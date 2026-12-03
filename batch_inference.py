import argparse
import json
import resource
import time
import torch
import torch.multiprocessing as mp
import os
from omegaconf import OmegaConf
import subprocess
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg
from einops import rearrange


def _fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"

from pipeline import CausalDiffusionInferencePipeline, CausalInferencePipeline
from utils.misc import set_seed
from utils import timers
from demo_utils.memory import get_cuda_free_memory_gb, DynamicSwapInstaller


def load_prompts(prompt_path):
    with open(prompt_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def make_filename(line_idx, prompt, sample_idx):
    stem = "".join(c for c in prompt[:20] if c.isalnum() or c in " _-").strip().replace(" ", "_")
    return f"line{line_idx}_{stem}-{sample_idx}.mp4"


def write_mp4(frames, output_path, fps=16):
    """uint8 frames [T, H, W, 3] -> output_path, H.264 with x264's defaults (preset medium, CRF 23,
    yuv420p) as torchvision's write_video, but byte-deterministic: bitexact muxing, no metadata,
    a fixed thread count (x264's output depends on it). Written to a temp name then renamed, so a
    worker killed mid-write never leaves a truncated .mp4 that resume would count as done."""
    t, h, w, _ = frames.shape
    tmp_path = output_path + f".tmp{os.getpid()}.mp4"
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
         "-pix_fmt", "yuv420p", "-threads", "8", "-map_metadata", "-1", "-fflags", "+bitexact",
         "-flags:v", "+bitexact", tmp_path],
        input=frames.tobytes(), check=True)
    os.replace(tmp_path, output_path)


def worker(gpu_id, task_queue, args, done_counter, total_tasks, start_time):
    """Each worker loads the model onto one GPU and pulls tasks from a shared queue."""
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    # One intra-op thread pool per worker over a shared host: torch's default (all cores per
    # process) oversubscribes the CPU and stalls the bank's small CPU gathers.
    torch.set_num_threads(args.cpu_threads or max(1, min(8, (os.cpu_count() or 1) // args.num_gpus)))

    free_mem = get_cuda_free_memory_gb(device)
    print(f"[GPU {gpu_id}] Free VRAM: {free_mem:.1f} GB")
    low_memory = free_mem < 40

    # ---- load config & pipeline ----
    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)

    # Inference rollouts are ~80 blocks vs training's 7 — the per-block K/V
    # history grows ~11× and OOMs on GPU. Force history offload to CPU at
    # inference; the live bank_k/bank_v stays on GPU regardless (see
    # memory_bank.record_block_kv).
    if "memory_bank_history_device" in config:
        config.memory_bank_history_device = "cpu"

    if hasattr(config, 'denoising_step_list'):
        pipeline = CausalInferencePipeline(config, device=device)
    else:
        pipeline = CausalDiffusionInferencePipeline(config, device=device)

    # ---- load checkpoint ----
    if args.checkpoint_path:
        full_state_dict = torch.load(args.checkpoint_path, map_location="cpu")
        key = 'generator_ema' if args.use_ema else 'generator'
        if key not in full_state_dict:  # e.g. the released Self-Forcing checkpoint only ships 'generator_ema'
            key = 'generator_ema' if 'generator_ema' in full_state_dict else 'generator'
        gen_state_dict = full_state_dict[key]
        gen_state_dict = {
            k.replace('._fsdp_wrapped_module', ''): v
            for k, v in gen_state_dict.items()
        }
        pipeline.generator.load_state_dict(gen_state_dict)

        if "memory_bank" in full_state_dict and pipeline.memory_bank is not None:
            pipeline.memory_bank.load_state_dict(full_state_dict["memory_bank"])
            print(f"[GPU {gpu_id}] Loaded memory bank weights")

        del full_state_dict

    # ---- move to device ----
    pipeline = pipeline.to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    else:
        pipeline.text_encoder.to(device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)

    print(f"[GPU {gpu_id}] Model loaded, processing tasks...")
    # Encode each finished video in the background while the next one generates; at most one
    # video is in flight.
    writer = ThreadPoolExecutor(max_workers=1)
    pending_write = None

    # ---- consume tasks from the shared queue ----
    while True:
        task = task_queue.get()
        if task is None:  # poison pill → exit
            break

        line_idx, prompt, sample_idx = task

        # Deterministic seed per (prompt, sample_idx) pair
        set_seed(args.base_seed + sample_idx)

        sampled_noise = torch.randn(
            [1, args.num_output_frames, 16, 60, 104],
            device=device, dtype=torch.bfloat16,
        )

        timers.reset()
        cpu0 = resource.getrusage(resource.RUSAGE_SELF)
        t_gen = time.perf_counter()
        video, latents = pipeline.inference(
            noise=sampled_noise,
            text_prompts=[prompt],
            return_latents=True,
            initial_latent=None,
            low_memory=low_memory,
        )

        gen_seconds = time.perf_counter() - t_gen
        with timers.section("to_uint8"):
            # truncating float -> uint8, as torchvision's write_video
            video_out = (255.0 * rearrange(video, 'b t c h w -> b t h w c')).to(torch.uint8).cpu().numpy()
        pipeline.vae.model.clear_cache()

        filename = make_filename(line_idx, prompt, sample_idx)
        output_path = os.path.join(args.output_folder, filename)
        with timers.section("write_wait"):  # the previous video's encode, if still running
            if pending_write is not None:
                pending_write.result()
        pending_write = writer.submit(write_mp4, video_out[0], output_path)
        if timers.ENABLED:  # profiling: per-section wall time, process CPU time, latents for identity checks
            cpu1 = resource.getrusage(resource.RUSAGE_SELF)
            with open(output_path[:-4] + ".timers.json", "w") as f:
                json.dump({
                    "generate_seconds": round(gen_seconds, 2),
                    "video_seconds": round(time.perf_counter() - t_gen, 2),
                    "process_cpu_seconds": round(cpu1.ru_utime + cpu1.ru_stime - cpu0.ru_utime - cpu0.ru_stime, 1),
                    "torch_threads": torch.get_num_threads(),
                    "max_rss_gb": round(cpu1.ru_maxrss / 2**20, 2),  # ru_maxrss is KiB on Linux
                    "max_gpu_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                    "sections": timers.snapshot(),
                }, f, indent=1)
            torch.save(latents.cpu(), output_path[:-4] + ".latents.pt")
        with done_counter.get_lock():
            done_counter.value += 1
            count = done_counter.value
        elapsed = time.time() - start_time.value
        rate = count / elapsed if elapsed > 0 else 0.0
        eta = (total_tasks - count) / rate if rate > 0 else 0.0
        pct = 100.0 * count / total_tasks
        print(
            f"[GPU {gpu_id}] [{count}/{total_tasks} {pct:5.1f}%] "
            f"elapsed={_fmt_eta(elapsed)} ETA={_fmt_eta(eta)} "
            f"({rate*60:.2f}/min) Saved: {filename}",
            flush=True,
        )

        del video, latents, video_out, sampled_noise
        torch.cuda.empty_cache()

    if pending_write is not None:
        pending_write.result()
    writer.shutdown()
    print(f"[GPU {gpu_id}] Finished.")


def main():
    parser = argparse.ArgumentParser(description="Batch inference with multi-GPU worker pool")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_folder", type=str, default="VBench_Long")
    parser.add_argument("--model_name", type=str, required=True,
                        help="Sub-folder under output_folder, e.g. vsink1_local6_1.3b")
    parser.add_argument("--num_output_frames", type=int, default=21)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--num_samples", type=int, default=5,
                        help="Number of samples per prompt")
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--base_seed", type=int, default=0)
    parser.add_argument("--cpu_threads", type=int, default=0,
                        help="torch intra-op CPU threads per worker; 0 = min(8, cores / num_gpus)")
    args = parser.parse_args()

    # ---- output directory: VBench_Long_Dynamic_Degree/{model_name} ----
    args.output_folder = os.path.join(args.output_folder, args.model_name)
    os.makedirs(args.output_folder, exist_ok=True)

    # ---- build full task list ----
    prompts = load_prompts(args.data_path)
    total_videos = len(prompts) * args.num_samples
    print(f"Loaded {len(prompts)} prompts × {args.num_samples} samples = {total_videos} videos")
    print(f"Using {args.num_gpus} GPUs")
    print(f"Output: {args.output_folder}")

    tasks = [(li, prompt, si) for li, prompt in enumerate(prompts) for si in range(args.num_samples)]

    # ---- resume: skip already-generated videos ----
    existing = set(os.listdir(args.output_folder))
    tasks = [(li, p, si) for li, p, si in tasks if make_filename(li, p, si) not in existing]

    skipped = total_videos - len(tasks)
    if skipped:
        print(f"Resuming: skipping {skipped} already generated videos")
    if not tasks:
        print("All videos already generated!")
        return
    print(f"Remaining tasks: {len(tasks)}")

    # ---- shared queue + poison pills ----
    task_queue = mp.Queue()
    for t in tasks:
        task_queue.put(t)
    for _ in range(args.num_gpus):
        task_queue.put(None)

    done_counter = mp.Value('i', 0)
    start_time = mp.Value('d', time.time())

    # ---- spawn one worker per GPU ----
    processes = []
    for gpu_id in range(args.num_gpus):
        p = mp.Process(target=worker, args=(gpu_id, task_queue, args, done_counter, len(tasks), start_time))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print(f"\nDone! Generated {done_counter.value} videos in {args.output_folder}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
