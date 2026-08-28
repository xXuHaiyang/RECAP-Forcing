import argparse
import torch
import os
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from torchvision.io import write_video
from einops import rearrange
import torch.distributed as dist
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from pipeline import (
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
)
from utils.dataset import TextDataset, TextImagePairDataset
from utils.misc import set_seed

from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, help="Path to the config file")
parser.add_argument("--checkpoint_path", type=str, help="Path to the checkpoint folder")
parser.add_argument("--data_path", type=str, help="Path to the dataset")
parser.add_argument("--extended_prompt_path", type=str, help="Path to the extended prompt")
parser.add_argument("--output_folder", type=str, help="Output folder")
parser.add_argument("--num_output_frames", type=int, default=21,
                    help="Number of overlap frames between sliding windows")
parser.add_argument("--i2v", action="store_true", help="Whether to perform I2V (or T2V by default)")
parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA parameters")
parser.add_argument("--seed", type=int, default=0, help="Random seed")
parser.add_argument("--num_samples", type=int, default=1, help="Number of samples to generate per prompt")
parser.add_argument("--save_with_index", action="store_true",
                    help="Whether to save the video using the index or prompt as the filename")
parser.add_argument("--sink_attn_scale", type=float, default=None,
                    help="Inference-only override: multiply sink K positions' un-normalized "
                         "attention weight by this factor (adds log(scale) pre-softmax bias). "
                         "Default = whatever the loaded ckpt's model_kwargs specified (usually 1.0).")
parser.add_argument("--bank_attn_scale", type=float, default=None,
                    help="Inference-only override: multiply memory-bank K positions' un-normalized "
                         "attention weight by this factor. Same semantics as --sink_attn_scale.")
args = parser.parse_args()


# Initialize distributed inference
if "LOCAL_RANK" in os.environ:
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()
    set_seed(args.seed + local_rank)
else:
    device = torch.device("cuda")
    local_rank = 0
    world_size = 1
    set_seed(args.seed)

gpu = device
print(f'Free VRAM {get_cuda_free_memory_gb(gpu)} GB')
low_memory = get_cuda_free_memory_gb(gpu) < 40

torch.set_grad_enabled(False)

config = OmegaConf.load(args.config_path)
default_config = OmegaConf.load("configs/default_config.yaml")
config = OmegaConf.merge(default_config, config)

# Initialize pipeline
if hasattr(config, 'denoising_step_list'):
    # Few-step inference
    pipeline = CausalInferencePipeline(config, device=device)
else:
    # Multi-step diffusion inference
    pipeline = CausalDiffusionInferencePipeline(config, device=device)

if args.checkpoint_path:
    full_state_dict = torch.load(args.checkpoint_path, map_location="cpu")
    # pipeline.generator.load_state_dict(state_dict['generator' if not args.use_ema else 'generator_ema'])
    key = 'generator_ema' if args.use_ema else 'generator'
    if key not in full_state_dict:  # e.g. the released Self-Forcing checkpoint only ships 'generator_ema'
        key = 'generator_ema' if 'generator_ema' in full_state_dict else 'generator'
    gen_state_dict = full_state_dict[key]
    gen_state_dict = {k.replace('._fsdp_wrapped_module', ''):v for k, v in gen_state_dict.items()}
    pipeline.generator.load_state_dict(gen_state_dict)

    # Load memory bank projections if present
    if "memory_bank" in full_state_dict and pipeline.memory_bank is not None:
        pipeline.memory_bank.load_state_dict(full_state_dict["memory_bank"])
        print("Loaded memory bank projection weights from checkpoint")

    checkpoint_step = os.path.basename(os.path.dirname(args.checkpoint_path))
    checkpoint_step = checkpoint_step.split('_')[-1]
    del full_state_dict


pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
else:
    pipeline.text_encoder.to(device=gpu)
pipeline.generator.to(device=gpu)
pipeline.vae.to(device=gpu)


# Inference-only sink/bank attention-weight reinforcement override. When set,
# overwrites the per-block scales that the ckpt was loaded with — lets us
# probe "what if I reinforce sink/bank attention at inference time only"
# without retraining. When not set, the ckpt's training-time values (usually
# 1.0) are preserved.
if args.sink_attn_scale is not None or args.bank_attn_scale is not None:
    for block in pipeline.generator.model.blocks:
        if args.sink_attn_scale is not None:
            block.self_attn.sink_attn_scale = float(args.sink_attn_scale)
        if args.bank_attn_scale is not None:
            block.self_attn.bank_attn_scale = float(args.bank_attn_scale)
    sa = args.sink_attn_scale if args.sink_attn_scale is not None else "unchanged"
    ba = args.bank_attn_scale if args.bank_attn_scale is not None else "unchanged"
    print(f"[attn-scale override] sink={sa}  bank={ba}  (applies log(scale) bias to pre-softmax logits)")

# Create dataset
if args.i2v:
    assert not dist.is_initialized(), "I2V does not support distributed inference yet"
    transform = transforms.Compose([
        transforms.Resize((480, 832)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    dataset = TextImagePairDataset(args.data_path, transform=transform)
else:
    dataset = TextDataset(prompt_path=args.data_path, extended_prompt_path=args.extended_prompt_path)
num_prompts = len(dataset)
print(f"Number of prompts: {num_prompts}")

if dist.is_initialized():
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
else:
    sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

# Create output directory (only on main process to avoid race conditions)
args.output_folder = os.path.join(args.output_folder, checkpoint_step)
if local_rank == 0:
    os.makedirs(args.output_folder, exist_ok=True)

if dist.is_initialized():
    dist.barrier()


def encode(self, videos: torch.Tensor) -> torch.Tensor:
    device, dtype = videos[0].device, videos[0].dtype
    scale = [self.mean.to(device=device, dtype=dtype),
             1.0 / self.std.to(device=device, dtype=dtype)]
    output = [
        self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
        for u in videos
    ]

    output = torch.stack(output, dim=0)
    return output


for i, batch_data in tqdm(enumerate(dataloader), disable=(local_rank != 0)):
    idx = batch_data['idx'].item()


    # For DataLoader batch_size=1, the batch_data is already a single item, but in a batch container
    # Unpack the batch data for convenience
    if isinstance(batch_data, dict):
        batch = batch_data
    elif isinstance(batch_data, list):
        batch = batch_data[0]  # First (and only) item in the batch

    all_video = []
    num_generated_frames = 0  # Number of generated (latent) frames

    if args.i2v:
        # For image-to-video, batch contains image and caption
        prompt = batch['prompts'][0]  # Get caption from batch
        prompts = [prompt] * args.num_samples

        # Process the image
        image = batch['image'].squeeze(0).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)

        # Encode the input image as the first latent
        initial_latent = pipeline.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
        initial_latent = initial_latent.repeat(args.num_samples, 1, 1, 1, 1)

        sampled_noise = torch.randn(
            [args.num_samples, args.num_output_frames - 1, 16, 60, 104], device=device, dtype=torch.bfloat16
        )
    else:
        # For text-to-video, batch is just the text prompt
        prompt = batch['prompts'][0]
        extended_prompt = batch['extended_prompts'][0] if 'extended_prompts' in batch else None
        if extended_prompt is not None:
            prompts = [extended_prompt] * args.num_samples
        else:
            prompts = [prompt] * args.num_samples
        initial_latent = None

        sampled_noise = torch.randn(
            [args.num_samples, args.num_output_frames, 16, 60, 104], device=device, dtype=torch.bfloat16
        )


    # Generate 81 frames
    video, latents = pipeline.inference(
        noise=sampled_noise,
        text_prompts=prompts,
        return_latents=True,
        initial_latent=initial_latent,
        low_memory=low_memory,
    )
    current_video = rearrange(video, 'b t c h w -> b t h w c').cpu()
    all_video.append(current_video)
    num_generated_frames += latents.shape[1]

    # Final output video
    video = 255.0 * torch.cat(all_video, dim=1)

    # Clear VAE cache
    pipeline.vae.model.clear_cache()

    # Save the video if the current prompt is not a dummy prompt
    if idx < num_prompts:
        model = "regular" if not args.use_ema else "ema"
        # num_samples==1 keeps the legacy "{prompt}.mp4" name (matches existing
        # comparison dirs); num_samples>1 writes "{prompt}-{idx}.mp4" per sample.
        for sample_idx in range(args.num_samples):
            if args.save_with_index:
                prompt_id = f"{idx + 1:02d}"
                if args.num_samples == 1:
                    output_name = f"{prompt_id}.mp4"
                else:
                    output_name = f"{prompt_id}_s{sample_idx + 1:02d}.mp4"
            else:
                if args.num_samples == 1:
                    output_name = f"{prompt[:50]}.mp4"
                else:
                    output_name = f"{prompt[:50]}-{sample_idx}.mp4"

            output_path = os.path.join(args.output_folder, output_name)
            write_video(output_path, video[sample_idx], fps=16)


if dist.is_initialized():
    dist.barrier()