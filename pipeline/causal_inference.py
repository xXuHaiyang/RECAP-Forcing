from typing import List, Optional
import torch

from utils import timers

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
from wan.modules.memory_bank import MemoryBank

from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, move_model_to_device_with_memory_preservation


class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        # Step 1: Initialize all models
        drop_rope = getattr(args, "drop_rope_generator", False)
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True,
            drop_rope=drop_rope) if generator is None else generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.independent_first_frame = args.independent_first_frame
        self.local_attn_size = self.generator.model.local_attn_size

        # Memory bank configuration
        self.use_memory_bank = getattr(args, "use_memory_bank", False)
        self.memory_bank = None
        if self.use_memory_bank:
            memory_bank_capacity = getattr(args, "memory_bank_capacity", 1024)
            model_dim = self.generator.model.dim
            num_heads = self.generator.model.num_heads
            head_dim = model_dim // num_heads
            _index_pick_mode = getattr(args, "memory_bank_index_pick_mode", "kmeans")
            self.memory_bank = MemoryBank(
                capacity=memory_bank_capacity,
                dim=model_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                num_layers=self.num_transformer_blocks,
                vanilla_kmeans_iters=getattr(args, "memory_bank_vanilla_kmeans_iters", 20),
                vanilla_warm_start=getattr(args, "memory_bank_vanilla_warm_start", True),
                bank_history_device=getattr(args, "memory_bank_history_device", "cpu"),
                index_pick_mode=_index_pick_mode,
                flow_model_name=getattr(args, "memory_bank_flow_model", None),
                flow_input_resolution=getattr(args, "memory_bank_flow_input_resolution", "half"),
                flow_reference_mode=getattr(args, "memory_bank_flow_reference_mode", "prev_frame"),
                flow_novelty_reduction=getattr(args, "memory_bank_flow_novelty_reduction", "max_pool"),
                flow_photo_weight=getattr(args, "memory_bank_flow_photo_weight", 0.5),
                flow_score_norm=getattr(args, "memory_bank_flow_score_norm", "none"),
                flow_iters=getattr(args, "memory_bank_flow_iters", 12),
                flow_history_device=getattr(args, "memory_bank_flow_history_device", "cpu"),
                flow_cycle_threshold=getattr(args, "memory_bank_flow_cycle_threshold", 2.0),
                flow_photo_threshold=getattr(args, "memory_bank_flow_photo_threshold", 0.2),
                flow_variant=getattr(args, "memory_bank_flow_variant", "default"),
                flow_adaptive_cycle=getattr(args, "memory_bank_flow_adaptive_cycle", False),
                flow_adaptive_a1=getattr(args, "memory_bank_flow_adaptive_a1", 0.01),
                flow_adaptive_a2=getattr(args, "memory_bank_flow_adaptive_a2", 0.5),
                flow_camera_comp=getattr(args, "memory_bank_flow_camera_comp", False),
                flow_camera_weight=getattr(args, "memory_bank_flow_camera_weight", 1.0),
                flow_camera_min_disp=getattr(args, "memory_bank_flow_camera_min_disp", 0.5),
                flow_camera_model=getattr(args, "memory_bank_flow_camera_model", "affine"),
                flow_persist_gate=getattr(args, "memory_bank_flow_persist_gate", 0),
                candidate_store=getattr(args, "memory_bank_candidate_store", "host"),
                dino_model_name=getattr(args, "memory_bank_dino_model", None),
                dino_input_resolution=getattr(args, "memory_bank_dino_input_resolution", (420, 728)),
                dino_match_threshold=getattr(args, "memory_bank_dino_match_threshold", 0.6),
                dino_novelty_floor=getattr(args, "memory_bank_dino_novelty_floor", 0.3),
                dino_centroid_ema=getattr(args, "memory_bank_dino_centroid_ema", 0.9),
                dino_gallery_cap=getattr(args, "memory_bank_dino_gallery_cap", 4096),
                dino_pick_cap_per_frame=getattr(args, "memory_bank_dino_pick_cap_per_frame", 0),
                dino_history_device=getattr(args, "memory_bank_dino_history_device", "gpu"),
            )
            if _index_pick_mode == "optical_flow":
                self.memory_bank.attach_vae(self.vae)
                self.memory_bank.build_flow_model(device=device)
            elif _index_pick_mode in ("dino_gallery", "dino_feat_kmeans"):
                self.memory_bank.attach_vae(self.vae)
                self.memory_bank.build_dino_model(device=device)
            print(f"Memory bank enabled (indexed-copy, pick={_index_pick_mode}): "
                  f"capacity={memory_bank_capacity}, "
                  f"history_device={self.memory_bank.bank_history_device}")

        print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        initial_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        profile: bool = False,
        low_memory: bool = False,
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            initial_latent (torch.Tensor): The initial latent tensor of shape
                (batch_size, num_input_frames, num_channels, height, width).
                If num_input_frames is 1, perform image to video.
                If num_input_frames is greater than 1, perform video extension.
            return_latents (bool): Whether to return the latents.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
                It is normalized to be in the range [0, 1].
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames
        with timers.section("text_encoder"):
            conditional_dict = self.text_encoder(
                text_prompts=text_prompts
            )

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Set up profiling if requested
        if profile:
            init_start = torch.cuda.Event(enable_timing=True)
            init_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            vae_start = torch.cuda.Event(enable_timing=True)
            vae_end = torch.cuda.Event(enable_timing=True)
            block_times = []
            block_start = torch.cuda.Event(enable_timing=True)
            block_end = torch.cuda.Event(enable_timing=True)
            init_start.record()

        # Step 1: Initialize KV cache to all zeros
        if self.kv_cache1 is None:
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
            self._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache[block_index]["is_init"] = False
            # reset kv cache
            for block_index in range(len(self.kv_cache1)):
                self.kv_cache1[block_index]["global_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)
                self.kv_cache1[block_index]["local_end_index"] = torch.tensor(
                    [0], dtype=torch.long, device=noise.device)

        # Reset memory bank for new inference
        if self.memory_bank is not None:
            self.memory_bank.reset(device=noise.device, dtype=noise.dtype)
            self.memory_bank.to(noise.device)

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            if self.independent_first_frame:
                # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
                assert (num_input_frames - 1) % self.num_frame_per_block == 0
                num_input_blocks = (num_input_frames - 1) // self.num_frame_per_block
                output[:, :1] = initial_latent[:, :1]
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    memory_bank=self.memory_bank,
                    update_memory_bank=True,
                )
                current_start_frame += 1
            else:
                # Assume num_input_frames is self.num_frame_per_block * num_input_blocks
                assert num_input_frames % self.num_frame_per_block == 0
                num_input_blocks = num_input_frames // self.num_frame_per_block

            for _ in range(num_input_blocks):
                current_ref_latents = \
                    initial_latent[:, current_start_frame:current_start_frame + self.num_frame_per_block]
                output[:, current_start_frame:current_start_frame + self.num_frame_per_block] = current_ref_latents
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    memory_bank=self.memory_bank,
                    update_memory_bank=True,
                )
                current_start_frame += self.num_frame_per_block

        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        for block_idx, current_num_frames in enumerate(all_num_frames):
            if profile:
                block_start.record()

            noisy_input = noise[
                :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]

            # Step 3.1: Spatial denoising loop
            denoise_timer = timers.section("denoise")
            denoise_timer.__enter__()
            for index, current_timestep in enumerate(self.denoising_step_list):
                # print(f"current_timestep: {current_timestep}")
                # set current timestep
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device,
                    dtype=torch.int64) * current_timestep

                if index < len(self.denoising_step_list) - 1:
                    _, denoised_pred = self.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        memory_bank=self.memory_bank,
                    )
                    next_timestep = self.denoising_step_list[index + 1]
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_timestep * torch.ones(
                            [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])
                else:
                    # for getting real output
                    _, denoised_pred = self.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        memory_bank=self.memory_bank,
                    )

            denoise_timer.__exit__(None, None, None)

            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: rerun with timestep zero to update KV cache using clean context
            # Also update memory bank with clean hidden states
            context_timestep = torch.ones_like(timestep) * self.args.context_noise
            with timers.section("context_rerun"):
                self.generator(
                    noisy_image_or_video=denoised_pred,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                    memory_bank=self.memory_bank,
                    update_memory_bank=True,
                )

            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_time = block_start.elapsed_time(block_end)
                block_times.append(block_time)

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        if profile:
            # End diffusion timing and synchronize CUDA
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()

        # Step 4: Decode the output
        # Chunked VAE decode to avoid OOM on long videos. Wan2.1 VAE is 3D
        # so chunking on the temporal axis can introduce mild boundary
        # artefacts at very small chunks; chunk_frames=30 (~7.5s) is a
        # conservative default. Set vae_decode_chunk_frames<=0 to disable.
        chunk = int(getattr(self.args, "vae_decode_chunk_frames", 30))
        with timers.section("vae_decode_final"):
            if chunk <= 0 or output.shape[1] <= chunk:
                video = self.vae.decode_to_pixel(output, use_cache=False)
                video = (video * 0.5 + 0.5).clamp(0, 1)
            else:
                parts = []
                for s in range(0, output.shape[1], chunk):
                    part = self.vae.decode_to_pixel(
                        output[:, s:s + chunk], use_cache=False)
                    # Normalize each chunk while it is still small on GPU, then
                    # offload to CPU. Never re-materialize the full-length pixel
                    # video on GPU: at 5 min (~4800 pixel frames) that is ~21 GB
                    # and OOMs an 80 GB card even though each chunk fits easily.
                    # Elementwise normalize commutes with the temporal cat, so the
                    # result is identical to decoding + normalizing all at once.
                    part = (part * 0.5 + 0.5).clamp(0, 1)
                    parts.append(part.cpu())
                    del part
                    torch.cuda.empty_cache()
                video = torch.cat(parts, dim=1)          # assembled on CPU
                del parts

        if profile:
            # End VAE timing and synchronize CUDA
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output
        else:
            return video

    # ------------------------------------------------------------------
    # Multi-shot (cut-aware) extension
    # ------------------------------------------------------------------
    def _reset_sink_to_recent_block(self):
        """Re-anchor the persistent sink to the FIRST frame of the most
        recently written block (= the opening frame of the new shot).

        The KV cache stores raw (pre-RoPE) K/V; RoPE is applied at
        retrieval with the sink pinned to freq[0] (V-sink window trick).
        The sink slot is always ``[:sink_tokens]`` and is never touched by
        the sliding-window roll (which starts at ``sink_tokens``), so the
        most-recent block always lives at ``[le - block_token_count : le]``
        regardless of how far the window has shifted. We copy that block's
        first ``sink_tokens`` (frame 0 of the new shot) into the sink slot,
        pre-RoPE → consistent with the existing sink-swap in causal_model.
        """
        attn0 = self.generator.model.blocks[0].self_attn
        sink_size = attn0.sink_size
        if sink_size <= 0:
            return
        sink_tokens = sink_size * self.frame_seq_length
        block_token_count = self.num_frame_per_block * self.frame_seq_length
        for layer_i in range(self.num_transformer_blocks):
            cache = self.kv_cache1[layer_i]
            le = cache["local_end_index"].item()
            src_lo = le - block_token_count
            assert src_lo >= sink_tokens, (
                f"sink reset source [{src_lo}:{src_lo + sink_tokens}] would "
                f"overlap the sink slot [0:{sink_tokens}] (le={le})"
            )
            cache["k"][:, :sink_tokens] = cache["k"][:, src_lo:src_lo + sink_tokens].clone()
            cache["v"][:, :sink_tokens] = cache["v"][:, src_lo:src_lo + sink_tokens].clone()

    @torch.no_grad()
    def inference_multishot(
        self,
        noise: torch.Tensor,
        shots: List[dict],
        cut_aware: bool = True,
        hard_cut: bool = False,
        return_latents: bool = False,
        low_memory: bool = False,
    ) -> torch.Tensor:
        """Generate a multi-shot video as ONE continuous AR rollout.

        Args:
            noise: [B, num_frames, C, H, W]. num_frames must equal
                ``sum(shot["num_blocks"]) * num_frame_per_block``.
            shots: ordered list of ``{"prompt": str, "num_blocks": int}``.
                Each shot is a contiguous run of AR blocks conditioned on
                its own text prompt. A "cut" is the first block of every
                shot after the first.
            cut_aware: True → OURS (cut-aware): at each cut we (1) switch
                text conditioning, (2) re-baseline the optical-flow picker,
                (3) re-anchor the sink to the new shot's opening frame.
                False → NAIVE baseline: only the text conditioning switches;
                the sink stays pinned to the video's frame 0 and the flow
                picker sees the cut as a giant disocclusion. The memory
                bank ACCUMULATES across shots in both modes.

        Single-shot ``inference`` is untouched; all cut behavior is gated
        by this separate method (T2V only, no I2V / profiling path).
        """
        assert not self.independent_first_frame, (
            "inference_multishot supports the standard (non-independent-"
            "first-frame) T2V model only"
        )
        batch_size, num_frames, num_channels, height, width = noise.shape
        assert num_frames % self.num_frame_per_block == 0
        num_blocks = num_frames // self.num_frame_per_block
        total_shot_blocks = sum(int(s["num_blocks"]) for s in shots)
        assert total_shot_blocks == num_blocks, (
            f"shots cover {total_shot_blocks} blocks but noise has "
            f"{num_blocks} blocks ({num_frames} frames / "
            f"{self.num_frame_per_block} per block)"
        )

        # Per-shot text conditioning (one text_encoder call per shot).
        shot_conds = [
            self.text_encoder(text_prompts=[str(s["prompt"])] * batch_size)
            for s in shots
        ]
        # block_idx → shot_idx, and the set of cut-boundary block indices.
        block_shot = []
        cut_blocks = set()
        running = 0
        for si, s in enumerate(shots):
            if si > 0:
                cut_blocks.add(running)
            for _ in range(int(s["num_blocks"])):
                block_shot.append(si)
            running += int(s["num_blocks"])

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(
                self.text_encoder, target_device=gpu,
                preserved_memory_gb=gpu_memory_preservation)

        output = torch.zeros(
            [batch_size, num_frames, num_channels, height, width],
            device=noise.device, dtype=noise.dtype,
        )

        # Fresh caches every call (mirrors inference's reset semantics).
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        self._initialize_crossattn_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        if self.memory_bank is not None:
            self.memory_bank.reset(device=noise.device, dtype=noise.dtype)
            self.memory_bank.to(noise.device)

        current_start_frame = 0
        all_num_frames = [self.num_frame_per_block] * num_blocks
        for block_idx, current_num_frames in enumerate(all_num_frames):
            shot_idx = block_shot[block_idx]
            conditional_dict = shot_conds[shot_idx]
            is_cut = block_idx in cut_blocks

            # ── Cut handling (before generating the cut block) ──────────
            # Prompt switch (BOTH modes): the cross-attn cache holds the
            # previous shot's text K/V keyed by is_init; clear it so the new
            # shot's prompt is actually re-encoded (else it is ignored).
            if is_cut:
                for block_index in range(self.num_transformer_blocks):
                    self.crossattn_cache[block_index]["is_init"] = False
                # Hard cut (controlled-reappearance benchmark): wipe the
                # sliding window so the new shot regenerates from the prompt
                # plus persistent memory ONLY (sink slot kept; memory bank
                # untouched). The window restarts right after the sink; the
                # global index is re-synced to the cut block's start token so
                # the next write lands at [sink_tokens : sink_tokens+new].
                if hard_cut:
                    _attn0 = self.generator.model.blocks[0].self_attn
                    _sink_tokens = max(0, _attn0.sink_size) * self.frame_seq_length
                    _cut_start_tokens = current_start_frame * self.frame_seq_length
                    for _layer_i in range(self.num_transformer_blocks):
                        _cache = self.kv_cache1[_layer_i]
                        _cache["local_end_index"].fill_(_sink_tokens)
                        _cache["global_end_index"].fill_(_cut_start_tokens)
                # Flow re-baseline (OURS only): treat this block's first
                # frame as the fresh reference, not a disocclusion vs the
                # previous shot. Runs before the block's compute_block_novelty
                # (which fires inside the Step-3.3 rerun below).
                if cut_aware and self.memory_bank is not None:
                    self.memory_bank.rebaseline_flow()

            noisy_input = noise[
                :, current_start_frame:current_start_frame + current_num_frames]

            # Spatial denoising loop.
            for index, current_timestep in enumerate(self.denoising_step_list):
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device, dtype=torch.int64) * current_timestep
                if index < len(self.denoising_step_list) - 1:
                    _, denoised_pred = self.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        memory_bank=self.memory_bank,
                    )
                    next_timestep = self.denoising_step_list[index + 1]
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_timestep * torch.ones(
                            [batch_size * current_num_frames],
                            device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])
                else:
                    _, denoised_pred = self.generator(
                        noisy_image_or_video=noisy_input,
                        conditional_dict=conditional_dict,
                        timestep=timestep,
                        kv_cache=self.kv_cache1,
                        crossattn_cache=self.crossattn_cache,
                        current_start=current_start_frame * self.frame_seq_length,
                        memory_bank=self.memory_bank,
                    )

            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: clean-context rerun (updates KV cache + memory bank).
            context_timestep = torch.ones_like(timestep) * self.args.context_noise
            self.generator(
                noisy_image_or_video=denoised_pred,
                conditional_dict=conditional_dict,
                timestep=context_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=current_start_frame * self.frame_seq_length,
                memory_bank=self.memory_bank,
                update_memory_bank=True,
            )

            # ── Cut handling (after the cut block is written) ───────────
            # Re-anchor the sink to the new shot's opening frame (OURS only)
            # so blocks AFTER the cut anchor to shot content, not frame 0.
            # Under hard_cut the frame-0 sink is deliberately KEPT: it is the
            # shared anchor of both arms, so the bank is the only cross-shot
            # channel that can carry a subject through the gap.
            if is_cut and cut_aware and not hard_cut:
                self._reset_sink_to_recent_block()

            current_start_frame += current_num_frames

        # Decode in fp32 for numerical safety. The cut-aware ("ours") path
        # can produce slightly wider-range post-cut latents that overflow the
        # bf16 VAE decoder → NaN pixels, which write_video silently DROPS
        # (truncating the mp4). Upcast the VAE + latents to fp32 for the
        # decode (applied to BOTH modes so ours-vs-naive stays a fair
        # comparison), then restore the VAE dtype. nan_to_num is a final
        # guard so every frame is always encodable.
        vae_dtype = next(self.vae.parameters()).dtype
        self.vae.float()
        output = output.float()
        chunk = int(getattr(self.args, "vae_decode_chunk_frames", 30))
        try:
            if chunk <= 0 or output.shape[1] <= chunk:
                video = self.vae.decode_to_pixel(output, use_cache=False)
                video = (video * 0.5 + 0.5).clamp(0, 1)
            else:
                parts = []
                for s in range(0, output.shape[1], chunk):
                    part = self.vae.decode_to_pixel(output[:, s:s + chunk], use_cache=False)
                    part = (part * 0.5 + 0.5).clamp(0, 1)
                    parts.append(part.cpu())
                    del part
                    torch.cuda.empty_cache()
                video = torch.cat(parts, dim=1)
                del parts
        finally:
            self.vae.to(dtype=vae_dtype)
        video = torch.nan_to_num(video, nan=0.0, posinf=1.0, neginf=0.0)

        if return_latents:
            return video, output
        return video

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        if self.local_attn_size != -1:
            # Use the local attention size to compute the KV cache size
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            # Use the default KV cache size
            kv_cache_size = 32760

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
