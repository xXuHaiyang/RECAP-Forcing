<div align="center">

# RECAP-Forcing

### REtaining Content APpearances for Long Video Generation

[Haiyang Xu](https://xxuhaiyang.github.io/) · [Zheng Ding](https://scholar.google.com/citations?user=TOYBXFQAAAAJ&hl=en) · [Zhuowen Tu](https://pages.ucsd.edu/~ztu/)

UC San Diego

[![Project Page](https://img.shields.io/badge/Project-Page-A84A2B?logo=googlechrome&logoColor=white)](https://xxuhaiyang.github.io/RECAP-Forcing/)
[![Paper](https://img.shields.io/badge/arXiv-2608.26671-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.26671)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

<img src="assets/teaser.jpg" width="100%" alt="Minute-long generation, consistent and dynamic">

**Minute-long generation, consistent *and* dynamic — training-free, on a frozen 1.3B causal backbone.**

</div>

## 🔍 Overview

Long autoregressive video generation must decide, within a finite attention window, which information from an ever-expanding history to retain. Instead of organizing memory temporally (keep recent, discard old), **RECAP-Forcing organizes memory by appearance novelty**: the KV cache of newly appearing content — entering subjects, disoccluded regions, new scenes — is retained at the moment it first becomes visible, so **memory scales with the amount of newly introduced content rather than with video length**.

Two mechanisms instantiate this single principle, entirely at inference time:

- 🧲 **Reinforced attention sink** — the opening scene is the video's first appearance event; a pre-softmax bias (λ = 5) turns the sink into memory that later queries genuinely retrieve.
- 🌊 **Optical-flow novelty bank** — RAFT flow detects novel appearance events after *t* = 0; their original per-layer keys/values are copied verbatim into a fixed budget of K = 1,560 slots, retained by novelty, never by recency.

No training, no learnable parameters, one setting for every prompt.

## 🔥 News

- **[2026-08]** Paper is on [arXiv](https://arxiv.org/abs/2608.26671)! 📄
- **[2026-08]** Code released! 🎉
- **[2026-08]** [Project page](https://xxuhaiyang.github.io/RECAP-Forcing/) is live, with 60-second galleries and side-by-side comparisons.

## 🛠️ Installation

```bash
conda create -n recap_forcing python=3.10 -y
conda activate recap_forcing
pip install torch torchvision          # tested with torch 2.8.0 (CUDA 12.8)
pip install -r requirements.txt
pip install flash-attn --no-build-isolation   # optional; falls back to PyTorch attention
pip install -e .
```

## 📦 Checkpoints

| Model | Purpose | Source |
|---|---|---|
| Wan2.1-T2V-1.3B | base model (DiT + VAE + T5) | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) |
| vsink1_ema_600.pt | causal generator (V-sink backbone) | [xuhaiyang3110/RECAP-Forcing](https://huggingface.co/xuhaiyang3110/RECAP-Forcing) |

```bash
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir-use-symlinks False --local-dir wan_models/Wan2.1-T2V-1.3B
huggingface-cli download xuhaiyang3110/RECAP-Forcing vsink1_ema_600.pt --local-dir checkpoints/
```

> [!NOTE]
> RECAP-Forcing is applied **entirely at inference time** — no fine-tuning is involved. The checkpoint above is our own trained baseline, following the Infinite-Forcing recipe (V-sink: `sink_size: 1`, `local_attn_size: 6`).

## 🚀 Quick Start

Generate a 60-second video (240 latent frames) with RECAP-Forcing:

```bash
python inference.py \
  --config_path configs/recap_forcing_inference.yaml \
  --checkpoint_path checkpoints/vsink1_ema_600.pt \
  --data_path prompts/demo.txt \
  --output_folder outputs/ \
  --num_output_frames 240
```

`--data_path` is a plain text file with one prompt per line; `--seed` and `--num_samples` control sampling. Both method knobs (the novelty bank and the sink reinforcement) are set in the config, so no extra flags are needed.

> [!TIP]
> Run from the repository root — the entry scripts resolve `configs/default_config.yaml` and `wan_models/` relative to it. A 60-second video takes ~2.5 minutes on one H100/GH200.

## ⚙️ Configuration

The release config is [`configs/recap_forcing_inference.yaml`](configs/recap_forcing_inference.yaml). Key settings:

| Knob | Value | Meaning |
|---|---|---|
| `memory_bank_capacity` | `1560` | Novelty bank size K (one frame's worth of tokens) |
| `model_kwargs.sink_attn_scale` | `5.0` | Sink reinforcement λ = 5 (pre-softmax `log λ` bias on sink keys) |
| `memory_bank_index_pick_mode` | `optical_flow` | RAFT-based appearance novelty selects which patches enter the bank |
| `model_kwargs.sink_size` | `1` | Number of persistent sink frames |
| `model_kwargs.local_attn_size` | `6` | Sliding attention window, in latent frames |
| `memory_bank_history_device` | `cpu` | Keep the novel-token history on CPU (required for 240-frame generation with `candidate_store: host`) |
| `memory_bank_candidate_store` | `gpu` | Keep only the bank's tokens and the not-yet-eligible candidates, on GPU (bounded memory, no host↔device copies; admits the same tokens as `host`, the release behaviour that keeps every candidate of the rollout on CPU) |

**Batch generation.** `batch_inference.py` seeds each (prompt, sample) independently, so outputs do not depend on how tasks are split across GPUs, and writes byte-deterministic mp4s. `RECAP_TIMERS=1` adds per-video section timers, CPU time, peak memory and the latents next to each video.

**Ablations.** Disable the novelty bank with `use_memory_bank: false`; disable the sink reinforcement with `sink_attn_scale: 1.0` (or `--sink_attn_scale 1.0` on the command line, which overrides the config).

## 📊 Results

VBench-Long, 128 prompts × 5 seeds, 60-second videos:

| Method | Dynamic Degree ↑ | Quality ↑ | Semantic ↑ | **Total ↑** |
|---|---|---|---|---|
| Self-Forcing | 27.5 | 80.4 | 58.0 | 75.9 |
| **+ RECAP-Forcing** | **58.1** | **82.9** | **65.5** | **79.5** |

More results — four backbones, training-free memory baselines, a 216-judgment human study, and minute-long video galleries — on the [project page](https://xxuhaiyang.github.io/RECAP-Forcing/).

## 🙏 Acknowledgements

This codebase is built on [Self-Forcing](https://github.com/guandeh17/Self-Forcing). We also thank the authors of [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [RAFT](https://github.com/princeton-vl/RAFT).

## 📄 License

This project is released under the Apache 2.0 License.

## 📖 Citation

If you find this work useful, please consider citing:

```bibtex
@article{recapforcing2026,
  title   = {RECAP-Forcing: REtaining Content APpearances for Long Video Generation},
  author  = {Xu, Haiyang and Ding, Zheng and Tu, Zhuowen},
  journal = {arXiv preprint arXiv:2608.26671},
  year    = {2026}
}
```
