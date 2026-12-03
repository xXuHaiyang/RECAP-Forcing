"""
Indexed-copy memory bank for infinite-length autoregressive video generation.

Bank slot K/V is sourced **directly** from each transformer layer's existing
``kv_cache["k"]/["v"]`` at the moment the source token's frame was generated.
No projection MLPs, no side-stream re-computation, no K-generation step at all.

Pipeline (per AR block, fired in the Step-3.3 context rerun):

  1. ``record_block_kv(layer_idx, block_id, k_slice, v_slice)`` for L=0..29
     captures the just-finished block's per-layer K/V (CPU-offloaded by
     default).
  2. ``update(tokens, positions)`` accumulates the block's layer-0
     patch-embedding tokens + per-token (t, h, w) source positions into the
     selection buffer.
  3. ``notify_block_end(...)`` filters the buffer by exclusion zones (sink +
     next-block recent), then picks ``capacity`` source positions per
     ``index_pick_mode``: ``"kmeans"`` runs vanilla KMeans++ with
     ``pick_nearest``; ``"random"`` (content-blind baseline) takes a uniform
     random permutation of the filtered buffer. For each picked slot, looks
     up its per-layer K/V from the history buffers and writes into
     ``bank_k[L, b, slot]`` / ``bank_v[L, b, slot]``.
  4. ``get_kv(layer_idx)`` returns ``bank_k[layer_idx][:, active_mask]``,
     ``bank_v[layer_idx][:, active_mask]`` — pure slice, zero compute.

KV cache structure with bank inserted:
    [Sink] | [Bank] | [Recent] | [Current]

By design, indexed-copy bank K at layer L is a literal historical recent-K
value at that layer — same ``self.k(norm(x))`` distribution as sink/prior/
current K.
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import timers


class MemoryBank(nn.Module):
    """Indexed-copy memory bank.

    Args:
        capacity: Number of bank slots (K).
        dim: Model hidden dimension (used by the KMeans content space — the
            patch-embedding/layer-0 representation).
        num_heads: Number of attention heads (for K/V storage).
        head_dim: Dimension per attention head.
        num_layers: Number of transformer layers.
        vanilla_kmeans_iters: Number of Lloyd iters per ``notify_block_end``.
        vanilla_warm_start: Reuse previous centroids as init (skip KMeans++ on
            subsequent calls). Saves ~0.5-1s per call.
        bank_history_device: Where to keep the per-layer per-block K/V
            history. Default ``'cpu'`` (≈ 5.9 GB / sample for a 7-block
            rollout in fp16; CPU pinned + non_blocking transfers). ``'gpu'``
            for batch=1 training where the buffer fits.
        index_pick_mode: How ``notify_block_end`` picks ``(t, h, w)`` source
            positions out of the exclusion-filtered buffer. ``"kmeans"``
            (default) runs KMeans++ + Lloyd + ``pick_nearest`` — content-aware
            clustering. ``"random"`` is a content-blind baseline that
            uniformly samples ``min(capacity, N)`` distinct buffer indices;
            ``vanilla_kmeans_iters`` / ``vanilla_warm_start`` are ignored.
            ``"optical_flow"`` picks top-K positions by RAFT-small forward-
            backward novelty (cycle + photometric residual) — requires
            ``attach_vae`` + ``build_flow_model`` to be called once after
            construction. Downstream indexed-copy K/V lookup is identical
            in all three modes.
        flow_model_name: ``"raft_small"`` or None. Only consulted when
            ``index_pick_mode == "optical_flow"``.
        flow_input_resolution: ``"half"`` (240×416), ``"quarter"`` (120×208),
            or ``"full"`` (480×832). Trades VAE-decode + RAFT cost vs flow
            quality. Half is the default; drop to quarter if per-block flow
            wall time exceeds budget.
        flow_reference_mode: ``"prev_frame"`` — flow computed only against
            the immediately preceding frame. Currently the only mode.
        flow_novelty_reduction: ``"max_pool"`` (default) or ``"mean_pool"``.
            Reduces per-pixel novelty to the (grid_h, grid_w) patch grid.
        flow_photo_weight: weight α on the photometric residual term in
            ``novelty = cycle + α · photo``.
        flow_iters: RAFT inner iter count. 12 default, 6 for fallback.
        flow_history_device: ``"cpu"`` or ``"gpu"`` — where the rolling
            ``_prev_frame_rgb`` + ``_fnf_map`` buffers live.
        flow_cycle_threshold: pixels of fwd/bwd cycle residual above which
            a pixel is treated as **disoccluded / newly-appearing** at
            this frame. Reliable RAFT correspondences are typically
            < 1-2 px; we use 2.0 as the default. Lowering it makes the
            "new content" decision stricter (fewer false positives, more
            chance of missing real disocclusion); raising it does the
            opposite.
        flow_photo_threshold: per-pixel photometric residual (mean abs
            channel diff in [-1, 1] image space) above which a pixel
            is also treated as disoccluded. Catches the failure mode
            where RAFT finds a cycle-consistent correspondence to the
            wrong target — e.g. a newly-appearing object's pixel
            backward-warping to a static background location whose
            F_fwd self-cycles. Default 0.2 (≈ 10% of full color
            range).
    """

    def __init__(
        self,
        capacity: int = 1024,
        dim: int = 1536,
        num_heads: int = 12,
        head_dim: int = 128,
        num_layers: int = 30,
        vanilla_kmeans_iters: int = 20,
        vanilla_warm_start: bool = True,
        bank_history_device: str = "cpu",
        index_pick_mode: str = "kmeans",
        flow_model_name: str | None = None,
        flow_input_resolution: str = "half",
        flow_reference_mode: str = "prev_frame",
        flow_novelty_reduction: str = "max_pool",
        flow_photo_weight: float = 0.5,
        flow_score_norm: str = "none",
        flow_iters: int = 12,
        flow_history_device: str = "cpu",
        flow_cycle_threshold: float = 2.0,
        flow_photo_threshold: float = 0.2,
        # ── Admission-score ablation (reviewer causal controls). Only the
        # SCORE changes; candidates, K, sink, indexed-copy, RoPE untouched.
        #   "default"       first-appearance novelty (paper method)
        #   "raw_mag"       ||flow|| magnitude, no first-appearance masking
        #   "no_claim_mask" cycle/photo/oob residual, but NO claimed-novelty
        #                   propagation: regions re-fire on every disocclusion
        #   "fa_random"     identical first-appearance candidate set, but the
        #                   frozen score is uniform random (reservoir top-K)
        flow_variant: str = "default",
        # ── Optical-flow picker improvements (all default-off → baseline) ──
        flow_adaptive_cycle: bool = False,
        flow_adaptive_a1: float = 0.01,
        flow_adaptive_a2: float = 0.5,
        flow_camera_comp: bool = False,
        flow_camera_weight: float = 1.0,
        flow_camera_min_disp: float = 0.5,
        flow_camera_model: str = "affine",
        flow_persist_gate: int = 0,
        # ── Where optical_flow keeps candidate K/V ──
        #   "host": every novelty>0 token's K/V, for the whole rollout, on CPU
        #           (grows with video length; the release behaviour).
        #   "gpu":  only the bank's tokens plus candidates still inside the
        #           exclusion window, on GPU (bounded by K + window tokens).
        candidate_store: str = "host",
        dino_model_name: str | None = None,
        dino_input_resolution: tuple[int, int] | list[int] = (420, 728),
        dino_match_threshold: float = 0.6,
        dino_novelty_floor: float = 0.3,
        dino_centroid_ema: float = 0.9,
        dino_gallery_cap: int = 4096,
        dino_pick_cap_per_frame: int = 0,
        dino_history_device: str = "gpu",
    ):
        super().__init__()
        self.capacity = capacity
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.vanilla_kmeans_iters = vanilla_kmeans_iters
        self.vanilla_warm_start = vanilla_warm_start
        assert bank_history_device in ("cpu", "gpu"), \
            f"bank_history_device must be 'cpu' or 'gpu', got {bank_history_device!r}"
        self.bank_history_device = bank_history_device
        assert index_pick_mode in (
            "kmeans", "random", "optical_flow", "dino_gallery", "dino_feat_kmeans"
        ), (
            "index_pick_mode must be 'kmeans', 'random', 'optical_flow', "
            f"'dino_gallery', or 'dino_feat_kmeans', got {index_pick_mode!r}"
        )
        self.index_pick_mode = index_pick_mode
        # Sparse-history fast path (see record_block_kv / notify_block_end).
        # Only optical_flow gates pickability on novelty>0, which lets us
        # (a) store K/V for *only* the ever-pickable (novelty>0) tokens
        # instead of every token of every block, and (b) refill the bank
        # incrementally with stable slots. Other modes keep the full-history
        # path unchanged.
        self._sparse_hist = (index_pick_mode == "optical_flow")
        assert candidate_store in ("host", "gpu"), \
            f"candidate_store must be 'host' or 'gpu', got {candidate_store!r}"
        assert candidate_store == "host" or self._sparse_hist, \
            "candidate_store='gpu' needs index_pick_mode optical_flow"
        self.candidate_store = candidate_store
        self._pool: dict[str, torch.Tensor] | None = None
        self._n_active = 0

        # Optical-flow knobs — only consulted in "optical_flow" mode.
        self.flow_model_name = flow_model_name
        assert flow_input_resolution in ("half", "quarter", "full"), \
            f"flow_input_resolution must be 'half'/'quarter'/'full', got {flow_input_resolution!r}"
        self.flow_input_resolution = flow_input_resolution
        assert flow_reference_mode in ("prev_frame",), \
            f"flow_reference_mode must be 'prev_frame', got {flow_reference_mode!r}"
        self.flow_reference_mode = flow_reference_mode
        assert flow_novelty_reduction in ("max_pool", "mean_pool"), \
            f"flow_novelty_reduction must be 'max_pool'/'mean_pool', got {flow_novelty_reduction!r}"
        # E6: per-block score normalization. Raw cycle+photo novelty inflates
        # over video time (drift/motion grow flow errors), giving the frozen-
        # score top-K bank an implicit recency tilt. "block_p90" divides each
        # block's positive novelty by max(p90 of the block's positive values,
        # 1.0) at creation (still frozen thereafter), making scores comparable
        # across time while preserving within-block structure. Default "none"
        # = paper behavior, byte-identical.
        assert flow_score_norm in ("none", "block_p90"), \
            f"flow_score_norm must be 'none'/'block_p90', got {flow_score_norm!r}"
        self.flow_score_norm = flow_score_norm
        self.flow_novelty_reduction = flow_novelty_reduction
        self.flow_photo_weight = float(flow_photo_weight)
        self.flow_iters = int(flow_iters)
        self.flow_cycle_threshold = float(flow_cycle_threshold)
        self.flow_photo_threshold = float(flow_photo_threshold)
        assert flow_variant in ("default", "raw_mag", "no_claim_mask", "fa_random"), \
            f"flow_variant must be default/raw_mag/no_claim_mask/fa_random, got {flow_variant!r}"
        self.flow_variant = flow_variant
        # ── Optical-flow picker improvements (gated; default reproduces base) ──
        # adaptive_cycle: Sundaram et al. (2010) forward-backward consistency —
        #   occlusion iff |f_fwd+f_bwd|² > a1·(|f_fwd|²+|f_bwd|²) + a2, a threshold
        #   that scales with motion magnitude instead of the fixed cycle_threshold.
        # camera_comp: subtract dominant (camera) translation from the backward
        #   flow; weight novelty by the *residual* (independent-object) motion so
        #   genuinely-new foreground subjects outrank camera-revealed background.
        # persist_gate: require a patch to read novel for ≥ this many consecutive
        #   frames before it can be banked (kills one-frame flow-noise flares).
        self.flow_adaptive_cycle = bool(flow_adaptive_cycle)
        self.flow_adaptive_a1 = float(flow_adaptive_a1)
        self.flow_adaptive_a2 = float(flow_adaptive_a2)
        self.flow_camera_comp = bool(flow_camera_comp)
        self.flow_camera_weight = float(flow_camera_weight)
        self.flow_camera_min_disp = float(flow_camera_min_disp)
        assert flow_camera_model in ("affine", "homography"), \
            f"flow_camera_model must be 'affine'/'homography', got {flow_camera_model!r}"
        self.flow_camera_model = flow_camera_model
        self.flow_persist_gate = int(flow_persist_gate)
        assert flow_history_device in ("cpu", "gpu"), \
            f"flow_history_device must be 'cpu' or 'gpu', got {flow_history_device!r}"
        self.flow_history_device = flow_history_device
        # Resolution lookup: full=480×832, half=240×416, quarter=128×224.
        # RAFT-small requires input H,W >= 128 (correlation pyramid needs
        # feature maps >= 16 after the model's internal 8× downsample), so
        # "quarter" is set to 128×224 — the smallest multiple-of-8 pair
        # that satisfies RAFT and still preserves the 480:832 aspect
        # (128/480=0.267, 224/832=0.269).
        self._flow_hw = {
            "full": (480, 832),
            "half": (240, 416),
            "quarter": (128, 224),
        }[flow_input_resolution]

        # ── DINOv2 feature-gallery knobs — only consulted in "dino_gallery" ──
        self.dino_model_name = dino_model_name
        self.dino_match_threshold = float(dino_match_threshold)
        self.dino_novelty_floor = float(dino_novelty_floor)
        self.dino_centroid_ema = float(dino_centroid_ema)
        self.dino_gallery_cap = int(dino_gallery_cap)
        # Optional anti-flood: cap bank picks drawn from any single source
        # frame (0 = off → plain topk). Per-concept capping isn't feasible at
        # notify time (gallery ids shift under eviction across the cumulative
        # buffer), so this uses the stable source-frame id as a proxy.
        self.dino_pick_cap_per_frame = int(dino_pick_cap_per_frame)
        assert dino_history_device in ("cpu", "gpu"), \
            f"dino_history_device must be 'cpu' or 'gpu', got {dino_history_device!r}"
        self.dino_history_device = dino_history_device
        # (H, W) DINO input; must be multiples of 14, and H/14==grid_h,
        # W/14==grid_w so the patch grid matches the teacher's 30×52.
        self._dino_hw = tuple(int(v) for v in dino_input_resolution)
        assert len(self._dino_hw) == 2 and all(v % 14 == 0 for v in self._dino_hw), \
            f"dino_input_resolution must be two multiples of 14, got {self._dino_hw}"

        # KMeans content state — clustering happens in dim-space (layer-0
        # patch-embedding tokens). Bank slot's "content" used only to drive
        # which source token the indexed-copy lookup picks.
        self.bank: torch.Tensor | None = None        # [K, dim] cluster centers (or nearest tokens)
        self.bank_usage: torch.Tensor | None = None  # [K], non-empty cluster mask
        self.bank_pos: torch.Tensor | None = None    # [K, 3] (t, h, w) per slot

        # Per-layer per-batch K/V storage (allocated lazily on first
        # record_block_kv call when batch_size + dtype + device are known).
        self.bank_k: torch.Tensor | None = None      # [num_layers, B, K, H, D]
        self.bank_v: torch.Tensor | None = None

        # KMeans buffer (cleared on reset, accumulated per update())
        self._token_buffer: list[torch.Tensor] = []
        self._pos_buffer: list[torch.Tensor] = []

        # Optical-flow buffers — parallel to _token_buffer / _pos_buffer.
        # Each entry is one frame's [grid_h * grid_w] fp32 novelty score.
        # Append order MUST match the caller's (b_idx, f_idx) loop in
        # causal_model._forward_inference so that the cat'd vector in
        # notify_block_end aligns 1:1 with X_full / P_full.
        #
        # Novelty here means **first-appearance novelty**: a per-pixel
        # score that is nonzero only at the frame where the content
        # first becomes visible (the "newly disoccluded" pixels). The
        # cumulative buffer therefore answers the user-facing question
        # "which patches in the whole rollout represent new
        # concepts/areas/objects (relative to frame 0)?" — and a given
        # new object's pixels accrue a score exactly once, at the
        # frame they entered.
        self._novelty_buffer: list[torch.Tensor] = []
        # Per-sample rolling "previous frame" RGB on flow_history_device,
        # shape [B, 3, H_lr, W_lr]. Lazily allocated on the first
        # compute_block_novelty call when B is known.
        self._prev_frame_rgb: torch.Tensor | None = None
        # Per-sample per-pixel "first-novel-frame" (FNF) map, [B, H_lr,
        # W_lr] long. Initialized to 0 (= "originated at frame 0 — not
        # novel"). For each new frame N, backward-warp the prev FNF map
        # via RAFT cycle-validated flow: pixels with reliable trace-back
        # inherit FNF; pixels with high cycle residual or out-of-bounds
        # warp get FNF=N (first-appearance event). The per-frame
        # novelty score is then (cycle_res + α·photo_res) restricted to
        # pixels whose FNF equals the current frame.
        self._fnf_map: torch.Tensor | None = None
        # Per-sample absolute frame counter; advanced once per
        # compute_block_novelty (b, f) iter. Used to label first-novel
        # events with the right t_abs in the FNF map.
        self._frame_count: list[int] | None = None

        # DINO feature-gallery state (only used in "dino_gallery" mode).
        # _dino_novelty_buffer is parallel to _novelty_buffer: one
        # [grid_h*grid_w] fp32 vector per (b, f), appended in the same order
        # as update(), so notify_block_end's topk aligns 1:1 with X_full.
        self._dino_novelty_buffer: list[torch.Tensor] = []
        # "dino_feat_kmeans" ablation: per-(b,f) L2-normalized DINOv2 patch
        # features [grid_h*grid_w, dino_dim], parallel to _token_buffer. The
        # bank's KMeans clusters THESE instead of patch-embed (no gallery,
        # no threshold) — isolates feature space from the gallery mechanism.
        self._dino_feat_buffer: list[torch.Tensor] = []
        # Persistent concept gallery: L2-normalized DINO centroids seen so
        # far, their source (t, h, w), and a hit counter for cap-eviction.
        self._gallery_feats: torch.Tensor | None = None   # [G, dino_dim]
        self._gallery_pos: torch.Tensor | None = None     # [G, 3] long
        self._gallery_hits: torch.Tensor | None = None    # [G] float

        # Attached externally (do not own these — bank just calls into them).
        # Use object.__setattr__ throughout so nn.Module doesn't register
        # these as submodules / parameters (otherwise load_state_dict on
        # ckpts predating optical_flow mode would report missing keys for
        # the entire VAE + RAFT subtrees).
        object.__setattr__(self, "_vae", None)
        object.__setattr__(self, "_flow_model", None)
        object.__setattr__(self, "_dino_model", None)

        # History buffer: _history_k[L] is a list keyed by block_id, each
        # entry shape [B, num_frame_per_block * frame_seqlen, H, D].
        self._history_k: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
        self._history_v: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]

        self._vanilla_initialized: bool = False


    @property
    def num_active(self) -> int:
        if self.candidate_store == "gpu":
            return self._n_active
        if self.bank_usage is None:
            return 0
        return int((self.bank_usage > 0).sum().item())

    def reset(self, device: torch.device, dtype: torch.dtype):
        """Reset bank state for a new inference rollout."""
        self.bank = torch.zeros(
            self.capacity, self.dim, device=device, dtype=dtype)
        self.bank_usage = torch.zeros(
            self.capacity, device=device, dtype=torch.float32)
        self.bank_pos = torch.zeros(
            self.capacity, 3, device=device, dtype=torch.long)
        # K/V storage allocated lazily once we know batch_size from
        # record_block_kv's incoming slice.
        self.bank_k = None
        self.bank_v = None
        self._token_buffer = []
        self._pos_buffer = []
        self._novelty_buffer = []
        self._prev_frame_rgb = None
        self._fnf_map = None
        self._frame_count = None
        self._dino_novelty_buffer = []
        self._dino_feat_buffer = []
        self._gallery_feats = None
        self._gallery_pos = None
        self._gallery_hits = None
        self._history_k = [[] for _ in range(self.num_layers)]
        self._history_v = [[] for _ in range(self.num_layers)]
        # Sparse-history fast path state (optical_flow only). `_pending_*`
        # is a persistent GPU staging buffer holding the *current* block's
        # full K/V across layers (overwritten every block, never offloaded).
        # `_cand_*` are the compact CPU stores keyed by block_id, each
        # holding only the novelty>0 (ever-pickable) tokens' K/V, stacked
        # [num_layers, B, n_cand, H, D], plus their within-block offsets.
        self._pending_k = None
        self._pending_v = None
        self._cand_k: dict[int, torch.Tensor] = {}
        self._cand_v: dict[int, torch.Tensor] = {}
        self._cand_off: dict[int, torch.Tensor] = {}
        self._pool = None
        self._n_active = 0
        self._vanilla_initialized = False

    @torch.no_grad()
    def rebaseline_flow(self):
        """Multi-shot cut re-baseline (does NOT clear the bank).

        A hard cut is whole-frame disocclusion: RAFT finds no valid
        correspondence from the previous shot's last frame to the new
        shot's first frame, so *every* pixel reads as first-appearance
        novel and floods the picker. Reset only the first-appearance
        tracking state so the new shot's opening frame becomes the fresh
        reference (t_abs==0 path in ``compute_block_novelty`` → novelty 0,
        FNF reset), exactly like the very first frame of the video.

        Intentionally preserved so concepts accumulate across shots:
          - ``bank`` / ``bank_k`` / ``bank_v`` / ``bank_pos`` / ``bank_usage``
          - ``_novelty_buffer`` (per-frame novelty scores; the picker still
            ranks shot-1 vs shot-2 tokens globally)
          - ``_cand_k`` / ``_cand_v`` / ``_cand_off`` sparse history

        Only the flow trackers are reset (setting to None makes
        ``compute_block_novelty`` re-lazy-init them on the next call):
          - ``_prev_frame_rgb`` (the frame flow is measured against)
          - ``_fnf_map`` (per-pixel first-novel-frame labels)
          - ``_frame_count`` (per-sample frame index → 0 = fresh reference)
        """
        self._prev_frame_rgb = None
        self._fnf_map = None
        self._frame_count = None

    @torch.no_grad()
    def update(self, tokens: torch.Tensor, positions: torch.Tensor):
        """Append one frame's tokens + per-token (t, h, w) positions to the
        KMeans buffer. Caller passes per-frame slices (see causal_model.py).

        Args:
            tokens: [N, dim], representative tokens for one frame (raw —
                no pooling, since indexed-copy needs original (h, w)).
            positions: [N, 3] long, per-token (t, h, w) source position.
        """
        if self.bank is None:
            raise RuntimeError("Bank not initialized. Call reset() first.")
        if self.candidate_store == "gpu":
            return  # positions come from the candidate pool; content rows are unused
        # Route to bank_history_device so long videos don't accumulate
        # ~MB-per-block on GPU. KMeans pulls a single GPU copy back inside
        # notify_block_end after exclusion-filter shrinks the pool.
        buf_device = (
            torch.device("cpu") if self.bank_history_device == "cpu"
            else tokens.device
        )
        # Device-to-host copies are blocking throughout: a non_blocking D2H returns before the
        # data lands, and these buffers are read on the CPU right away.
        self._token_buffer.append(
            tokens.detach().to(buf_device, non_blocking=buf_device.type == "cuda"))
        self._pos_buffer.append(
            positions.detach().to(buf_device, non_blocking=buf_device.type == "cuda"))

    @torch.no_grad()
    def record_block_kv(
        self,
        layer_idx: int,
        block_id: int,
        k_slice: torch.Tensor,
        v_slice: torch.Tensor,
    ):
        """Store the just-finished block's per-layer K/V into the history
        buffer. Called from causal_model._forward_inference at the end of
        each block's Step-3.3 context rerun.

        Args:
            layer_idx: 0..num_layers-1.
            block_id: rollout-absolute block index.
            k_slice: [B, num_frame_per_block * frame_seqlen, H, D] —
                must be a clone of kv_cache["k"][:, le-block_size:le], NOT
                a view (sliding-window shift would corrupt it).
            v_slice: same shape, V from cache.
        """
        if self.bank is None:
            raise RuntimeError("Bank not initialized. Call reset() first.")

        if self.bank_k is None:
            B, _, H, D = k_slice.shape
            assert H == self.num_heads and D == self.head_dim, \
                f"Expected H={self.num_heads}, D={self.head_dim}; got {H}, {D}"
            # Live bank K/V always on GPU: read every layer per attention call
            # in the hot path. Small (~140 MB total at K=1560, 30 layers, bf16).
            self.bank_k = torch.zeros(
                self.num_layers, B, self.capacity, H, D,
                device=k_slice.device, dtype=k_slice.dtype,
            )
            self.bank_v = torch.zeros_like(self.bank_k)

        # ── Sparse-history fast path (optical_flow) ──────────────────────
        # Instead of offloading every token of every block to CPU (~70 GB
        # over an 80-block rollout, of which we ever read back ≤1560 tokens),
        # stash the current block's full K/V into a persistent GPU staging
        # buffer. notify_block_end prunes it to the novelty>0 tokens — the
        # only ones the picker can ever select — and offloads *just those*.
        if self._sparse_hist:
            B, T, H, D = k_slice.shape
            if self._pending_k is None:
                self._pending_k = torch.empty(
                    self.num_layers, B, T, H, D,
                    device=k_slice.device, dtype=k_slice.dtype)
                self._pending_v = torch.empty_like(self._pending_k)
            self._pending_k[layer_idx] = k_slice.detach()
            self._pending_v[layer_idx] = v_slice.detach()
            return

        # History buffer scales linearly with rollout length. Offload to CPU
        # when bank_history_device='cpu' (~14 MB / block / layer @ B=1, bf16
        # → 80-block × 30-layer × 2 (K+V) ≈ 70 GB; doesn't fit on one GPU).
        hist_device = (
            torch.device("cpu") if self.bank_history_device == "cpu"
            else k_slice.device
        )
        k_store = k_slice.detach().to(hist_device, non_blocking=hist_device.type == "cuda")
        v_store = v_slice.detach().to(hist_device, non_blocking=hist_device.type == "cuda")

        # block_id should land at index block_id in _history_k[layer_idx];
        # block_ids arrive monotonically increasing within a rollout.
        layer_k = self._history_k[layer_idx]
        layer_v = self._history_v[layer_idx]
        while len(layer_k) <= block_id:
            layer_k.append(None)  # type: ignore[arg-type]
            layer_v.append(None)  # type: ignore[arg-type]
        layer_k[block_id] = k_store
        layer_v[block_id] = v_store

    @torch.no_grad()
    def notify_block_end(
        self,
        current_block_id: int,
        sink_size: int,
        num_frame_per_block: int,
        local_attn_size: int,
        grid_h: int,
        grid_w: int,
    ):
        """Filter buffer by exclusion zones, run KMeans + pick_nearest, and
        index-copy each slot's per-layer K/V from the history buffers.

        ``current_block_id`` is the block that just finished its Step-3.3
        rerun. Bank populated here is consumed by block ``current_block_id+1``.
        Exclusion zones are computed against ``current_block_id+1``'s view
        ([sink, recent_at_next_block]); current_at_next_block hasn't been
        generated yet so doesn't appear in the buffer.
        """
        if self.bank is None:
            raise RuntimeError("Bank not initialized. Call reset() first.")

        # Offload only this block's ever-pickable (novelty>0) tokens to the
        # compact CPU store. Must run before the early returns below: a later
        # block may pick a token from this block even if this block picks
        # nothing itself.
        if self.candidate_store == "gpu":
            with timers.section("bank_commit"):
                self._pool_commit(current_block_id, num_frame_per_block, grid_h * grid_w, grid_w)
            with timers.section("bank_select"):
                self._pool_select(current_block_id, sink_size, num_frame_per_block, local_attn_size)
            return

        if self._sparse_hist:
            self._commit_pending_history(
                current_block_id, num_frame_per_block, grid_h * grid_w)

        if len(self._token_buffer) == 0:
            return

        device = self.bank.device

        # ── Exclusion zone ───────────────────────────────────────────────
        next_current_first = (current_block_id + 1) * num_frame_per_block
        recent_count = local_attn_size - sink_size - num_frame_per_block
        excluded: set[int] = set(range(sink_size))
        if recent_count > 0:
            excluded |= set(range(
                next_current_first - recent_count, next_current_first
            ))

        # Buffers may live on CPU (bank_history_device='cpu'). Cat + filter
        # on whichever device the buffer is on, then ship only the filtered
        # pool to `device` (GPU) for KMeans.
        buf_device = self._token_buffer[0].device
        P_full = torch.cat(self._pos_buffer, dim=0)    # positions only: [N,3] long
        # optical_flow never needs the full content pool materialized (it
        # picks by novelty over positions and gathers content lazily for the
        # few newly-added slots), so skip the per-block multi-GB cat + fp32
        # upcast of the 1536-d token pool. Other modes need X on GPU.
        if self.index_pick_mode == "optical_flow":
            X_full = None
        else:
            X_full = torch.cat(self._token_buffer, dim=0)  # buffer dtype/device
            assert X_full.shape[0] == P_full.shape[0]

        if len(excluded) > 0:
            excluded_tensor = torch.tensor(
                sorted(excluded), device=buf_device, dtype=P_full.dtype)
            keep = ~torch.isin(P_full[:, 0], excluded_tensor)
            P_filt = P_full[keep]
            X_filt = None if X_full is None else X_full[keep]
        else:
            keep = None
            X_filt, P_filt = X_full, P_full

        P = P_filt.to(device=device, non_blocking=True)
        if self.index_pick_mode == "optical_flow":
            X = None
            N = P_filt.shape[0]
        else:
            X = X_filt.to(device=device, dtype=torch.float32, non_blocking=True)
            N = X.shape[0]
        # Empty filtered pool → bank stays empty (block 0 fires this branch).
        if N == 0:
            self.bank_usage.zero_()
            return

        K = self.capacity
        if self.index_pick_mode == "optical_flow":
            # Sparse-history fast path: pick the same novelty>0 top-K set as
            # the reference implementation, but refill the bank with stable
            # slots (unchanged positions keep their already-correct K/V) and
            # pull only the newly-added slots from the compact CPU store,
            # batched across all layers. See _optical_flow_notify_fast.
            self._optical_flow_notify_fast(
                current_block_id=current_block_id,
                P=P, keep=keep, n_pre_filter=int(P_full.shape[0]),
                N=N, excluded=excluded, device=device, K=K,
                grid_h=grid_h, grid_w=grid_w,
                num_frame_per_block=num_frame_per_block,
            )
            return
        elif self.index_pick_mode == "dino_gallery":
            # ── DINOv2 gallery novelty pick ──────────────────────────────
            # Structural clone of the optical_flow branch: position-selection
            # only (representatives are the filtered patch-embed tokens X;
            # K/V are indexed-copied from history via bank_pos). novelty =
            # distance to the persistent DINO gallery, computed in
            # compute_block_dino_novelty. Pick only patches above
            # dino_novelty_floor so the bank holds genuine new content; empty
            # slots stay inactive (bank_usage=0).
            assert len(self._dino_novelty_buffer) > 0, (
                "dino_gallery mode requires compute_block_dino_novelty() to "
                "have been called before notify_block_end()."
            )
            novelty_full = torch.cat(self._dino_novelty_buffer, dim=0).to(device)
            assert novelty_full.shape[0] == X_full.shape[0], (
                f"novelty/token buffer size mismatch: {novelty_full.shape[0]} "
                f"vs {X_full.shape[0]} — caller must pace "
                f"compute_block_dino_novelty with the (b_idx, f_idx) loop."
            )
            novelty_filt = novelty_full[keep] if len(excluded) > 0 else novelty_full
            n_pickable = int((novelty_filt > self.dino_novelty_floor).sum().item())
            n_pick = min(K, n_pickable)
            representatives = torch.zeros(
                K, X.shape[1], device=device, dtype=X.dtype
            )
            new_pos = self.bank_pos.clone()
            counts = torch.zeros(K, device=device, dtype=torch.float32)
            n_sel = 0
            if n_pick > 0:
                top_idx = self._topk_with_frame_cap(
                    novelty_filt, P[:, 0], self.dino_pick_cap_per_frame, n_pick
                )
                n_sel = int(top_idx.shape[0])
                representatives[:n_sel] = X[top_idx]
                new_pos[:n_sel] = P[top_idx]
                counts[:n_sel] = 1.0
                picked_novelty_mean = float(novelty_filt[top_idx].mean())
            else:
                picked_novelty_mean = 0.0
            self.bank_pos.copy_(new_pos)
            self.bank.copy_(representatives.to(self.bank.dtype))
            self.bank_usage.copy_(counts)
            # Observability-first anti-flood check: which source frames the
            # bank drew from this block (see plan — defer hard per-concept cap,
            # but surface monopolization so viz can catch it).
            picked_frames = new_pos[:n_sel, 0].cpu() if n_sel > 0 else torch.zeros(0, dtype=torch.long)
            gallery_size = int(self._gallery_feats[0].shape[0]) if (
                self._gallery_feats and self._gallery_feats[0] is not None
            ) else 0
            _all_maps = torch.stack(
                list(self._dino_novelty_buffer), dim=0
            ).reshape(-1, grid_h, grid_w).cpu()           # [F_total, gh, gw]
            _nblk_maps = _all_maps[-num_frame_per_block:]  # [nfpb, gh, gw]
        elif self.index_pick_mode == "random":
            # ── Random pick (content-blind baseline) ─────────────────────
            # Uniform sample min(K, N) distinct buffer indices. Slots
            # beyond min(K, N) keep zero content / zero usage — same
            # "empty cluster" semantics as the KMeans path, so downstream
            # indexed-copy K/V lookup and segment logging are unchanged.
            n_pick = min(K, N)
            perm = torch.randperm(N, device=device)[:n_pick]
            representatives = torch.zeros(
                K, X.shape[1], device=device, dtype=X.dtype)
            new_pos = self.bank_pos.clone()
            counts = torch.zeros(K, device=device, dtype=torch.float32)
            representatives[:n_pick] = X[perm]
            new_pos[:n_pick] = P[perm]
            counts[:n_pick] = 1.0
            self.bank_pos.copy_(new_pos)
            self.bank.copy_(representatives.to(self.bank.dtype))
            self.bank_usage.copy_(counts)
            # No `_vanilla_initialized` flip — random mode never warm-starts.
        elif self.index_pick_mode == "dino_feat_kmeans":
            # ── KMeans on DINOv2 features (feature-space ablation) ────────
            # Same fixed-K KMeans++/Lloyd/pick_nearest as the plain `kmeans`
            # branch below, but the CLUSTERING input is DINOv2 patch features
            # (good feature space) instead of layer-0 patch-embed. No gallery,
            # no persistence, no match/novelty threshold — isolates "feature
            # space" from the gallery mechanism (vs dino_gallery). pick_nearest
            # runs in feature space; the chosen pool index maps to its (t,h,w)
            # (→ indexed-copy K/V) and to its patch-embed token (→ self.bank
            # content, vestigial under indexed-copy). Always fresh KMeans++
            # (no warm-start: DINOv2 dim != self.bank dim).
            assert len(self._dino_feat_buffer) > 0, (
                "dino_feat_kmeans mode requires compute_block_dino_features() "
                "to have been called before notify_block_end()."
            )
            feat_full = torch.cat(self._dino_feat_buffer, dim=0).to(device)
            assert feat_full.shape[0] == X_full.shape[0], (
                f"dino-feat/token buffer size mismatch: {feat_full.shape[0]} "
                f"vs {X_full.shape[0]} — caller must pace "
                f"compute_block_dino_features with the (b_idx, f_idx) loop."
            )
            FEAT = (feat_full[keep] if len(excluded) > 0 else feat_full).float()
            if N < K:
                pad_idx = torch.randint(0, N, (K - N,), device=device)
                FEAT_seed = torch.cat([FEAT, FEAT[pad_idx]], dim=0)
            else:
                FEAT_seed = FEAT
            centers = self._kmeans_pp_init(FEAT_seed, K)
            for _ in range(self.vanilla_kmeans_iters):
                centers, _ = self._cosine_lloyd_iter(FEAT, centers)
            _, assign = self._cosine_lloyd_iter(
                FEAT, centers, return_assign_only=True)
            counts = torch.zeros(K, device=device, dtype=torch.float32)
            counts.index_add_(
                0, assign, torch.ones_like(assign, dtype=torch.float32))

            # pick_nearest in feature space (same vectorized segment-argmax
            # as the plain kmeans branch — see its comment for correctness).
            Fn = F.normalize(FEAT, dim=-1)
            Cn = F.normalize(centers, dim=-1)
            per_token_sim = (Fn * Cn[assign]).sum(dim=-1)       # [N]
            best_sim_per_k = torch.full(
                (K,), float('-inf'), device=device, dtype=per_token_sim.dtype)
            best_sim_per_k.scatter_reduce_(
                0, assign, per_token_sim, reduce='amax', include_self=True)
            is_max = per_token_sim >= best_sim_per_k[assign]
            idx_arange = torch.arange(N, device=device, dtype=torch.long)
            candidate = torch.where(
                is_max, idx_arange, torch.full_like(idx_arange, N))
            chosen_per_k = torch.full((K,), N, device=device, dtype=torch.long)
            chosen_per_k.scatter_reduce_(
                0, assign, candidate, reduce='amin', include_self=True)

            valid = chosen_per_k < N
            representatives = torch.zeros(
                K, X.shape[1], device=device, dtype=X.dtype)
            new_pos = self.bank_pos.clone()
            representatives[valid] = X[chosen_per_k[valid]]
            new_pos[valid] = P[chosen_per_k[valid]]
            self.bank_pos.copy_(new_pos)
            self.bank.copy_(representatives.to(self.bank.dtype))
            self.bank_usage.copy_(counts)
        else:
            # ── KMeans++ + Lloyd ─────────────────────────────────────────
            if (not self._vanilla_initialized) or (not self.vanilla_warm_start):
                if N < K:
                    pad_idx = torch.randint(0, N, (K - N,), device=device)
                    X_seed = torch.cat([X, X[pad_idx]], dim=0)
                else:
                    X_seed = X
                centers = self._kmeans_pp_init(X_seed, K)
            else:
                centers = self.bank.float().clone()

            for _ in range(self.vanilla_kmeans_iters):
                centers, _ = self._cosine_lloyd_iter(X, centers)

            _, assign = self._cosine_lloyd_iter(X, centers, return_assign_only=True)
            counts = torch.zeros(K, device=device, dtype=torch.float32)
            counts.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))

            # ── pick_nearest: each slot ← nearest cluster member ──────────
            # Vectorized "segment argmax" over assign. Bit-exact equivalent
            # to a K-iter Python loop with .item() syncs (verified in
            # scripts/analysis/bench_pick_nearest.py: torch.equal across
            # small/large/empty-cluster/forced-tie cases). The scattered max
            # value is one of per_token_sim's own entries (no arithmetic),
            # so the `>=` in is_max is exact equality — must remain a
            # *selected* value.
            Xn = F.normalize(X, dim=-1)
            Cn = F.normalize(centers, dim=-1)
            per_token_sim = (Xn * Cn[assign]).sum(dim=-1)  # [N]

            best_sim_per_k = torch.full(
                (K,), float('-inf'), device=device, dtype=per_token_sim.dtype)
            best_sim_per_k.scatter_reduce_(
                0, assign, per_token_sim, reduce='amax', include_self=True)
            is_max = per_token_sim >= best_sim_per_k[assign]

            idx_arange = torch.arange(N, device=device, dtype=torch.long)
            candidate = torch.where(
                is_max, idx_arange, torch.full_like(idx_arange, N))
            chosen_per_k = torch.full((K,), N, device=device, dtype=torch.long)
            chosen_per_k.scatter_reduce_(
                0, assign, candidate, reduce='amin', include_self=True)

            valid = chosen_per_k < N
            representatives = centers.clone()
            new_pos = self.bank_pos.clone()
            representatives[valid] = X[chosen_per_k[valid]]
            new_pos[valid] = P[chosen_per_k[valid]]
            centers = representatives
            self.bank_pos.copy_(new_pos)
            self.bank.copy_(centers.to(self.bank.dtype))
            self.bank_usage.copy_(counts)  # 0 for empty clusters; >0 otherwise
            self._vanilla_initialized = True

        # ── Indexed-copy per layer per slot ──────────────────────────────
        # Group slots by block_id so we can do one index_select per
        # (layer, source_block) pair instead of K * num_layers tiny copies.
        active = (counts > 0).nonzero(as_tuple=True)[0]  # [N_active] long
        if active.numel() == 0:
            # No active slots: nothing to indexed-copy.
            return

        active_pos = self.bank_pos[active]                # [N_active, 3]
        block_ids = (active_pos[:, 0] // num_frame_per_block).cpu().tolist()
        frame_in_block = active_pos[:, 0] % num_frame_per_block
        # frame_seqlen = grid_h * grid_w
        token_offsets_active = (
            frame_in_block.long() * (grid_h * grid_w)
            + active_pos[:, 1].long() * grid_w
            + active_pos[:, 2].long()
        )                                                  # [N_active] long

        # Bucket active slots by source block_id.
        bucket: dict[int, list[int]] = {}
        for i, bid in enumerate(block_ids):
            bucket.setdefault(bid, []).append(i)

        kv_dtype = self.bank_k.dtype
        kv_device = self.bank_k.device
        for bid, slot_local_ids in bucket.items():
            k_block = self._history_k[0][bid] if bid < len(self._history_k[0]) else None
            if k_block is None:
                # Source block not captured (shouldn't happen if record_block_kv
                # fires for every prior block) — leave bank_usage but skip.
                continue
            slot_local = torch.tensor(slot_local_ids, device=kv_device, dtype=torch.long)
            # `active` lives on bank.device (GPU); bank_k may be on CPU
            # (history_device='cpu'). All three of (slot_global, offsets,
            # bank_k[L]) must agree on device for index_copy_.
            slot_global = active[slot_local.to(active.device)].to(kv_device)
            offsets = token_offsets_active[slot_local.to(active.device)].to(kv_device)  # [n]
            for L in range(self.num_layers):
                k_src = self._history_k[L][bid]              # [B, T, H, D] (may be CPU)
                v_src = self._history_v[L][bid]
                # index_select on dim=1 with `offsets` → [B, n, H, D].
                # k_src may live on CPU (history offloaded); do the gather
                # on its native device, then move only the picked slice to
                # the live-bank GPU (small: n≤capacity tokens, not full block).
                offsets_h = offsets.to(k_src.device)
                k_picked = k_src.index_select(1, offsets_h).to(kv_device, non_blocking=True).to(kv_dtype)
                v_picked = v_src.index_select(1, offsets_h).to(kv_device, non_blocking=True).to(kv_dtype)
                self.bank_k[L].index_copy_(1, slot_global, k_picked)
                self.bank_v[L].index_copy_(1, slot_global, v_picked)


    # ─── Sparse-history fast path (optical_flow) ───────────────────────────

    @torch.no_grad()
    def _commit_pending_history(self, block_id, num_frame_per_block, frame_seqlen):
        """Offload only the current block's ever-pickable (novelty>0) tokens'
        K/V to the compact CPU store, keyed by ``block_id``.

        The optical_flow picker selects strictly from tokens with novelty>0,
        and a token's novelty is fixed at the block where it first appears.
        So the novelty>0 tokens of this block are exactly the ones any future
        block could pull into the bank; the rest (the vast majority) can be
        dropped. Reduces per-block D2H from a full ~14 MB/layer block to a
        few dozen tokens. The 30-layer staging buffer is pruned with a single
        index_select and offloaded in one D2H."""
        if self._pending_k is None:
            return
        with timers.section("bank_commit"):
            self._commit_pending_history_impl(block_id, num_frame_per_block, frame_seqlen)

    def _commit_pending_history_impl(self, block_id, num_frame_per_block, frame_seqlen):
        # Current block's per-token novelty = the last nfpb frame-maps
        # appended to _novelty_buffer, in the same (b, f) order as update().
        nov = torch.cat(self._novelty_buffer[-num_frame_per_block:], dim=0)  # [nfpb*fseq] cpu
        off = (nov > 0).nonzero(as_tuple=True)[0]                            # cpu long, ascending
        if off.numel() == 0:
            self._cand_k[block_id] = None
            self._cand_v[block_id] = None
            self._cand_off[block_id] = off
            return
        off_g = off.to(self._pending_k.device)
        # [L, B, T, H, D] -> [L, B, n_cand, H, D]; single D2H for all layers.
        self._cand_k[block_id] = self._pending_k.index_select(2, off_g).to("cpu")
        self._cand_v[block_id] = self._pending_v.index_select(2, off_g).to("cpu")
        self._cand_off[block_id] = off              # within-block token offsets

    @torch.no_grad()
    def _optical_flow_notify_fast(
        self, current_block_id, P, keep, n_pre_filter, N, excluded,
        device, K, grid_h, grid_w, num_frame_per_block,
    ):
        """Optical_flow bank refresh with stable slots + incremental refill.

        Picks the identical novelty>0 top-K *set* as the reference path, but:
          (1) positions already in the bank keep their slot (and thus their
              already-correct K/V and content — no re-copy);
          (2) only newly-added positions are index-copied from the compact
              CPU store, batched across all layers, one transfer per source
              block; their content is gathered from the token buffer;
          (3) dropped positions are simply deactivated.
        Bank attention is permutation-invariant over slots, so slot identity
        is free to choose — the attended (position, K, V, content) *set* is
        bit-identical to the reference implementation."""
        fseq = grid_h * grid_w
        assert len(self._novelty_buffer) > 0, (
            "optical_flow mode requires compute_block_novelty() before "
            "notify_block_end()."
        )
        novelty_full = torch.cat(self._novelty_buffer, dim=0)   # cpu [n_pre_filter]
        assert novelty_full.shape[0] == n_pre_filter, (
            f"novelty/token buffer size mismatch: {novelty_full.shape[0]} "
            f"vs {n_pre_filter}."
        )
        # `keep` is a pre-filter-pool mask built on the buffer device (CUDA when
        # history_device=gpu); every use below indexes CPU tensors — novelty_full
        # here, and the CPU-mapped indices inside _gather_content — so normalize it
        # to CPU once. No-op when history_device=cpu (the batch_inference path).
        if keep is not None:
            keep = keep.cpu()
        novelty_filt = (novelty_full[keep] if keep is not None
                        else novelty_full).to(device)
        n_pickable = int((novelty_filt > 0).sum().item())
        n_pick = min(K, n_pickable)

        if n_pick > 0:
            _, top_idx = torch.topk(novelty_filt, n_pick, largest=True, sorted=False)
            picked_pos = P[top_idx]                    # [n_pick, 3] long, GPU
            picked_novelty_mean = float(novelty_filt[top_idx].mean())
        else:
            top_idx = None
            picked_pos = P[:0]
            picked_novelty_mean = 0.0

        # ── Stable-slot diff (encode (t,h,w) → int key; h<64, w<64) ──────
        def _key(pos):
            return pos[:, 0] * 4096 + pos[:, 1] * 64 + pos[:, 2]
        picked_key = _key(picked_pos)
        active_slot = (self.bank_usage > 0).nonzero(as_tuple=True)[0]
        cur_key = _key(self.bank_pos[active_slot]) if active_slot.numel() > 0 \
            else picked_key.new_zeros(0)

        new_mask = ~torch.isin(picked_key, cur_key)         # picked, not yet banked
        removed = ~torch.isin(cur_key, picked_key)          # banked, no longer picked
        self.bank_usage[active_slot[removed]] = 0.0         # deactivate dropped

        n_new = int(new_mask.sum().item())
        if n_new > 0:
            new_local = top_idx[new_mask]                   # filtered-pool idx of new picks
            new_pos = picked_pos[new_mask]
            free_slot = (self.bank_usage == 0).nonzero(as_tuple=True)[0][:n_new]
            self.bank_pos[free_slot] = new_pos
            self.bank_usage[free_slot] = 1.0
            self.bank[free_slot] = self._gather_content(
                new_local, keep, fseq).to(device=device, dtype=self.bank.dtype)
            self._refill_from_cand(
                free_slot, new_pos, grid_w, fseq, num_frame_per_block)
        # kept picks: slot / position / content / K/V all already correct.


    @torch.no_grad()
    def _pool_commit(self, block_id, num_frame_per_block, frame_seqlen, grid_w):
        """Append the just-finished block's novelty>0 tokens (position, frozen score, per-layer
        K/V) to the on-GPU candidate pool, then drop the consumed novelty entries."""
        if self._pending_k is None:
            return
        assert self._pending_k.shape[1] == 1, "candidate_store='gpu' needs batch size 1"
        nov = torch.cat(self._novelty_buffer[-num_frame_per_block:], dim=0)  # cpu [nfpb * fseq]
        self._novelty_buffer.clear()
        off = (nov > 0).nonzero(as_tuple=True)[0]
        if off.numel() == 0:
            return
        dev = self._pending_k.device
        off_g = off.to(dev)
        t = block_id * num_frame_per_block + off_g // frame_seqlen
        r = off_g % frame_seqlen
        new = {
            "pos": torch.stack([t, r // grid_w, r % grid_w], dim=1),
            "score": nov[off].to(dev, dtype=torch.float32),
            "k": self._pending_k.index_select(2, off_g),
            "v": self._pending_v.index_select(2, off_g),
        }
        if self._pool is None:
            self._pool = new
        else:
            self._pool = {name: torch.cat([self._pool[name], new[name]], dim=2 if name in ("k", "v") else 0)
                          for name in new}

    @torch.no_grad()
    def _pool_select(self, current_block_id, sink_size, num_frame_per_block, local_attn_size):
        """Bank = top-K eligible pool tokens by frozen score (ties: earliest token), laid out
        compactly in (t, h, w) order. Then prune the pool to the bank plus the tokens that are
        not eligible yet: the eligible pool only grows and scores are frozen, so the K-th best
        score never decreases and an eligible token outside the top-K can never enter later."""
        pool = self._pool
        if pool is None:
            self._n_active = 0
            self.bank_usage.zero_()
            return
        t = pool["pos"][:, 0]
        next_current_first = (current_block_id + 1) * num_frame_per_block
        recent_count = local_attn_size - sink_size - num_frame_per_block
        waiting = torch.zeros_like(t, dtype=torch.bool)  # inside the recent window: eligible later
        if recent_count > 0:
            waiting = (t >= next_current_first - recent_count) & (t < next_current_first)
        eligible = (t >= sink_size) & ~waiting
        score = torch.where(eligible, pool["score"], torch.full_like(pool["score"], float("-inf")))
        n = min(self.capacity, int(eligible.sum()))
        # Pool order is insertion order = (t, h, w) ascending, so a stable descending sort gives
        # ties to the earliest token; sorting the picks restores (t, h, w) order.
        picks = torch.sort(score, descending=True, stable=True).indices[:n].sort().values
        self._n_active = n
        self.bank_usage.zero_()
        if n:
            self.bank_k[:, :, :n] = pool["k"][:, :, picks]
            self.bank_v[:, :, :n] = pool["v"][:, :, picks]
            self.bank_pos[:n] = pool["pos"][picks]
            self.bank_usage[:n] = 1.0
        keep = waiting.clone()
        keep[picks] = True
        idx = keep.nonzero(as_tuple=True)[0]
        self._pool = {name: (val.index_select(2, idx) if name in ("k", "v") else val[idx])
                      for name, val in pool.items()}

    @torch.no_grad()
    def _gather_content(self, filtered_idx, keep, frame_seqlen):
        """Gather patch-embed content rows for a few filtered-pool indices
        straight from the per-frame token buffer, avoiding a full-pool cat.

        Bit-identical to ``torch.cat(_token_buffer)[keep][filtered_idx]``:
        map filtered→full index through ``keep``, then full→(frame entry,
        row) via the fixed frame_seqlen stride."""
        fi = filtered_idx.detach().cpu()
        if keep is not None:
            fi = keep.nonzero(as_tuple=True)[0][fi]         # filtered → full-pool
        entry = (fi // frame_seqlen).tolist()
        row = (fi % frame_seqlen).tolist()
        rows = [self._token_buffer[e][r] for e, r in zip(entry, row)]
        return torch.stack(rows, dim=0)                     # [n_new, dim] buffer device

    @torch.no_grad()
    def _refill_from_cand(self, slots, pos, grid_w, frame_seqlen, num_frame_per_block):
        """Index-copy K/V for the newly-added ``slots`` (positions ``pos``)
        from the compact per-block candidate store into the live bank. One
        index_select + one H2D + one index_copy per source block, batched
        across all layers."""
        with timers.section("bank_refill"):
            self._refill_from_cand_impl(slots, pos, grid_w, frame_seqlen, num_frame_per_block)

    def _refill_from_cand_impl(self, slots, pos, grid_w, frame_seqlen, num_frame_per_block):
        blk = pos[:, 0] // num_frame_per_block
        fib = pos[:, 0] % num_frame_per_block
        off = fib * frame_seqlen + pos[:, 1] * grid_w + pos[:, 2]  # within-block offset
        kv_device = self.bank_k.device
        kv_dtype = self.bank_k.dtype
        for b in torch.unique(blk).tolist():
            ck = self._cand_k.get(b)
            if ck is None:
                continue
            sel = (blk == b).nonzero(as_tuple=True)[0]
            want = off[sel].cpu()
            cand_off = self._cand_off[b]                         # cpu, ascending
            col = torch.searchsorted(cand_off, want)
            assert torch.equal(cand_off[col], want), (
                "optical_flow refill: a picked position is missing from the "
                "candidate store — novelty>0 invariant violated.")
            # Advanced indexing, not index_select: on CPU, index_select along a middle dim of
            # this small-inner-block layout scales badly with intra-op threads (~25x slower at 88).
            k_pick = ck[:, :, col].to(kv_device, non_blocking=True).to(kv_dtype)
            v_pick = self._cand_v[b][:, :, col].to(kv_device, non_blocking=True).to(kv_dtype)

            tgt = slots[sel].to(kv_device)
            self.bank_k.index_copy_(2, tgt, k_pick)
            self.bank_v.index_copy_(2, tgt, v_pick)

    # ─── Optical-flow novelty path ─────────────────────────────────────────

    def attach_vae(self, vae):
        """Attach a VAE handle for ``decode_for_flow``. Bank does not own
        or move the VAE; the caller is responsible for the VAE's lifetime
        and device placement."""
        assert self.index_pick_mode in (
            "optical_flow", "dino_gallery", "dino_feat_kmeans"
        ), (
            "attach_vae only meaningful for optical_flow / dino_gallery / "
            "dino_feat_kmeans modes"
        )
        if self.index_pick_mode == "optical_flow":
            assert self.flow_model_name is not None, (
                "attach_vae requires flow_model_name to be set"
            )
        else:
            assert self.dino_model_name is not None, (
                "attach_vae requires dino_model_name to be set"
            )
        # Bypass nn.Module submodule registration (see __init__).
        object.__setattr__(self, "_vae", vae)

    def build_flow_model(self, device: torch.device):
        """Instantiate the (frozen) optical-flow model on ``device``.

        Only ``raft_small`` is wired up; other backbones can be added by
        mapping ``self.flow_model_name`` to the corresponding torchvision
        weights enum.
        """
        assert self.index_pick_mode == "optical_flow", (
            "build_flow_model only meaningful when index_pick_mode='optical_flow'"
        )
        if self.flow_model_name == "raft_small":
            from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
            weights = Raft_Small_Weights.C_T_V2
            model = raft_small(weights=weights).to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            # Bypass nn.Module submodule registration (see __init__).
            object.__setattr__(self, "_flow_model", model)
        elif self.flow_model_name == "raft_large":
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            weights = Raft_Large_Weights.C_T_SKHT_V2
            model = raft_large(weights=weights).to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            object.__setattr__(self, "_flow_model", model)
        else:
            raise ValueError(
                f"Unsupported flow_model_name={self.flow_model_name!r}"
            )

    def build_dino_model(self, device: torch.device):
        """Instantiate the (frozen) DINOv2 backbone on ``device`` for the
        dino_gallery picker. Mirrors build_flow_model. torch.hub fetches
        facebookresearch/dinov2 on first use (needs internet / pre-cache).
        forward_features(x)['x_norm_patchtokens'] gives CLS/register-free
        patch tokens with non-square pos-embed interpolation handled."""
        assert self.index_pick_mode in ("dino_gallery", "dino_feat_kmeans"), (
            "build_dino_model only meaningful when index_pick_mode is "
            "'dino_gallery' or 'dino_feat_kmeans'"
        )
        if self.dino_model_name in (
            "dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14",
            "dinov2_vits14_reg", "dinov2_vitb14_reg",
            "dinov2_vitl14_reg", "dinov2_vitg14_reg",
        ):
            # DINOv2's layer code warns once per module (Attention/Block/SwiGLU)
            # when xFormers isn't installed; it falls back to native PyTorch
            # attention, which is correct (just a touch slower). Silence the
            # noise — with torchrun --nproc_per_node=N this otherwise fires N×.
            warnings.filterwarnings("ignore", message="xFormers is not available")
            model = torch.hub.load(
                "facebookresearch/dinov2", self.dino_model_name
            ).to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            object.__setattr__(self, "_dino_model", model)
        else:
            raise ValueError(
                f"Unsupported dino_model_name={self.dino_model_name!r}"
            )

    @torch.no_grad()
    def decode_for_flow(
        self,
        latent_block: torch.Tensor,
        target_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Decode a clean latent block to RGB at the flow input resolution.

        WAN VAE expands time 4× (L latent frames → 1 + 4·(L-1) pixel frames),
        so for a 3-latent block we get 9 pixel frames. We need exactly one
        representative pixel frame per latent (so compute_block_novelty's
        loop matches update()'s per-latent-frame loop). Mid-of-group pick
        mirrors ``visualize_indexed_copy_bank.latent_to_pixel_indices``:
        local latent 0 → local pixel 0, local latent k≥1 → mid of [4k-3, 4k+1).

        Args:
            latent_block: [B, num_frames_in_block, C_latent, H_latent, W_latent]
                — clean x_0 latent for one AR block.
        Returns:
            [B, num_frames_in_block, 3, H_lr, W_lr] in [0, 1] — one RGB
            frame per latent frame (subsampled from VAE's temporally-
            expanded output).
        """
        assert self._vae is not None, "call attach_vae() before decode_for_flow()"
        B, L = latent_block.shape[:2]
        video = self._vae.decode_to_pixel(latent_block, use_cache=False)
        # decode_to_pixel returns clamped [-1, 1] floats in [B, F_pix, 3, H, W]
        # where F_pix = 1 + 4*(L - 1) for L latent frames.
        video = (video * 0.5 + 0.5).clamp(0, 1)
        F_pix = video.shape[1]
        # Subsample one representative pixel per latent.
        pick_idx = [0] + [4 * k - 2 for k in range(1, L)]
        pick_idx = [min(max(i, 0), F_pix - 1) for i in pick_idx]
        video = video[:, pick_idx]  # [B, L, 3, H_pix, W_pix]
        H_lr, W_lr = target_hw if target_hw is not None else self._flow_hw
        if (video.shape[-2], video.shape[-1]) != (H_lr, W_lr):
            flat = video.reshape(B * L, 3, video.shape[-2], video.shape[-1])
            flat = F.adaptive_avg_pool2d(flat, (H_lr, W_lr))
            video = flat.reshape(B, L, 3, H_lr, W_lr)
        return video

    @torch.no_grad()
    def compute_block_novelty(
        self,
        block_rgb: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ):
        """Append one entry to ``_novelty_buffer`` per (sample, frame) in
        the block, in ``(b, f)`` order matching the caller's update loop.

        **First-appearance semantics.** Each per-pixel novelty score is
        nonzero only at the frame where that pixel's content first
        becomes visible. Subsequent frames showing the same content
        (which RAFT can trace back) produce zero — so a new
        concept/object is "counted once" at its entry frame. This is
        the user-facing memory model: bank token = patch carrying a
        new concept/area/object relative to frame 0; later frames of
        the same object don't accumulate novelty.

        Implementation: maintain ``_fnf_map[b]`` (per-pixel first-novel-
        frame, long). For each new frame N: backward-warp prev FNF map
        via RAFT cycle-validated flow. Reliable trace-back ⇒ inherit
        prev FNF (pixel is "old"). High cycle residual or oob warp ⇒
        FNF := N (first-appearance event). Per-pixel novelty score for
        frame N then equals ``(cycle_res + α·photo_res)`` masked by
        ``(FNF == N)``. Max-pool to the patch grid for storage in the
        per-frame ``_novelty_buffer`` entry.

        First call ever (``_frame_count[b] == 0``) bypasses flow
        entirely: t=0 is the reference; its novelty entry is all-zeros
        and ``_fnf_map[b]`` stays at 0. This makes the very first
        frame's content the natural reference for "what was already in
        the scene at the start".

        Args:
            block_rgb: [B, num_frames_in_block, 3, H_lr, W_lr] in [0, 1].
            grid_h, grid_w: patch-grid size (e.g. 30, 52) — novelty is
                reduced from pixel to patch resolution at this size.
        """
        assert self._flow_model is not None, (
            "call build_flow_model() before compute_block_novelty()"
        )
        B, F_n = block_rgb.shape[:2]
        device = block_rgb.device
        H_lr, W_lr = block_rgb.shape[-2:]
        prev_device = (
            torch.device("cpu") if self.flow_history_device == "cpu" else device
        )
        # Lazy-init prev/FNF buffers + frame counter when B / spatial dims
        # first become known.
        if (
            self._prev_frame_rgb is None
            or tuple(self._prev_frame_rgb.shape[1:]) != tuple(block_rgb.shape[2:])
            or self._prev_frame_rgb.shape[0] != B
        ):
            self._prev_frame_rgb = torch.zeros(
                B, *block_rgb.shape[2:],
                dtype=block_rgb.dtype, device=prev_device,
            )
            self._fnf_map = torch.zeros(
                B, H_lr, W_lr, dtype=torch.long, device=prev_device,
            )
            self._frame_count = [0] * B
        N_tok = grid_h * grid_w
        for b in range(B):
            for f in range(F_n):
                cur = block_rgb[b, f]  # [3, H_lr, W_lr]
                t_abs = self._frame_count[b]
                if t_abs == 0:
                    # Very first frame ever for sample b: the reference
                    # frame. Nothing is "new relative to" itself, so
                    # novelty is zero and FNF stays at 0 for all pixels
                    # (so subsequent frames' inherited FNF is 0 → "not
                    # novel").
                    novelty_patch = torch.zeros(
                        N_tok, dtype=torch.float32, device=device
                    )
                else:
                    prev = self._prev_frame_rgb[b].to(
                        device, non_blocking=True
                    )
                    fnf_prev = self._fnf_map[b].to(
                        device, non_blocking=True
                    )
                    novelty_pix, fnf_curr = self._compute_frame_novelty_with_fnf(
                        prev, cur, fnf_prev, t_abs,
                    )
                    novelty_patch = self._reduce_pix_to_patch_grid(
                        novelty_pix, grid_h, grid_w
                    )
                    # fa_random ablation: identical first-appearance candidate
                    # set (novelty > 0), but the frozen score is uniform
                    # random — top-K over frozen U(0,1) == reservoir sampling
                    # of all candidates ever seen.
                    if self.flow_variant == "fa_random":
                        novelty_patch = (novelty_patch > 0).to(
                            novelty_patch.dtype) * torch.rand_like(novelty_patch)
                    self._fnf_map[b] = fnf_curr.to(
                        prev_device, non_blocking=prev_device.type == "cuda"
                    )
                self._novelty_buffer.append(novelty_patch.detach().cpu())
                self._prev_frame_rgb[b] = cur.detach().to(
                    prev_device, non_blocking=prev_device.type == "cuda"
                )
                self._frame_count[b] += 1

        # E6 per-block score normalization (see __init__). Applied once, at
        # creation, to the F_n entries this call appended — scores stay frozen
        # afterwards exactly as in the raw path.
        if self.flow_score_norm == "block_p90":
            assert B == 1, "flow_score_norm requires batch size 1"
            blk = self._novelty_buffer[-F_n:]
            pos = torch.cat([m[m > 0] for m in blk]) if any((m > 0).any() for m in blk) \
                else torch.zeros(0)
            if pos.numel() > 0:
                scale = max(float(pos.quantile(0.9)), 1.0)
                for m in blk:
                    m.div_(scale)

    def _reduce_pix_to_patch_grid(
        self,
        novelty_pix: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        """Pool a [H, W] per-pixel novelty score to the [grid_h, grid_w]
        patch grid, returned flattened (row-major) as fp32 length
        ``grid_h * grid_w``. ``max_pool`` (default) makes a patch
        "novel" if any pixel inside it is novel — desirable since
        bank slots are patch-sized."""
        nv = novelty_pix[None, None]  # [1, 1, H, W]
        if self.flow_novelty_reduction == "max_pool":
            red = F.adaptive_max_pool2d(nv, (grid_h, grid_w))
        else:
            red = F.adaptive_avg_pool2d(nv, (grid_h, grid_w))
        return red.flatten().to(torch.float32)

    @torch.no_grad()
    def _compute_frame_novelty_with_fnf(
        self,
        prev_rgb: torch.Tensor,
        cur_rgb: torch.Tensor,
        fnf_prev: torch.Tensor,
        t_abs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """First-appearance novelty + updated FNF map for one (prev,
        cur) pair.

        Args:
            prev_rgb, cur_rgb: [3, H_lr, W_lr] in [0, 1].
            fnf_prev: [H_lr, W_lr] long — first-novel-frame map at the
                previous frame's pixel grid.
            t_abs: absolute frame index of cur (= int).
        Returns:
            (novelty_pix, fnf_curr) where:
              novelty_pix: [H_lr, W_lr] fp32 — per-pixel first-appearance
                novelty score (nonzero iff cur pixel is first-novel
                at this frame, weighted by cycle + α·photo residual).
              fnf_curr: [H_lr, W_lr] long — updated first-novel-frame
                map for the current frame.
        """
        # RAFT expects [B, 3, H, W] in [-1, 1] (canonical torchvision RAFT
        # preprocessing — see Raft_Small_Weights transforms).
        I_prev = (prev_rgb.unsqueeze(0) * 2 - 1).to(dtype=torch.float32)
        I_cur = (cur_rgb.unsqueeze(0) * 2 - 1).to(dtype=torch.float32)
        flow_fwd_list = self._flow_model(
            I_prev, I_cur, num_flow_updates=self.flow_iters
        )
        flow_bwd_list = self._flow_model(
            I_cur, I_prev, num_flow_updates=self.flow_iters
        )
        F_fwd = flow_fwd_list[-1]  # [1, 2, H, W]
        F_bwd = flow_bwd_list[-1]
        H, W = F_bwd.shape[-2:]

        # Backward warp grid: cur pixel (x, y) → prev pixel (x + dx, y + dy).
        yy, xx = torch.meshgrid(
            torch.arange(H, device=cur_rgb.device, dtype=F_bwd.dtype),
            torch.arange(W, device=cur_rgb.device, dtype=F_bwd.dtype),
            indexing="ij",
        )
        new_x = xx.unsqueeze(0) + F_bwd[:, 0]  # [1, H, W]
        new_y = yy.unsqueeze(0) + F_bwd[:, 1]
        new_x_n = 2.0 * new_x / max(W - 1, 1) - 1.0
        new_y_n = 2.0 * new_y / max(H - 1, 1) - 1.0
        grid_bwd = torch.stack([new_x_n, new_y_n], dim=-1)  # [1, H, W, 2]

        # Cycle residual: F_bwd at cur + F_fwd sampled at the prev
        # location (= grid_bwd) should sum to zero for reliable flow.
        F_fwd_at_bwd = F.grid_sample(
            F_fwd, grid_bwd,
            align_corners=True, mode="bilinear", padding_mode="zeros",
        )
        cycle_res = (F_bwd + F_fwd_at_bwd).norm(dim=1).squeeze(0)  # [H, W]

        # Photometric residual: I_cur vs backward-warp(I_prev).
        warped_prev = F.grid_sample(
            I_prev, grid_bwd,
            align_corners=True, mode="bilinear", padding_mode="zeros",
        )
        photo_res = (I_cur - warped_prev).abs().mean(dim=1).squeeze(0)  # [H, W]

        # Backward-warp the FNF map (nearest interp to preserve integer
        # labels). padding_mode="zeros" maps OOB to label 0 ⇒ would look
        # like "frame 0 origin"; we override OOB explicitly below.
        fnf_prev_4d = fnf_prev.float()[None, None]
        fnf_warped = F.grid_sample(
            fnf_prev_4d, grid_bwd,
            align_corners=True, mode="nearest", padding_mode="zeros",
        )
        fnf_warped = fnf_warped[0, 0].long()  # [H, W]

        # First-appearance detection. A cur pixel is treated as
        # disoccluded (and thus novel) if any one holds:
        #   (a) cycle_res > flow_cycle_threshold — flow not consistent.
        #   (b) photo_res > flow_photo_threshold — even a cycle-self-
        #       consistent flow is useless if the warped prev pixel
        #       doesn't look like the cur pixel. Catches the failure
        #       mode where a newly-appearing object's pixel maps to a
        #       static-background prev location whose F_fwd cycles
        #       back consistently (cycle_res small) but the colors
        #       are completely different.
        #   (c) ~in_bounds — backward warp went off image.
        nx = new_x.squeeze(0)
        ny = new_y.squeeze(0)
        in_bounds = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)

        # Cycle (forward-backward) occlusion test. Default: fixed threshold.
        # Adaptive (Sundaram et al. 2010): the consistency tolerance scales
        # with motion magnitude — |f_bwd + f_fwd∘w|² > a1·(|f_bwd|²+|f_fwd∘w|²)
        # + a2 — so fast motion isn't spuriously flagged and slow motion isn't
        # missed. Robust across the slow-pan vs fast-drive scenes alike.
        if self.flow_adaptive_cycle:
            fwd_sq = (F_fwd_at_bwd ** 2).sum(dim=1).squeeze(0)
            bwd_sq = (F_bwd ** 2).sum(dim=1).squeeze(0)
            cyc_sq = (F_bwd + F_fwd_at_bwd).pow(2).sum(dim=1).squeeze(0)
            cycle_occ = cyc_sq > (
                self.flow_adaptive_a1 * (fwd_sq + bwd_sq) + self.flow_adaptive_a2
            )
        else:
            cycle_occ = cycle_res > self.flow_cycle_threshold

        disoccluded = (
            cycle_occ
            | (photo_res > self.flow_photo_threshold)
            | (~in_bounds)
        )
        t_tensor = torch.tensor(
            t_abs, dtype=torch.long, device=fnf_warped.device
        )
        fnf_curr = torch.where(disoccluded, t_tensor, fnf_warped)

        # Per-pixel novelty: continuous residual score, masked to the
        # subset of pixels whose FNF equals this frame. Pixels that
        # traced back to an earlier frame contribute zero, regardless of
        # how much they moved. Admission-score ablations replace ONLY this
        # scoring; candidates, K, sink, indexed-copy and RoPE are untouched.
        if self.flow_variant == "raw_mag":
            # Motion-salience control: per-pixel backward-flow magnitude,
            # fires every frame, no first-appearance masking.
            novelty_pix = F_bwd.squeeze(0).norm(dim=0)
        elif self.flow_variant == "no_claim_mask":
            # Same cycle/photo/oob residual score, but WITHOUT the
            # claimed-novelty propagation: any pixel that currently looks
            # disoccluded fires again, however often it has fired before.
            novelty_pix = disoccluded.to(cycle_res.dtype) * (
                cycle_res + self.flow_photo_weight * photo_res
            )
        else:
            is_first_novel = (fnf_curr == t_abs).to(cycle_res.dtype)
            novelty_pix = is_first_novel * (
                cycle_res + self.flow_photo_weight * photo_res
            )

        # Camera-motion compensation: a global affine camera model explains
        # background that merely scrolls into view (pan/zoom/rotation). Weight
        # each pixel's novelty up by its *residual* (independent-object) motion
        # so genuinely-new foreground subjects outrank camera-revealed
        # background — exactly the patches a two-subject identity bank wants.
        if self.flow_camera_comp:
            resid_mag = self._camera_residual_mag(F_bwd)  # [H, W]
            cam_w = 1.0 + self.flow_camera_weight * F.relu(
                resid_mag - self.flow_camera_min_disp
            )
            novelty_pix = novelty_pix * cam_w
        return novelty_pix, fnf_curr

    @torch.no_grad()
    def _camera_residual_mag(self, F_bwd: torch.Tensor) -> torch.Tensor:
        """Per-pixel residual magnitude after subtracting the dominant (camera)
        motion model from the backward flow [H, W]. Background that moves
        rigidly with the camera fits the model (residual ≈ 0); independently-
        moving foreground does not. ``flow_camera_model`` selects the model:
        ``affine`` (2×3, default) or ``homography`` (8-DOF projective — models
        pan/zoom/rotation *and* perspective, e.g. forward camera motion that
        affine can't capture)."""
        _, _, H, W = F_bwd.shape
        dev = F_bwd.device
        yy, xx = torch.meshgrid(
            torch.arange(H, device=dev, dtype=torch.float32),
            torch.arange(W, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        xn = (xx / max(W - 1, 1)) * 2 - 1
        yn = (yy / max(H - 1, 1)) * 2 - 1
        flow_flat = F_bwd[0].permute(1, 2, 0).reshape(-1, 2)  # [HW, 2] (px units)
        # work in normalized coords; scale flow by the same factor per axis
        sx, sy = 2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1)
        p = torch.stack([xn.reshape(-1), yn.reshape(-1)], dim=-1)  # [HW,2] src
        pp = p + torch.stack([flow_flat[:, 0] * sx, flow_flat[:, 1] * sy], -1)  # dst
        n = p.shape[0]
        step = max(1, n // 4096)
        ps, pps = p[::step], pp[::step]
        if self.flow_camera_model == "homography":
            pred_n = self._fit_homography_predict(ps, pps, p)      # [HW,2] normalized
        else:
            ones = torch.ones(ps.shape[0], 1, device=dev)
            A_s = torch.cat([ps, ones], dim=-1)                   # [Ns,3]
            sol = torch.linalg.lstsq(A_s, pps).solution           # [3,2]
            r = (pps - A_s @ sol).norm(dim=-1)
            tau = torch.clamp(r.median(), min=1e-6)
            w = (1.0 / (1.0 + (r / tau) ** 2)).sqrt().unsqueeze(-1)
            sol = torch.linalg.lstsq(A_s * w, pps * w).solution
            A_full = torch.cat([p, torch.ones(n, 1, device=dev)], dim=-1)
            pred_n = A_full @ sol
        # residual back in pixel units (undo the normalization scale)
        resid_n = pred_n - pp
        resid_px = torch.stack([resid_n[:, 0] / sx, resid_n[:, 1] / sy], -1)
        return resid_px.norm(dim=-1).reshape(H, W)

    @torch.no_grad()
    def _fit_homography_predict(self, ps, pps, p_all):
        """Normalized-DLT homography fit (src ps → dst pps) with one IRLS
        reweight, then predict dst for all points p_all. Inputs/outputs in the
        normalized [-1,1] coord frame. Returns [N,2] predicted dst points."""
        dev = ps.device
        def normalize(pts):
            c = pts.mean(0)
            d = (pts - c).norm(dim=-1).mean().clamp(min=1e-6)
            s = (2.0 ** 0.5) / d
            T = torch.tensor([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]],
                             device=dev, dtype=pts.dtype)
            ph = torch.cat([pts, torch.ones(pts.shape[0], 1, device=dev)], -1)
            return (ph @ T.t())[:, :2], T
        def solve(src, dst, wts):
            sn, Ts = normalize(src); dn, Td = normalize(dst)
            x, y = sn[:, 0], sn[:, 1]; u, v = dn[:, 0], dn[:, 1]
            o, l = torch.zeros_like(x), torch.ones_like(x)
            r1 = torch.stack([x, y, l, o, o, o, -u * x, -u * y, -u], -1)
            r2 = torch.stack([o, o, o, x, y, l, -v * x, -v * y, -v], -1)
            ww = wts.repeat_interleave(2).unsqueeze(-1)
            A = torch.cat([r1, r2], 0) if False else torch.stack([r1, r2], 1).reshape(-1, 9)
            A = A * ww
            _, _, Vh = torch.linalg.svd(A, full_matrices=False)
            Hn = Vh[-1].reshape(3, 3)
            H = torch.linalg.inv(Td) @ Hn @ Ts
            return H
        w = torch.ones(ps.shape[0], device=dev)
        Hm = solve(ps, pps, w)
        # IRLS reweight on residuals
        srch = torch.cat([ps, torch.ones(ps.shape[0], 1, device=dev)], -1)
        proj = srch @ Hm.t()
        pred = proj[:, :2] / proj[:, 2:].clamp(min=1e-6)
        r = (pred - pps).norm(dim=-1)
        tau = torch.clamp(r.median(), min=1e-6)
        w = 1.0 / (1.0 + (r / tau) ** 2)
        Hm = solve(ps, pps, w)
        allh = torch.cat([p_all, torch.ones(p_all.shape[0], 1, device=dev)], -1)
        proj = allh @ Hm.t()
        return proj[:, :2] / proj[:, 2:].clamp(min=1e-6)

    # ─── DINOv2 feature-gallery novelty path ───────────────────────────────

    @torch.no_grad()
    def compute_block_dino_novelty(
        self,
        block_rgb: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ):
        """Append one ``[grid_h*grid_w]`` fp32 novelty vector to
        ``_dino_novelty_buffer`` per (sample, frame), in ``(b, f)`` order
        matching the caller's update loop — parallel to
        ``compute_block_novelty`` (optical-flow path).

        **Content-based global novelty.** ``novelty = 1 - max cosine`` to the
        per-sample persistent DINO gallery (concepts seen so far). The very
        first frame / empty gallery → all-zero novelty (the reference scene),
        and its patches seed the gallery. A concept that *reappears* later
        (even after occlusion / leaving frame) matches the gallery → low
        novelty → not re-picked. This is the fix over the optical-flow FNF
        picker, whose track-based novelty re-flags a returning concept.

        Patch order inside each frame is row-major ``h*grid_w + w`` — DINOv2
        returns ``x_norm_patchtokens`` in that order, matching ``update()``'s
        ``meshgrid(..., indexing="ij")`` positions and the indexed-copy token
        offset ``frame*grid_h*grid_w + h*grid_w + w``.

        Args:
            block_rgb: [B, num_frames_in_block, 3, H_dino, W_dino] in [0, 1].
            grid_h, grid_w: patch-grid size (e.g. 30, 52). H_dino==grid_h*14,
                W_dino==grid_w*14 so DINO returns exactly grid_h*grid_w tokens.
        """
        assert self._dino_model is not None, (
            "call build_dino_model() before compute_block_dino_novelty()"
        )
        B, F_n = block_rgb.shape[:2]
        device = block_rgb.device
        N_tok = grid_h * grid_w
        gal_device = (
            torch.device("cpu") if self.dino_history_device == "cpu" else device
        )

        # Lazy per-sample gallery + frame-counter init (mirrors the flow path).
        if self._gallery_feats is None or len(self._gallery_feats) != B:
            self._gallery_feats = [None] * B
            self._gallery_pos = [None] * B
            self._gallery_hits = [None] * B
        if self._frame_count is None or len(self._frame_count) != B:
            self._frame_count = [0] * B

        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        for b in range(B):
            for f in range(F_n):
                t_abs = self._frame_count[b]
                cur = block_rgb[b, f].unsqueeze(0)              # [1,3,H,W] in [0,1]
                cur_n = (cur - mean) / std                      # ImageNet norm
                feats = self._dino_model.forward_features(cur_n)[
                    "x_norm_patchtokens"][0]                    # [N_tok, dim]
                assert feats.shape[0] == N_tok, (
                    f"DINO returned {feats.shape[0]} tokens, expected {N_tok} "
                    f"(grid {grid_h}x{grid_w}) — check dino_input_resolution"
                )
                feats = F.normalize(feats.float(), dim=-1)      # [N_tok, dim]

                gal = self._gallery_feats[b]
                if gal is None or gal.shape[0] == 0:
                    novelty_patch = torch.zeros(
                        N_tok, dtype=torch.float32, device=device)
                else:
                    sims = feats @ gal.to(device).t()           # [N_tok, G]
                    max_sim, _ = sims.max(dim=1)
                    novelty_patch = (1.0 - max_sim).clamp(min=0.0)

                self._dino_novelty_buffer.append(novelty_patch.detach().cpu())
                self._update_dino_gallery(
                    b, feats, t_abs, grid_h, grid_w, gal_device)
                self._frame_count[b] += 1

    @torch.no_grad()
    def compute_block_dino_features(
        self,
        block_rgb: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ):
        """``dino_feat_kmeans`` ablation: append one L2-normalized DINOv2
        patch-feature tensor ``[grid_h*grid_w, dino_dim]`` to
        ``_dino_feat_buffer`` per (sample, frame), in ``(b, f)`` order matching
        ``update()``'s loop. No gallery, no novelty — these features are the
        *clustering input* for the KMeans pick in ``notify_block_end`` (the
        plain ``kmeans`` mode clusters patch-embed instead). Patch order is
        row-major ``h*grid_w + w`` (DINOv2 ``x_norm_patchtokens`` order),
        matching ``update()``'s positions and the indexed-copy token offset.
        """
        assert self._dino_model is not None, (
            "call build_dino_model() before compute_block_dino_features()"
        )
        B, F_n = block_rgb.shape[:2]
        device = block_rgb.device
        N_tok = grid_h * grid_w
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        for b in range(B):
            for f in range(F_n):
                cur = block_rgb[b, f].unsqueeze(0)              # [1,3,H,W] in [0,1]
                cur_n = (cur - mean) / std                      # ImageNet norm
                feats = self._dino_model.forward_features(cur_n)[
                    "x_norm_patchtokens"][0]                    # [N_tok, dim]
                assert feats.shape[0] == N_tok, (
                    f"DINO returned {feats.shape[0]} tokens, expected {N_tok} "
                    f"(grid {grid_h}x{grid_w}) — check dino_input_resolution"
                )
                feats = F.normalize(feats.float(), dim=-1)      # [N_tok, dim]
                self._dino_feat_buffer.append(feats.detach().cpu())

    @torch.no_grad()
    def _update_dino_gallery(self, b, feats, t_abs, grid_h, grid_w, gal_device):
        """Fold one frame's patch features into sample ``b``'s gallery:
        EMA-refresh matched concepts (cos > match_threshold), append unmatched
        ones, cap at ``dino_gallery_cap`` (evict lowest hits). Fully vectorized
        — within-frame pick flooding is handled at pick time
        (``dino_pick_cap_per_concept`` in notify_block_end), not here."""
        device = feats.device
        dim = feats.shape[1]
        # Row-major (t, h, w) source positions for this frame's patches.
        hh = torch.arange(grid_h, device=device).repeat_interleave(grid_w)
        ww = torch.arange(grid_w, device=device).repeat(grid_h)
        patch_pos = torch.stack([
            torch.full((grid_h * grid_w,), int(t_abs), device=device, dtype=torch.long),
            hh.long(), ww.long(),
        ], dim=1)                                              # [N_tok, 3]

        gal = self._gallery_feats[b]
        if gal is None or gal.shape[0] == 0:
            self._gallery_feats[b] = feats.to(gal_device)
            self._gallery_pos[b] = patch_pos.to(gal_device)
            self._gallery_hits[b] = torch.ones(feats.shape[0], device=gal_device)
            return

        gal_d = gal.to(device)
        hits_d = self._gallery_hits[b].to(device)
        pos_d = self._gallery_pos[b].to(device)
        sims = feats @ gal_d.t()                                # [N_tok, G]
        max_sim, argmax = sims.max(dim=1)
        matched = max_sim > self.dino_match_threshold

        # EMA-refresh matched slots (mean of matched feats per unique slot).
        if matched.any():
            m = matched.nonzero(as_tuple=True)[0]
            g = argmax[m]
            uniq, inv = torch.unique(g, return_inverse=True)
            sums = torch.zeros(uniq.shape[0], dim, device=device).index_add_(
                0, inv, feats[m])
            cnts = torch.zeros(uniq.shape[0], device=device).index_add_(
                0, inv, torch.ones(m.shape[0], device=device))
            ema = self.dino_centroid_ema
            blended = ema * gal_d[uniq] + (1 - ema) * (sums / cnts.unsqueeze(1))
            gal_d[uniq] = F.normalize(blended, dim=-1)
            hits_d[uniq] += cnts

        # Append unmatched patches as new concepts.
        if (~matched).any():
            nm = (~matched).nonzero(as_tuple=True)[0]
            gal_d = torch.cat([gal_d, feats[nm]], dim=0)
            hits_d = torch.cat(
                [hits_d, torch.ones(nm.shape[0], device=device)], dim=0)
            pos_d = torch.cat([pos_d, patch_pos[nm]], dim=0)

        # Cap-evict lowest-hits concepts.
        if gal_d.shape[0] > self.dino_gallery_cap:
            keep = torch.topk(
                hits_d, self.dino_gallery_cap, largest=True).indices
            keep, _ = torch.sort(keep)
            gal_d = gal_d[keep]
            hits_d = hits_d[keep]
            pos_d = pos_d[keep]

        self._gallery_feats[b] = gal_d.to(gal_device)
        self._gallery_hits[b] = hits_d.to(gal_device)
        self._gallery_pos[b] = pos_d.to(gal_device)

    def _topk_with_frame_cap(self, novelty, frames, cap, n_pick):
        """Top-`n_pick` indices into the filtered pool by novelty, optionally
        capping how many come from any single source frame. cap<=0 → plain
        topk. Loop is over unique frames (≤ a few hundred), each vectorized."""
        if cap is None or cap <= 0:
            _, idx = torch.topk(novelty, n_pick, largest=True, sorted=False)
            return idx
        order = torch.argsort(novelty, descending=True)        # [M] pool idx, desc
        frames_ord = frames[order]
        cap_ok = torch.zeros(order.shape[0], dtype=torch.bool, device=novelty.device)
        for u in torch.unique(frames_ord).tolist():
            pos = (frames_ord == u).nonzero(as_tuple=True)[0]
            cap_ok[pos[:cap]] = True
        eligible = order[cap_ok]                                # capped, still desc
        k = min(n_pick, int(eligible.shape[0]))
        return eligible[:k]



    # ─── Read path ─────────────────────────────────────────────────────────

    def get_kv(
        self, layer_idx: int, batch_size: int = 1
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Return (bank_k, bank_v, bank_pos_active) for this layer, sliced to
        active slots.

        Shapes: bank_k/bank_v = [B, N_active, num_heads, head_dim];
        bank_pos_active = [N_active, 3] (long, on bank.device).

        ``bank_pos_active`` is returned alongside K/V on every call so the
        attention consumer can use a *snapshot* of positions matching this
        forward's K/V selection — required for correctness under gradient
        checkpointing, where ``notify_block_end`` mutates
        ``self.bank_pos`` between forward and recompute. Reading
        ``self.bank_pos`` directly inside attention's recompute would see
        the NEW state and disagree with the precomputed K/V slot count.

        ``batch_size`` arg kept for signature compat; ignored — bank_k
        already carries the batch dim from record_block_kv.
        """
        if self.candidate_store == "gpu":
            n = self._n_active
            if self.bank is None or self.bank_k is None or n == 0:
                return None, None, None
            # The bank is compact: active slots are [0, n) in (t, h, w) order.
            return (self.bank_k[layer_idx][:, :n], self.bank_v[layer_idx][:, :n],
                    self.bank_pos[:n].clone())
        if self.bank is None or self.bank_k is None or self.num_active == 0:
            return None, None, None
        # Cross-device lookup: bank_k may be on CPU (offload mode) while
        # bank_usage lives on GPU. Index mask must match bank_k's device.
        kv_device = self.bank_k.device
        active_gpu = self.bank_usage > 0
        active_kv = active_gpu.to(kv_device)
        k = self.bank_k[layer_idx][:, active_kv]
        v = self.bank_v[layer_idx][:, active_kv]
        if k.device != self.bank.device:
            k = k.to(self.bank.device, non_blocking=True)
            v = v.to(self.bank.device, non_blocking=True)
        # Snapshot positions so attention's checkpoint-recompute sees the
        # same N_active as K/V even if notify_block_end has fired since.
        pos = self.bank_pos[active_gpu].clone()
        return k, v, pos

    # ─── KMeans primitives (kept from prior implementation) ────────────────

    def _cosine_lloyd_iter(
        self, X: torch.Tensor, centers: torch.Tensor,
        return_assign_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One Lloyd iter with cosine-argmax assignment, scatter-add update."""
        K, D = centers.shape
        Xn = F.normalize(X, dim=-1)
        Cn = F.normalize(centers, dim=-1)
        assign = (Xn @ Cn.T).argmax(dim=1)
        if return_assign_only:
            return centers, assign
        sums = torch.zeros(K, D, device=X.device, dtype=torch.float32)
        sums.index_add_(0, assign, X)
        counts = torch.zeros(K, device=X.device, dtype=torch.float32)
        counts.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))
        new_centers = centers.clone()
        nz = counts > 0
        new_centers[nz] = sums[nz] / counts[nz].unsqueeze(1)
        return new_centers, assign

    @staticmethod
    def _kmeans_pp_init(X: torch.Tensor, K: int) -> torch.Tensor:
        """KMeans++ seed on Euclidean distance in fp32. Returns [K, dim]."""
        N, dim = X.shape
        device = X.device
        centers = torch.empty(K, dim, device=device, dtype=X.dtype)
        first = int(torch.randint(0, N, (1,), device=device).item())
        centers[0] = X[first]
        closest_sq = ((X - centers[0]) ** 2).sum(dim=-1)
        for k in range(1, K):
            probs = closest_sq / (closest_sq.sum() + 1e-12)
            idx = int(torch.multinomial(probs, 1).item())
            centers[k] = X[idx]
            new_sq = ((X - centers[k]) ** 2).sum(dim=-1)
            closest_sq = torch.minimum(closest_sq, new_sq)
        return centers

    def extra_repr(self) -> str:
        return (
            f"capacity={self.capacity}, dim={self.dim}, "
            f"num_layers={self.num_layers}, mode=indexed_copy, "
            f"vanilla_iters={self.vanilla_kmeans_iters}, "
            f"warm_start={self.vanilla_warm_start}, "
            f"history_device={self.bank_history_device}"
        )
