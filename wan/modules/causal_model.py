from utils import timers
from wan.modules.attention import attention
from wan.modules.model import (
    WanRMSNorm,
    rope_apply,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    rope_params,
    MLPProj,
    sinusoidal_embedding_1d
)
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.nn.attention.flex_attention import BlockMask
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch
import math
import copy
import random
import torch.distributed as dist

# wan 1.3B model has a weird channel / head configurations and require max-autotune to work with flexattention
# see https://github.com/pytorch/pytorch/issues/133254
# change to default for other models
flex_attention = torch.compile(
    flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")


def bank_rope_apply_per_slot(x, bank_pos, freqs, temporal_slot="per_slot"):
    """Apply RoPE to bank tokens using each slot's source (h, w) — and
    optionally each slot's source (t).

    Spatial phase always read per-slot from ``bank_pos[:, 1] / [:, 2]`` —
    bank storage index has no spatial meaning, RoPE follows content.
    Temporal phase has three modes:

      - ``"per_slot"`` (default for indexed-copy): read from
        ``bank_pos[:, 0]``, i.e. each slot's true source frame index. Bank
        K's phase matches what it had when originally written into the
        layer's ``kv_cache["k"]``, so a query at frame F vs bank slot at
        source frame t carries relative phase F-t.
      - ``int`` (e.g. 0 / 1023): all slots share a fixed temporal index
        (``"sink_like"`` / ``"dedicated_slot"`` legacy semantics).
      - ``None``: identity temporal rotation (``drop_temporal`` legacy).

    Args:
        x:          [B, N, n_heads, head_dim] — bank K (indexed-copy mode).
        bank_pos:   [N, 3] long, (t, h, w). Column 0 (t) is read only when
                    ``temporal_slot == "per_slot"``.
        freqs:      full freqs tensor (split internally; same convention as
                    causal_rope_apply).
        temporal_slot: ``"per_slot"`` | int | None.
    """
    b, N, n, d = x.shape
    c = d // 2
    freqs_split = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    if temporal_slot == "per_slot":
        t_part = freqs_split[0][bank_pos[:, 0]]
    elif temporal_slot is None:
        t_part = torch.ones_like(freqs_split[0][:1]).expand(N, -1)
    else:
        t_part = freqs_split[0][temporal_slot:temporal_slot + 1].expand(N, -1)
    h_part = freqs_split[1][bank_pos[:, 1]]
    w_part = freqs_split[2][bank_pos[:, 2]]
    per_slot = torch.cat([t_part, h_part, w_part], dim=-1)            # [N, c]

    x_complex = torch.view_as_complex(
        x.to(torch.float64).reshape(b, N, n, c, 2))                   # [B, N, n, c]
    rotated = x_complex * per_slot.view(1, N, 1, c)                   # broadcast
    out = torch.view_as_real(rotated).flatten(3)                      # [B, N, n, d]
    return out.type_as(x)


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0, drop_temporal_rope=False, rope_alpha=None):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []

    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))

        # Determine temporal freqs based on drop_rope and rope_alpha
        if drop_temporal_rope:
            if rope_alpha is not None and rope_alpha > 0.0:
                # Annealed rope: freq^alpha interpolates between full rope (1) and no rope (0)
                temporal_freqs = freqs[0][start_frame:start_frame + f].pow(rope_alpha)
            else:
                # Fully dropped (original behavior)
                temporal_freqs = torch.ones_like(freqs[0][start_frame:start_frame + f])
        else:
            # Full temporal rope (original behavior)
            temporal_freqs = freqs[0][start_frame:start_frame + f]

        freqs_i = torch.cat([
            temporal_freqs.view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6,
                 # custom
                 drop_rope=False,
                 rope_mode="window",
                 sink_dropout=0.0,
                 recent_dropout=0.0,
                 sink_frame_id=0,
                 bank_temporal_rope_mode="per_slot",
                 sink_skip_until_active=False,
                 random_sink_pick=False,
                 sink_attn_scale=1.0,
                 bank_attn_scale=1.0):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.random_sink_pick = random_sink_pick
        self.qk_norm = qk_norm
        self.eps = eps
        self.max_attention_size = 32760 if local_attn_size == -1 else local_attn_size * 1560

        self.drop_rope = drop_rope
        self.rope_mode = rope_mode
        self.rope_alpha = 0.0 if drop_rope else 1.0  # annealing: 1.0=full rope, 0.0=no temporal rope
        assert rope_mode in ("window", "absolute"), \
            f"rope_mode must be 'window' or 'absolute', got {rope_mode!r}"
        self.sink_frame_id = sink_frame_id
        assert bank_temporal_rope_mode in ("per_slot", "zero"), \
            f"bank_temporal_rope_mode must be 'per_slot' or 'zero', got {bank_temporal_rope_mode!r}"
        self.bank_temporal_rope_mode = bank_temporal_rope_mode
        # When True, drop the sink segment from K_cat for blocks where the
        # sink slot is "not yet logically populated": current_block_id in
        # [1, target_block_id+1]. Avoids (a) sink slot leaking f0 before the
        # post-loop swap fires, and (b) the swapped frame appearing twice
        # (sink slot and recent slot 2) in the target+1 block. Block 0 is a
        # 3-frame self-attn cold-start and is unaffected. Default False
        # preserves byte-identical behavior for existing checkpoints.
        self.sink_skip_until_active = sink_skip_until_active

        # Sink / bank attention-weight reinforcement. Pre-softmax logit bias
        # `log(scale)` added to the corresponding K positions in roped_k:
        # softmax then redistributes mass so each affected K position's
        # un-normalized weight is multiplied by `scale` before
        # renormalization. scale=1.0 ⇒ no bias ⇒ flash-attention path
        # preserved byte-identically; any value ≠ 1.0 routes through SDPA
        # with an additive bias. Knobs are mutable instance attributes
        # (inference.py overrides them post-load for inference-only mode).
        self.sink_attn_scale = float(sink_attn_scale)
        self.bank_attn_scale = float(bank_attn_scale)
        assert self.sink_attn_scale > 0.0 and self.bank_attn_scale > 0.0, \
            "sink_attn_scale/bank_attn_scale must be > 0 (log(scale) bias)"

        # Segment-level bank-forcing dropout — two independent knobs, each treats
        # its segment as one unit (single Bernoulli per sample per forward call,
        # all-or-nothing). Gate flipped on only by the trainer around
        # generator_loss (self.training is unreliable because trainer calls
        # self.model.eval() every step).
        self.sink_dropout = sink_dropout
        self.recent_dropout = recent_dropout
        self._bank_dropout_active = False

        # On-device counters so the trainer can verify that sink/recent are
        # actually being zeroed. `_draws` counts total Bernoulli samples taken
        # (= batch_size per call that actually drew for that segment); `_hits`
        # counts samples that were dropped (i.e. keep=0). Registered as buffers
        # so `.to(device)` moves them with the module; lazy-init on first use.
        self.register_buffer("_sink_drop_hits", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_sink_drop_draws", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_recent_drop_hits", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_recent_drop_draws", torch.zeros((), dtype=torch.float32), persistent=False)

        # Debug: when True, use manual attention to capture score breakdown

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
        # custom
        memory_bank=None,
        layer_idx=None,
        precomputed_bank_kv=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            block_mask (BlockMask)
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        if cache_start is None:
            cache_start = current_start

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        """
        # NOTE: Construct [Sink|Recent|Current] K/V, w/o RoPE.
        """
        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        current_start_frame = current_start // frame_seqlen

        current_end = current_start + q.shape[1]
        sink_tokens = self.sink_size * frame_seqlen
        # If we are using local attention and the current KV cache size is larger than the local attention size, we need to truncate the KV cache
        kv_cache_size = kv_cache["k"].shape[1]
        num_new_tokens = q.shape[1]
        if self.local_attn_size != -1 and (current_end > kv_cache["global_end_index"].item()) and (num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):
            # Calculate the number of new tokens added in this step
            # Shift existing cache content left to discard oldest tokens
            # Clone the source slice to avoid overlapping memory error
            num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
            num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens
            kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
            # Insert the new keys/values at the end
            local_end_index = kv_cache["local_end_index"].item() + current_end - \
                kv_cache["global_end_index"].item() - num_evicted_tokens
            local_start_index = local_end_index - num_new_tokens
            # kv_cache["k"][:, local_start_index:local_end_index] = roped_key
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v
        else:
            # Assign new keys/values directly up to current_end
            local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
            local_start_index = local_end_index - num_new_tokens
            # kv_cache["k"][:, local_start_index:local_end_index] = roped_key
            kv_cache["k"][:, local_start_index:local_end_index] = k
            kv_cache["v"][:, local_start_index:local_end_index] = v
        grid_sizes_kv = copy.deepcopy(grid_sizes)
        grid_sizes_kv[:, 0] = (sink_tokens + (local_end_index - max(sink_tokens, local_end_index - self.max_attention_size + sink_tokens))) // frame_seqlen

        """
        # NOTE: Helpers: Construct [Sink|Recent|Current] K, w/ RoPE.
        """
        def _maybe_rope(tensor, gs, start_frame=0):
            """Apply causal_rope_apply, optionally dropping temporal RoPE."""
            return causal_rope_apply(
                tensor, gs, freqs, start_frame=start_frame,
                drop_temporal_rope=self.drop_rope,
                rope_alpha=self.rope_alpha if self.drop_rope else None).type_as(v)

        # Global current-block start frame. In absolute mode this is the true
        # position of the current block in the video; in window mode it is
        # ignored in favour of the window-local `q_start_frame` computed below.
        current_start_frame = current_start // frame_seqlen
        current_end_frame = current_end // frame_seqlen

        def _rope_k_cat(k_cat_, grid_sizes_kv_, sink_len_in_kcat):
            """Rope k_cat. 
            In window mode: [sink1, recent2, current3] -> [0,1,2,3,4,5], always a 6-frame window
            In absolute mode: [sink1, recent2, current3] -> [0, abs_end-5, abs_end-4, abs_end-3, abs_end-2, abs_end-1]
            """
            if self.rope_mode == "window":
                return _maybe_rope(k_cat_, grid_sizes_kv_, start_frame=0)
            sink_frames = sink_len_in_kcat // frame_seqlen
            tail_len = k_cat_.shape[1] - sink_len_in_kcat
            tail_frames = tail_len // frame_seqlen
            tail_global_start = current_end_frame - tail_frames
            sink_part = k_cat_[:, :sink_len_in_kcat]
            tail_part = k_cat_[:, sink_len_in_kcat:]
            gs_sink = grid_sizes_kv_.clone()
            gs_sink[:, 0] = sink_frames # [F, H, W], so [0] is frame dimension
            gs_tail = grid_sizes_kv_.clone()
            gs_tail[:, 0] = tail_frames
            parts = []
            if sink_frames > 0:
                parts.append(_maybe_rope(sink_part, gs_sink, start_frame=0))
            if tail_frames > 0:
                parts.append(_maybe_rope(tail_part, gs_tail, start_frame=tail_global_start))
            return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

        """
        # NOTE: Construct [Current] Q, w/o RoPE.
        """
        # Q only contains current block tokens
        q_start_frame_window = (sink_tokens + (local_end_index - max(sink_tokens, local_end_index - self.max_attention_size + sink_tokens)) - q.shape[1]) // frame_seqlen
        q_start_frame = current_start_frame if self.rope_mode == "absolute" else q_start_frame_window

        """
        # NOTE: Construct [Bank] K w/ per-slot RoPE, V w/o RoPE.
        # Indexed-copy bank: K/V come from each layer's prior kv_cache writes
        # (raw, no RoPE at capture). Apply per-slot real-source RoPE on K
        # here so the phase reflects each slot's source (t, h, w).
        # Bank K/V/pos are 3-tuple snapshot from precompute — required for
        # gradient-checkpoint recompute correctness (see MemoryBank.get_kv).
        """
        bank_k, bank_v, bank_pos_active = None, None, None
        if precomputed_bank_kv is not None:
            bank_k, bank_v, bank_pos_active = precomputed_bank_kv
        elif memory_bank is not None and layer_idx is not None:
            bank_k, bank_v, bank_pos_active = memory_bank.get_kv(layer_idx, batch_size=b)
        if bank_k is not None:
            assert bank_pos_active is not None and \
                bank_pos_active.shape[0] == bank_k.shape[1], (
                    f"bank_pos_active "
                    f"({None if bank_pos_active is None else bank_pos_active.shape[0]}) "
                    f"!= bank_k slots ({bank_k.shape[1]})"
                )
            ts = 0 if self.bank_temporal_rope_mode == "zero" else "per_slot"
            bank_k = bank_rope_apply_per_slot(
                bank_k, bank_pos_active, freqs, temporal_slot=ts
            ).type_as(v)

        """
        # NOTE: Construct [Sink|(Bank)|Recent|Current] Q w/ RoPE, K w/ RoPE, V w/o RoPE; 
                Conduct Attention: 
                    - Q: [Current] w/ RoPE
                    - K: [Sink|(Bank)|Recent|Current] w/ RoPE
                    - V: [Sink|(Bank)|Recent|Current] w/o RoPE
        """
        if self.random_sink_pick and (self.sink_size > 1) and (local_end_index - self.max_attention_size + sink_tokens > sink_tokens):
            # Opt-in legacy path (random_sink_pick=True): pick ONE random sink
            # frame out of `sink_size` candidates and use it as the sink. The
            # default path now routes sink_size>1 through the else-branch below,
            # which treats all `sink_size` frames as a static multi-frame sink
            # (matching inference, where the rolling cache pins this branch).
            #
            # NOTE: this legacy path has a known shape inconsistency
            # (grid_sizes_kv carries the else-branch frame count) and the
            # sink_skip_until_active correctness fix is NOT applied to it. It
            # is retained only for byte-identical reproducibility of any old
            # `sink_size>1` run that may have predated this gate.
            random_sink_id = random.randint(0, self.sink_size - 1)
            # concat [sink, recent+current]
            k_cat = torch.cat([
                kv_cache["k"][:, random_sink_id*frame_seqlen:(random_sink_id+1)*frame_seqlen],
                kv_cache["k"][:, max(sink_tokens, local_end_index - self.max_attention_size + sink_tokens):local_end_index],
            ], dim=1)
            v_cat = torch.cat([
                kv_cache["v"][:, random_sink_id*frame_seqlen:(random_sink_id+1)*frame_seqlen],
                kv_cache["v"][:, max(sink_tokens, local_end_index - self.max_attention_size + sink_tokens):local_end_index],
            ], dim=1)
            # apply RoPE on q and k_cat
            roped_q = _maybe_rope(q, grid_sizes, start_frame=q_start_frame)
            sink_len_premask = frame_seqlen  # one random sink frame
            roped_k = _rope_k_cat(k_cat, grid_sizes_kv, sink_len_in_kcat=sink_len_premask)
            roped_k, v_cat = self._apply_bank_forcing_dropout(
                roped_k, v_cat, sink_len=sink_len_premask, current_len=num_new_tokens)
            if bank_k is not None:
                # Insert bank KV (roped) between sink and recent
                sink_len = sink_len_premask
                roped_k = torch.cat([roped_k[:, :sink_len], bank_k, roped_k[:, sink_len:]], dim=1)
                v_cat = torch.cat([v_cat[:, :sink_len], bank_v, v_cat[:, sink_len:]], dim=1)
            x = self._attn(roped_q, roped_k, v_cat,
                           sink_len=sink_len_premask,
                           bank_len=bank_k.shape[1] if bank_k is not None else 0)
        else:
            # Pre-active sink detection. Drop the sink segment from K_cat
            # when sink_skip_until_active=True AND we are in a block where
            # the sink slot is not yet logically populated:
            #   - current_block_id < target_block_id: swap hasn't fired,
            #     sink slot still has natural-write content (e.g. f0).
            #   - current_block_id == target_block_id + 1: swap already
            #     fired post-loop on the previous block, but the chosen
            #     sink frame's natural KV is still in the recent segment
            #     (slot 2). Including sink would duplicate that frame at
            #     two RoPE positions in the same forward.
            # Block 0 (cache <6f) is excluded — its K_cat is naturally just
            # the 3 current frames at p0..p2, no separate sink section.
            should_drop_sink = False
            if (
                self.sink_skip_until_active
                and self.sink_frame_id > 0
                and sink_tokens > 0
                and local_end_index >= self.max_attention_size
            ):
                nfpb = grid_sizes[0, 0].item()
                target_block_id = self.sink_frame_id // nfpb
                current_block_id = current_start // (nfpb * frame_seqlen)
                if 1 <= current_block_id <= target_block_id + 1:
                    should_drop_sink = True
            sink_in_kcat = 0 if should_drop_sink else sink_tokens

            k_cat = torch.cat([
                kv_cache["k"][:, :sink_in_kcat],
                kv_cache["k"][:, max(sink_tokens, local_end_index - self.max_attention_size + sink_tokens):local_end_index],
            ], dim=1)
            v_cat = torch.cat([
                kv_cache["v"][:, :sink_in_kcat],
                kv_cache["v"][:, max(sink_tokens, local_end_index - self.max_attention_size + sink_tokens):local_end_index],
            ], dim=1)
            if should_drop_sink:
                gs_kv_eff = grid_sizes_kv.clone()
                gs_kv_eff[:, 0] = gs_kv_eff[:, 0] - 1
                # Window mode q_start_frame is K_cat_frames - Q_frames; if K_cat
                # loses 1 frame, Q's relative start shifts back by 1. Absolute
                # mode q_start = current_start_frame (true global) — invariant.
                q_start_eff = q_start_frame - 1 if self.rope_mode == "window" else q_start_frame
            else:
                gs_kv_eff = grid_sizes_kv
                q_start_eff = q_start_frame
            roped_q = _maybe_rope(q, grid_sizes, start_frame=q_start_eff) # NOTE: apply RoPE on Q
            roped_k = _rope_k_cat(k_cat, gs_kv_eff, sink_len_in_kcat=sink_in_kcat) # NOTE: apply RoPE on K
            # Dropout on Sink and Recent Segments or not
            roped_k, v_cat = self._apply_bank_forcing_dropout(roped_k, v_cat, sink_len=sink_in_kcat, current_len=num_new_tokens)
            if bank_k is not None:
                # Insert bank KV (roped) between sink and recent
                roped_k = torch.cat([roped_k[:, :sink_in_kcat], bank_k, roped_k[:, sink_in_kcat:]], dim=1)
                v_cat = torch.cat([v_cat[:, :sink_in_kcat], bank_v, v_cat[:, sink_in_kcat:]], dim=1)
            x = self._attn(roped_q, roped_k, v_cat,
                           sink_len=sink_in_kcat,
                           bank_len=bank_k.shape[1] if bank_k is not None else 0)
        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x

    def _apply_bank_forcing_dropout(self, roped_k, v_cat, sink_len, current_len):
        """Two independent segment-level Bernoullis, each treats its segment
        as one unit:
          - With prob `self.sink_dropout` → zero ALL sink K/V (whole segment).
          - With prob `self.recent_dropout` → zero ALL prior-recent K/V.
        One draw per sample per forward call, per segment (so within a sample
        the sink and recent draws are independent). Current-block positions
        (last `current_len` tokens) and bank K/V (inserted AFTER this call)
        are never touched.

        Active only when `self._bank_dropout_active=True` (trainer flips it
        around `generator_loss`; `self.training` cannot be used because the
        trainer calls `self.model.eval()` every step).

        Layout of the concat at this point (pre-bank-insertion):
            [sink (sink_len)] | [prior-recent] | [current (current_len)]
        """
        if not self._bank_dropout_active:
            return roped_k, v_cat
        if self.sink_dropout <= 0.0 and self.recent_dropout <= 0.0:
            return roped_k, v_cat
        total_len = roped_k.shape[1]
        b = roped_k.shape[0]
        prior_end = total_len - current_len
        prior_len = prior_end - sink_len

        if self.sink_dropout > 0.0 and sink_len > 0:
            keep = torch.empty(b, 1, 1, 1, device=roped_k.device, dtype=roped_k.dtype)
            keep.bernoulli_(1.0 - self.sink_dropout)
            roped_k = torch.cat([roped_k[:, :sink_len] * keep, roped_k[:, sink_len:]], dim=1)
            v_cat = torch.cat([v_cat[:, :sink_len] * keep, v_cat[:, sink_len:]], dim=1)
            # Counters: (1-keep) is 1 for dropped samples, 0 for kept. Stay on
            # device — trainer syncs once per step via collect_bank_dropout_stats.
            self._sink_drop_hits += (1.0 - keep).sum().to(self._sink_drop_hits.dtype)
            self._sink_drop_draws += float(b)

        if self.recent_dropout > 0.0 and prior_len > 0:
            keep = torch.empty(b, 1, 1, 1, device=roped_k.device, dtype=roped_k.dtype)
            keep.bernoulli_(1.0 - self.recent_dropout)
            roped_k = torch.cat([
                roped_k[:, :sink_len],
                roped_k[:, sink_len:prior_end] * keep,
                roped_k[:, prior_end:],
            ], dim=1)
            v_cat = torch.cat([
                v_cat[:, :sink_len],
                v_cat[:, sink_len:prior_end] * keep,
                v_cat[:, prior_end:],
            ], dim=1)
            self._recent_drop_hits += (1.0 - keep).sum().to(self._recent_drop_hits.dtype)
            self._recent_drop_draws += float(b)

        return roped_k, v_cat

    def _build_attn_bias(self, roped_k, sink_len, bank_len):
        """Return a pre-softmax additive bias over K positions, or None if no
        reweighting is active.

        K-dim layout of `roped_k`:
            [sink (sink_len)] | [bank (bank_len)] | [prior-recent] | [current]

        Bias = log(scale) at each affected K position; softmax then multiplies
        that position's un-normalized weight by `scale` before
        renormalization, i.e. "attention weight × scale" relative to the
        un-affected positions.
        """
        if self.sink_attn_scale == 1.0 and self.bank_attn_scale == 1.0:
            return None
        K = roped_k.shape[1]
        bias = torch.zeros(K, device=roped_k.device, dtype=torch.float32)
        if self.sink_attn_scale != 1.0 and sink_len > 0:
            bias[:sink_len] = math.log(self.sink_attn_scale)
        if self.bank_attn_scale != 1.0 and bank_len > 0:
            bias[sink_len:sink_len + bank_len] = math.log(self.bank_attn_scale)
        return bias  # [K]

    def _attn_with_bias(self, roped_q, roped_k, v_cat, bias):
        """SDPA path with additive per-K-position bias (sink/bank
        reinforcement). Only used when bias is not None; otherwise the
        flash-attention path is taken upstream."""
        # roped_q/k/v: [B, L, H, D] → SDPA wants [B, H, L, D]
        q = roped_q.transpose(1, 2)
        k = roped_k.transpose(1, 2)
        v = v_cat.transpose(1, 2)
        # attn_mask broadcast: [1, 1, 1, K] → [B, H, Q, K]
        attn_mask = bias.view(1, 1, 1, -1).to(q.dtype)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        return out.transpose(1, 2).contiguous()

    def _attn(self, roped_q, roped_k, v_cat, sink_len, bank_len):
        """Attention over [sink | bank | prior-recent | current]. Applies the
        sink/bank attention-weight reinforcement (sink_attn_scale /
        bank_attn_scale != 1.0) as an additive pre-softmax bias."""
        attn_bias = self._build_attn_bias(roped_k, sink_len, bank_len)
        if attn_bias is None:
            return attention(roped_q, roped_k, v_cat)
        return self._attn_with_bias(roped_q, roped_k, v_cat, attn_bias)


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 # custom
                 drop_rope=False,
                 rope_mode="window",
                 sink_dropout=0.0,
                 recent_dropout=0.0,
                 sink_frame_id=0,
                 bank_temporal_rope_mode="per_slot",
                 sink_skip_until_active=False,
                 random_sink_pick=False,
                 sink_attn_scale=1.0,
                 bank_attn_scale=1.0):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(
            dim, num_heads, local_attn_size, sink_size, qk_norm, eps,
            drop_rope=drop_rope,
            rope_mode=rope_mode,
            sink_dropout=sink_dropout,
            recent_dropout=recent_dropout,
            sink_frame_id=sink_frame_id,
            bank_temporal_rope_mode=bank_temporal_rope_mode,
            sink_skip_until_active=sink_skip_until_active,
            random_sink_pick=random_sink_pick,
            sink_attn_scale=sink_attn_scale,
            bank_attn_scale=bank_attn_scale,
        )
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        block_mask,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        cache_start=None,
        # custom
        memory_bank=None,
        layer_idx=None,
        precomputed_bank_kv=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        y = self.self_attn(
            (self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]).flatten(1, 2),
            seq_lens, grid_sizes,
            freqs, block_mask, kv_cache, current_start, cache_start,
            memory_bank=memory_bank, layer_idx=layer_idx,
            precomputed_bank_kv=precomputed_bank_kv)

        x = x + (y.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * e[2]).flatten(1, 2)

        def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None):
            x = x + self.cross_attn(self.norm3(x), context,
                                    context_lens, crossattn_cache=crossattn_cache)
            y = self.ffn(
                (self.norm2(x).unflatten(dim=1, sizes=(num_frames,
                 frame_seqlen)) * (1 + e[4]) + e[3]).flatten(1, 2)
            )
            x = x + (y.unflatten(dim=1, sizes=(num_frames,
                     frame_seqlen)) * e[5]).flatten(1, 2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache)
        return x


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, F, 1, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        x = (self.head(self.norm(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * (1 + e[1]) + e[0]))
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 # custom
                 drop_rope=False,
                 rope_mode="window",
                 sink_dropout=0.0,
                 recent_dropout=0.0,
                 sink_frame_id=0,
                 bank_temporal_rope_mode="per_slot",
                 sink_skip_until_active=False,
                 random_sink_pick=False,
                 sink_attn_scale=1.0,
                 bank_attn_scale=1.0):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
            drop_rope (`bool`, *optional*, defaults to False):
                Drop rotary position embeddings (DRoPE) for context length generalization
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps,
                                    drop_rope=drop_rope,
                                    rope_mode=rope_mode,
                                    sink_dropout=sink_dropout,
                                    recent_dropout=recent_dropout,
                                    sink_frame_id=sink_frame_id,
                                    bank_temporal_rope_mode=bank_temporal_rope_mode,
                                    sink_skip_until_active=sink_skip_until_active,
                                    random_sink_pick=random_sink_pick,
                                    sink_attn_scale=sink_attn_scale,
                                    bank_attn_scale=bank_attn_scale)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False

        self.block_mask = None

        self.num_frame_per_block = 1
        self.independent_first_frame = False

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=0,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for tmp in frame_indices:
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | (q_idx == kv_idx)
            # return ((kv_idx < total_length) & (q_idx < total_length))  | (q_idx == kv_idx) # bidirectional mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        import torch.distributed as dist
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)


        return block_mask

    @staticmethod
    def _prepare_teacher_forcing_mask(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [1 latent frame] ... [1 latent frame]
        We use flexattention to construct the attention mask
        """

        total_length = num_frames * frame_seqlen * 2

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        clean_ends = num_frames * frame_seqlen
        # for clean context frames, we can construct their flex attention mask based on a [start, end] interval
        context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        # for noisy frames, we need two intervals to construct the flex attention mask [context_start, context_end] [noisy_start, noisy_end]
        noise_context_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_context_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_starts = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)
        noise_noise_ends = torch.zeros(total_length + padded_length, device=device, dtype=torch.long)

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        attention_block_size = frame_seqlen * num_frame_per_block
        frame_indices = torch.arange(
            start=0,
            end=num_frames * frame_seqlen,
            step=attention_block_size,
            device=device, dtype=torch.long
        )

        # attention for clean context frames
        for start in frame_indices:
            context_ends[start:start + attention_block_size] = start + attention_block_size

        noisy_image_start_list = torch.arange(
            num_frames * frame_seqlen, total_length,
            step=attention_block_size,
            device=device, dtype=torch.long
        )
        noisy_image_end_list = noisy_image_start_list + attention_block_size

        # attention for noisy frames
        for block_index, (start, end) in enumerate(zip(noisy_image_start_list, noisy_image_end_list)):
            # attend to noisy tokens within the same block
            noise_noise_starts[start:end] = start
            noise_noise_ends[start:end] = end
            # attend to context tokens in previous blocks
            # noise_context_starts[start:end] = 0
            noise_context_ends[start:end] = block_index * attention_block_size

        def attention_mask(b, h, q_idx, kv_idx):
            # first design the mask for clean frames
            clean_mask = (q_idx < clean_ends) & (kv_idx < context_ends[q_idx])
            # then design the mask for noisy frames
            # noisy frames will attend to all clean preceeding clean frames + itself
            C1 = (kv_idx < noise_noise_ends[q_idx]) & (kv_idx >= noise_noise_starts[q_idx])
            C2 = (kv_idx < noise_context_ends[q_idx]) & (kv_idx >= noise_context_starts[q_idx])
            noise_mask = (q_idx >= clean_ends) & (C1 | C2)

            eye_mask = q_idx == kv_idx
            return eye_mask | clean_mask | noise_mask

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)


        return block_mask

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_i2v(
        device: torch.device | str, num_frames: int = 21,
        frame_seqlen: int = 1560, num_frame_per_block=4, local_attn_size=-1
    ) -> BlockMask:
        """
        we will divide the token sequence into the following format
        [1 latent frame] [N latent frame] ... [N latent frame]
        The first frame is separated out to support I2V generation
        We use flexattention to construct the attention mask
        """
        total_length = num_frames * frame_seqlen

        # we do right padding to get to a multiple of 128
        padded_length = math.ceil(total_length / 128) * 128 - total_length

        ends = torch.zeros(total_length + padded_length,
                           device=device, dtype=torch.long)

        # special handling for the first frame
        ends[:frame_seqlen] = frame_seqlen

        # Block-wise causal mask will attend to all elements that are before the end of the current chunk
        frame_indices = torch.arange(
            start=frame_seqlen,
            end=total_length,
            step=frame_seqlen * num_frame_per_block,
            device=device
        )

        for idx, tmp in enumerate(frame_indices):
            ends[tmp:tmp + frame_seqlen * num_frame_per_block] = tmp + \
                frame_seqlen * num_frame_per_block

        def attention_mask(b, h, q_idx, kv_idx):
            if local_attn_size == -1:
                return (kv_idx < ends[q_idx]) | (q_idx == kv_idx)
            else:
                return ((kv_idx < ends[q_idx]) & (kv_idx >= (ends[q_idx] - local_attn_size * frame_seqlen))) | \
                    (q_idx == kv_idx)

        block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=total_length + padded_length,
                                       KV_LEN=total_length + padded_length, _compile=False, device=device)

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f" cache a block wise causal mask with block size of {num_frame_per_block} frames")
            print(block_mask)


        return block_mask

    def _forward_inference(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        kv_cache: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0,
        memory_bank=None,
        update_memory_bank: bool = False
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # Capture the raw clean latent BEFORE patch_embedding mutates `x`.
        # Used downstream only by the optical_flow bank mode (VAE decode +
        # RAFT-small novelty scoring). For T2V (y is None) this is the
        # pre-conditioning latent; for I2V it includes the y concat — flow
        # is computed on the concatenated tensor in that case, which the
        # current codebase doesn't exercise (training is T2V).
        _pick_mode = (
            getattr(memory_bank, "index_pick_mode", None)
            if memory_bank is not None else None
        )
        # Pixel-space pickers (optical_flow / dino_gallery) need the block's
        # clean RGB decoded before the block loop.
        _pixel_picker_active = (
            memory_bank is not None
            and update_memory_bank
            and _pick_mode in ("optical_flow", "dino_gallery", "dino_feat_kmeans")
        )
        if _pixel_picker_active:
            # x at this point is a tensor [B, C, F, H, W] (from wan_wrapper
            # permute) or a list of [C, F, H, W]. Stack to [B, F, C, H, W]
            # for VAE decode_to_pixel.
            if isinstance(x, list):
                _raw_latent_block = torch.stack(
                    [u.detach().permute(1, 0, 2, 3) for u in x], dim=0
                )
            else:
                _raw_latent_block = x.detach().permute(0, 2, 1, 3, 4)
            # dino pickers decode at their own (h*14, w*14); optical_flow uses
            # its configured flow resolution (target_hw=None → self._flow_hw).
            _decode_hw = (
                memory_bank._dino_hw
                if _pick_mode in ("dino_gallery", "dino_feat_kmeans")
                else None
            )
            with timers.section("bank_decode"):
                _block_rgb_lowres = memory_bank.decode_for_flow(
                    _raw_latent_block, target_hw=_decode_hw)
        else:
            _block_rgb_lowres = None

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        # Snapshot patch-embedding output (pre-block-loop) — used as the
        # KMeans clustering content for the indexed-copy memory bank.
        # Layer-L K/V is pulled from each layer's kv_cache directly, so the
        # snapshot's only role is choosing *which* source token represents
        # each cluster.
        x_layer0 = x.detach() if memory_bank is not None else None

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask
        )

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        # Pre-compute memory bank K/V for all layers BEFORE the checkpointed
        # loop. Avoids the bank's mutable state being re-evaluated inside
        # checkpoint recomputation. For indexed-copy bank, get_kv is a pure
        # slice into pre-stored per-layer K/V — zero compute.
        precomputed_bank_kv = {}
        if memory_bank is not None:
            for layer_i in range(len(self.blocks)):
                precomputed_bank_kv[layer_i] = memory_bank.get_kv(
                    layer_i, batch_size=x.shape[0])

        for block_index, block in enumerate(self.blocks):
            bank_k, bank_v, bank_pos_active = precomputed_bank_kv.get(
                block_index, (None, None, None))

            if torch.is_grad_enabled() and self.gradient_checkpointing:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start,
                        "precomputed_bank_kv": (bank_k, bank_v, bank_pos_active),
                        "layer_idx": block_index,
                        "memory_bank": memory_bank,
                    }
                )
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                kwargs.update(
                    {
                        "kv_cache": kv_cache[block_index],
                        "crossattn_cache": crossattn_cache[block_index],
                        "current_start": current_start,
                        "cache_start": cache_start,
                        "precomputed_bank_kv": (bank_k, bank_v, bank_pos_active),
                        "layer_idx": block_index,
                        "memory_bank": memory_bank,
                    }
                )
                x = block(x, **kwargs)

        # ── Indexed-copy bank: capture per-layer K/V for the just-finished
        # block, BEFORE the sink-content swap so frame-0's true content is
        # preserved in history regardless of sink_frame_id. Cloned (not
        # viewed) because the next block's sliding-window shift mutates
        # the source region in-place.
        attn0 = self.blocks[0].self_attn
        if memory_bank is not None and update_memory_bank:
            num_frames_in_block = grid_sizes[0, 0].item()
            spatial_h = grid_sizes[0, 1].item()
            spatial_w = grid_sizes[0, 2].item()
            frame_seqlen = spatial_h * spatial_w
            block_token_count = num_frames_in_block * frame_seqlen
            current_block_id = current_start // block_token_count
            with timers.section("bank_record_kv"):
                for layer_i in range(len(self.blocks)):
                    cache = kv_cache[layer_i]
                    le = cache["local_end_index"].item()
                    k_slice = cache["k"][:, le - block_token_count:le].detach().clone()
                    v_slice = cache["v"][:, le - block_token_count:le].detach().clone()
                    memory_bank.record_block_kv(layer_i, current_block_id, k_slice, v_slice)


        # Sink-content swap (sink_frame_id > 0). Runs once per
        # _forward_inference call of the *target block* (the block whose
        # generated frames include sink_frame_id), AFTER all 30 layers
        # have computed attention with the un-corrupted cache. The swap
        # uses absolute kv_cache indexing (frame f at f*fseq), which is
        # only valid before any sliding-window shift has evicted frame 0.
        # Constraint: sink_frame_id + sink_size <= local_attn_size, so
        # frame sink_frame_id is still in cache at block-target end (no
        # shift has happened yet during target block's processing).
        # Earlier blocks (current_start < target_block_start) leave the
        # sink slot at frame 0's natural content; only blocks AFTER the
        # swap see the chosen sink frame. All 30 layers share the same
        # sink_frame_id / sink_size, read from blocks[0].self_attn.
        if attn0.sink_frame_id > 0 and attn0.sink_size > 0:
            fseq = math.prod(grid_sizes[0][1:]).item()
            num_frames_in_block = grid_sizes[0, 0].item()
            target_block_id = attn0.sink_frame_id // num_frames_in_block
            target_block_start = target_block_id * num_frames_in_block * fseq
            if current_start == target_block_start:
                assert attn0.sink_frame_id + attn0.sink_size <= attn0.local_attn_size, (
                    f"sink_frame_id+sink_size ({attn0.sink_frame_id}+{attn0.sink_size}) "
                    f"must fit within local_attn_size ({attn0.local_attn_size}) so the "
                    f"target frame is still in cache when the swap fires."
                )
                sink_tokens = attn0.sink_size * fseq
                src_lo = attn0.sink_frame_id * fseq
                src_hi = src_lo + sink_tokens
                for layer_i in range(len(self.blocks)):
                    cache = kv_cache[layer_i]
                    cache["k"][:, :sink_tokens] = cache["k"][:, src_lo:src_hi].clone()
                    cache["v"][:, :sink_tokens] = cache["v"][:, src_lo:src_hi].clone()

        # Update memory bank: append layer-0 patch-embed tokens + per-token
        # (t, h, w) source positions to the KMeans buffer, then run KMeans +
        # exclusion-zone filter + indexed-copy slot resolution.
        if memory_bank is not None and update_memory_bank:
            x_source = x_layer0 if x_layer0 is not None else x.detach()
            start_frame = current_start // frame_seqlen
            tokens_per_frame = frame_seqlen
            spatial_pos = torch.stack(torch.meshgrid(
                torch.arange(spatial_h, device=x_source.device),
                torch.arange(spatial_w, device=x_source.device),
                indexing="ij",
            ), dim=-1).view(-1, 2).long()

            # Pixel-space novelty (optical_flow / dino_gallery): append B*F
            # entries to the picker's novelty buffer in (b, f) order matching
            # the upcoming update() loop. _block_rgb_lowres was decoded at the
            # top of _forward_inference (before patch_embedding) so it's the
            # clean x_0's RGB at the picker's input resolution.
            if _block_rgb_lowres is not None:
                with timers.section("bank_novelty"):
                    if _pick_mode == "dino_gallery":
                        memory_bank.compute_block_dino_novelty(
                            _block_rgb_lowres, spatial_h, spatial_w,
                        )
                    elif _pick_mode == "dino_feat_kmeans":
                        memory_bank.compute_block_dino_features(
                            _block_rgb_lowres, spatial_h, spatial_w,
                        )
                    else:
                        memory_bank.compute_block_novelty(
                            _block_rgb_lowres, spatial_h, spatial_w,
                        )

            for b_idx in range(x.shape[0]):
                for f_idx in range(num_frames_in_block):
                    start = f_idx * tokens_per_frame
                    end = start + tokens_per_frame
                    t_idx = start_frame + f_idx
                    positions = torch.cat([
                        torch.full((tokens_per_frame, 1), t_idx,
                                   dtype=torch.long, device=x_source.device),
                        spatial_pos,
                    ], dim=-1)  # [N, 3]
                    memory_bank.update(x_source[b_idx, start:end], positions=positions)

            with timers.section("bank_notify"):
                memory_bank.notify_block_end(
                    current_block_id=current_block_id,
                    sink_size=attn0.sink_size,
                    num_frame_per_block=num_frames_in_block,
                    local_attn_size=attn0.local_attn_size,
                    grid_h=spatial_h,
                    grid_w=spatial_w,
                )

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def _forward_train(
        self,
        x,
        t,
        context,
        seq_len,
        clean_x=None,
        aug_t=None,
        clip_fea=None,
        y=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # Construct blockwise causal attn mask
        if self.block_mask is None:
            if clean_x is not None:
                if self.independent_first_frame:
                    raise NotImplementedError()
                else:
                    self.block_mask = self._prepare_teacher_forcing_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block
                    )
            else:
                if self.independent_first_frame:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask_i2v(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )
                else:
                    self.block_mask = self._prepare_blockwise_causal_attn_mask(
                        device, num_frames=x.shape[2],
                        frame_seqlen=x.shape[-2] * x.shape[-1] // (self.patch_size[1] * self.patch_size[2]),
                        num_frame_per_block=self.num_frame_per_block,
                        local_attn_size=self.local_attn_size
                    )

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]

        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_lens[0] - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(
            1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        if clean_x is not None:
            clean_x = [self.patch_embedding(u.unsqueeze(0)) for u in clean_x]
            clean_x = [u.flatten(2).transpose(1, 2) for u in clean_x]

            seq_lens_clean = torch.tensor([u.size(1) for u in clean_x], dtype=torch.long)
            assert seq_lens_clean.max() <= seq_len
            clean_x = torch.cat([
                torch.cat([u, u.new_zeros(1, seq_lens_clean[0] - u.size(1), u.size(2))], dim=1) for u in clean_x
            ])

            x = torch.cat([clean_x, x], dim=1)
            if aug_t is None:
                aug_t = torch.zeros_like(t)
            e_clean = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, aug_t.flatten()).type_as(x))
            e0_clean = self.time_projection(e_clean).unflatten(
                1, (6, self.dim)).unflatten(dim=0, sizes=t.shape)
            e0 = torch.cat([e0_clean, e0], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            block_mask=self.block_mask)

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

        if clean_x is not None:
            x = x[:, x.shape[1] // 2:]

        # head
        x = self.head(x, e.unflatten(dim=0, sizes=t.shape).unsqueeze(2))

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def forward(
        self,
        *args,
        **kwargs
    ):
        if kwargs.get('kv_cache', None) is not None:
            # Filter out keys not accepted by _forward_inference
            inference_keys = {
                'x', 't', 'context', 'seq_len', 'clip_fea', 'y',
                'kv_cache', 'crossattn_cache', 'current_start', 'cache_start',
                'memory_bank', 'update_memory_bank'
            }
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in inference_keys}
            return self._forward_inference(*args, **filtered_kwargs)
        else:
            # Filter out memory_bank kwargs for training path
            train_keys = {
                'x', 't', 'context', 'seq_len', 'clean_x', 'aug_t',
                'clip_fea', 'y'
            }
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in train_keys}
            return self._forward_train(*args, **filtered_kwargs)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)


def set_bank_dropout_active(model, active):
    """Flip `_bank_dropout_active` on every `CausalWanSelfAttention` under `model`.
    Called by the trainer with `active=True` only around the `generator_loss`
    call inside the `train_generator=True` branch (wrapped in try/finally so it
    flips back before critic training / inference / `_log_inference_video`).

    `self.training` cannot be used as the gate because the trainer invokes
    `self.model.eval()` every step (Self-Forcing convention to suppress other
    randomness), which recursively sets every attention module's
    `training=False`. An explicit flag avoids that collision.
    """
    for m in model.modules():
        if isinstance(m, CausalWanSelfAttention):
            m._bank_dropout_active = bool(active)


def reset_bank_dropout_stats(model):
    """Zero the sink/recent drop counters on every CausalWanSelfAttention.
    Call once at the start of a training step (before the generator forward)."""
    for m in model.modules():
        if isinstance(m, CausalWanSelfAttention):
            m._sink_drop_hits.zero_()
            m._sink_drop_draws.zero_()
            m._recent_drop_hits.zero_()
            m._recent_drop_draws.zero_()


def collect_bank_dropout_stats(model):
    """Sum the sink/recent drop counters across all CausalWanSelfAttention
    modules. Returns a dict with raw hit/draw counts and computed rates.
    Rates are None when no draws happened (so the logger can skip them).
    This triggers one CPU/GPU sync per counter — call at most once per step."""
    sh = sd = rh = rd = 0.0
    for m in model.modules():
        if isinstance(m, CausalWanSelfAttention):
            sh += m._sink_drop_hits.item()
            sd += m._sink_drop_draws.item()
            rh += m._recent_drop_hits.item()
            rd += m._recent_drop_draws.item()
    return {
        "sink_drop_hits": sh,
        "sink_drop_draws": sd,
        "sink_drop_rate": (sh / sd) if sd > 0 else None,
        "recent_drop_hits": rh,
        "recent_drop_draws": rd,
        "recent_drop_rate": (rh / rd) if rd > 0 else None,
    }
