"""Replay check: candidate_store="gpu" admits the same bank as the release "host" store.

Run from the repo root on a GPU: ``python tests/test_bank_candidate_store.py``.

Both banks get identical per-block inputs (novelty scores, per-layer K/V, positions) through
the same calls the model makes. With continuous scores (no ties) the two must hold the same set
of (t, h, w) positions with the same per-layer K/V after every block; only slot order may differ
(the gpu store is compact, in (t, h, w) order). A second case checks the gpu store's tie rule
(earliest token wins) and that pruning bounds its pool.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wan.modules.memory_bank import MemoryBank  # noqa: E402

L, H, D, DIM = 3, 2, 8, 16
GH, GW, NFPB, SINK, LOCAL = 6, 8, 3, 1, 6
FSEQ = GH * GW


def make(store, capacity):
    bank = MemoryBank(capacity=capacity, dim=DIM, num_heads=H, head_dim=D, num_layers=L,
                      index_pick_mode="optical_flow", candidate_store=store, bank_history_device="cpu")
    bank.reset(torch.device("cuda"), torch.bfloat16)
    return bank


def feed_block(bank, block_id, scores, k, v):
    """One block as causal_model drives it: novelty per frame, K/V per layer, update, notify."""
    for f in range(NFPB):
        bank._novelty_buffer.append(scores[f].clone())
    for layer in range(L):
        bank.record_block_kv(layer, block_id, k[layer].clone(), v[layer].clone())
    hw = torch.stack(torch.meshgrid(torch.arange(GH), torch.arange(GW), indexing="ij"), -1).view(-1, 2)
    for f in range(NFPB):
        pos = torch.cat([torch.full((FSEQ, 1), block_id * NFPB + f), hw], 1).cuda()
        bank.update(torch.zeros(FSEQ, DIM, device="cuda", dtype=torch.bfloat16), pos)
    bank.notify_block_end(block_id, SINK, NFPB, LOCAL, GH, GW)


def bank_state(bank):
    """{(t, h, w): per-layer K/V of that token} for the active slots."""
    active = (bank.bank_usage > 0).nonzero(as_tuple=True)[0]
    out = {}
    for s in active.tolist():
        key = tuple(bank.bank_pos[s].tolist())
        out[key] = (bank.bank_k[:, 0, s].float().cpu(), bank.bank_v[:, 0, s].float().cpu())
    return out


def test_same_bank_as_host(blocks=40, capacity=50):
    g = torch.Generator().manual_seed(0)
    host, gpu = make("host", capacity), make("gpu", capacity)
    for b in range(blocks):
        scores = torch.rand(NFPB, FSEQ, generator=g)
        scores[torch.rand(NFPB, FSEQ, generator=g) < 0.6] = 0  # most tokens are not novel
        if b == 0:
            scores[0] = 0  # frame 0 is the reference
        k = torch.randn(L, 1, NFPB * FSEQ, H, D, generator=g).to("cuda", torch.bfloat16)
        v = torch.randn(L, 1, NFPB * FSEQ, H, D, generator=g).to("cuda", torch.bfloat16)
        feed_block(host, b, scores, k, v)
        feed_block(gpu, b, scores, k, v)
        sh, sg = bank_state(host), bank_state(gpu)
        assert sh.keys() == sg.keys(), f"block {b}: banks differ by {len(set(sh) ^ set(sg))} positions"
        for key in sh:
            assert torch.equal(sh[key][0], sg[key][0]) and torch.equal(sh[key][1], sg[key][1]), f"block {b}: K/V of {key}"
        assert gpu.num_active == len(sg)
        # get_kv: compact slice, same K/V set as the host's masked gather
        kh, _, ph = host.get_kv(1)
        kg, _, pg = gpu.get_kv(1)
        if kh is None:
            assert kg is None
        else:
            assert sorted(map(tuple, ph.tolist())) == list(map(tuple, pg.tolist())) and kg.shape == kh.shape
        pool = gpu._pool["pos"].shape[0] if gpu._pool is not None else 0
        assert pool <= capacity + (LOCAL - SINK) * FSEQ, f"block {b}: pool {pool} not bounded"
    print(f"same bank as host over {blocks} blocks (final {len(sg)} slots, gpu pool {pool} tokens)")


def test_ties_earliest_first(capacity=10):
    gpu = make("gpu", capacity)
    for b in range(6):
        scores = torch.zeros(NFPB, FSEQ)
        scores[:, :5] = 1.0  # 5 tied tokens per frame, every frame
        k = torch.zeros(L, 1, NFPB * FSEQ, H, D, device="cuda", dtype=torch.bfloat16)
        feed_block(gpu, b, scores, k, k)
    picked = sorted(bank_state(gpu))
    # eligible frames start at 1; earliest tokens win ties: frames 1 and 2, w = 0..4
    assert picked == [(t, 0, w) for t in (1, 2) for w in range(5)], picked
    print("ties go to the earliest tokens:", picked[:3], "...")


if __name__ == "__main__":
    test_same_bank_as_host()
    test_ties_earliest_first()
    print("ok")
