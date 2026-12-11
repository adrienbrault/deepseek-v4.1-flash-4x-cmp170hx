# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 packed prefill candidate scoring, using the daily's BF16 score tile."""

import torch

from vllm.triton_utils import tl, triton

HEADS, DIM = 32, 128
CANDIDATES, SUB, TILE = 2048, 8, 128
MIN_DEPTH, MAX_WIDTH = 128 * 1024, 512 * 1024
PHASES = TILE // SUB
# One low bit distinguishes an over-width candidate (last column only).
PHASE_STRIDE = 2 * (MAX_WIDTH // SUB)
GRID_TILES = CANDIDATES // PHASES


def eligible(q, candidates, block_size, width, max_depth, topk):
    """Match the pinned FP8 reader layout and a depth that can benefit."""
    return (
        candidates is not None
        and candidates.shape == (q.shape[0], CANDIDATES)
        and candidates.dtype == torch.int32
        and block_size == SUB
        and q.shape[1:] == (HEADS, DIM)
        and q.dtype == torch.float8_e4m3fn
        and MIN_DEPTH <= max_depth <= width <= MAX_WIDTH
        and topk == 512
    )


# Phase sorting, histogram and deduplication follow the sibling decode reader.
@triton.jit(do_not_specialize=["width"])
def _pack_candidates(
    candidates, ks, ke, plan, limits,
    stride_c_row, stride_c_col, stride_ks, stride_ke, width,
    K: tl.constexpr, SUB: tl.constexpr, PHASES: tl.constexpr,
    PHASE_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(ks + row * stride_ks)
    end = tl.minimum(tl.load(ke + row * stride_ke), width)
    slots = tl.arange(0, K)
    block = tl.load(candidates + row * stride_c_row + slots * stride_c_col)

    # Clamp positive out-of-range candidates before multiplying them. As in
    # apply_candidate_mask, the clamp admits just width - 1, if it is causal.
    last = tl.maximum(width - 1 - start, 0) // SUB
    edge = block > last
    block = tl.minimum(block, last)
    valid = (start < end) & (block >= 0)
    valid &= tl.where(edge, width == end, start + block * SUB < end)
    phase = tl.where(valid, block % PHASES, PHASES)
    key = tl.where(valid, phase * PHASE_STRIDE + 2 * block + edge,
                   PHASES * PHASE_STRIDE)
    tl.store(plan + row * K + slots, tl.sort(key, descending=False))

    counts = tl.histogram(phase, 2 * PHASES)
    ends = tl.cumsum(counts)
    phases = tl.arange(0, 2 * PHASES)
    tl.store(limits + row * (PHASES + 1) + phases + 1, ends, phases < PHASES)
    tl.store(limits + row * (PHASES + 1), 0)


@triton.jit(do_not_specialize=["width"])
def _score_packed(
    q_ptr, k_ptr, scales_ptr, weights_ptr, ks, ke, logits, plan, limits,
    stride_q_m, stride_q_h, stride_q_d, stride_k_n, stride_k_d,
    stride_w_m, stride_w_h, stride_ks, stride_ke, width,
    K: tl.constexpr, SUB: tl.constexpr, PHASES: tl.constexpr,
    PHASE_STRIDE: tl.constexpr, GRID_TILES: tl.constexpr,
    TILE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
):
    row = tl.program_id(0)
    first_job = tl.program_id(1)
    phases = tl.arange(0, PHASES)
    row_limits = limits + row * (PHASES + 1)
    jobs = tl.max(tl.load(row_limits + phases + 1) - tl.load(row_limits + phases), 0)
    if first_job >= jobs:
        return

    start = tl.load(ks + row * stride_ks)
    end = tl.minimum(tl.load(ke + row * stride_ke), width)
    lanes = tl.arange(0, TILE)
    # A packed request can begin at any column. Rotate the mapping from the
    # logical block phase to the MMA lane, including blocks that cross tiles.
    relative_lanes = (lanes + TILE - start % TILE) % TILE
    phase_limits = row_limits + relative_lanes // SUB
    begin = tl.load(phase_limits)
    stop = tl.load(phase_limits + 1)
    heads = tl.arange(0, HEADS)
    dims = tl.arange(0, DIM)
    q = tl.load(q_ptr + row * stride_q_m + heads[:, None] * stride_q_h
                + dims[None, :] * stride_q_d)
    weights = tl.load(weights_ptr + row * stride_w_m + heads * stride_w_h)

    # A phase can hold more than GRID_TILES keys. Striding covers even the
    # all-in-one-phase case without an overflowing plan or extra allocation.
    keys = plan + row * K
    for job in range(first_job, jobs, GRID_TILES):
        index = begin + job
        key = tl.load(keys + index, index < stop, other=0)
        prev = tl.load(keys + index - 1, (job > 0) & (index < stop), other=-2)
        block = (key % PHASE_STRIDE) // 2
        col = start + block * SUB + relative_lanes % SUB
        keep = (index < stop) & ((job == 0) | (key // 2 != prev // 2))
        keep &= (col < end) & (((key & 1) == 0) | (col == width - 1))
        k = tl.load(k_ptr + col[:, None] * stride_k_n + dims[None, :] * stride_k_d,
                    mask=keep[:, None], other=0.0)
        scales = tl.load(scales_ptr + col, mask=keep, other=0.0)

        # Match _fp8_mqa_logits_kernel's BF16 dot and FP32 epilogue.
        s = tl.dot(q, tl.trans(k)) * scales[None, :]
        s = tl.where(s > 0, s, 0.0) * weights[:, None]
        out = tl.sum(s, axis=0)
        tl.store(logits + row.to(tl.int64) * width + col, out, mask=keep)


def prefill_sparse_mqa_logits(q, kv, weights, ks, ke, candidates):
    """Write FP32 scores to the incumbent's dense column positions."""
    k_fp8, scales = kv
    # The daily casts with torch; the decode reader's LUT changes NaN inputs.
    q_bf16 = q.to(torch.bfloat16)
    k_bf16 = k_fp8.to(torch.bfloat16)
    scales = scales.reshape(-1)
    rows, width = q.shape[0], k_bf16.shape[0]
    plan = torch.empty((rows, CANDIDATES), dtype=torch.int32, device=q.device)
    limits = torch.empty((rows, PHASES + 1), dtype=torch.int32, device=q.device)
    logits = torch.full((rows, width), float("-inf"), dtype=torch.float32, device=q.device)
    _pack_candidates[(rows,)](
        candidates, ks, ke, plan, limits, *candidates.stride(), ks.stride(0),
        ke.stride(0), width, K=CANDIDATES, SUB=SUB, PHASES=PHASES,
        PHASE_STRIDE=PHASE_STRIDE, num_warps=16,
    )
    _score_packed[(rows, GRID_TILES)](
        q_bf16, k_bf16, scales, weights, ks, ke, logits, plan, limits,
        *q_bf16.stride(), *k_bf16.stride(), *weights.stride(), ks.stride(0),
        ke.stride(0), width, K=CANDIDATES, SUB=SUB, PHASES=PHASES,
        PHASE_STRIDE=PHASE_STRIDE, GRID_TILES=GRID_TILES, TILE=TILE,
        HEADS=HEADS, DIM=DIM, num_warps=4, num_stages=1,
    )
    return logits
