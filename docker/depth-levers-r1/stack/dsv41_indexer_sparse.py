# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 candidate reader. The score block follows mqa_logits_triton.py."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.mqa_logits_triton import (
    _decode_e4m3fn_bf16_lut,
    _get_e4m3fn_bf16_lut,
)

CANDIDATES = 2048
SUBPAGE = 8
PAGE = 128
PHASES = PAGE // SUBPAGE
GRID_TILES = CANDIDATES // PHASES


@triton.jit
def _pack_candidates(
    candidates, lengths, plan, limits,
    stride_c_row, stride_c_col,
    width, table_cols,
    K: tl.constexpr, PAGE: tl.constexpr, SUB: tl.constexpr,
    PHASES: tl.constexpr, PHASE_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    visible = tl.minimum(tl.minimum(tl.load(lengths + row), width), table_cols * PAGE)
    slots = tl.arange(0, K)
    block = tl.load(candidates + row * stride_c_row + slots * stride_c_col)

    # The incumbent mask clamps an over-width candidate to the final column
    # only. A regular candidate for that same block takes precedence.
    last = (width - 1) // SUB
    edge = block > last
    block = tl.minimum(block, last)
    valid = (block >= 0) & tl.where(edge, width <= visible, block * SUB < visible)
    phase = tl.where(valid, block % PHASES, PHASES)
    key = tl.where(valid, phase * PHASE_STRIDE + 2 * block + edge, PHASES * PHASE_STRIDE)
    ordered = tl.sort(key, descending=False)
    tl.store(plan + row * K + slots, ordered)

    # Phase p owns [limits[p], limits[p+1]). Invalid entries form bin PHASES.
    counts = tl.histogram(phase, 2 * PHASES)
    ends = tl.cumsum(counts)
    phases = tl.arange(0, 2 * PHASES)
    tl.store(limits + row * (PHASES + 1) + phases + 1, ends, phases < PHASES)
    tl.store(limits + row * (PHASES + 1), 0)


@triton.jit
def _reduce_scores(q, k, scales, weights):
    s = tl.dot(q, tl.trans(k)) * scales[None, :]
    s = tl.where(s > 0, s, 0.0) * weights[:, None]
    return tl.sum(s, axis=0)


@triton.jit
def _score_packed(
    q_ptr, kv_fp8_ptr, kv_scale_ptr, weights_ptr, fp8_lut_ptr,
    context_lens_ptr, block_tables_ptr, logits_ptr, plan, limits,
    stride_q_b, stride_q_h, stride_q_d,
    stride_kvf_block, stride_kvf_s, stride_kvf_d,
    stride_kvs_block, stride_kvs_s, stride_w_t, stride_w_h,
    stride_bt_b, stride_bt_k, stride_l_t,
    width,
    K: tl.constexpr, PAGE: tl.constexpr, SUB: tl.constexpr,
    PHASES: tl.constexpr, PHASE_STRIDE: tl.constexpr, GRID_TILES: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    first_job = tl.program_id(1)
    phases = tl.arange(0, PHASES)
    begin = tl.load(limits + row * (PHASES + 1) + phases)
    end = tl.load(limits + row * (PHASES + 1) + phases + 1)
    jobs = tl.max(end - begin, 0)
    if first_job >= jobs:
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, PAGE)
    phase = offs_n // SUB
    phase_limits = limits + row * (PHASES + 1) + phase
    starts = tl.load(phase_limits)
    stops = tl.load(phase_limits + 1)

    q_base = q_ptr + row * stride_q_b
    q_byte = tl.load(q_base + offs_h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d)
    q = _decode_e4m3fn_bf16_lut(q_byte, fp8_lut_ptr)
    w = tl.load(weights_ptr + row * stride_w_t + offs_h * stride_w_h)
    context_len = tl.load(context_lens_ptr + row)

    # This loop is normally one tile per CTA. Striding covers all candidates
    # even if they occupy a single phase, without a second launch or overflow.
    for job in range(first_job, jobs, GRID_TILES):
        index = starts + job
        keys = plan + row * K
        key = tl.load(keys + index, index < stops, other=0)
        prev = tl.load(keys + index - 1, (job > 0) & (index < stops), other=-2)
        block = (key % PHASE_STRIDE) // 2
        k_offset = block * SUB + offs_n % SUB
        keep = (index < stops) & ((key // 2) != (prev // 2))
        keep &= (k_offset < context_len) & (k_offset < width)
        keep &= ((key & 1) == 0) | (k_offset == width - 1)

        # A packed tile can draw its 16 subpages from different cache pages.
        # Each retained key still occupies its original N lane and the MMA
        # and head-reduction dimensions match the incumbent.
        logical_page = block // PHASES
        physical_page = tl.load(
            block_tables_ptr + row * stride_bt_b + logical_page * stride_bt_k,
            keep,
            other=0,
        ).to(tl.int64)
        kvf_base = kv_fp8_ptr + physical_page * stride_kvf_block
        k_byte = tl.load(
            kvf_base[:, None] + offs_n[:, None] * stride_kvf_s + offs_d[None, :] * stride_kvf_d,
            mask=keep[:, None], other=0,
        )
        kvs_base = kv_scale_ptr + physical_page * stride_kvs_block
        k_scale = tl.load(kvs_base + offs_n * stride_kvs_s, mask=keep, other=0.0)
        k = _decode_e4m3fn_bf16_lut(k_byte, fp8_lut_ptr)
        out = _reduce_scores(q, k, k_scale, w)

        tl.store(logits_ptr + row * stride_l_t + k_offset, out, mask=keep)


@triton.jit
def _load_page(kv_fp8, kv_scale, lut, page, stride_kvf_block, stride_kvf_s,
               stride_kvf_d, stride_kvs_block, stride_kvs_s, PAGE: tl.constexpr,
               DIM: tl.constexpr):
    n = tl.arange(0, PAGE)
    d = tl.arange(0, DIM)
    raw = tl.load(kv_fp8 + page * stride_kvf_block + n[:, None] * stride_kvf_s
                  + d[None, :] * stride_kvf_d)
    scales = tl.load(kv_scale + page * stride_kvs_block + n * stride_kvs_s)
    return _decode_e4m3fn_bf16_lut(raw, lut), scales


@triton.jit
def _score_row(q, weights, lut, logits, k, scales, row, end, page_col, stride_q_b,
               stride_q_h, stride_q_d, stride_w_t, stride_w_h, stride_l_t,
               HEADS: tl.constexpr, PAGE: tl.constexpr, DIM: tl.constexpr):
    h = tl.arange(0, HEADS)
    d = tl.arange(0, DIM)
    col = page_col + tl.arange(0, PAGE)
    q_bytes = tl.load(q + row * stride_q_b + h[:, None] * stride_q_h + d[None, :] * stride_q_d)
    q_values = _decode_e4m3fn_bf16_lut(q_bytes, lut)
    w = tl.load(weights + row * stride_w_t + h * stride_w_h)
    out = _reduce_scores(q_values, k, scales, w)
    tl.store(logits + row * stride_l_t + col, out, mask=col < end)


@triton.jit
def _score_paired(
    q_ptr, kv_fp8_ptr, kv_scale_ptr, weights_ptr, fp8_lut_ptr,
    context_lens_ptr, block_tables_ptr, logits_ptr, rows,
    stride_q_b, stride_q_h, stride_q_d,
    stride_kvf_block, stride_kvf_s, stride_kvf_d,
    stride_kvs_block, stride_kvs_s, stride_w_t, stride_w_h,
    stride_bt_b, stride_bt_k, stride_l_t,
    HEADS: tl.constexpr, PAGE: tl.constexpr, DIM: tl.constexpr,
):
    row0 = 2 * tl.program_id(0)
    row1 = row0 + 1
    logical_page = tl.program_id(1)
    page_col = logical_page * PAGE
    end0 = tl.load(context_lens_ptr + row0)
    end1 = tl.load(context_lens_ptr + row1, row1 < rows, other=0)
    live0, live1 = page_col < end0, page_col < end1
    if live0 | live1:
        table_col = block_tables_ptr + logical_page * stride_bt_k
        page0 = tl.load(table_col + row0 * stride_bt_b, live0, other=-1).to(tl.int64)
        page1 = tl.load(table_col + row1 * stride_bt_b, live1, other=-1).to(tl.int64)
        k, scales = _load_page(
            kv_fp8_ptr, kv_scale_ptr, fp8_lut_ptr, tl.where(live0, page0, page1),
            stride_kvf_block, stride_kvf_s, stride_kvf_d, stride_kvs_block, stride_kvs_s, PAGE, DIM,
        )
        if live0:
            _score_row(q_ptr, weights_ptr, fp8_lut_ptr, logits_ptr, k, scales,
                       row0, end0, page_col, stride_q_b, stride_q_h, stride_q_d, stride_w_t,
                       stride_w_h, stride_l_t, HEADS, PAGE, DIM)
        if live1:
            if live0 & (page0 != page1):
                k, scales = _load_page(
                    kv_fp8_ptr, kv_scale_ptr, fp8_lut_ptr, page1,
                    stride_kvf_block, stride_kvf_s, stride_kvf_d, stride_kvs_block, stride_kvs_s, PAGE, DIM,
                )
            _score_row(q_ptr, weights_ptr, fp8_lut_ptr, logits_ptr, k, scales,
                       row1, end1, page_col, stride_q_b, stride_q_h, stride_q_d, stride_w_t,
                       stride_w_h, stride_l_t, HEADS, PAGE, DIM)


def _cache_views(kv_cache, dim):
    pages = kv_cache.shape[0]
    flat = kv_cache.view(pages, -1)
    k_end = PAGE * dim
    keys = flat[:, :k_end].as_strided((pages, PAGE, dim), (flat.stride(0), dim, 1))
    return keys, flat[:, k_end:].view(torch.float32)


def paired_paged_mqa_logits(q, kv_cache, weights, lengths, block_tables, width):
    """Reuse decoded K when two adjacent verify rows see the same physical page."""
    rows, _, heads, dim = q.shape
    logits = torch.full((rows, width), float("-inf"), dtype=torch.float32, device=q.device)
    if not rows:
        return logits
    kv_byte, kv_scale = _cache_views(kv_cache, dim)
    q_byte = q.view(torch.uint8)
    lut = _get_e4m3fn_bf16_lut(q.device)
    page_cols = min(block_tables.shape[1], triton.cdiv(width, PAGE))
    _score_paired[(triton.cdiv(rows, 2), page_cols)](
        q_byte, kv_byte, kv_scale, weights, lut, lengths, block_tables, logits, rows,
        q_byte.stride(0), q_byte.stride(2), q_byte.stride(3),
        *kv_byte.stride(), *kv_scale.stride(), *weights.stride(),
        *block_tables.stride(), logits.stride(0),
        HEADS=heads, PAGE=PAGE, DIM=dim, num_warps=4, num_stages=2,
    )
    return logits


def eligible(q, kv_cache, candidates, candidate_block_size, width):
    """The served ratio-1 FP8 layout with device-flattened decode rows."""
    return (
        candidates is not None
        and candidate_block_size == SUBPAGE
        and q.shape[1:] == (1, 32, 128)
        and q.dtype == torch.float8_e4m3fn
        and kv_cache.shape[1:] == (PAGE, 1, 132)
        and kv_cache.dtype == torch.uint8
        and candidates.shape == (q.shape[0], CANDIDATES)
        and candidates.dtype == torch.int32
        and 131_072 <= width <= 524_288
    )


def sparse_paged_mqa_logits(q, kv_cache, weights, lengths, block_tables, width, candidates):
    """Return full-width FP32 logits, initialized to -inf outside the publication."""
    rows, _, heads, dim = q.shape
    kv_byte, kv_scale = _cache_views(kv_cache, dim)
    q_byte = q.view(torch.uint8)
    lut = _get_e4m3fn_bf16_lut(q.device)

    logits = torch.full((rows, width), float("-inf"), dtype=torch.float32, device=q.device)
    if not rows:
        return logits
    plan = torch.empty((rows, CANDIDATES), dtype=torch.int32, device=q.device)
    limits = torch.empty((rows, PHASES + 1), dtype=torch.int32, device=q.device)
    phase_stride = 2 * triton.next_power_of_2(triton.cdiv(width, SUBPAGE))
    _pack_candidates[(rows,)](
        candidates, lengths, plan, limits, *candidates.stride(), width, block_tables.shape[1],
        K=CANDIDATES, PAGE=PAGE, SUB=SUBPAGE, PHASES=PHASES, PHASE_STRIDE=phase_stride,
        num_warps=4,
    )
    _score_packed[(rows, GRID_TILES)](
        q_byte, kv_byte, kv_scale, weights, lut,
        lengths, block_tables, logits, plan, limits,
        q_byte.stride(0), q_byte.stride(2), q_byte.stride(3),
        *kv_byte.stride(), *kv_scale.stride(), *weights.stride(),
        *block_tables.stride(), logits.stride(0), width,
        K=CANDIDATES, PAGE=PAGE, SUB=SUBPAGE, PHASES=PHASES,
        PHASE_STRIDE=phase_stride, GRID_TILES=GRID_TILES,
        BLOCK_H=heads, BLOCK_D=dim, num_warps=4, num_stages=2,
    )
    return logits
