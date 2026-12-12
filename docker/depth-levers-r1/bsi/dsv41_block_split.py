# SPDX-License-Identifier: Apache-2.0
"""Self-contained vLLM engine overlay runtime for exact 4-way block-split indexer.

Drop-in site-packages module paired with `patch_indexer.py` on top of stack C (`036040aa`).
Handles non-reader dense-scan decode layers:
  - Layer 20 (`candidate_write=True`): exact top-512 indices + exact top-2048 candidate blocks.
  - Layers 2, 8, 14 on replicated decode steps (when row-shard is inactive): exact top-512 indices.
"""

from __future__ import annotations

import logging
import math
import os
import struct
from dataclasses import dataclass
from typing import Any, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only stdlib environment
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

SWITCH = "DSV41_BLOCK_SPLIT_INDEXER"
MODE_ENV = "DSV41_BLOCK_SPLIT_MODE"
MIN_WIDE_WIDTH = 262_144  # Strictly above SHORT bucket (WIDE = 524_288)
MIN_SHORT_ROWS = 12       # SHORT bucket wins at rows >= 12 (16, 18, 30)

COL_MASK = 0x7FFFFFFF
SIGN_BIT_U32 = 0x80000000
ALL_BITS_U32 = 0xFFFFFFFF
POS_INF_U32 = 0xFF800000
NEG_INF_U32 = 0x007FFFFF

_LOGGED_ACTIVE = False
_SPLIT_KERNEL = None
_GLOBAL_SUB_IDS: dict[tuple[Any, ...], "torch.Tensor"] = {}


def should_use_block_split(
    rows: int,
    width: int,
    world_size: int,
    topk: int = 512,
    candidate_blocks: Any = None,
    candidate_block_size: int = 8,
    candidate_write: bool = False,
    block_size: int = 128,
) -> bool:
    """Dispatch gate: activate only where 4-way block-split is strictly faster.

    - WIDE bucket (`width > 262_144`): wins at all decode row counts (6..30, 1.12x-2.21x).
    - SHORT bucket (`width <= 262_144`): wins at `rows >= 12` (16..30, 1.32x-1.88x);
      keeps 6-8 rows on the incumbent replicated kernel.
    """
    if world_size <= 1 or rows <= 0 or width <= 0:
        return False
    if topk <= 0 or topk % world_size != 0:
        return False
    if not (width > MIN_WIDE_WIDTH or rows >= MIN_SHORT_ROWS):
        return False
    if candidate_blocks is not None:
        if not candidate_write:
            # Never intercept reader layers (24, 28, 32, 36); sparse_reader owns them.
            return False
        if candidate_block_size <= 0 or block_size % candidate_block_size != 0:
            return False
        cand_k = (
            candidate_blocks.shape[1]
            if hasattr(candidate_blocks, "shape")
            else len(candidate_blocks[0])
        )
        if cand_k <= 0 or cand_k % world_size != 0:
            return False
    return True


def _resolve_mode() -> str:
    mode = os.environ.get(MODE_ENV, "graph_m512")
    if mode not in ("graph_m512", "graph_m256"):
        raise ValueError(f"invalid {MODE_ENV}={mode!r}; expected 'graph_m512' or 'graph_m256'")
    return mode


# ---------------------------------------------------------------------------
# Pure-Python Layer 20 candidate_write reference (for CPU unit tests)
# ---------------------------------------------------------------------------


def _fp32_to_ordered_u32(val: float) -> int:
    if val == 0.0:
        val = 0.0
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    return (bits ^ ALL_BITS_U32) if (bits & SIGN_BIT_U32) else (bits ^ SIGN_BIT_U32)


def select_candidates_reference_py(
    scores_row: Sequence[float],
    row_end: int,
    width: int,
    sub_size: int = 8,
    topk_blocks: int = 2048,
) -> list[int]:
    """Exact `(max_score DESC, block_id ASC)` reference matching `candidate_blocks.py`."""
    col_end = max(0, min(row_end, width, len(scores_row)))
    nblocks = math.ceil(width / sub_size)
    pinned_block = (row_end - 1) // sub_size if row_end > 0 else -1
    keys: list[int] = []
    for b in range(nblocks):
        start = b * sub_size
        end = min(start + sub_size, col_end)
        if start >= col_end:
            max_u = NEG_INF_U32
        else:
            max_u = max(_fp32_to_ordered_u32(scores_row[c]) for c in range(start, end))
        if b == pinned_block:
            max_u = POS_INF_U32
        if max_u > NEG_INF_U32:
            keys.append((max_u << 31) | (COL_MASK - b))
    keys.sort(reverse=True)
    out = [COL_MASK - (k & COL_MASK) for k in keys[:topk_blocks]]
    if len(out) < topk_blocks:
        out.extend([-1] * (topk_blocks - len(out)))
    return out


def select_candidates_block_split_py(
    scores_row: Sequence[float],
    row_end: int,
    width: int,
    block_size: int = 128,
    sub_size: int = 8,
    world_size: int = 4,
    topk_blocks: int = 2048,
) -> list[int]:
    """Pure-Python simulation of 4-way block-split Layer 20 candidate publication."""
    if block_size % sub_size != 0:
        raise ValueError("block_size must be divisible by sub_size")
    col_end = max(0, min(row_end, width, len(scores_row)))
    nblocks = math.ceil(width / sub_size)
    subs_per_page = block_size // sub_size
    pinned_block = (row_end - 1) // sub_size if row_end > 0 else -1

    per_rank: list[list[int]] = [[] for _ in range(world_size)]
    for b in range(nblocks):
        page_idx = b // subs_per_page
        owner = page_idx % world_size
        start = b * sub_size
        end = min(start + sub_size, col_end)
        if start >= col_end:
            max_u = NEG_INF_U32
        else:
            max_u = max(_fp32_to_ordered_u32(scores_row[c]) for c in range(start, end))
        if b == pinned_block:
            max_u = POS_INF_U32
        if max_u > NEG_INF_U32:
            per_rank[owner].append((max_u << 31) | (COL_MASK - b))

    gathered: list[int] = []
    for r in range(world_size):
        per_rank[r].sort(reverse=True)
        gathered.extend(per_rank[r][:topk_blocks])
    gathered.sort(reverse=True)
    out = [COL_MASK - (k & COL_MASK) for k in gathered[:topk_blocks]]
    if len(out) < topk_blocks:
        out.extend([-1] * (topk_blocks - len(out)))
    return out


# ---------------------------------------------------------------------------
# GPU Triton split scorer + CUDA-graph-safe workspace & TP collectives
# ---------------------------------------------------------------------------


def _get_split_kernel():
    global _SPLIT_KERNEL
    if _SPLIT_KERNEL is not None:
        return _SPLIT_KERNEL

    from vllm.triton_utils import tl, triton
    from vllm.v1.attention.ops.mqa_logits_triton import _decode_e4m3fn_bf16_lut

    @triton.jit
    def _fp8_paged_mqa_keys_split_kernel(
        q_ptr,
        kv_fp8_ptr,
        kv_scale_ptr,
        weights_ptr,
        fp8_lut_ptr,
        context_lens_ptr,
        block_tables_ptr,
        keys_ptr,
        stride_q_b,
        stride_q_n,
        stride_q_h,
        stride_q_d,
        stride_kvf_block,
        stride_kvf_s,
        stride_kvf_d,
        stride_kvs_block,
        stride_kvs_s,
        stride_w_t,
        stride_w_h,
        stride_bt_b,
        stride_bt_k,
        stride_k_t,
        stride_k_n,
        num_block_cols,
        rank,
        world_size: tl.constexpr,
        next_n: tl.constexpr,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        token_id = tl.program_id(0)
        block_local = tl.program_id(1)
        block_rk = block_local * world_size + rank

        batch_id = token_id // next_n
        next_n_id = token_id % next_n

        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < block_size
        local_col = block_local * block_size + offs_n

        context_len = tl.load(context_lens_ptr + batch_id)
        if (block_rk >= num_block_cols) | (block_rk * block_size >= context_len):
            tl.store(
                keys_ptr + token_id * stride_k_t + local_col * stride_k_n,
                tl.zeros([BLOCK_N], dtype=tl.int64),
                mask=mask_n,
            )
            return

        q_offset = context_len - next_n + next_n_id
        block_idx = tl.load(
            block_tables_ptr + batch_id * stride_bt_b + block_rk * stride_bt_k
        ).to(tl.int64)

        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        mask_h = offs_h < num_heads
        mask_d = offs_d < head_dim

        q_base = q_ptr + batch_id * stride_q_b + next_n_id * stride_q_n
        q_byte = tl.load(
            q_base + offs_h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
            mask=mask_h[:, None] & mask_d[None, :],
            other=0,
        )
        q = _decode_e4m3fn_bf16_lut(q_byte, fp8_lut_ptr)

        kvf_base = kv_fp8_ptr + block_idx * stride_kvf_block
        k_byte = tl.load(
            kvf_base + offs_n[:, None] * stride_kvf_s + offs_d[None, :] * stride_kvf_d,
            mask=mask_n[:, None] & mask_d[None, :],
            other=0,
        )
        kvs_base = kv_scale_ptr + block_idx * stride_kvs_block
        k_scale = tl.load(
            kvs_base + offs_n * stride_kvs_s,
            mask=mask_n,
            other=0.0,
        )
        k = _decode_e4m3fn_bf16_lut(k_byte, fp8_lut_ptr)

        s = tl.dot(q, tl.trans(k)) * k_scale[None, :]
        w = tl.load(
            weights_ptr + token_id * stride_w_t + offs_h * stride_w_h,
            mask=mask_h,
            other=0.0,
        )
        s = tl.where(s > 0, s, 0.0) * w[:, None]
        out = tl.sum(s, axis=0)

        out = tl.where(out == 0.0, 0.0, out)
        bits_u = out.to(tl.uint32, bitcast=True)
        sign = bits_u >> 31
        mask_u = tl.where(
            sign != 0,
            tl.full([BLOCK_N], 0xFFFFFFFF, dtype=tl.uint32),
            tl.full([BLOCK_N], 0x80000000, dtype=tl.uint32),
        )
        u32 = bits_u ^ mask_u

        k_offset = block_rk * block_size + offs_n
        valid = mask_n & (k_offset <= q_offset) & (k_offset < context_len)
        inv_col = (0x7FFFFFFF - k_offset).to(tl.int64)
        key = (u32.to(tl.int64) << 31) | inv_col
        key = tl.where(valid, key, tl.zeros([BLOCK_N], dtype=tl.int64))

        tl.store(
            keys_ptr + token_id * stride_k_t + local_col * stride_k_n,
            key,
            mask=mask_n,
        )

    _SPLIT_KERNEL = _fp8_paged_mqa_keys_split_kernel
    return _SPLIT_KERNEL


@dataclass
class BlockSplitWorkspace:
    """Fixed-shape preallocated GPU workspace for CUDA-graph capture & replay."""

    local_keys: "torch.Tensor"
    gathered_topk: "torch.Tensor"
    q128_gathered: "torch.Tensor"
    overflow_flag: "torch.Tensor"
    global_sub_ids: "torch.Tensor | None" = None
    gathered_cand: "torch.Tensor | None" = None
    sub_keys_buf: "torch.Tensor | None" = None


def _get_global_sub_ids(
    device: "torch.device",
    local_sub_blocks: int,
    rank: int,
    world_size: int,
    block_size: int,
    cand_sub_size: int,
) -> "torch.Tensor":
    key = (device, rank, world_size, block_size, cand_sub_size)
    cached = _GLOBAL_SUB_IDS.get(key)
    if cached is None or cached.shape[1] < local_sub_blocks:
        cap = max(local_sub_blocks, 16_384)
        subs_per_page = block_size // cand_sub_size
        sub_idx = torch.arange(cap, dtype=torch.int64, device=device)
        cached = (
            ((sub_idx // subs_per_page) * world_size + rank) * subs_per_page
            + (sub_idx % subs_per_page)
        ).unsqueeze(0)
        if not torch.cuda.is_current_stream_capturing():
            _GLOBAL_SUB_IDS[key] = cached
    return cached[:, :local_sub_blocks]


def _get_workspace(
    device: "torch.device",
    rows: int,
    active_local_width: int,
    local_width: int,
    rank: int,
    world_size: int,
    topk: int,
    gather_m: int,
    block_size: int,
    cand_k: int,
    cand_sub_size: int,
) -> BlockSplitWorkspace:
    """Allocate transient per-call buffers (shared by PyTorch's CUDA graph pool when capturing).

    Avoids pinning hundreds of MiB across distinct `(rows, width)` decode shapes so deep-prefill
    VRAM headroom stays above the 1,024 MiB gate floor.
    """
    global_sub_ids = None
    gathered_cand = None
    sub_keys_buf = None
    if cand_k > 0:
        local_sub_blocks = active_local_width // cand_sub_size
        global_sub_ids = _get_global_sub_ids(
            device=device,
            local_sub_blocks=local_sub_blocks,
            rank=rank,
            world_size=world_size,
            block_size=block_size,
            cand_sub_size=cand_sub_size,
        )
        gathered_cand = torch.empty(
            (world_size, rows, cand_k), dtype=torch.int64, device=device
        )
        padded_subs = max(cand_k, local_sub_blocks)
        sub_keys_buf = torch.empty(
            (rows, padded_subs), dtype=torch.int64, device=device
        )
        if padded_subs > local_sub_blocks:
            sub_keys_buf[:, local_sub_blocks:].zero_()

    local_keys = torch.empty((rows, local_width), dtype=torch.int64, device=device)
    if local_width > active_local_width:
        local_keys[:, active_local_width:].zero_()

    return BlockSplitWorkspace(
        local_keys=local_keys,
        gathered_topk=torch.empty(
            (world_size, rows, gather_m), dtype=torch.int64, device=device
        ),
        q128_gathered=torch.empty((world_size, rows), dtype=torch.int64, device=device),
        overflow_flag=torch.zeros((1,), dtype=torch.int32, device=device),
        global_sub_ids=global_sub_ids,
        gathered_cand=gathered_cand,
        sub_keys_buf=sub_keys_buf,
    )


def _extract_pynccl(tp_group: Any) -> Any:
    dev_comm = getattr(tp_group, "device_communicator", None)
    pynccl = getattr(dev_comm, "pynccl_comm", None) if dev_comm is not None else None
    if pynccl is None:
        pynccl = getattr(tp_group, "communicator", None)
    if pynccl is not None and getattr(pynccl, "available", True) and not getattr(
        pynccl, "disabled", False
    ):
        return pynccl
    return None


def _tp_all_gather(tp_group: Any, dst: "torch.Tensor", src: "torch.Tensor") -> None:
    src_c = src.contiguous()
    pynccl = _extract_pynccl(tp_group)
    if pynccl is not None:
        pynccl.all_gather(dst, src_c)
        return
    gathered = tp_group.all_gather(src_c, dim=0)
    dst.copy_(gathered.view_as(dst))


def _tp_all_reduce_max(tp_group: Any, tensor: "torch.Tensor") -> None:
    pynccl = _extract_pynccl(tp_group)
    if pynccl is not None:
        import torch.distributed as dist

        pynccl.all_reduce(tensor, out_tensor=tensor, op=dist.ReduceOp.MAX)
        return
    import torch.distributed as dist

    dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=getattr(tp_group, "device_group", None))


def _unpack_keys_to_int32(keys: "torch.Tensor") -> "torch.Tensor":
    cols = (COL_MASK - (keys & COL_MASK)).to(torch.int32)
    return torch.where(keys > 0, cols, cols.new_full((), -1))


def run_decode_block_split(
    q: "torch.Tensor",
    kv_cache: "torch.Tensor",
    weights: "torch.Tensor",
    context_lens: "torch.Tensor",
    block_tables: "torch.Tensor",
    width: int,
    topk_indices_out: "torch.Tensor",
    tp_group: Any,
    topk: int = 512,
    candidate_blocks_out: "torch.Tensor | None" = None,
    candidate_block_size: int = 8,
) -> "torch.Tensor":
    """Run exact 4-way block-split scoring + TP merge for decode (and Layer 20 candidates)."""
    global _LOGGED_ACTIVE
    from vllm.triton_utils import triton
    from vllm.v1.attention.ops.mqa_logits_triton import _get_e4m3fn_bf16_lut

    rank = int(tp_group.rank_in_group)
    world_size = int(tp_group.world_size)
    mode = _resolve_mode()
    gather_m = topk if mode == "graph_m512" else (topk // 2)

    B, next_n, num_heads, head_dim = q.shape
    num_blocks, block_size, one, d_plus_4 = kv_cache.shape
    assert one == 1 and d_plus_4 == head_dim + 4
    rows = B * next_n

    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.warning(
            "DSV41_BSI_ACTIVE rank=%d world=%d rows=%d width=%d mode=%s candidate_write=%s",
            rank,
            world_size,
            rows,
            width,
            mode,
            candidate_blocks_out is not None,
        )

    num_block_cols = min(block_tables.shape[1], triton.cdiv(width, block_size))
    max_local_blocks = triton.cdiv(num_block_cols, world_size)
    active_local_width = max_local_blocks * block_size
    local_width = max(topk, active_local_width)
    cand_k = candidate_blocks_out.shape[1] if candidate_blocks_out is not None else 0

    ws = _get_workspace(
        device=q.device,
        rows=rows,
        active_local_width=active_local_width,
        local_width=local_width,
        rank=rank,
        world_size=world_size,
        topk=topk,
        gather_m=gather_m,
        block_size=block_size,
        cand_k=cand_k,
        cand_sub_size=candidate_block_size,
    )

    kv_flat = kv_cache.view(num_blocks, -1)
    k_end = block_size * head_dim
    kv_byte = kv_flat[:, :k_end].as_strided(
        (num_blocks, block_size, head_dim),
        (kv_flat.stride(0), head_dim, 1),
    )
    kv_scale = kv_flat[:, k_end:].view(torch.float32)
    q_byte = q.view(torch.uint8)
    fp8_lut = _get_e4m3fn_bf16_lut(q.device)

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)
    BLOCK_N = triton.next_power_of_2(block_size)

    kernel = _get_split_kernel()
    kernel[(rows, max_local_blocks)](
        q_byte,
        kv_byte,
        kv_scale,
        weights,
        fp8_lut,
        context_lens,
        block_tables,
        ws.local_keys,
        q_byte.stride(0),
        q_byte.stride(1),
        q_byte.stride(2),
        q_byte.stride(3),
        kv_byte.stride(0),
        kv_byte.stride(1),
        kv_byte.stride(2),
        kv_scale.stride(0),
        kv_scale.stride(1),
        weights.stride(0),
        weights.stride(1),
        block_tables.stride(0),
        block_tables.stride(1),
        ws.local_keys.stride(0),
        ws.local_keys.stride(1),
        num_block_cols,
        rank,
        world_size=world_size,
        next_n=next_n,
        num_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=2,
    )

    # Optional SM80 uint64 radix-select + 4-way sorted merge (`topk-u64-r1`).
    try:
        import dsv41_topk_u64 as _u64
        _has_u64 = _u64.load_extension(auto_build=False) is not None
    except Exception:
        _u64 = None
        _has_u64 = False

    def _select_sorted(keys: "torch.Tensor", k: int) -> "torch.Tensor":
        if _has_u64 and _u64 is not None and keys.is_cuda and 1 <= k <= 2048:
            return _u64.radix_select_u64(keys, k, sorted=True)
        return torch.topk(keys, k, dim=-1, largest=True, sorted=True).values

    def _merge_gathered(gathered: "torch.Tensor", k: int) -> "torch.Tensor":
        if _has_u64 and _u64 is not None and gathered.is_cuda and world_size == 4 and gathered.shape[-1] == k:
            return _u64.merge4_sorted_u64(gathered.transpose(0, 1), k)
        return torch.topk(
            gathered.transpose(0, 1).reshape(rows, world_size * gathered.shape[-1]),
            k,
            dim=-1,
            largest=True,
            sorted=True,
        ).values

    # 1. Exact top-512 indices (+ optional Layer 20 candidate publication).
    local_top = _select_sorted(ws.local_keys, topk)

    if candidate_blocks_out is not None and mode == "graph_m512":
        assert (
            ws.global_sub_ids is not None
            and ws.sub_keys_buf is not None
        )
        local_sub_blocks = active_local_width // candidate_block_size
        sub_u32 = (
            ws.local_keys[:, :active_local_width]
            .view(rows, local_sub_blocks, candidate_block_size)
            >> 31
        ).max(dim=-1).values
        vis = context_lens.to(torch.int64).unsqueeze(1)
        pinned = (vis > 0) & (ws.global_sub_ids == ((vis - 1) // candidate_block_size))
        sub_u32 = torch.where(pinned, sub_u32.new_full((), POS_INF_U32), sub_u32)
        valid_sub = sub_u32 > NEG_INF_U32
        sub_keys = torch.where(
            valid_sub,
            (sub_u32 << 31) | (COL_MASK - ws.global_sub_ids),
            torch.zeros_like(sub_u32),
        )
        ws.sub_keys_buf[:, :local_sub_blocks].copy_(sub_keys)
        local_top_sub = _select_sorted(ws.sub_keys_buf, cand_k)

        # Fused single all_gather for [local_top (512), local_top_sub (2048)] -> [world, rows, 2560].
        packed = torch.cat((local_top, local_top_sub), dim=-1)
        gathered_both = torch.empty(
            (world_size, rows, topk + cand_k), dtype=torch.int64, device=local_top.device
        )
        _tp_all_gather(tp_group, gathered_both, packed)
        merged_keys = _merge_gathered(gathered_both[:, :, :topk], topk)
        merged_cand = _merge_gathered(gathered_both[:, :, topk:], cand_k)
        topk_indices_out.copy_(_unpack_keys_to_int32(merged_keys))
        candidate_blocks_out.copy_(_unpack_keys_to_int32(merged_cand))
        return topk_indices_out

    if mode == "graph_m256":
        q_idx = topk // world_size - 1
        _tp_all_gather(tp_group, ws.q128_gathered, local_top[:, q_idx])
        tau_safe = ws.q128_gathered.min(dim=0).values
        cand_edge = local_top[:, gather_m]
        ws.overflow_flag.copy_(
            ((cand_edge > 0) & (cand_edge >= tau_safe)).any().to(torch.int32).reshape(1)
        )
        _tp_all_reduce_max(tp_group, ws.overflow_flag)
        _tp_all_gather(tp_group, ws.gathered_topk, local_top[:, :gather_m])
    else:
        _tp_all_gather(tp_group, ws.gathered_topk, local_top)

    merged_keys = _merge_gathered(ws.gathered_topk, topk)
    topk_indices_out.copy_(_unpack_keys_to_int32(merged_keys))

    # 2. Layer 20 candidate publication (`candidate_write=True`, non-graph_m512 fallback).
    if candidate_blocks_out is not None:
        assert (
            ws.global_sub_ids is not None
            and ws.gathered_cand is not None
            and ws.sub_keys_buf is not None
        )
        local_sub_blocks = active_local_width // candidate_block_size
        sub_u32 = (
            ws.local_keys[:, :active_local_width]
            .view(rows, local_sub_blocks, candidate_block_size)
            >> 31
        ).max(dim=-1).values
        vis = context_lens.to(torch.int64).unsqueeze(1)
        pinned = (vis > 0) & (ws.global_sub_ids == ((vis - 1) // candidate_block_size))
        sub_u32 = torch.where(pinned, sub_u32.new_full((), POS_INF_U32), sub_u32)
        valid_sub = sub_u32 > NEG_INF_U32
        sub_keys = torch.where(
            valid_sub,
            (sub_u32 << 31) | (COL_MASK - ws.global_sub_ids),
            torch.zeros_like(sub_u32),
        )
        ws.sub_keys_buf[:, :local_sub_blocks].copy_(sub_keys)
        local_top_sub = _select_sorted(ws.sub_keys_buf, cand_k)
        _tp_all_gather(tp_group, ws.gathered_cand, local_top_sub)
        merged_cand = _merge_gathered(ws.gathered_cand, cand_k)
        candidate_blocks_out.copy_(_unpack_keys_to_int32(merged_cand))

    return topk_indices_out
