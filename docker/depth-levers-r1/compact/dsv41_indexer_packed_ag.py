# SPDX-License-Identifier: Apache-2.0
"""Lossless packed AllGather optimization for sharded decode indexer (Opera TP4).

Feature-flagged behind `VLLM_DSV41_INDEXER_PACKED_AG=1` (default-off).

Eliminates/shrinks decode indexer `ncclDevKernel_AllGather_RING` collectives while
remaining 100% bit-identical on ties, short sequences, ragged tails, and CUDA graph
capture:
  1. Sparse-reader layers (24, 28, 32, 36): skip row-sharding when
     `compact_sparse_reader_topk` is eligible on the full decode batch, removing
     4 `AllGather` calls/step and enabling the shared 1-of-4 candidate plan +
     16K compact radix-select on `c4-k3` (16 rows) / `c8-k3` (32 rows).
  2. Layer 20 (`candidate_write=True`): row-shard and pack `(shard_topk[512],
     shard_cands[2048])` into a single `[chunk_rows, 2560]` int32 `AllGather`
     (8x smaller than block-split's `[rows, 2560]` int64 `AllGather`, and
     eliminates both 4-way `merge4_sorted_u64` merges).
  3. Ragged-tail decode batches (`num_rows % world_size != 0`, e.g. 15, 18, 30):
     pad the last rank's shard to uniform `chunk_rows = ceil(num_rows / world_size)`
     with `-1` (and pad 1-row shards to 2 rows for `k1b`/`wide_topk` min-rows=2),
     then slice `[:num_rows]` after `AllGather` (7.2-7.5x smaller than BSI int64).
  4. Contiguous non-ragged dense layers (2, 8, 14): direct `pynccl.all_gather`
     into `topk_indices_buffer` with zero temporary output allocation or D2D copy.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python CPU test environment
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

SWITCH = "VLLM_DSV41_INDEXER_PACKED_AG"
SKIP_READERS_ENV = "VLLM_DSV41_INDEXER_PACKED_AG_SKIP_READERS"
L20_PACKED_ENV = "VLLM_DSV41_INDEXER_PACKED_AG_L20"
RAGGED_ENV = "VLLM_DSV41_INDEXER_PACKED_AG_RAGGED"

_LOGGED_ACTIVE = False


def _parse_bool_env(name: str, default: str, environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    raw = env.get(name, default)
    if raw not in ("0", "1"):
        raise ValueError(f"invalid {name}={raw!r}; expected '0' or '1'")
    return raw == "1"


def is_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True iff `VLLM_DSV41_INDEXER_PACKED_AG=1` (default-off)."""
    return _parse_bool_env(SWITCH, "0", environ)


def skip_readers_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Skip row-sharding on sparse-reader layers when compact_topk is eligible."""
    return is_enabled(environ) and _parse_bool_env(SKIP_READERS_ENV, "1", environ)


def l20_packed_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Use row-sharded packed int32 (topk, cands) AllGather on Layer 20."""
    return is_enabled(environ) and _parse_bool_env(L20_PACKED_ENV, "1", environ)


def ragged_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Allow padded row-sharding when `num_rows % world_size != 0`."""
    return is_enabled(environ) and _parse_bool_env(RAGGED_ENV, "1", environ)


@dataclass(frozen=True)
class RowShardPlan:
    """Static, CUDA-graph-safe shard layout for `num_rows` across `world_size` ranks."""

    num_rows: int
    world_size: int
    rank: int
    chunk_rows: int
    start: int
    stop: int
    valid_rows: int
    is_ragged: bool
    needs_min2_pad: bool


def plan_decode_row_shard(
    num_rows: int,
    world_size: int,
    rank: int,
    min_rows: int,
    *,
    allow_ragged: bool = True,
) -> RowShardPlan | None:
    """Compute uniform-chunk shard bounds for `rank`, or None if sharding is off.

    Every rank gets the same `chunk_rows = ceil(num_rows / world_size)` so all
    ranks submit identical tensor shapes to `all_gather` (CUDA-graph safe).
    """
    if world_size < 2 or num_rows < min_rows:
        return None
    if rank < 0 or rank >= world_size:
        raise ValueError(f"invalid rank={rank} for world_size={world_size}")
    is_ragged = (num_rows % world_size) != 0
    if is_ragged and not allow_ragged:
        return None
    chunk_rows = math.ceil(num_rows / world_size)
    if chunk_rows < 2:
        return None
    start = min(rank * chunk_rows, num_rows)
    stop = min((rank + 1) * chunk_rows, num_rows)
    valid_rows = stop - start
    return RowShardPlan(
        num_rows=num_rows,
        world_size=world_size,
        rank=rank,
        chunk_rows=chunk_rows,
        start=start,
        stop=stop,
        valid_rows=valid_rows,
        is_ragged=is_ragged,
        needs_min2_pad=(valid_rows == 1),
    )


def should_skip_reader_row_shard(
    *,
    is_sparse_reader: bool,
    compact_enabled: bool,
    compact_eligible_full_batch: bool,
    verify_mode: bool = False,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Return True if a sparse-reader layer should skip row-sharding and run
    replicated `compact_sparse_reader_topk` instead (saving 1 AllGather/layer)."""
    if verify_mode or not skip_readers_enabled(environ):
        return False
    return bool(is_sparse_reader and compact_enabled and compact_eligible_full_batch)


def pad_shard_inputs_for_min2(
    q_slice: Any,
    weights_slice: Any,
    lens_slice: Any,
    block_table_slice: Any,
    plan: RowShardPlan,
    *,
    torch_mod: Any = None,
) -> tuple[Any, Any, Any, Any, int]:
    """Ensure scorer/top-k sees >= 2 rows when a ragged tail has `valid_rows == 1`.

    Duplicates row 0 for `q`, `weights`, and `block_table`, and sets row 1's
    `lens` to 0. Because all scoring, top-k, and candidate-block kernels are
    strictly row-independent, row 0 is bit-identical and row 1 is discarded
    before `all_gather`.
    """
    t = torch if torch_mod is None else torch_mod
    if not plan.needs_min2_pad:
        return q_slice, weights_slice, lens_slice, block_table_slice, plan.valid_rows
    q_pad = t.cat((q_slice, q_slice), dim=0)
    w_pad = t.cat((weights_slice, weights_slice), dim=0)
    bt_pad = t.cat((block_table_slice, block_table_slice), dim=0)
    zero_len = t.zeros_like(lens_slice)
    lens_pad = t.cat((lens_slice, zero_len), dim=0)
    return q_pad, w_pad, lens_pad, bt_pad, 2


def pack_topk_and_candidates(
    shard_topk: Any | None,
    shard_cands: Any | None,
    plan: RowShardPlan,
    topk_width: int,
    cand_width: int = 0,
    *,
    device: Any = None,
    torch_mod: Any = None,
) -> Any:
    """Pack `[valid_rows, topk_width]` (+ optional `[valid_rows, cand_width]`)
    into a contiguous `[plan.chunk_rows, topk_width + cand_width]` int32 tensor.

    Padding rows `[plan.valid_rows : plan.chunk_rows]` are filled with `-1`.
    Zero-copy when `cand_width == 0`, `plan.valid_rows == plan.chunk_rows`, and
    `shard_topk` is already contiguous.
    """
    t = torch if torch_mod is None else torch_mod
    total_cols = topk_width + cand_width
    if plan.valid_rows == 0:
        dev = device if device is not None else shard_topk.device
        return t.full((plan.chunk_rows, total_cols), -1, dtype=t.int32, device=dev)

    assert shard_topk is not None
    valid_topk = shard_topk[: plan.valid_rows, :topk_width]
    if cand_width == 0:
        if plan.valid_rows == plan.chunk_rows:
            return valid_topk.contiguous()
        packed = t.full(
            (plan.chunk_rows, topk_width), -1, dtype=t.int32, device=valid_topk.device
        )
        packed[: plan.valid_rows].copy_(valid_topk)
        return packed

    assert shard_cands is not None
    valid_cands = shard_cands[: plan.valid_rows, :cand_width]
    if plan.valid_rows == plan.chunk_rows:
        return t.cat((valid_topk, valid_cands), dim=-1).contiguous()
    packed = t.full(
        (plan.chunk_rows, total_cols), -1, dtype=t.int32, device=valid_topk.device
    )
    packed[: plan.valid_rows, :topk_width].copy_(valid_topk)
    packed[: plan.valid_rows, topk_width:].copy_(valid_cands)
    return packed


def _extract_pynccl(tp_group: Any) -> Any:
    dev_comm = getattr(tp_group, "device_communicator", None)
    pynccl = getattr(dev_comm, "pynccl_comm", None) if dev_comm is not None else None
    if pynccl is None:
        pynccl = getattr(tp_group, "communicator", None)
    if (
        pynccl is not None
        and getattr(pynccl, "available", True)
        and not getattr(pynccl, "disabled", False)
    ):
        return pynccl
    return None


def all_gather_packed_rows(
    tp_group: Any,
    packed_shard: Any,
    plan: RowShardPlan,
    topk_out: Any,
    cand_out: Any | None = None,
    *,
    topk_width: int = 512,
    torch_mod: Any = None,
) -> None:
    """Gather uniform `[chunk_rows, total_cols]` int32 shards across TP ranks
    and unpack the first `plan.num_rows` rows into `topk_out` (and `cand_out`).

    When non-ragged, `cand_out is None`, PyNCCL is available, and `topk_out` is
    contiguous, gathers directly into `topk_out` with zero extra allocation/copy.
    """
    global _LOGGED_ACTIVE
    t = torch if torch_mod is None else torch_mod
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.warning(
            "DSV41_INDEXER_PACKED_AG_ACTIVE rank=%d world=%d rows=%d chunk=%d "
            "ragged=%s has_cands=%s",
            plan.rank,
            plan.world_size,
            plan.num_rows,
            plan.chunk_rows,
            plan.is_ragged,
            cand_out is not None,
        )

    src = packed_shard.contiguous()
    pynccl = _extract_pynccl(tp_group)

    # Zero-copy fast path: even rows, topk-only, contiguous output buffer.
    if (
        pynccl is not None
        and cand_out is None
        and not plan.is_ragged
        and topk_out.is_contiguous()
        and tuple(topk_out.shape) == (plan.num_rows, topk_width)
        and topk_out.dtype == src.dtype
    ):
        pynccl.all_gather(topk_out, src)
        return

    total_rows = plan.world_size * plan.chunk_rows
    total_cols = src.shape[1]
    if pynccl is not None:
        gathered = t.empty((total_rows, total_cols), dtype=src.dtype, device=src.device)
        pynccl.all_gather(gathered, src)
    else:
        gathered = tp_group.all_gather(src, dim=0)

    valid = gathered[: plan.num_rows]
    if cand_out is None:
        topk_out.copy_(valid[:, :topk_width])
    else:
        topk_out.copy_(valid[:, :topk_width])
        cand_out.copy_(valid[:, topk_width : topk_width + cand_out.shape[1]])
