# SPDX-License-Identifier: Apache-2.0
"""SM80 CUDA C++ radix top-k and 4-way sorted merge for packed int64 keys.

Eliminates PyTorch `int64` `radixSortKVInPlace`/`mbtopk`/`sbtopk` overhead in
`dsv41_block_split.py` and `dsv41_compact_topk.py` with 100% bit-exact (`torch.equal`)
results, zero host sync, `torch.library.custom_op` registration (`torch.compile` and
CUDA-graph safe), and zero retained VRAM.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python CPU test environment
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
EXT_NAME = "_dsv41_topk_u64"
SO_PATH = HERE / f"{EXT_NAME}.so"

SIGN_BIT_U64 = 1 << 63
MASK_U64 = (1 << 64) - 1
RADIX_SHIFTS = (53, 42, 31, 20, 9, 0)
RADIX_BINS = (2048, 2048, 2048, 2048, 2048, 512)
RADIX_MASKS = (0x7FF, 0x7FF, 0x7FF, 0x7FF, 0x7FF, 0x1FF)

_EXT_MOD: Any = None
_EXT_LOAD_ATTEMPTED = False


# ---------------------------------------------------------------------------
# Pure-Python exact mirrors of the SM80 CUDA kernels (for CPU unit tests)
# ---------------------------------------------------------------------------


def _i64_to_ordered_u64_py(v: int) -> int:
    return (v & MASK_U64) ^ SIGN_BIT_U64


def _ordered_u64_to_i64_py(u: int) -> int:
    raw = u ^ SIGN_BIT_U64
    return raw - (1 << 64) if (raw & SIGN_BIT_U64) else raw


def radix_select_u64_py(
    row: Sequence[int],
    k: int,
    *,
    sorted: bool = True,
) -> list[int]:
    """Exact pure-Python mirror of the 6-pass 11-bit MSB radix select kernel."""
    n = len(row)
    if k < 1 or k > n:
        raise ValueError(f"k={k} out of range for row length {n}")

    u_row = [_i64_to_ordered_u64_py(v) for v in row]
    prefix = 0
    prefix_mask = 0
    rem = k
    cur_bucket_cnt = n

    for shift, num_bins, mask in zip(RADIX_SHIFTS, RADIX_BINS, RADIX_MASKS):
        if cur_bucket_cnt == rem:
            break
        hist = [0] * num_bins
        for u in u_row:
            if (u & prefix_mask) == prefix:
                hist[(u >> shift) & mask] += 1

        # Descending exclusive scan to find winning bucket
        excl = 0
        win_bin = 0
        win_cnt = 0
        for b in range(num_bins - 1, -1, -1):
            c = hist[b]
            if excl < rem <= excl + c:
                win_bin = b
                win_cnt = c
                break
            excl += c

        prefix |= win_bin << shift
        prefix_mask |= mask << shift
        rem -= excl
        cur_bucket_cnt = win_cnt

    include_eq = cur_bucket_cnt == rem
    selected: list[int] = []
    for u in u_row:
        masked = u & prefix_mask
        if masked > prefix or (include_eq and masked == prefix):
            selected.append(u)
    while len(selected) < k:
        selected.append(prefix)
    if sorted:
        selected.sort(reverse=True)
    return [_ordered_u64_to_i64_py(u) for u in selected[:k]]


def _merge2_at_py(x: Sequence[int], y: Sequence[int], idx: int) -> int:
    """Exact pure-Python mirror of device `merge2_at` (descending Merge Path)."""
    lo = 0
    hi = idx
    while lo < hi:
        mid = (lo + hi) >> 1
        if x[mid] >= y[idx - 1 - mid]:
            lo = mid + 1
        else:
            hi = mid
    i = lo
    j = idx - i
    return x[i] if x[i] >= y[j] else y[j]


def merge4_sorted_u64_py(runs: Sequence[Sequence[int]], k: int) -> list[int]:
    """Exact pure-Python mirror of the 2-stage Merge Path 4-way merge kernel."""
    if len(runs) != 4:
        raise ValueError(f"expected 4 sorted runs, got {len(runs)}")
    a, b, c, d = runs
    if not (len(a) >= k and len(b) >= k and len(c) >= k and len(d) >= k):
        raise ValueError(f"each run must have length >= k={k}")
    ab = [_merge2_at_py(a, b, idx) for idx in range(k)]
    cd = [_merge2_at_py(c, d, idx) for idx in range(k)]
    return [_merge2_at_py(ab, cd, idx) for idx in range(k)]


def fused_layer20_all_gather_and_merge_py(
    per_rank_top: Sequence[Sequence[Sequence[int]]],
    per_rank_cand: Sequence[Sequence[Sequence[int]]],
) -> tuple[list[list[int]], list[list[int]]]:
    """Pure-Python simulation of fused Layer-20 `all_gather` (512 + 2048 = 2560 int64s).

    Inputs:
      `per_rank_top[r][row]`  : sorted descending list of length `k_top` (512)
      `per_rank_cand[r][row]` : sorted descending list of length `k_cand` (2048)
    Returns `(merged_top, merged_cand)` across all rows.
    """
    world_size = len(per_rank_top)
    if world_size != 4 or len(per_rank_cand) != 4:
        raise ValueError("expected world_size=4")
    rows = len(per_rank_top[0])
    k_top = len(per_rank_top[0][0]) if rows > 0 else 0
    k_cand = len(per_rank_cand[0][0]) if rows > 0 else 0

    # Single fused packed buffer per rank: [rows, k_top + k_cand]
    packed_per_rank = [
        [list(per_rank_top[r][row]) + list(per_rank_cand[r][row]) for row in range(rows)]
        for r in range(world_size)
    ]
    # Single fused all_gather produces [4, rows, k_top + k_cand]
    gathered_packed = packed_per_rank

    merged_top = [
        merge4_sorted_u64_py([gathered_packed[r][row][:k_top] for r in range(4)], k_top)
        for row in range(rows)
    ]
    merged_cand = [
        merge4_sorted_u64_py([gathered_packed[r][row][k_top:] for r in range(4)], k_cand)
        for row in range(rows)
    ]
    return merged_top, merged_cand


# ---------------------------------------------------------------------------
# CUDA Extension Loader & `torch.library.custom_op` Registration
# ---------------------------------------------------------------------------


def load_extension(*, auto_build: bool = False, verbose: bool = False) -> Any | None:
    """Load `_dsv41_topk_u64.so` if present (or build if `auto_build=True`)."""
    global _EXT_MOD, _EXT_LOAD_ATTEMPTED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _EXT_LOAD_ATTEMPTED and not auto_build:
        return None
    _EXT_LOAD_ATTEMPTED = True

    if torch is None:
        return None

    so_path = SO_PATH
    if not so_path.is_file() and (
        auto_build or os.environ.get("DSV41_TOPK_U64_AUTO_BUILD", "0") == "1"
    ):
        from build import build as _build_ext

        so_path = _build_ext(HERE, verbose=verbose)

    if not so_path.is_file():
        return None

    spec = importlib.util.spec_from_file_location(EXT_NAME, str(so_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MOD = mod
    return _EXT_MOD


def is_cuda_ext_available() -> bool:
    return load_extension(auto_build=False) is not None


def _torch_radix_select_fallback(keys_i64: "torch.Tensor", k: int, sorted: bool) -> "torch.Tensor":
    return torch.topk(keys_i64, k, dim=-1, largest=True, sorted=sorted).values


def _torch_merge4_fallback(runs_i64: "torch.Tensor", k: int) -> "torch.Tensor":
    rows = runs_i64.shape[0]
    flat = runs_i64.reshape(rows, 4 * k)
    return torch.topk(flat, k, dim=-1, largest=True, sorted=True).values


if torch is not None and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "dsv41_topk_u64::radix_select_u64",
        mutates_args=(),
        schema="(Tensor keys_i64, int k, bool sorted=True) -> Tensor",
    )
    def _radix_select_u64_op(
        keys_i64: "torch.Tensor", k: int, sorted: bool = True
    ) -> "torch.Tensor":
        ext = load_extension(auto_build=False)
        if ext is not None and keys_i64.is_cuda and 1 <= k <= 2048:
            return ext.radix_select_u64_cuda(keys_i64, int(k), bool(sorted))
        return _torch_radix_select_fallback(keys_i64, int(k), bool(sorted))

    @_radix_select_u64_op.register_fake
    def _radix_select_u64_fake(
        keys_i64: "torch.Tensor", k: int, sorted: bool = True
    ) -> "torch.Tensor":
        return keys_i64.new_empty((keys_i64.shape[0], int(k)))

    @torch.library.custom_op(
        "dsv41_topk_u64::merge4_sorted_u64",
        mutates_args=(),
        schema="(Tensor runs_i64, int k) -> Tensor",
    )
    def _merge4_sorted_u64_op(runs_i64: "torch.Tensor", k: int) -> "torch.Tensor":
        ext = load_extension(auto_build=False)
        if ext is not None and runs_i64.is_cuda and 1 <= k <= 2048:
            return ext.merge4_sorted_u64_cuda(runs_i64, int(k))
        return _torch_merge4_fallback(runs_i64, int(k))

    @_merge4_sorted_u64_op.register_fake
    def _merge4_sorted_u64_fake(runs_i64: "torch.Tensor", k: int) -> "torch.Tensor":
        return runs_i64.new_empty((runs_i64.shape[0], int(k)))

else:
    _radix_select_u64_op = None
    _merge4_sorted_u64_op = None


# ---------------------------------------------------------------------------
# Public Python API + Exactness Checkers + Layer-20 Fused all_gather Helper
# ---------------------------------------------------------------------------


def radix_select_u64(
    keys_i64: "torch.Tensor",
    k: int,
    *,
    sorted: bool = True,
    verify: bool = False,
) -> "torch.Tensor":
    """Exact descending top-`k` of `[rows, N]` int64 keys without index materialization.

    Uses the SM80 CUDA custom op when available on CUDA tensors (`1 <= k <= 2048`),
    falling back seamlessly to `torch.topk` otherwise.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for tensor radix_select_u64")
    if _radix_select_u64_op is not None:
        out = torch.ops.dsv41_topk_u64.radix_select_u64(keys_i64, int(k), bool(sorted))
    else:
        ext = load_extension(auto_build=False)
        if ext is not None and keys_i64.is_cuda and 1 <= k <= 2048:
            out = ext.radix_select_u64_cuda(keys_i64, int(k), bool(sorted))
        else:
            out = _torch_radix_select_fallback(keys_i64, int(k), bool(sorted))

    if verify:
        ref = torch.topk(keys_i64, int(k), dim=-1, largest=True, sorted=True).values
        cmp = out if sorted else torch.sort(out, dim=-1, descending=True).values
        if not torch.equal(cmp, ref):
            raise AssertionError(
                f"radix_select_u64 mismatch vs torch.topk for shape={tuple(keys_i64.shape)}, k={k}"
            )
    return out


def merge4_sorted_u64(
    runs_i64: "torch.Tensor",
    k: int,
    *,
    verify: bool = False,
) -> "torch.Tensor":
    """Exact descending top-`k` merge of 4 descending-sorted runs of length `k`.

    Accepts `[rows, 4, k]` (including zero-copy `gathered.transpose(0, 1)` where
    `stride(-1) == 1`) or `[rows, 4*k]`.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for tensor merge4_sorted_u64")
    if _merge4_sorted_u64_op is not None:
        out = torch.ops.dsv41_topk_u64.merge4_sorted_u64(runs_i64, int(k))
    else:
        ext = load_extension(auto_build=False)
        if ext is not None and runs_i64.is_cuda and 1 <= k <= 2048:
            out = ext.merge4_sorted_u64_cuda(runs_i64, int(k))
        else:
            out = _torch_merge4_fallback(runs_i64, int(k))

    if verify:
        ref = _torch_merge4_fallback(runs_i64, int(k))
        if not torch.equal(out, ref):
            raise AssertionError(
                f"merge4_sorted_u64 mismatch vs torch.topk for shape={tuple(runs_i64.shape)}, k={k}"
            )
    return out


def pack_layer20_local_topk(
    local_top: "torch.Tensor",
    local_top_sub: "torch.Tensor",
) -> "torch.Tensor":
    """Pack `[rows, k_top]` (512) + `[rows, k_cand]` (2048) -> `[rows, 2560]` int64."""
    if local_top.shape[0] != local_top_sub.shape[0]:
        raise ValueError(
            f"row mismatch: local_top={tuple(local_top.shape)}, local_top_sub={tuple(local_top_sub.shape)}"
        )
    return torch.cat((local_top, local_top_sub), dim=-1).contiguous()


def unpack_and_merge_layer20_gathered(
    gathered_packed: "torch.Tensor",
    k_top: int = 512,
    k_cand: int = 2048,
    *,
    verify: bool = False,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Zero-copy slice `[4, rows, k_top + k_cand]` and run `merge4_sorted_u64` on both."""
    if gathered_packed.dim() != 3 or gathered_packed.shape[0] != 4:
        raise ValueError(
            f"expected gathered_packed shape [4, rows, {k_top + k_cand}], got {tuple(gathered_packed.shape)}"
        )
    if gathered_packed.shape[2] != k_top + k_cand:
        raise ValueError(
            f"expected last dim {k_top + k_cand}, got {gathered_packed.shape[2]}"
        )
    # Zero-copy strided views: shape [rows, 4, k], stride(-1) == 1!
    top_runs = gathered_packed[:, :, :k_top].transpose(0, 1)
    cand_runs = gathered_packed[:, :, k_top:].transpose(0, 1)
    merged_top = merge4_sorted_u64(top_runs, k_top, verify=verify)
    merged_cand = merge4_sorted_u64(cand_runs, k_cand, verify=verify)
    return merged_top, merged_cand


def fused_layer20_all_gather_and_merge(
    local_top: "torch.Tensor",
    local_top_sub: "torch.Tensor",
    all_gather_fn: Callable[["torch.Tensor", "torch.Tensor"], None],
    *,
    world_size: int = 4,
    gathered_packed_out: "torch.Tensor | None" = None,
    verify: bool = False,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Fuse Layer-20 `all_gather` of `[local_top (512), local_top_sub (2048)]` into ONE
    `all_gather` of `2560` int64s, then run zero-copy `merge4_sorted_u64` on both.

    Transient per-call allocations only (zero VRAM retained; shared by CUDA graph pool).
    """
    if world_size != 4:
        raise ValueError(f"fused_layer20_all_gather_and_merge requires world_size=4, got {world_size}")
    rows, k_top = local_top.shape
    k_cand = local_top_sub.shape[1]
    packed_local = pack_layer20_local_topk(local_top, local_top_sub)
    if gathered_packed_out is None:
        gathered_packed = torch.empty(
            (world_size, rows, k_top + k_cand),
            dtype=local_top.dtype,
            device=local_top.device,
        )
    else:
        gathered_packed = gathered_packed_out
    all_gather_fn(gathered_packed, packed_local)
    return unpack_and_merge_layer20_gathered(
        gathered_packed, k_top=k_top, k_cand=k_cand, verify=verify
    )
