# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave 3B (`compact-topk-r1`): bit-identical compact 16K top-512 + shared plan.

Replaces the sparse-reader dense `[rows, 262K..524K]` FP32 logit materialization
and full-width top-512 (`k1b` / `wide-topk`) on DeepSeek-V4.1-Flash reader layers
(24, 28, 32, 36) with:
  1. Per-step shared candidate plan across the 4 reader layers (CUDA-graph safe:
     rebuilds unconditionally on the first reader layer of every step/replay).
  2. Compact `512 + 16,384 = 16,896`-column packed `int64` key buffer directly
     encoding `(selection_key(score) << 31) | (COL_MASK - col)`, where slots
     `0..511` hold earliest-`-inf` placeholders overwritten in-place when any
     column `< 512` is scored.

Default-off behind `DSV41_COMPACT_READER_TOPK=1`.
"""

from __future__ import annotations

import logging
import os
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python CPU test environment
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

SWITCH = "DSV41_COMPACT_READER_TOPK"

CANDIDATES = 2048
SUBPAGE = 8
PAGE = 128
PHASES = PAGE // SUBPAGE  # 16
GRID_TILES = CANDIDATES // PHASES  # 128
TOPK = 512
MAX_SCORED = CANDIDATES * SUBPAGE  # 16,384
COMPACT_WIDTH = TOPK + MAX_SCORED  # 16,896
READER_LAYERS = (24, 28, 32, 36)

SHORT_WIDTH = 262_144
MIN_WIDE_ROWS = 12
MIN_SHORT_ROWS = 12

COL_MASK = 0x7FFFFFFF
SIGN_BIT_U32 = 0x80000000
ALL_BITS_U32 = 0xFFFFFFFF
NINF_BITS_U32 = 0xFF800000
NINF_KEY_U32 = 0x007FFFFF
NEG_ZERO_KEY_U32 = 0x7FFFFFFF
POS_ZERO_KEY_U32 = 0x80000000
NAN_KEY_U32 = 0xFFFFFFFF

_KERNELS = None
_LOGGED_ACTIVE = False


def is_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True iff `DSV41_COMPACT_READER_TOPK=1` (default-off)."""
    env = os.environ if environ is None else environ
    raw = env.get(SWITCH, "0")
    if raw not in ("0", "1"):
        raise ValueError(f"invalid {SWITCH}={raw!r}; expected '0' or '1'")
    return raw == "1"


def should_use_compact_topk(rows: int, width: int, topk: int = TOPK) -> bool:
    """Strict dispatch gate: activate ONLY on winning cells from Opera microbench.

    - L384 / WIDE (`width > 262_144`): wins at `rows >= 16` (+150..+801 us, 1.15x-1.91x).
    - L240 / SHORT (`width <= 262_144`): wins at `rows >= 20` (+46..+759 us, 1.04x-1.86x).
    - Zero regression on rows=6/12/16(L240)/18(L240).
    """
    if topk != TOPK or rows <= 0 or width <= 0:
        return False
    return (width > SHORT_WIDTH and rows >= MIN_WIDE_ROWS) or (rows >= MIN_SHORT_ROWS)


def parse_layer_idx(layer_name: str | None) -> int | None:
    """Extract integer layer id from a vLLM layer name (e.g. 'model.layers.24.self_attn...')."""
    if not layer_name:
        return None
    parts = str(layer_name).split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def eligible(
    q: Any,
    kv_cache: Any,
    candidates: Any,
    candidate_block_size: int,
    width: int,
    topk: int = TOPK,
) -> bool:
    """Match `dsv41_indexer_sparse.eligible` plus `topk == 512`."""
    if torch is None:
        return False
    return (
        topk == TOPK
        and candidates is not None
        and candidate_block_size == SUBPAGE
        and q.shape[1:] == (1, 32, 128)
        and q.dtype == torch.float8_e4m3fn
        and kv_cache.shape[1:] == (PAGE, 1, 132)
        and kv_cache.dtype == torch.uint8
        and candidates.shape == (q.shape[0], CANDIDATES)
        and candidates.dtype == torch.int32
        and 131_072 <= width <= 524_288
    )


# ---------------------------------------------------------------------------
# Pure-Python bit-exact model (shared by CPU unit tests)
# ---------------------------------------------------------------------------


def fp32_to_bits_py(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def selection_key_py(bits: int) -> int:
    """Exact `k1b`/`wide_topk` `selection_key(uint32_t bits)`."""
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return NAN_KEY_U32
    return bits ^ (ALL_BITS_U32 if (bits & SIGN_BIT_U32) else SIGN_BIT_U32)


def cub_key_py(bits: int) -> int:
    """Exact CCCL 3.0.1 `BlockRadixSort<float>::SortDescending` key."""
    if (bits & 0x7FFFFFFF) == 0:
        bits = 0
    return bits ^ (ALL_BITS_U32 if (bits & SIGN_BIT_U32) else SIGN_BIT_U32)


def pack_key_py(bits: int, col: int) -> int:
    """Pack `(selection_key(bits), col)` into a non-negative signed int64."""
    return (selection_key_py(bits) << 31) | (COL_MASK - col)


def unpack_col_py(key: int) -> int:
    return COL_MASK - (key & COL_MASK)


def pack_candidates_py(
    candidates_row: Sequence[int],
    length: int,
    width: int,
    table_cols: int,
    *,
    k_cands: int = CANDIDATES,
    page: int = PAGE,
    sub: int = SUBPAGE,
) -> tuple[list[int], list[int], int]:
    """Pure-Python equivalent of `_pack_candidates` for one row."""
    phases = page // sub
    nblocks = (width + sub - 1) // sub
    phase_stride = 2 * (1 << (nblocks - 1).bit_length()) if nblocks > 0 else 2
    visible = min(min(length, width), table_cols * page)
    last = (width - 1) // sub if width > 0 else 0

    keys: list[int] = []
    counts = [0] * (2 * phases)
    for slot in range(k_cands):
        block = candidates_row[slot] if slot < len(candidates_row) else -1
        edge = 1 if block > last else 0
        if edge:
            block = last
        valid = (block >= 0) and ((width <= visible) if edge else (block * sub < visible))
        phase = (block % phases) if valid else phases
        counts[phase] += 1
        key = (phase * phase_stride + 2 * block + edge) if valid else (phases * phase_stride)
        keys.append(key)

    keys.sort()
    limits = [0]
    acc = 0
    for p in range(phases):
        acc += counts[p]
        limits.append(acc)
    return keys, limits, phase_stride


def compact_topk_py(
    scores_by_col: Mapping[int, int] | Sequence[int],
    candidates_row: Sequence[int],
    length: int,
    width: int,
    table_cols: int,
    *,
    k_cands: int = CANDIDATES,
    topk: int = TOPK,
    page: int = PAGE,
    sub: int = SUBPAGE,
) -> list[int]:
    """Pure-Python bit-exact simulation of `_pack_candidates` + compact 16K top-512.

    `scores_by_col` maps `col -> fp32 uint32 bits` (or is a sequence indexed by `col`).
    """
    phases = page // sub
    plan, limits, phase_stride = pack_candidates_py(
        candidates_row, length, width, table_cols, k_cands=k_cands, page=page, sub=sub
    )
    compact_width = topk + k_cands * sub
    compact_keys = [0] * compact_width
    for c in range(topk):
        compact_keys[c] = (NINF_KEY_U32 << 31) | (COL_MASK - c)

    for p in range(phases):
        start, stop = limits[p], limits[p + 1]
        for idx in range(start, stop):
            key = plan[idx]
            prev = plan[idx - 1] if idx > start else -2
            if (key // 2) == (prev // 2):
                continue
            block = (key % phase_stride) // 2
            is_edge = (key & 1) == 1
            for s in range(sub):
                col = block * sub + s
                if col >= length or col >= width:
                    continue
                if is_edge and col != width - 1:
                    continue
                bits = scores_by_col[col]
                packed = pack_key_py(bits, col)
                dst = col if col < topk else (topk + idx * sub + s)
                compact_keys[dst] = packed

    top_keys = sorted(compact_keys, reverse=True)[:topk]
    cutoff = top_keys[-1] >> 31
    if cutoff < NEG_ZERO_KEY_U32:
        promoted = [
            (k + (1 << 31)) if (k >> 31) == NEG_ZERO_KEY_U32 else k
            for k in top_keys
        ]
        if promoted != top_keys:
            promoted.sort(reverse=True)
            top_keys = promoted

    return [
        unpack_col_py(top_keys[i]) if i < length else -1
        for i in range(topk)
    ]


def incumbent_dense_topk_py(
    scores_by_col: Mapping[int, int] | Sequence[int],
    candidates_row: Sequence[int],
    length: int,
    width: int,
    table_cols: int,
    *,
    k_cands: int = CANDIDATES,
    topk: int = TOPK,
    page: int = PAGE,
    sub: int = SUBPAGE,
) -> list[int]:
    """Exact incumbent reference: dense `-inf`-filled logits + `k1b`/`wide_topk`."""
    dense = [NINF_BITS_U32] * width
    visible = min(min(length, width), table_cols * page)
    last = (width - 1) // sub if width > 0 else 0
    seen_regular: set[int] = set()
    seen_edge: set[int] = set()

    for slot in range(min(k_cands, len(candidates_row))):
        raw_block = candidates_row[slot]
        edge = raw_block > last
        block = last if edge else raw_block
        valid = (block >= 0) and ((width <= visible) if edge else (block * sub < visible))
        if not valid:
            continue
        if edge:
            seen_edge.add(block)
        else:
            seen_regular.add(block)

    for block in seen_regular:
        for s in range(sub):
            col = block * sub + s
            if col < length and col < width:
                dense[col] = scores_by_col[col]
    for block in seen_edge:
        if block in seen_regular:
            continue
        col = width - 1
        if 0 <= col < length and col < width:
            dense[col] = scores_by_col[col]

    # Exact `k1b`/`wide_topk` `gather_full` + `final_sort` + `store_indices`.
    clamped_len = max(0, min(length, width))
    bound = max(topk, width)
    prefix = [dense[c] if c < clamped_len else NINF_BITS_U32 for c in range(bound)]
    sel_keys = [selection_key_py(v) for v in prefix]
    cutoff = sorted(sel_keys, reverse=True)[topk - 1]
    strict = [(prefix[i], i) for i in range(bound) if sel_keys[i] > cutoff]
    equal = [(prefix[i], i) for i in range(bound) if sel_keys[i] == cutoff]
    selected = strict + equal[: topk - len(strict)]
    selected.sort(key=lambda pair: cub_key_py(pair[0]), reverse=True)
    return [selected[i][1] if i < length else -1 for i in range(topk)]


# ---------------------------------------------------------------------------
# CUDA-graph-safe shared candidate plan across the 4 reader layers
# ---------------------------------------------------------------------------


@dataclass
class CandidatePlan:
    """Packed candidate plan built once on the first reader layer of a step."""

    plan: Any  # torch.Tensor [rows, CANDIDATES] int32
    limits: Any  # torch.Tensor [rows, PHASES + 1] int32
    phase_stride: int
    rows: int
    width: int
    table_cols: int
    candidates_ptr: int
    lengths_ptr: int
    device: Any


def _tensor_ptr(tensor: Any) -> int:
    if hasattr(tensor, "data_ptr"):
        return int(tensor.data_ptr())
    return id(tensor)


def _tensor_device(tensor: Any) -> Any:
    return getattr(tensor, "device", "cpu")


class ReaderPlanCoordinator:
    """CUDA-graph-safe per-step plan reuse across reader layers (24, 28, 32, 36).

    Inside a CUDA graph, `candidates` and `lengths` are updated IN-PLACE at the
    same device addresses on every replay. Therefore pointer equality alone MUST
    NOT skip `_pack_candidates` across steps. Instead:
      - With explicit `layer_idx`: rebuilds unconditionally on `first_reader_layer`
        (default 24), and reuses on subsequent distinct reader layers in the same
        step iff `(rows, width, table_cols, candidates_ptr, lengths_ptr, device)`
        match. Rebuilds safely if a layer repeats or any metadata differs.
      - Without `layer_idx` (`layer_idx=None`): rebuilds every `num_reader_layers`
        calls (0, 4, 8, ...), or whenever metadata differs or `reset()` is called.
    """

    def __init__(
        self,
        reader_layers: Sequence[int] = READER_LAYERS,
        num_reader_layers: int | None = None,
    ) -> None:
        if not reader_layers:
            raise ValueError("reader_layers must be non-empty")
        self.reader_layers = tuple(reader_layers)
        self.first_reader_layer = self.reader_layers[0]
        self.last_reader_layer = self.reader_layers[-1]
        self.num_reader_layers = (
            len(self.reader_layers) if num_reader_layers is None else int(num_reader_layers)
        )
        if self.num_reader_layers <= 0:
            raise ValueError("num_reader_layers must be positive")
        self._cached: CandidatePlan | None = None
        self._seen_layers: set[int] = set()
        self._cycle_count: int = 0

    @property
    def has_cached_plan(self) -> bool:
        return self._cached is not None

    def reset(self) -> None:
        self._cached = None
        self._seen_layers.clear()
        self._cycle_count = 0

    def _matches(
        self,
        cached: CandidatePlan,
        rows: int,
        width: int,
        table_cols: int,
        candidates_ptr: int,
        lengths_ptr: int,
        device: Any,
    ) -> bool:
        return (
            cached.rows == rows
            and cached.width == width
            and cached.table_cols == table_cols
            and cached.candidates_ptr == candidates_ptr
            and cached.lengths_ptr == lengths_ptr
            and cached.device == device
        )

    def should_rebuild(
        self,
        rows: int,
        width: int,
        table_cols: int,
        candidates_ptr: int,
        lengths_ptr: int,
        device: Any,
        layer_idx: int | None = None,
        force_rebuild: bool = False,
    ) -> bool:
        if force_rebuild or self._cached is None:
            return True
        if not self._matches(
            self._cached, rows, width, table_cols, candidates_ptr, lengths_ptr, device
        ):
            return True
        if layer_idx is not None:
            if layer_idx == self.first_reader_layer:
                return True
            if layer_idx in self._seen_layers:
                return True
            return False
        return self._cycle_count >= self.num_reader_layers

    def record_build(self, plan: CandidatePlan, layer_idx: int | None = None) -> CandidatePlan:
        self._cached = plan
        self._seen_layers.clear()
        if layer_idx is not None:
            self._seen_layers.add(layer_idx)
        self._cycle_count = 1
        # Release immediately if this is a 1-layer configuration (0 bytes retained).
        if self.num_reader_layers == 1 or (
            layer_idx is not None and layer_idx == self.last_reader_layer
        ):
            self.reset()
        return plan

    def record_reuse(self, layer_idx: int | None = None) -> CandidatePlan:
        assert self._cached is not None
        plan = self._cached
        if layer_idx is not None:
            self._seen_layers.add(layer_idx)
        self._cycle_count += 1
        # Release references immediately after the final reader layer of the step
        # so 0 MiB is retained between steps or during 300K deep prefill.
        if (
            self._cycle_count >= self.num_reader_layers
            or (layer_idx is not None and layer_idx == self.last_reader_layer)
        ):
            self.reset()
        return plan

    def get_or_build(
        self,
        candidates: Any,
        lengths: Any,
        width: int,
        table_cols: int,
        builder: Any,
        *,
        rows: int | None = None,
        layer_idx: int | None = None,
        force_rebuild: bool = False,
    ) -> tuple[CandidatePlan, bool]:
        """Return `(CandidatePlan, rebuilt)`."""
        n_rows = int(candidates.shape[0]) if rows is None else int(rows)
        c_ptr = _tensor_ptr(candidates)
        l_ptr = _tensor_ptr(lengths)
        dev = _tensor_device(candidates)
        if self.should_rebuild(
            n_rows, width, table_cols, c_ptr, l_ptr, dev, layer_idx=layer_idx, force_rebuild=force_rebuild
        ):
            plan = builder(candidates, lengths, width, table_cols)
            return self.record_build(plan, layer_idx=layer_idx), True
        return self.record_reuse(layer_idx=layer_idx), False


_DEFAULT_COORDINATOR = ReaderPlanCoordinator()


def reset_reader_plan_cache() -> None:
    _DEFAULT_COORDINATOR.reset()


# ---------------------------------------------------------------------------
# GPU Triton kernels + compact top-512 runtime
# ---------------------------------------------------------------------------


def _get_kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    from vllm.triton_utils import tl, triton
    from vllm.v1.attention.ops.mqa_logits_triton import _decode_e4m3fn_bf16_lut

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

        last = (width - 1) // SUB
        edge = block > last
        block = tl.minimum(block, last)
        valid = (block >= 0) & tl.where(edge, width <= visible, block * SUB < visible)
        phase = tl.where(valid, block % PHASES, PHASES)
        key = tl.where(valid, phase * PHASE_STRIDE + 2 * block + edge, PHASES * PHASE_STRIDE)
        ordered = tl.sort(key, descending=False)
        tl.store(plan + row * K + slots, ordered)

        counts = tl.histogram(phase, 2 * PHASES)
        ends = tl.cumsum(counts)
        phases = tl.arange(0, 2 * PHASES)
        tl.store(limits + row * (PHASES + 1) + phases + 1, ends, phases < PHASES)
        tl.store(limits + row * (PHASES + 1), 0)

    @triton.jit
    def _init_compact_keys(
        compact_keys_ptr,
        stride_ck_row,
        TOPK: tl.constexpr,
        TILE: tl.constexpr,
    ):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * TILE + tl.arange(0, TILE)
        # Slots [0, TOPK) hold earliest -inf placeholders; [TOPK, COMPACT_WIDTH) hold 0 (invalid).
        ninf_key = (tl.full([TILE], 0x007FFFFF, dtype=tl.int64) << 31) | (0x7FFFFFFF - offs).to(tl.int64)
        vals = tl.where(offs < TOPK, ninf_key, tl.zeros([TILE], dtype=tl.int64))
        tl.store(compact_keys_ptr + row * stride_ck_row + offs, vals)

    @triton.jit
    def _reduce_scores(q, k, scales, weights):
        s = tl.dot(q, tl.trans(k)) * scales[None, :]
        s = tl.where(s > 0, s, 0.0) * weights[:, None]
        return tl.sum(s, axis=0)

    @triton.jit
    def _score_packed_compact(
        q_ptr, kv_fp8_ptr, kv_scale_ptr, weights_ptr, fp8_lut_ptr,
        context_lens_ptr, block_tables_ptr, compact_keys_ptr, plan, limits,
        stride_q_b, stride_q_h, stride_q_d,
        stride_kvf_block, stride_kvf_s, stride_kvf_d,
        stride_kvs_block, stride_kvs_s, stride_w_t, stride_w_h,
        stride_bt_b, stride_bt_k, stride_ck_row,
        width,
        K: tl.constexpr, PAGE: tl.constexpr, SUB: tl.constexpr,
        PHASES: tl.constexpr, PHASE_STRIDE: tl.constexpr, GRID_TILES: tl.constexpr,
        TOPK: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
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

            # Exact `k1b`/`wide_topk` selection_key encoding (handles -0.0, +0.0, -inf, NaN).
            bits_u = out.to(tl.uint32, bitcast=True)
            is_nan = (bits_u & 0x7FFFFFFF) > 0x7F800000
            sign_neg = (bits_u & 0x80000000) != 0
            xor_mask = tl.where(
                sign_neg,
                tl.full([PAGE], 0xFFFFFFFF, dtype=tl.uint32),
                tl.full([PAGE], 0x80000000, dtype=tl.uint32),
            )
            u32 = tl.where(is_nan, tl.full([PAGE], 0xFFFFFFFF, dtype=tl.uint32), bits_u ^ xor_mask)
            inv_col = (0x7FFFFFFF - k_offset).to(tl.int64)
            packed_key = (u32.to(tl.int64) << 31) | inv_col

            # Columns < 512 overwrite their -inf placeholder in-place; columns >= 512
            # write to their unique bijection slot in [512, 512 + 16384).
            dst_col = tl.where(k_offset < TOPK, k_offset, TOPK + index * SUB + (offs_n % SUB))
            tl.store(compact_keys_ptr + row * stride_ck_row + dst_col, packed_key, mask=keep)

    @triton.jit
    def _finalize_topk_512(
        top_keys_ptr,
        lengths_ptr,
        out_ptr,
        stride_tk_row,
        stride_out_row,
        next_n: tl.constexpr,
        PER_ROW: tl.constexpr,
        TOPK: tl.constexpr,
    ):
        row = tl.program_id(0)
        slots = tl.arange(0, TOPK)
        keys = tl.load(top_keys_ptr + row * stride_tk_row + slots)

        # Match CCCL 3.0.1 BlockRadixSort<float> zero-sign normalization in final_sort:
        # if any -0.0 (u32 == 0x7FFFFFFF) is strictly above the 512th cutoff, promote it
        # to +0.0's sort key (0x80000000) so +0.0 and -0.0 interleave in col ASC order.
        cutoff_key = tl.load(top_keys_ptr + row * stride_tk_row + (TOPK - 1))
        cutoff_u32 = cutoff_key >> 31
        u32 = keys >> 31
        promote = (u32 == 0x7FFFFFFF) & (cutoff_u32 < 0x7FFFFFFF)
        if tl.sum(promote.to(tl.int32), axis=0) > 0:
            step = tl.full([TOPK], 0x80000000, dtype=tl.int64)
            keys = tl.where(promote, keys + step, keys)
            keys = tl.sort(keys, descending=True)

        cols = (0x7FFFFFFF - (keys & 0x7FFFFFFF)).to(tl.int32)
        if PER_ROW:
            end = tl.load(lengths_ptr + row)
        else:
            grp = row // next_n
            rem = next_n - 1 - (row % next_n)
            end = tl.maximum(0, tl.load(lengths_ptr + grp) - rem)
        out = tl.where(slots < end, cols, -1)
        tl.store(out_ptr + row * stride_out_row + slots, out)

    _KERNELS = (_pack_candidates, _init_compact_keys, _score_packed_compact, _finalize_topk_512)
    return _KERNELS


def _cache_views(kv_cache: "torch.Tensor", dim: int):
    pages = kv_cache.shape[0]
    flat = kv_cache.view(pages, -1)
    k_end = PAGE * dim
    keys = flat[:, :k_end].as_strided((pages, PAGE, dim), (flat.stride(0), dim, 1))
    return keys, flat[:, k_end:].view(torch.float32)


def build_candidate_plan(
    candidates: "torch.Tensor",
    lengths: "torch.Tensor",
    width: int,
    table_cols: int,
    *,
    plan: "torch.Tensor | None" = None,
    limits: "torch.Tensor | None" = None,
) -> CandidatePlan:
    """Launch `_pack_candidates` once and return a `CandidatePlan`."""
    from vllm.triton_utils import triton

    pack_kernel, _, _, _ = _get_kernels()
    rows = candidates.shape[0]
    device = candidates.device
    if plan is None:
        plan = torch.empty((rows, CANDIDATES), dtype=torch.int32, device=device)
    if limits is None:
        limits = torch.empty((rows, PHASES + 1), dtype=torch.int32, device=device)
    phase_stride = 2 * triton.next_power_of_2(triton.cdiv(width, SUBPAGE))
    if rows > 0:
        pack_kernel[(rows,)](
            candidates, lengths, plan, limits,
            *candidates.stride(), width, table_cols,
            K=CANDIDATES, PAGE=PAGE, SUB=SUBPAGE, PHASES=PHASES, PHASE_STRIDE=phase_stride,
            num_warps=4,
        )
    return CandidatePlan(
        plan=plan,
        limits=limits,
        phase_stride=phase_stride,
        rows=rows,
        width=width,
        table_cols=table_cols,
        candidates_ptr=int(candidates.data_ptr()),
        lengths_ptr=int(lengths.data_ptr()),
        device=device,
    )


def compact_select_topk_from_keys(
    compact_keys: "torch.Tensor",
    lengths: "torch.Tensor",
    topk_indices_out: "torch.Tensor | None" = None,
    *,
    next_n: int = 1,
) -> "torch.Tensor":
    """Select top-512 indices from packed `compact_keys` `[rows, COMPACT_WIDTH]` int64."""
    rows = compact_keys.shape[0]
    if topk_indices_out is None:
        topk_indices_out = torch.empty((rows, TOPK), dtype=torch.int32, device=compact_keys.device)
    if rows == 0:
        return topk_indices_out

    top_keys = None
    if compact_keys.is_cuda:
        try:
            import dsv41_topk_u64 as _u64
            if _u64.load_extension(auto_build=False) is not None:
                top_keys = _u64.radix_select_u64(compact_keys, TOPK, sorted=True)
        except Exception:
            top_keys = None
    if top_keys is None:
        top_keys = torch.topk(compact_keys, TOPK, dim=-1, largest=True, sorted=True).values
    if compact_keys.is_cuda:
        _, _, _, finalize_kernel = _get_kernels()
        per_row = lengths.numel() == rows
        finalize_kernel[(rows,)](
            top_keys,
            lengths,
            topk_indices_out,
            top_keys.stride(0),
            topk_indices_out.stride(0),
            next_n=next_n,
            PER_ROW=per_row,
            TOPK=TOPK,
            num_warps=4,
        )
        return topk_indices_out

    # Pure PyTorch CPU fallback for CPU tensor tests.
    u32 = top_keys >> 31
    cutoff = u32[:, -1:]
    promote = (u32 == NEG_ZERO_KEY_U32) & (cutoff < NEG_ZERO_KEY_U32)
    if bool(promote.any()):
        top_keys = torch.where(promote, top_keys + (1 << 31), top_keys)
        top_keys = torch.sort(top_keys, dim=-1, descending=True).values
    cols = (COL_MASK - (top_keys & COL_MASK)).to(torch.int32)
    if lengths.numel() == rows:
        ends = lengths.to(torch.int32)
    else:
        row_ids = torch.arange(rows, device=lengths.device)
        ends = torch.clamp(lengths[row_ids // next_n] - (next_n - 1 - (row_ids % next_n)), min=0).to(torch.int32)
    slots = torch.arange(TOPK, dtype=torch.int32, device=compact_keys.device).unsqueeze(0)
    topk_indices_out.copy_(torch.where(slots < ends.unsqueeze(1), cols, cols.new_full((), -1)))
    return topk_indices_out


def compact_sparse_reader_topk(
    q: "torch.Tensor",
    kv_cache: "torch.Tensor",
    weights: "torch.Tensor",
    lengths: "torch.Tensor",
    block_tables: "torch.Tensor",
    width: int,
    candidates: "torch.Tensor",
    topk_indices_out: "torch.Tensor | None" = None,
    *,
    layer_idx: int | None = None,
    plan_coordinator: ReaderPlanCoordinator | None = None,
    step_plan: CandidatePlan | None = None,
    next_n: int = 1,
    return_plan: bool = False,
) -> "torch.Tensor | tuple[torch.Tensor, CandidatePlan]":
    """Score sparse candidates into compact 16K buffer and select exact top-512.

    CUDA-graph safe:
      - If `step_plan` is supplied, reuses it directly (caller owns step boundary).
      - Else uses `plan_coordinator` (or module default `_DEFAULT_COORDINATOR`),
        which rebuilds unconditionally on the first reader layer (`layer_idx=24`
        or cycle index 0) and reuses across the remaining 3 reader layers.
    """
    global _LOGGED_ACTIVE
    from vllm.v1.attention.ops.mqa_logits_triton import _get_e4m3fn_bf16_lut

    rows, _, heads, dim = q.shape
    if not _LOGGED_ACTIVE and rows > 0:
        _LOGGED_ACTIVE = True
        rank = 0
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                rank = int(dist.get_rank())
        except Exception:
            rank = 0
        logger.warning(
            "DSV41_COMPACT_TOPK_ACTIVE rank=%d rows=%d width=%d layer=%s",
            rank,
            rows,
            width,
            layer_idx,
        )
    if topk_indices_out is None:
        topk_indices_out = torch.empty((rows, TOPK), dtype=torch.int32, device=q.device)
    if rows == 0:
        if return_plan:
            empty_plan = CandidatePlan(
                plan=torch.empty((0, CANDIDATES), dtype=torch.int32, device=q.device),
                limits=torch.empty((0, PHASES + 1), dtype=torch.int32, device=q.device),
                phase_stride=2,
                rows=0,
                width=width,
                table_cols=block_tables.shape[1],
                candidates_ptr=int(candidates.data_ptr()),
                lengths_ptr=int(lengths.data_ptr()),
                device=q.device,
            )
            return topk_indices_out, empty_plan
        return topk_indices_out

    if step_plan is not None:
        cplan = step_plan
    else:
        coord = _DEFAULT_COORDINATOR if plan_coordinator is None else plan_coordinator
        cplan, _ = coord.get_or_build(
            candidates,
            lengths,
            width,
            block_tables.shape[1],
            build_candidate_plan,
            rows=rows,
            layer_idx=layer_idx,
        )

    _, init_kernel, score_kernel, _ = _get_kernels()
    compact_keys = torch.empty((rows, COMPACT_WIDTH), dtype=torch.int64, device=q.device)
    init_kernel[(rows, COMPACT_WIDTH // PAGE)](
        compact_keys,
        compact_keys.stride(0),
        TOPK=TOPK,
        TILE=PAGE,
        num_warps=4,
    )

    kv_byte, kv_scale = _cache_views(kv_cache, dim)
    q_byte = q.view(torch.uint8)
    lut = _get_e4m3fn_bf16_lut(q.device)

    score_kernel[(rows, GRID_TILES)](
        q_byte, kv_byte, kv_scale, weights, lut,
        lengths, block_tables, compact_keys, cplan.plan, cplan.limits,
        q_byte.stride(0), q_byte.stride(2), q_byte.stride(3),
        *kv_byte.stride(), *kv_scale.stride(), *weights.stride(),
        *block_tables.stride(), compact_keys.stride(0), width,
        K=CANDIDATES, PAGE=PAGE, SUB=SUBPAGE, PHASES=PHASES,
        PHASE_STRIDE=cplan.phase_stride, GRID_TILES=GRID_TILES,
        TOPK=TOPK, BLOCK_H=heads, BLOCK_D=dim,
        num_warps=4, num_stages=2,
    )

    compact_select_topk_from_keys(compact_keys, lengths, topk_indices_out, next_n=next_n)
    if return_plan:
        return topk_indices_out, cplan
    return topk_indices_out
