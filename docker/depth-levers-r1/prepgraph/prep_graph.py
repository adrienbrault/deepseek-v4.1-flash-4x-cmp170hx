# SPDX-License-Identifier: MIT
"""prep-graph-r1: CUDA-graph capture of pure-decode build_attn_metadata().

Eliminates ~2.5-3.5 ms/step of Python/Triton eager metadata prep CPU overhead
between drafter.replay() and target.replay() under ring-dma-fix (`8:drafter`),
where the GPU queue drains to only the ~2.3 ms drafter and otherwise sits idle
for ~3.5-4.1 ms waiting for 20+ tiny metadata kernels to launch from Python.

Every builder called during pure-decode FULL-graph steps (4x SWA, 2x MLA
sparse, 2x Indexer, 1x Compressor) reads only static GPU input buffers and
writes only to pre-allocated static GPU metadata buffers. Capturing the full
build_attn_metadata() call per exact (attn_groups, num_reqs, num_tokens,
query_start_loc_cpu, causal, bucket/ctx, input tensor data_ptrs/strides) key
replays the exact same kernels on the exact same buffers in ~30 us CPU time.

Configuration:
  - DSV41_PREP_GRAPH_SWITCH=<path> (live mtime-checked file for 1-boot A/B)
  - DSV41_PREP_GRAPH=1|0           (static fallback, default "0")
"""
from __future__ import annotations

import logging
import os
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

logger = logging.getLogger("vllm.v1.worker.gpu.attn_utils")

SWITCH_ENV = "DSV41_PREP_GRAPH_SWITCH"
STATIC_ENV = "DSV41_PREP_GRAPH"
_MAX_CACHED_GRAPHS = 24
_MAX_DECODE_QUERY_LEN = 6
_MAX_DECODE_TOKENS = 80


def parse_enabled(raw: str | None) -> bool:
    s = (raw or "").strip().lower()
    return s in ("1", "on", "true", "yes")


@dataclass
class PrepGraphStats:
    hits: int = 0
    warmups: int = 0
    captures: int = 0
    bypasses: int = 0
    failures: int = 0
    evictions: int = 0


@dataclass
class _CapturedEntry:
    graph: Any
    result: dict[str, Any]
    max_seq_objs: list[Any]
    decode_max_seq_objs: list[Any]


def _collect_seq_len_objs(
    attn_metadata: dict[str, Any],
) -> tuple[list[Any], list[Any]]:
    """Collect unique metadata objects with writable max_seq_len fields."""
    seen_ids: set[int] = set()
    max_seq_objs: list[Any] = []
    decode_max_seq_objs: list[Any] = []
    for meta in attn_metadata.values():
        mid = id(meta)
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        if hasattr(meta, "max_seq_len"):
            max_seq_objs.append(meta)
        dec = getattr(meta, "decode", None)
        if dec is not None and id(dec) not in seen_ids and hasattr(dec, "max_seq_len"):
            seen_ids.add(id(dec))
            decode_max_seq_objs.append(dec)
    return max_seq_objs, decode_max_seq_objs


def _resolve_decode_ctx(
    indexer_context_bucket: Any,
    max_seq_len: int,
    seq_lens_cpu_upper_bound: Any,
    num_reqs: int,
) -> tuple[Any, int | None]:
    if indexer_context_bucket is None:
        return None, None
    try:
        from vllm.v1.attention.backends.mla.indexer import (
            SHORT_DECODE_CONTEXT,
            decode_max_seq_len,
        )
    except Exception:
        return (indexer_context_bucket, max_seq_len <= 65536), max_seq_len
    max_dec = decode_max_seq_len(
        indexer_context_bucket,
        max_seq_len,
        seq_lens_cpu_upper_bound,
        num_reqs,
    )
    return (indexer_context_bucket, bool(max_dec <= SHORT_DECODE_CONTEXT)), max_dec


@dataclass
class PrepGraphCache:
    switch_path: str = ""
    enabled: bool = False
    max_entries: int = _MAX_CACHED_GRAPHS
    _mtime_ns: int = -1
    _pool: Any = None
    _capture_stream: Any = None
    _seen: set[Any] = field(default_factory=set)
    _failed: set[Any] = field(default_factory=set)
    _cache: OrderedDict[Any, _CapturedEntry] = field(default_factory=OrderedDict)
    stats: PrepGraphStats = field(default_factory=PrepGraphStats)

    @classmethod
    def from_env(cls) -> PrepGraphCache:
        sw = os.environ.get(SWITCH_ENV, "").strip()
        inst = cls(switch_path=sw)
        if sw:
            logger.info("DSV41_PREP_GRAPH_SWITCH ready path=%s", sw)
            inst.reload_switch()
        else:
            inst.enabled = parse_enabled(os.environ.get(STATIC_ENV, "0"))
            if inst.enabled:
                logger.info("DSV41_PREP_GRAPH enabled")
        return inst

    def reload_switch(self) -> None:
        if not self.switch_path:
            return
        try:
            st = os.stat(self.switch_path)
        except OSError:
            if self._mtime_ns != -2:
                self._mtime_ns = -2
                self._set_enabled(False)
            return
        if st.st_mtime_ns == self._mtime_ns:
            return
        self._mtime_ns = st.st_mtime_ns
        try:
            with open(self.switch_path, "r", encoding="utf-8") as fh:
                en = parse_enabled(fh.read())
        except Exception as exc:
            logger.warning("DSV41_PREP_GRAPH switch parse error, disabling: %s", exc)
            en = False
        self._set_enabled(en)

    def _set_enabled(self, en: bool) -> None:
        if en != self.enabled:
            if self.stats.hits > 0 or self.stats.captures > 0:
                logger.info(
                    "DSV41_PREP_GRAPH stats hits=%d captures=%d warmups=%d "
                    "bypasses=%d failures=%d cached=%d",
                    self.stats.hits,
                    self.stats.captures,
                    self.stats.warmups,
                    self.stats.bypasses,
                    self.stats.failures,
                    len(self._cache),
                )
            self.enabled = en
            logger.info("DSV41_PREP_GRAPH enabled=%s", en)

    def _build_key(
        self,
        *,
        attn_groups: Any,
        num_reqs: int,
        num_tokens: int,
        query_start_loc_gpu: Any,
        query_start_loc_cpu: Any,
        max_query_len: int,
        seq_lens: Any,
        max_seq_len: int,
        block_tables: Sequence[Any],
        slot_mappings: Any,
        seq_lens_cpu_upper_bound: Any,
        dcp_local_seq_lens: Any,
        dcp_local_seq_lens_cpu_upper_bound: Any,
        positions: Any,
        is_prefilling: Any,
        mm_req_doc_ranges: Any,
        model_specific_attn_metadata: Any,
        for_cudagraph_capture: bool,
        causal: Any,
        rswa_prefix_lens: Any,
        ubatch_idx: int,
        fast_prefill: Any,
        indexer_context_bucket: Any,
    ) -> tuple[Any, int | None] | None:
        if (
            for_cudagraph_capture
            or ubatch_idx != 0
            or dcp_local_seq_lens is not None
            or dcp_local_seq_lens_cpu_upper_bound is not None
            or fast_prefill is not None
            or mm_req_doc_ranges
            or positions is None
            or num_reqs <= 0
            or num_tokens <= 0
            or max_query_len > _MAX_DECODE_QUERY_LEN
            or num_tokens > _MAX_DECODE_TOKENS
        ):
            return None
        if rswa_prefix_lens is not None and rswa_prefix_lens.shape[0] < num_reqs:
            return None
        if is_prefilling is not None and bool(is_prefilling.any()):
            return None
        # Uniform decode batches only (num_reqs * max_query_len == num_tokens):
        # avoids variable-length repeat_interleave temp allocations in the
        # private CUDA graph pool and keeps VRAM overhead <15 MiB.
        if num_reqs * max_query_len != num_tokens:
            return None

        # Only capture if causal is a bool or Mapping[int, bool] (never GPU tensor).
        if isinstance(causal, bool):
            causal_key: Any = causal
        elif isinstance(causal, Mapping):
            causal_key = tuple(sorted(causal.items()))
        else:
            return None

        # Only capture when model_specific_attn_metadata is None or ReplayAttnMetadata.
        replay_ptr = 0
        if model_specific_attn_metadata is not None:
            rs = getattr(model_specific_attn_metadata, "replay_start", None)
            if rs is None or type(model_specific_attn_metadata).__name__ != "ReplayAttnMetadata":
                return None
            replay_ptr = int(rs.data_ptr())

        ctx_key, max_dec_seq = _resolve_decode_ctx(
            indexer_context_bucket, max_seq_len, seq_lens_cpu_upper_bound, num_reqs
        )
        qsl_bytes = query_start_loc_cpu[: num_reqs + 1].numpy().tobytes()
        bt_sig = tuple(
            (int(bt.data_ptr()), tuple(bt.shape), tuple(bt.stride()))
            for bt in block_tables
        )
        key = (
            id(attn_groups),
            num_reqs,
            num_tokens,
            max_query_len,
            qsl_bytes,
            causal_key,
            ctx_key,
            int(query_start_loc_gpu.data_ptr()),
            tuple(query_start_loc_gpu.shape),
            int(seq_lens.data_ptr()),
            tuple(seq_lens.shape),
            int(slot_mappings.data_ptr()),
            tuple(slot_mappings.shape),
            tuple(slot_mappings.stride()),
            int(positions.data_ptr()),
            tuple(positions.shape),
            bt_sig,
            replay_ptr,
            int(rswa_prefix_lens.data_ptr()) if rswa_prefix_lens is not None else 0,
        )
        return key, max_dec_seq

    def maybe_run(
        self,
        eager_fn: Callable[[], dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.switch_path:
            self.reload_switch()
        if not self.enabled or torch is None or not torch.cuda.is_available():
            return eager_fn()
        if torch.cuda.is_current_stream_capturing():
            return eager_fn()

        built = self._build_key(**kwargs)
        if built is None:
            self.stats.bypasses += 1
            return eager_fn()
        key, max_dec_seq = built
        if key in self._failed:
            self.stats.bypasses += 1
            return eager_fn()

        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
            entry.graph.replay()
            max_seq_len = kwargs["max_seq_len"]
            for m in entry.max_seq_objs:
                m.max_seq_len = max_seq_len
            if max_dec_seq is not None:
                for d in entry.decode_max_seq_objs:
                    d.max_seq_len = max_dec_seq
            self.stats.hits += 1
            return entry.result

        # First sight of this shape: run eager to warm JIT + lazy buffer allocs.
        if key not in self._seen:
            self._seen.add(key)
            self.stats.warmups += 1
            return eager_fn()

        # Second sight: capture into a tiny private-pool CUDA graph, then replay.
        try:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                g,
                pool=self._pool,
                stream=self._capture_stream,
                capture_error_mode="thread_local",
            ):
                result = eager_fn()
            g.replay()
            max_seq_objs, decode_max_seq_objs = _collect_seq_len_objs(result)
            if len(self._cache) >= self.max_entries:
                self._cache.popitem(last=False)
                self.stats.evictions += 1
            self._cache[key] = _CapturedEntry(
                graph=g,
                result=result,
                max_seq_objs=max_seq_objs,
                decode_max_seq_objs=decode_max_seq_objs,
            )
            self.stats.captures += 1
            return result
        except Exception as exc:
            self._failed.add(key)
            self.stats.failures += 1
            logger.warning(
                "DSV41_PREP_GRAPH capture failed for num_reqs=%s num_tokens=%s "
                "(falling back to eager): %s",
                kwargs.get("num_reqs"),
                kwargs.get("num_tokens"),
                exc,
            )
            return eager_fn()


_GLOBAL_CACHE: PrepGraphCache | None = None


def get_prep_graph_cache() -> PrepGraphCache:
    global _GLOBAL_CACHE
    if _GLOBAL_CACHE is None:
        _GLOBAL_CACHE = PrepGraphCache.from_env()
    return _GLOBAL_CACHE
