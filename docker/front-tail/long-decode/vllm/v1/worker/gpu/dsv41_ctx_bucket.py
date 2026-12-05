# SPDX-License-Identifier: Apache-2.0
"""Decode-context selection for the r18b Ampere target."""
import os
from dataclasses import replace
from enum import Enum, auto


SHORT_DECODE_CONTEXT = 262_144
WIDE_DECODE_CONTEXT = 524_288


class DecodeContextBucket(Enum):
    SHORT = auto()
    EAGER = auto()
    WIDE = auto()


def enabled() -> bool:
    return os.environ.get("DSV41_CTX_BUCKET", "0") == "1"



def wide_enabled(short_enabled, max_model_len):
    switch = os.environ.get("DSV41_CTX_BUCKET_WIDE", "0")
    if switch not in ("0", "1"):
        raise ValueError(f"invalid DSV41_CTX_BUCKET_WIDE={switch!r}")
    if switch == "1" and (not short_enabled or max_model_len != 1_048_576):
        raise ValueError("c8 wide FULL twins require the active short bucket on the pinned 1M engine")
    return switch == "1"


def wide_short(desc):
    return (desc.cg_mode.name == "FULL"
            and desc.indexer_context_bucket is DecodeContextBucket.SHORT
            and desc.num_reqs is not None and 1 <= desc.num_reqs <= 8
            and 0 < desc.num_tokens <= 48
            and desc.uniform_token_count is not None and desc.num_ubatches == 1)


def wide_twin(desc):
    return replace(desc, indexer_context_bucket=DecodeContextBucket.WIDE)


def captured_twins(planned, graphs):
    short = {desc for desc in planned if wide_short(desc)}
    wanted = {wide_twin(desc) for desc in short}
    actual = {desc for desc in graphs if desc.indexer_context_bucket is DecodeContextBucket.WIDE}
    if not wanted or not short.issubset(graphs) or actual != wanted:
        raise RuntimeError(f"incomplete c8 wide FULL captures: {len(actual)} wide vs {len(wanted)} planned")
    return len(actual)


def select_wide_twin(desc, graphs, num_reqs, num_tokens, num_active_loras):
    if wide_short(desc):
        twin = wide_twin(desc)
        if twin in graphs:
            return twin
    # Match dispatch_cg_and_sync_dp(need_eager=True), including unpadded live
    # geometry and actual (not capture-specialized) LoRA count.
    return type(desc)(cg_mode=type(desc.cg_mode).NONE, num_reqs=num_reqs,
                      num_tokens=num_tokens, num_active_loras=num_active_loras)


def disabled_reason(config, device, platform, full_decode_only) -> str | None:
    if not enabled():
        return "DSV41_CTX_BUCKET is unset or not 1"
    model = config.model_config
    if model.max_model_len <= SHORT_DECODE_CONTEXT:
        return f"max_model_len={model.max_model_len} already fits the short bucket"
    if model.hf_config.model_type != "deepseek_v41":
        return f"model_type={model.hf_config.model_type}, requires deepseek_v41"
    mode = config.compilation_config.cudagraph_mode
    if mode != full_decode_only and getattr(mode, "name", "") != "FULL_AND_PIECEWISE":
        return f"cudagraph_mode={mode}, requires FULL_DECODE_ONLY"
    parallel = config.parallel_config
    for name in (
        "data_parallel_size",
        "pipeline_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        size = getattr(parallel, name)
        if size != 1:
            return f"{name}={size}, requires 1"
    # The default ubatch_size is zero. use_ubatching also accounts for DBO
    # and the DeepSeek two-batch-overlap switch.
    if parallel.use_ubatching:
        return "microbatching is enabled"
    if not platform.is_cuda() or not platform.is_device_capability(80, device.index or 0):
        return "requires CUDA SM80"
    return None


def exceeds_short_context(computed_tokens, scheduled_tokens) -> bool:
    # Active rows only. Use optimistic CPU progress and the scheduled upper
    # bound before adaptive verification compacts or redistributes drafts.
    return bool(((computed_tokens + scheduled_tokens) > SHORT_DECODE_CONTEXT).any())


def decode_max_seq_len(
    bucket: DecodeContextBucket, batch_max: int, seq_lens_cpu_upper_bound, num_decodes: int
) -> int:
    if bucket is DecodeContextBucket.WIDE:
        return WIDE_DECODE_CONTEXT
    if bucket is DecodeContextBucket.SHORT:
        return SHORT_DECODE_CONTEXT
    # Match the daily's active batch bound, including prefills, whenever it fits.
    if batch_max <= SHORT_DECODE_CONTEXT:
        return batch_max
    # Cap the contribution from longer prefills while covering every decode.
    decode_max = int(seq_lens_cpu_upper_bound[:num_decodes].max().item())
    return max(SHORT_DECODE_CONTEXT, decode_max)
