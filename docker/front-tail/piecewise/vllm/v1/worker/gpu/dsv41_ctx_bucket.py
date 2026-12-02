# SPDX-License-Identifier: Apache-2.0
"""Decode-context selection for the r18b Ampere target."""
import os
from enum import Enum, auto


SHORT_DECODE_CONTEXT = 262_144


class DecodeContextBucket(Enum):
    SHORT = auto()
    EAGER = auto()


def enabled() -> bool:
    return os.environ.get("DSV41_CTX_BUCKET", "0") == "1"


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
    if bucket is DecodeContextBucket.SHORT:
        return SHORT_DECODE_CONTEXT
    # Match the daily's active batch bound, including prefills, whenever it fits.
    if batch_max <= SHORT_DECODE_CONTEXT:
        return batch_max
    # Cap the contribution from longer prefills while covering every decode.
    decode_max = int(seq_lens_cpu_upper_bound[:num_decodes].max().item())
    return max(SHORT_DECODE_CONTEXT, decode_max)
