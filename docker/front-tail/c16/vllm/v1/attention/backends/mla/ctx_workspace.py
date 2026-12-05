# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed prefill workspace geometry for the DeepSeek V4.1 SM8x target."""

import os

SHORT_CONTEXT = 262_144
MAX_CONTEXT = 1_048_576
MAX_REQUESTS = 8
WINDOW = 128
MAX_QUERY_ROWS = 2048
# Keep the full r18b ratio-1 short rectangle. It also fits one 1M prefix
# together with the window and query append.
MLA_GATHER_ROWS = 4 * (SHORT_CONTEXT + WINDOW + MAX_QUERY_ROWS)
INDEXER_KEY_ROWS = MAX_REQUESTS * MAX_CONTEXT
# c16-r1: the workspace above is sized by MAX_REQUESTS; the indexer's prefill chunker splits
# multi-request chunks at INDEXER_KEY_ROWS, so more sequences need no larger workspace.
MAX_SEQS = 16


def ctx_workspace_enabled(config, platform) -> bool:
    if os.environ.get("DSV41_CTX_WORKSPACE") != "1":
        return False
    model = config.model_config
    if (
        model is None
        or model.hf_config.model_type != "deepseek_v41"
        or not platform.is_cuda()
        or not platform.is_device_capability_family(80)
    ):
        return False

    scheduler = config.scheduler_config
    parallel = config.parallel_config
    text = model.hf_text_config
    if (
        model.max_model_len > MAX_CONTEXT
        or scheduler.max_num_seqs > MAX_SEQS
        or scheduler.max_num_batched_tokens > MAX_QUERY_ROWS
        or text.sliding_window > WINDOW
        or text.head_dim != 512
        or text.index_head_dim != 128
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise ValueError("DSV41_CTX_WORKSPACE requires r18b prefill workspace geometry")
    return True
