# SPDX-License-Identifier: MIT
"""Default-off WIDE dispatch, installed after the daily's k1b binding."""

import functools
import importlib.util
from pathlib import Path

SWITCH = "DSV41_WIDE_TOPK"
NATIVE = "_dsv41_wide_topk_sm80"
ENGINE_NATIVE = Path("/opt/indexer-wide") / (NATIVE + ".so")
SHORT_WIDTH = 262_144
WIDE_WIDTH = 524_288
MAX_ROWS = 48
K = 512


def supported(t, logits, lens, next_n, out, k):
    if logits.ndim != 2:
        return False
    rows, width = logits.shape
    return (
        2 <= rows <= MAX_ROWS and SHORT_WIDTH < width <= WIDE_WIDTH and k == K
        and logits.is_cuda and logits.dtype == t.float32
        and logits.stride(1) == 1 and logits.stride(0) >= width
        and type(next_n) is int and 1 <= next_n <= 8
        and lens.dtype == t.int32 and lens.device == logits.device and lens.is_contiguous()
        and (lens.numel() == rows or lens.numel() * next_n == rows)
        and out.shape == (rows, K) and out.dtype == t.int32 and out.device == logits.device
        and out.stride(1) == 1 and out.stride(0) >= K
    )


def load_native(path):
    spec = importlib.util.spec_from_file_location(NATIVE, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    if not callable(native.run) or not callable(native.workspace_blocks):
        raise ValueError("unexpected WIDE native ABI")
    return native


class Binding:
    def __init__(self, torch, native, device):
        self.t, self.native, self.device = torch, native, device
        tiles = native.workspace_blocks(device.index)
        self.scratch = (
            torch.empty(MAX_ROWS * K, dtype=torch.float32, device=device),
            torch.empty(MAX_ROWS * K, dtype=torch.int64, device=device),
            torch.empty(tiles * 256, dtype=torch.int16, device=device),
            torch.empty(MAX_ROWS * 2, dtype=torch.int32, device=device),
            torch.empty(tiles * 2, dtype=torch.int32, device=device),
        )
        self.bytes = sum(t.numel() * t.element_size() for t in self.scratch)

    def run(self, logits, lens, next_n, out, k):
        self.native.run(logits, lens, next_n, out, *self.scratch)

    def wrap(self, daily, record=None):
        @functools.wraps(daily)
        def wide(logits, lens, next_n, out, k):
            if logits.device == self.device and supported(self.t, logits, lens, next_n, out, k):
                if record is not None:
                    record(logits.shape, next_n)
                return self.run(logits, lens, next_n, out, k)
            return daily(logits, lens, next_n, out, k)
        wide._dsv41_wide_topk = True
        return wide


def install():
    import torch
    from dsv41_attn_port import topk_glue
    from vllm.logger import init_logger

    daily = topk_glue.run
    if not getattr(daily, "_indexer_bounded", False) or getattr(daily, "_dsv41_wide_topk", False):
        raise ValueError("WIDE top-k needs the daily's single k1b binding underneath")
    logger = init_logger("vllm.dsv41_wide_topk")
    device = torch.device("cuda", torch.cuda.current_device())
    binding = Binding(torch, load_native(ENGINE_NATIVE), device)
    seen = set()

    def record(shape, next_n):
        key = (shape[0], next_n)
        if key not in seen:
            seen.add(key)
            logger.info("WIDE_TOPK_ACTIVE rows=%d width=%d next_n=%d", shape[0], shape[1], next_n)

    topk_glue.run = binding.wrap(daily, record)
    logger.info("WIDE_TOPK_INSTALLED device=%s scratch_bytes=%d", device, binding.bytes)
