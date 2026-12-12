# SPDX-License-Identifier: MIT
"""ring-dma-fix-r1: Asymmetric pinned-sentinel deferred drafter launch.

Eliminates the ~100 MB queued-graph PCIe DMA storm on Opera TP4 without the two
regressions that sank launch-wait-r2:
  1. Asymmetric wait (`drafter` mode): holds ONLY the drafter FULL graph launch
     behind a running target FULL graph (`ModelCudaGraphManager`), overlapping
     the drafter's ~0.4 ms CPU launch with the ~0.7-1.0 ms eager LM-head +
     sampling kernels on the GPU (0.0 ms bubble). Does NOT wait before the
     target FULL graph launch, eliminating launch-wait-r2's ~2.2 ms empty-GPU
     bubble.
  2. Zero-driver-lock pinned D2H sentinel + adaptive EMA sleep: after target
     replay, enqueues an 8-byte async GPU->pinned-CPU copy on the current
     stream (before eager LM-head/sampling). When the drafter is about to
     launch, sleeps until (ema - lead) to keep CPU cores free for Engram and
     the engine core, then polls pinned host RAM directly (zero cuEventQuery
     calls, zero CUDA driver lock contention), with a safety timeout fallback.

Configuration:
  - DSV41_RING_DMA_FIX_SWITCH=<path> (live mtime-checked file for 1-boot A/B)
  - DSV41_RING_DMA_FIX=<spec>        (static fallback, default "0")

Spec formats:
  - "0" | "off" | ""          : disabled
  - "<N>" | "<N>:drafter"     : asymmetric pinned-sentinel wait (Target->Drafter only)
  - "<N>:both"                : symmetric pinned-sentinel wait (both transitions)
  - "<N>:drafter_sync"        : asymmetric CUDA-event synchronize (Target->Drafter only)
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - CPU-only host test without torch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger("vllm.v1.worker.gpu.cudagraph_utils")

SWITCH_ENV = "DSV41_RING_DMA_FIX_SWITCH"
STATIC_ENV = "DSV41_RING_DMA_FIX"
VALID_MODES = ("off", "drafter", "both", "drafter_sync")

_SENTINEL_SLOTS = 256
_EMA_ALPHA = 0.20
_EMA_MIN_S = 0.001
_EMA_MAX_S = 0.250
_SLEEP_LEAD_S = 0.0015   # wake ~1.5 ms before EMA completion
_YIELD_LEAD_S = 0.0003   # switch from sleep(0) to pure pinned poll ~300 us before EMA
_SAFETY_TIMEOUT_S = 5.0  # fallback to stream.synchronize() if sentinel never flips


def parse_spec(raw: str | None) -> tuple[int, str]:
    """Parse '<N>[:mode]' into (min_reqs, mode)."""
    s = (raw or "").strip().lower()
    if not s or s in ("0", "off", "false", "none"):
        return 0, "off"
    if ":" in s:
        a, b = s.split(":", 1)
        n_str, mode = a.strip(), b.strip()
    else:
        n_str, mode = s, "drafter"
    if mode not in VALID_MODES or mode == "off":
        raise ValueError(f"Invalid ring-dma-fix mode {mode!r} (expected one of {VALID_MODES})")
    n = int(n_str)
    if n <= 0:
        return 0, "off"
    return n, mode


def is_target_manager(manager: Any) -> bool:
    """True for ModelCudaGraphManager (target), False for drafter managers."""
    return type(manager).__name__ == "ModelCudaGraphManager"


@dataclass
class RingDmaFixStats:
    waits: int = 0
    already_done: int = 0
    skipped_target_launch: int = 0
    timeouts: int = 0
    slept_s: float = 0.0
    polled_s: float = 0.0


@dataclass
class RingDmaFixController:
    switch_path: str = ""
    min_reqs: int = 0
    mode: str = "off"
    sleep_lead_s: float = _SLEEP_LEAD_S
    yield_lead_s: float = _YIELD_LEAD_S
    safety_timeout_s: float = _SAFETY_TIMEOUT_S
    _mtime_ns: int = -1
    _last_key: tuple[int, Any] | None = None
    _last_num_reqs: int = 0
    _last_is_target: bool = False
    _last_launch_t: float = 0.0
    _last_seq: int = 0
    _seq: int = 0
    _ema_s: dict[tuple[int, Any], float] = field(default_factory=dict)
    _sentinel_host: Any = None
    _sentinel_gpu_vals: Any = None
    _sync_event: Any = None
    stats: RingDmaFixStats = field(default_factory=RingDmaFixStats)

    @classmethod
    def from_env(cls) -> RingDmaFixController:
        sw = os.environ.get(SWITCH_ENV, "").strip()
        ctrl = cls(switch_path=sw)
        if sw:
            logger.info("DSV41_RING_DMA_FIX_SWITCH ready path=%s", sw)
            ctrl.reload_switch()
        else:
            try:
                n, mode = parse_spec(os.environ.get(STATIC_ENV, "0"))
            except ValueError as exc:
                logger.warning("DSV41_RING_DMA_FIX invalid env, disabling: %s", exc)
                n, mode = 0, "off"
            ctrl.min_reqs = n
            ctrl.mode = mode
            if n > 0:
                logger.info("DSV41_RING_DMA_FIX min_reqs=%d mode=%s", n, mode)
        return ctrl

    def reload_switch(self) -> None:
        if not self.switch_path:
            return
        try:
            st = os.stat(self.switch_path)
        except OSError:
            if self._mtime_ns != -2:
                self._mtime_ns = -2
                self._apply_mode(0, "off")
            return
        if st.st_mtime_ns == self._mtime_ns:
            return
        self._mtime_ns = st.st_mtime_ns
        try:
            with open(self.switch_path, "r", encoding="utf-8") as fh:
                n, mode = parse_spec(fh.read())
        except Exception as exc:
            logger.warning("DSV41_RING_DMA_FIX switch parse error, disabling: %s", exc)
            n, mode = 0, "off"
        self._apply_mode(n, mode)

    def _apply_mode(self, n: int, mode: str) -> None:
        if (n, mode) != (self.min_reqs, self.mode):
            if self.stats.waits > 0 or self.stats.already_done > 0:
                logger.info(
                    "DSV41_RING_DMA_FIX stats waits=%d already_done=%d skipped_target=%d "
                    "timeouts=%d slept_ms=%.1f polled_ms=%.1f",
                    self.stats.waits,
                    self.stats.already_done,
                    self.stats.skipped_target_launch,
                    self.stats.timeouts,
                    self.stats.slept_s * 1000.0,
                    self.stats.polled_s * 1000.0,
                )
            self.min_reqs = n
            self.mode = mode
            logger.info("DSV41_RING_DMA_FIX mode min_reqs=%d mode=%s", n, mode)

    def _ensure_sentinel(self, device: Any) -> None:
        if self._sentinel_host is not None:
            return
        pin = getattr(device, "type", str(device)) == "cuda"
        self._sentinel_host = torch.zeros(1, dtype=torch.int64, pin_memory=pin)
        self._sentinel_gpu_vals = torch.arange(
            1, _SENTINEL_SLOTS + 1, dtype=torch.int64, device=device
        )

    def _should_wait(self, manager: Any, desc: Any) -> bool:
        if self.min_reqs <= 0 or self.mode == "off":
            return False
        if self._last_key is None:
            return False
        key = (id(manager), desc)
        if key == self._last_key:
            return False
        if self._last_num_reqs < self.min_reqs:
            return False
        if self.mode in ("drafter", "drafter_sync"):
            # Asymmetric: ONLY wait when launching a non-target graph (drafter)
            # behind a running target graph. NEVER stall before target.replay()!
            if is_target_manager(manager) or not self._last_is_target:
                self.stats.skipped_target_launch += 1
                return False
        return True

    def _should_record_after(self, manager: Any, desc: Any) -> bool:
        if self.min_reqs <= 0 or self.mode == "off":
            return False
        n = getattr(desc, "num_reqs", 0) or 0
        if n < self.min_reqs:
            return False
        if self.mode in ("drafter", "drafter_sync") and not is_target_manager(manager):
            return False
        return True

    def _wait_pinned(self, expected_val: int, last_key: tuple[int, Any]) -> None:
        host = self._sentinel_host
        assert host is not None
        if int(host[0].item()) == expected_val:
            self.stats.already_done += 1
            return

        self.stats.waits += 1
        t_wait_start = time.perf_counter()
        ema = self._ema_s.get(last_key, 0.0)
        if ema > self.sleep_lead_s:
            sleep_for = (self._last_launch_t + ema - self.sleep_lead_s) - t_wait_start
            if sleep_for > 0.0005:
                time.sleep(sleep_for)
                self.stats.slept_s += time.perf_counter() - t_wait_start

        t_poll_start = time.perf_counter()
        deadline = t_wait_start + self.safety_timeout_s
        yield_until = self._last_launch_t + ema - self.yield_lead_s if ema > 0.0 else 0.0

        while int(host[0].item()) != expected_val:
            now = time.perf_counter()
            if now >= deadline:
                self.stats.timeouts += 1
                logger.warning(
                    "DSV41_RING_DMA_FIX sentinel timeout (%.1fs); falling back to stream.synchronize()",
                    self.safety_timeout_s,
                )
                if torch.cuda.is_available():
                    torch.cuda.current_stream().synchronize()
                break
            if now < yield_until:
                time.sleep(0)

        t_done = time.perf_counter()
        self.stats.polled_s += max(0.0, t_done - t_poll_start)
        obs = max(_EMA_MIN_S, min(_EMA_MAX_S, t_done - self._last_launch_t))
        prev = self._ema_s.get(last_key)
        self._ema_s[last_key] = obs if prev is None else (1.0 - _EMA_ALPHA) * prev + _EMA_ALPHA * obs

    def pre_replay(self, manager: Any, desc: Any) -> None:
        if self.switch_path:
            self.reload_switch()
        if not self._should_wait(manager, desc):
            return
        if self.mode == "drafter_sync":
            if self._sync_event is not None:
                self.stats.waits += 1
                self._sync_event.synchronize()
            return
        if self._last_seq > 0 and self._sentinel_host is not None and self._last_key is not None:
            expected_val = ((self._last_seq - 1) % _SENTINEL_SLOTS) + 1
            self._wait_pinned(expected_val, self._last_key)

    def post_replay(self, manager: Any, desc: Any) -> None:
        key = (id(manager), desc)
        n = getattr(desc, "num_reqs", 0) or 0
        is_tgt = is_target_manager(manager)
        self._last_key = key
        self._last_num_reqs = n
        self._last_is_target = is_tgt
        self._last_launch_t = time.perf_counter()
        self._last_seq = 0

        if not self._should_record_after(manager, desc):
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return

        if self.mode == "drafter_sync":
            if self._sync_event is None:
                self._sync_event = torch.cuda.Event(enable_timing=False)
            self._sync_event.record(torch.cuda.current_stream())
            return

        dev = getattr(manager, "device", None)
        if dev is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._ensure_sentinel(dev)
        assert self._sentinel_host is not None and self._sentinel_gpu_vals is not None
        self._seq += 1
        slot = (self._seq - 1) % _SENTINEL_SLOTS
        # Single 8-byte async GPU->pinned-host DMA on the current stream right
        # after the FULL graph completes, BEFORE eager LM-head/sampling finishes.
        self._sentinel_host.copy_(self._sentinel_gpu_vals[slot : slot + 1], non_blocking=True)
        self._last_seq = self._seq
