# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer PCIe CUDA-IPC all-reduce integration.

This backend targets small tensor-parallel all-reduces on a single PCIe-only
node.  Its workspace has a stricter lifetime and stream contract than the
existing FlashInfer MNNVL/TRT-LLM all-reduce implementation, so it intentionally
lives behind a separate wrapper and an opt-in environment variable.
"""

import os

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

try:
    import flashinfer.comm as flashinfer_comm

    _pcie_ipc_available = hasattr(flashinfer_comm, "PcieIpcAllReduceWorkspace")
except ImportError:
    flashinfer_comm = None  # type: ignore[assignment]
    _pcie_ipc_available = False


class FlashInferPcieIpcAllReduce:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-reduce."""

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.tbo_workspace = None
        self.hidden_dim = 0
        self.dtype: torch.dtype | None = None

        if not _pcie_ipc_available:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce was requested but this "
                "FlashInfer build does not provide PcieIpcAllReduceWorkspace; "
                "falling back to another all-reduce backend."
            )
            return
        if not current_platform.is_cuda():
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce requires the CUDA platform."
            )
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce does not support world_size=%d; "
                "supported sizes are %s.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return
        if not all(in_the_same_node_as(tune_group, source_rank=0)):
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce requires every rank in the TP "
                "group to be on one node."
            )
            return

        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = False

    @property
    def initialized(self) -> bool:
        return not self.disabled and self.workspace is not None

    def setup(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
        tbo_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Allocate, tune, and prepare the exact graph-capture shapes."""
        if self.disabled or self.workspace is not None:
            return
        if dtype not in _SUPPORTED_DTYPES:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce does not support dtype=%s; "
                "falling back to another all-reduce backend.",
                dtype,
            )
            self.disabled = True
            return

        batches = tuple(sorted({int(size) for size in capture_sizes if size > 0}))
        if not batches:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce has no CUDA Graph capture sizes "
                "to prepare; falling back to another all-reduce backend."
            )
            self.disabled = True
            return

        self.hidden_dim = int(hidden_dim)
        self.dtype = dtype
        max_numel = batches[-1] * self.hidden_dim
        true_ring = os.environ.get("DSV41_TRUE_RING", "0")
        if true_ring not in ("0", "1"):
            raise ValueError("DSV41_TRUE_RING must be 0 or 1")
        if true_ring == "1":
            from .opera_true_ring import initialize

            initialize(
                world_size=self.world_size, hidden_dim=self.hidden_dim,
                dtype=dtype, max_numel=max_numel, tbo_stream=tbo_stream,
            )
        workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
            group=self.group,
            max_numel=max_numel,
            dtype=dtype,
            tune_batches=batches,
            tune_cache=str(tune_cache),
        )
        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(
            [self.hidden_dim],
            dtype=dtype,
            tune_group=self.tune_group,
        )
        workspace.prepare([(batch, self.hidden_dim) for batch in batches], dtype=dtype)
        if true_ring == "1":
            from .opera_true_ring import install

            # Keep stock tuning/cache entries intact. Only qualified exact
            # row counts override dispatch, after a loaded-workspace gate.
            workspace = install(workspace, tune_group=self.tune_group)
            self.workspace = workspace
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        if tbo_stream is not None:
            # One workspace per stream; the two halves serialize on tbo_stream.
            with torch.cuda.stream(tbo_stream):
                tbo_workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
                    group=self.group,
                    max_numel=max_numel,
                    dtype=dtype,
                    tune_batches=batches,
                    tune_cache=str(tune_cache.with_suffix(".tbo.json")),
                )
                tbo_workspace.rebind_stream()
                tbo_workspace.tune(
                    [self.hidden_dim], dtype=dtype, tune_group=self.tune_group
                )
                tbo_workspace.prepare(
                    [(n, self.hidden_dim) for n in batches], dtype=dtype
                )
                self.tbo_workspace = tbo_workspace
            torch.accelerator.synchronize(self.device)
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, hidden_dim=%d, "
            "dtype=%s, max_tokens=%d.",
            self.world_size,
            self.hidden_dim,
            dtype,
            batches[-1],
        )

    def active_workspace(self):
        if getattr(self, "tbo_workspace", None) is not None:
            from vllm.v1.worker.ubatching import dbo_enabled

            if dbo_enabled():
                return self.tbo_workspace
        return self.workspace

    def should_use(self, inp: torch.Tensor) -> bool:
        workspace = self.active_workspace()
        return bool(
            not self.disabled
            and workspace is not None
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dim() == 2
            and inp.shape[1] == self.hidden_dim
            and inp.dtype == self.dtype
            and workspace.supports(inp)
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        workspace = self.active_workspace()
        assert workspace is not None
        return workspace.all_reduce(inp)

    @contextmanager
    def capture(self):
        """Move the single-stream workspace to and from the capture stream."""
        workspace = self.workspace
        if workspace is None:
            yield
            return

        # The caller orders graph capture against normal execution. A device
        # sync makes that assertion explicit before relaxing FlashInfer's
        # single-stream guard. Captured launches themselves are exempt from the
        # guard, while capture warmups execute and bind to the capture stream.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        try:
            yield
        finally:
            torch.accelerator.synchronize(self.device)
            workspace.rebind_stream()

    def destroy(self) -> None:
        if self.tbo_workspace is not None:
            self.tbo_workspace.destroy()
            self.tbo_workspace = None
        workspace = self.workspace
        if workspace is not None:
            workspace.destroy()
            self.workspace = None


def warmup_flashinfer_pcie_ipc_allreduce(worker: "Worker") -> None:
    """Initialize the TP PCIe IPC backend immediately before graph capture."""
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        resolve_flashinfer_autotune_file,
    )

    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    pcie_comm = communicator.fi_pcie_ipc_ar_comm
    if pcie_comm is None or pcie_comm.disabled:
        return
    if worker.vllm_config.parallel_config.use_ubatching and not envs.VLLM_DSV41_TBO:
        logger.warning_once(
            "FlashInfer PCIe IPC all-reduce does not yet support DBO or "
            "multi-ubatch execution; falling back to another backend."
        )
        pcie_comm.disabled = True
        return

    from vllm.config.compilation import decode_cudagraph_capture_max_tokens
    config = worker.vllm_config.compilation_config
    decode_cap = decode_cudagraph_capture_max_tokens(config)
    capture_sizes = [size for size in (config.cudagraph_capture_sizes or ()) if size <= decode_cap]
    if not capture_sizes:
        return

    tbo_stream = None
    if envs.VLLM_DSV41_TBO:
        tbo_stream = worker.model_runner.ubatch_runner.comm_stream
        # Half sizes differ from parent graph buckets, including ragged totals.
        capture_sizes = sorted(set(capture_sizes) | set(range(1, 49)))
    base_cache = resolve_flashinfer_autotune_file(worker.model_runner)
    ranks = "-".join(str(rank) for rank in tp_group.ranks)
    tune_cache = base_cache.with_name(f"pcie_ipc_allreduce_tp_{ranks}.json")
    pcie_comm.setup(
        hidden_dim=worker.model_config.get_hidden_size(),
        dtype=worker.model_config.dtype,
        capture_sizes=capture_sizes,
        tune_cache=tune_cache,
        tbo_stream=tbo_stream,
    )
