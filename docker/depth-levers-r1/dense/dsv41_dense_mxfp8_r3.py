"""Default-off SM80 decode dispatch over r18e's existing Marlin weights (r5)."""

from functools import cache, wraps
import os
from pathlib import Path
from typing import NamedTuple

import torch

SWITCH = "VLLM_DSV41_DENSE_MXFP8"
SPLIT_SWITCH = "VLLM_DSV41_DENSE_MXFP8_SPLIT"
SWIGLU_SWITCH = "VLLM_DSV41_DENSE_MXFP8_SWIGLU"
GATE_SWITCH = "VLLM_DSV41_FUSED_GATE_TOPK"
DRAFTER_SWITCH = "VLLM_DSV41_DENSE_MXFP8_DRAFTER"
TRACE = "VLLM_DSV41_DENSE_MXFP8_TRACE"
LIBRARY = Path(__file__).with_name("_dsv41_dense_mxfp8_r5.so")
DISPATCH_OP = "dsv41_dense_mxfp8_r5::apply"
SPLIT_OP = "dsv41_dense_mxfp8_r5::project_qkv"
PARTS_KEY = "dsv41_dense_mxfp8_r5_parts"
QKV_WIDTHS = (1280, 512)


class Launch(NamedTuple):
    op: str
    config: int
    slices: int = 1


# Upper M bounds and launch configs for SM80 (108 SMs).
# r5 extends single-launch ksplit_nobarrier across M <= 32 (TB=2,3,4) and
# shared_w13 at M <= 16..32, keeping M = 48 on splitk/splitk_wide.
TIERS = {
    (5120, 1792): (  # qkv_a (28 tiles)
        (8, Launch("ksplit_nobarrier", 0, 4)), (16, Launch("ksplit_nobarrier", 14, 4)),
        (24, Launch("ksplit_nobarrier", 39, 3)), (32, Launch("ksplit_nobarrier", 49, 3)),
        (48, Launch("splitk_wide", 82, 8)),
    ),
    (1280, 8192): (  # wq_b (128 tiles)
        (4, Launch("ksplit_nobarrier", 9, 2)), (8, Launch("ksplit_nobarrier", 1)),
        (16, Launch("ksplit_nobarrier", 17)), (24, Launch("ksplit_nobarrier", 32)),
        (32, Launch("ksplit_nobarrier", 42)), (48, Launch("splitk", 61, 3)),
    ),
    (2048, 5120): (  # wo_b (80 tiles, including RowParallelLinearWithLoRA.base_layer)
        (8, Launch("ksplit_nobarrier", 5)), (16, Launch("ksplit_nobarrier", 13)),
        (24, Launch("ksplit_nobarrier", 33)), (32, Launch("ksplit_nobarrier", 43)),
        (48, Launch("splitk", 60, 5)),
    ),
    (5120, 1152): (  # shared_w13 (18 tiles)
        (8, Launch("ksplit_nobarrier", 7, 2)), (16, Launch("ksplit_nobarrier", 24, 5)),
        (24, Launch("ksplit_nobarrier", 37, 5)), (32, Launch("ksplit_nobarrier", 47, 5)),
        (48, Launch("splitk_wide", 82, 10)),
    ),
    (576, 5120): (  # shared_w2 (80 tiles)
        (8, Launch("ksplit_nobarrier", 1)), (16, Launch("ksplit_nobarrier", 17)),
        (24, Launch("ksplit_nobarrier", 32)), (32, Launch("ksplit_nobarrier", 42)),
        (48, Launch("splitk_wide", 84)),
    ),
    (6144, 6400): (  # Engram wkv (100 tiles)
        (8, Launch("ksplit_nobarrier", 5)), (16, Launch("ksplit_nobarrier", 13)),
        (24, Launch("ksplit_nobarrier", 33)), (32, Launch("ksplit_nobarrier", 43)),
    ),
}

# No-barrier scratch is laid out in full 8-row tile multiples (TOK = TB * 8).
SENTINEL_ELEMENTS = max(
    n * (launch.slices - 1) * (((limit + 7) // 8) * 8)
    for (_, n), tiers in TIERS.items()
    for limit, launch in tiers if launch.op == "ksplit_nobarrier"
)
SPLITK_ELEMENTS = max(
    n * launch.slices * limit
    for (_, n), tiers in TIERS.items()
    for limit, launch in tiers if launch.op != "ksplit_nobarrier" and launch.slices > 1
)


class Parts(NamedTuple):
    sentinel: torch.Tensor
    splitk: torch.Tensor


def _stream_parts(workspace, stream, device, *, prepare=False):
    # The manager scopes the map to the current ubatch and workspace lane.
    # A stream first seen after warmup stays on Marlin.
    try:
        by_stream = workspace.get_persistent_resource(PARTS_KEY, dict)
    except AssertionError:
        if not workspace.is_locked():
            raise
        return None
    parts = by_stream.get(stream)
    if parts is None and prepare:
        parts = by_stream[stream] = Parts(
            torch.full((SENTINEL_ELEMENTS,), -1, dtype=torch.int32, device=device).view(torch.float32),
            torch.empty((SPLITK_ELEMENTS,), dtype=torch.float32, device=device),
        )
    return parts


def select_launch(m, k, n):
    if m < 1:
        return None
    for limit, launch in TIERS.get((k, n), ()):
        if m <= limit:
            return launch
    return None


def packed_scales(layer, k, n):
    """Validate the exact unpadded Marlin layout and the kernel's scale range once."""
    weight, scales = layer.weight, layer.weight_scale
    if (
        weight.shape != (k // 16, 4 * n)
        or scales.shape != (k // 32, n)
        or weight.dtype != torch.int32
        or scales.dtype != torch.float8_e8m0fnu
        or not weight.is_cuda
        or scales.device != weight.device
        or not weight.is_contiguous()
        or not scales.is_contiguous()
        or weight.data_ptr() % 16
        or scales.data_ptr() % 16
        or torch.cuda.get_device_capability(weight.device) != (8, 0)
    ):
        return None
    scale_bytes = scales.view(torch.uint8)
    if not ((scale_bytes >= 1) & (scale_bytes <= 134)).all().item():
        return None
    return scale_bytes


def _workspace_unlocked(workspace):
    return workspace is not None and not workspace.is_locked()


def _register_dispatch(ops, marlin, current_stream, get_workspace, trace, *, split=False):
    witnessed = set()

    def stock(x, weight, scales, k, n):
        out = marlin(input=x, weight=weight, weight_scale=scales, workspace=None,
                     size_n=n, size_k=k)
        if split:
            q, kv = out.split(QKV_WIDTHS, dim=-1)
            # Match the layout in the fake implementation, including for M=1.
            return (q.clone(memory_format=torch.contiguous_format),
                    kv.clone(memory_format=torch.contiguous_format))
        return out

    def run(x, weight, scales, scale_bytes, k, n, rank):
        workspace = get_workspace()
        unlocked = _workspace_unlocked(workspace)
        capturing = (unlocked or trace) and torch.cuda.is_current_stream_capturing()
        if unlocked and not capturing:
            # vLLM locks the manager after graph capture. Reserve Marlin's locks
            # on this stream in its uncaptured warmup, then initialize our scratch.
            out = stock(x, weight, scales, k, n)
            _stream_parts(workspace, current_stream(), x.device, prepare=True)
            return out

        # M is concrete here, including when the FX node has a symbolic batch.
        m = x.numel() // k
        launch = select_launch(m, k, n)
        if launch is None or x.data_ptr() % 16 or workspace is None:
            return stock(x, weight, scales, k, n)
        parts = _stream_parts(workspace, current_stream(), x.device)
        if parts is None:
            return stock(x, weight, scales, k, n)

        widths = QKV_WIDTHS if split else (n,)
        outputs = tuple(torch.empty((*x.shape[:-1], width), dtype=x.dtype, device=x.device)
                        for width in widths)
        op = launch.op + "_split" if split else launch.op
        kernel = getattr(ops, op)
        args = (x.view(m, k), weight, scale_bytes,
                *(out.view(m, width) for out, width in zip(outputs, widths)))
        if launch.op == "ksplit_nobarrier":
            # The final CTA resets every partial it consumed to 0xFFFFFFFF.
            kernel(*args, parts.sentinel, launch.config)
        else:
            kernel(*args, parts.splitk, launch.config, launch.slices)
        if trace:
            key = (rank, k, n, capturing)
            if key not in witnessed:
                witnessed.add(key)
                print(f"DSV41_DENSE_MXFP8_DISPATCH rank={rank} k={k} n={n} m={m} "
                      f"op={op} cfg={launch.config} capturing={int(capturing)}", flush=True)
        return outputs if split else outputs[0]

    if split:
        @torch.library.custom_op(SPLIT_OP, mutates_args=())
        def project_qkv(
            x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
            scale_bytes: torch.Tensor, k: int, n: int, rank: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return run(x, weight, scales, scale_bytes, k, n, rank)

        @project_qkv.register_fake
        def fake_split(x, weight, scales, scale_bytes, k, n, rank):
            q, kv = QKV_WIDTHS
            return x.new_empty((*x.shape[:-1], q)), x.new_empty((*x.shape[:-1], kv))

        return project_qkv

    @torch.library.custom_op(DISPATCH_OP, mutates_args=())
    def dispatch(
        x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
        scale_bytes: torch.Tensor, k: int, n: int, rank: int,
    ) -> torch.Tensor:
        return run(x, weight, scales, scale_bytes, k, n, rank)

    @dispatch.register_fake
    def fake(x, weight, scales, scale_bytes, k, n, rank):
        return torch.empty((*x.shape[:-1], n), dtype=x.dtype, device=x.device)

    return dispatch


@cache
def _load_ops():
    torch.ops.load_library(str(LIBRARY))
    return torch.ops._dsv41_dense_mxfp8


@cache
def _load_dispatch(*, split=False):
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        apply_mxfp8_marlin_linear,
    )
    from vllm.utils.torch_utils import current_stream
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    def get_workspace():
        return current_workspace_manager() if is_workspace_manager_initialized() else None

    return _register_dispatch(
        _load_ops(), apply_mxfp8_marlin_linear, current_stream,
        get_workspace, trace=os.environ.get(TRACE) == "1", split=split,
    )


def _eligible_input(layer, x, weight, scales, k):
    return (
        layer.weight is weight
        and layer.weight_scale is scales
        and isinstance(x, torch.Tensor)
        and x.dtype == torch.bfloat16
        and x.device == weight.device
        and x.ndim > 0
        and x.shape[-1] == k
        and x.is_contiguous()
    )


def dense_apply(dispatch, original, k, n, weight, scales, scale_bytes, rank):
    @wraps(original)
    def apply_weights(layer, x, bias=None):
        if bias is not None or not _eligible_input(layer, x, weight, scales, k):
            return original(layer, x, bias)
        return dispatch(x, weight, scales, scale_bytes, k, n, rank)

    return apply_weights


def split_apply(dispatch, layer, scale_bytes, rank):
    k = layer.input_size_per_partition
    n = layer.output_size_per_partition
    weight, scales = layer.weight, layer.weight_scale
    max_rows = TIERS[k, n][-1][0]

    def project(x):
        if (not _eligible_input(layer, x, weight, scales, k)
                or x.ndim != 2 or not 1 <= x.shape[0] <= max_rows):
            return None
        return dispatch(x, weight, scales, scale_bytes, k, n, rank)

    return project


def _log_unhooked_summary(unhooked, rank, model_tag):
    for (k, n, reason), (count, sample) in sorted(unhooked.items()):
        print(f"DSV41_DENSE_MXFP8_UNHOOKED rank={rank} model={model_tag} "
              f"k={k} n={n} reason={reason} count={count} sample={sample}", flush=True)


def install_model(model, kernel_cls, rank, *, standalone=True, attention_cls=None,
                  trace=False, model_tag="main"):
    """Bind eligible live kernel instances after stock weight prep and LoRA wrapping."""
    hooked = 0
    dispatch = None
    split_dispatch = None
    unhooked = {}
    split_owners = {}
    if attention_cls is not None:
        split_owners = {
            id(attn.fused_wqa_wkv): attn for attn in model.modules()
            if type(attn) is attention_cls
            and (attn.q_lora_rank, attn.head_dim) == QKV_WIDTHS
            and not getattr(attn.fused_wqa_wkv, "gather_output", True)
            and "_dsv41_dense_split" not in vars(attn)
        }

    def record_unhooked(k, n, reason, name):
        if not trace:
            return
        key = (k, n, reason)
        if key in unhooked:
            unhooked[key] = (unhooked[key][0] + 1, unhooked[key][1])
        else:
            unhooked[key] = (1, name)

    for name, layer in model.named_modules():
        kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
        if type(kernel) is not kernel_cls or "apply_weights" in vars(kernel):
            continue
        k = layer.input_size_per_partition
        n = layer.output_size_per_partition
        if (k, n) not in TIERS:
            record_unhooked(k, n, "shape_not_in_tiers", name)
            continue
        if getattr(layer, "bias", None) is not None:
            record_unhooked(k, n, "has_bias", name)
            continue
        split_owner = split_owners.get(id(layer)) if (k, n) == (5120, sum(QKV_WIDTHS)) else None
        if not standalone and split_owner is None:
            record_unhooked(k, n, "standalone_disabled", name)
            continue
        scale_bytes = packed_scales(layer, k, n)
        if scale_bytes is None:
            record_unhooked(k, n, "layout_or_scale", name)
            continue
        if standalone:
            if dispatch is None:
                dispatch = _load_dispatch()
            kernel.apply_weights = dense_apply(
                dispatch, kernel.apply_weights, k, n, layer.weight, layer.weight_scale, scale_bytes, rank
            )
        if split_owner is not None:
            if split_dispatch is None:
                split_dispatch = _load_dispatch(split=True)
            split_owner._dsv41_dense_split = split_apply(split_dispatch, layer, scale_bytes, rank)
        hooked += 1
    if trace and unhooked:
        _log_unhooked_summary(unhooked, rank, model_tag)
    return hooked


def _get_drafter_model(worker):
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        return None
    for attr in ("speculator", "drafter"):
        holder = getattr(runner, attr, None)
        model = getattr(holder, "model", None)
        if model is not None:
            return model
    get_draft_model = getattr(runner, "get_draft_model", None)
    if callable(get_draft_model):
        return get_draft_model()
    return None


def _enable_model(worker):
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel

    trace = os.environ.get(TRACE) == "1"
    standalone = os.environ.get(SWITCH) == "1"
    drafter_enabled = os.environ.get(DRAFTER_SWITCH) == "1"
    attention_cls = None
    if os.environ.get(SPLIT_SWITCH) == "1":
        from vllm.models.deepseek_v41.ampere.ampere_sparse import DeepseekV41AmpereMLAAttention

        attention_cls = DeepseekV41AmpereMLAAttention

    main_hooked = install_model(
        worker.get_model(), MarlinMxfp8LinearKernel, worker.rank,
        standalone=standalone, attention_cls=attention_cls, trace=trace, model_tag="main",
    )

    drafter_hooked = 0
    drafter_model = _get_drafter_model(worker)
    if drafter_model is not None:
        if drafter_enabled:
            drafter_hooked = install_model(
                drafter_model, MarlinMxfp8LinearKernel, worker.rank,
                standalone=standalone, attention_cls=attention_cls,
                trace=trace, model_tag="drafter",
            )
        elif trace:
            unhooked = {}
            for name, layer in drafter_model.named_modules():
                kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
                if type(kernel) is not MarlinMxfp8LinearKernel or "apply_weights" in vars(kernel):
                    continue
                key = (layer.input_size_per_partition, layer.output_size_per_partition, "drafter_disabled")
                if key in unhooked:
                    unhooked[key] = (unhooked[key][0] + 1, unhooked[key][1])
                else:
                    unhooked[key] = (1, name)
            if unhooked:
                _log_unhooked_summary(unhooked, worker.rank, "drafter")
    return main_hooked, drafter_hooked


def wrap_worker_load(original):
    @wraps(original)
    def load_model(worker, *args, **kwargs):
        result = original(worker, *args, **kwargs)
        if not getattr(worker, "_dsv41_dense_mxfp8_reported", False):
            enabled = os.environ.get(SWITCH) == "1"
            split = os.environ.get(SPLIT_SWITCH) == "1"
            drafter = os.environ.get(DRAFTER_SWITCH) == "1"
            hooked, drafter_hooked = _enable_model(worker) if enabled or split else (0, 0)
            for flag, reason in (
                (SWIGLU_SWITCH, "stock_bf16_activation_rounding"),
                (GATE_SWITCH, "stock_router_gemm_reduction"),
            ):
                if os.environ.get(flag) == "1":
                    print(f"DSV41_DENSE_MXFP8_SKIPPED rank={worker.rank} flag={flag} "
                          f"reason={reason}", flush=True)
            print(f"DSV41_DENSE_MXFP8_READY rank={worker.rank} enabled={int(enabled)} "
                  f"hooked_layers={hooked} drafter={int(drafter)} drafter_hooked={drafter_hooked} "
                  f"split={int(split)}", flush=True)
            worker._dsv41_dense_mxfp8_reported = True
        return result

    return load_model
