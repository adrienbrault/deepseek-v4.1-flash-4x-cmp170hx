"""Decode on the loaded native Marlin banks inside the modular MoE kernel (r2)."""

from functools import lru_cache, wraps
import os
from pathlib import Path

EXPERTS, HIDDEN, INTERMEDIATE, TOPK = 384, 5120, 576, 6
BLOCK, DQ, LIMIT = 8, 3, 10.0


@lru_cache(maxsize=1)
def load_ops(torch):
    torch.ops.load_library(str(Path(__file__).with_name("_dsv41_mxfp4_v2_r2.so")))
    ops = torch.ops._dsv4_moe2
    if ops.abi() != 1:
        raise RuntimeError("unexpected _dsv4_moe2 ABI")
    return ops


def select_w13_cfg(rows, width):
    """Measured-optimal (cfg13, ks13) dispatch for CMP 170HX (108 SM).

    Keeps r1 dynks3 (cfg13=11, KS=5) wherever it beats r2, and switches to r2
    PAIRED_GU KS=1 only on shapes where 24-layer CUDA-graph microbench won:
      - width=640: M in [16..17, 19..28] -> cfg13=13 (ks1_cr4: +778us@16, +191us@24)
                   M >= 29               -> cfg13=14 (ks1_cr2: +177us@30, +564us@32)
      - width=384: M in [29..30]         -> cfg13=13 (ks1_cr4: +677us@30)
    """
    if rows == 1:
        return 4, 4
    if width >= 576:
        if rows in (16, 17) or (19 <= rows <= 28):
            return 13, 1
        if rows >= 29:
            return 14, 1
        return 11, 5
    if 29 <= rows <= 30:
        return 13, 1
    return 11, 5


def select_w2_cfg(rows):
    if rows in (4, 6, 7, 8):
        return 11
    if rows in (5, 10, 24) or rows > 32:
        return 12
    return 13


def decode(torch, ops, x, ids, weights, w13, w2, s13, s2, workspace, output, width,
           cfg13_override=None):
    rows = x.shape[0]
    slots = rows * TOPK
    cfg13, ks13 = select_w13_cfg(rows, width) if cfg13_override is None else cfg13_override
    cfg2 = select_w2_cfg(rows)
    fuse_sum = rows <= 32

    # Transient per-call buffers on the current stream (zero retained VRAM).
    # ops.align_zero zeroes ctr and sync inside the align CTA (0 cudaMemsetAsync).
    integers = dict(device=x.device, dtype=torch.int32)
    routing = (torch.empty(slots * BLOCK, **integers), torch.empty(slots, **integers),
               torch.empty(1, **integers))
    ctr = torch.empty(2, **integers)
    if ks13 == 1:
        sync_len = 128 if fuse_sum else 0
        part = torch.empty(0, device=x.device, dtype=torch.float32)
    else:
        sync_len = 128 + slots * (width // 64)
        part = torch.empty((ks13, slots, 2 * width), device=x.device, dtype=torch.float32)
    sync = torch.empty(sync_len, **integers)
    h = torch.empty((slots, width), device=x.device, dtype=x.dtype)
    # Like Marlin, use workspace2 for W2 rows. The final output can alias workspace13.
    w2_out = workspace.view(-1)[:slots * HIDDEN].view(slots, HIDDEN)

    ops.align_zero(ids, EXPERTS, BLOCK, *routing, ctr, sync)
    args = (*routing, weights.view(-1), TOPK, slots)
    ops.gemm(x, w13, s13, *args, HIDDEN, 2 * width, True, cfg13, DQ,
             True, LIMIT, 0, ctr, sync, part, h)
    ops.gemm(h, w2, s2, *args, width, HIDDEN, False, cfg2, DQ,
             fuse_sum, 0.0, 1, ctr, sync, w2_out, output if fuse_sum else w2_out[:0])
    if not fuse_sum:
        torch.sum(w2_out.view(rows, TOPK, HIDDEN), dim=1, out=output)


def _workspace_unlocked():
    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )
    except Exception:
        return False
    return is_workspace_manager_initialized() and not current_workspace_manager().is_locked()


def wrap_expert_apply(torch, ops, experts, layer, silu, scales):
    original = experts.apply
    width = layer.moe_config.intermediate_size_per_partition_unpadded
    capmapped = hasattr(layer, "_mxfp4_tp_shard")
    report_dispatch = capmapped
    expected_w13, expected_w2 = layer.w13_weight, layer.w2_weight

    @wraps(original)
    def apply(output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
              global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
              workspace2, expert_tokens_meta, apply_router_weight_on_input):
        nonlocal report_dispatch
        x = hidden_states
        rows = x.shape[0] if x.ndim == 2 else 0
        if (
            1 <= rows <= 48
            # vLLM locks its workspace after capturing the FULL graphs. Run
            # Marlin in uncaptured warmups to size its fallback workspace.
            and (not _workspace_unlocked() or (capmapped and torch.cuda.is_current_stream_capturing()))
            and x.shape == (rows, HIDDEN) and x.dtype == torch.bfloat16
            and w1 is expected_w13 and w2 is expected_w2
            and global_num_experts == EXPERTS and expert_map is None
            and not apply_router_weight_on_input
            and a1q_scale is None and a2_scale is None and expert_tokens_meta is None
            and activation is silu and experts._lora_context is None
            and not experts._uses_post_gemm2_hook(rows)
            and topk_ids.shape == topk_weights.shape == (rows, TOPK)
            and topk_ids.dtype in (torch.int32, torch.int64)
            and topk_weights.dtype == torch.float32
            and output.shape == x.shape and output.dtype == workspace2.dtype == x.dtype
            and workspace2.numel() >= rows * TOPK * HIDDEN
            and all(t.device == w1.device and t.is_contiguous()
                    for t in (x, output, workspace2, topk_ids, topk_weights))
            and all(t.storage_offset() % 2 == 0 for t in (x, output, workspace2))
        ):
            decode(torch, ops, x, topk_ids, topk_weights, w1, w2, *scales, workspace2, output, width)
            if report_dispatch:
                print(f"MXFP4_V2_DISPATCH name={layer.layer_name} width={width} rows={rows}", flush=True)
                report_dispatch = False
            return
        return original(output, x, w1, w2, topk_weights, topk_ids, activation,
                        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
                        workspace2, expert_tokens_meta, apply_router_weight_on_input)

    return apply


def install_layer(layer, marlin_shapes):
    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod, Mxfp4MoeBackend

    moe = layer.moe_config
    width = moe.intermediate_size_per_partition_unpadded
    method = layer.quant_method
    if (
        type(method) is not Mxfp4MoEMethod
        or method.mxfp4_backend is not Mxfp4MoeBackend.MARLIN
        or method.moe_kernel is None or layer.use_ep
        or (moe.tp_size, moe.dp_size, moe.num_local_experts, moe.hidden_dim,
            layer.top_k)
        != (4, 1, EXPERTS, HIDDEN, TOPK)
        or width not in (384, 512, 576, 640)
        or layer.params_dtype != torch.bfloat16 or layer.activation is not MoEActivation.SILU
    ):
        return False
    experts = method.moe_kernel.fused_experts
    if (
        type(experts) is not MarlinExperts
        or not experts.quant_config.use_mxfp4_w4a16
        or experts.activation_config.clamp_limit != LIMIT
        or any(value is not None for value in (experts.w1_bias, experts.w2_bias, experts.g1_alphas,
                                               experts.g2_alphas, experts.w1_zp, experts.w2_zp))
    ):
        return False
    banks = (layer.w13_weight, layer.w2_weight, experts.w1_scale, experts.w2_scale)
    device = banks[0].device
    shapes = marlin_shapes(EXPERTS, 640 if width == 576 else width)
    dtypes = (torch.int32, torch.int32, torch.float8_e8m0fnu, torch.float8_e8m0fnu)
    if (
        device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 0)
        or any(t is None or list(t.shape) != shape or t.dtype != dtype
               or t.device != device or not t.is_contiguous() or t.storage_offset() != 0
               for t, shape, dtype in zip(banks, shapes, dtypes))
    ):
        return False
    scales = (banks[2].view(torch.uint8), banks[3].view(torch.uint8))
    # DQ=3 handles byte exponents through 254. Check once before graph capture.
    if any(s.amax().item() == 255 for s in scales):
        return False
    experts.apply = wrap_expert_apply(torch, load_ops(torch), experts, layer, MoEActivation.SILU, scales)
    return True


def install_layers(runner):
    from vllm_exl3 import native_runtime as native

    config = runner.vllm_config.quant_config
    selected = getattr(config, "raw_config", {}).get(native.FIELD, ())
    if not selected:
        return 0

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    count = 0
    for layer in runner.model.modules():
        if isinstance(layer, RoutedExperts):
            match = native.PREFIX.search(layer.layer_name)
            if match and int(match[1]) in selected and int(match[1]) in native.MAIN:
                count += install_layer(layer, native.marlin_shapes)
    return count


def install_for_runner(runner):
    """Run after the parent's inventory and before profiling or graph capture."""
    if getattr(runner, "_dsv41_mxfp4_v2_ready", False):
        return
    from vllm.distributed import get_tp_group

    enabled = os.environ.get("VLLM_DSV41_MXFP4_V2") == "1"
    count = install_layers(runner) if enabled else 0
    rank = get_tp_group().rank_in_group
    print(f"DSV41_MXFP4_V2_READY rank={rank} enabled={int(enabled)} hooked_layers={count}",
          flush=True)
    runner._dsv41_mxfp4_v2_ready = True


def finish_capmapped_load(original, layer):
    from dsv41_mxfp4_contract import marlin_shapes

    original(layer)
    if not install_layer(layer, marlin_shapes):
        raise RuntimeError(f"MXFP4 decode v2 could not attach to {layer.layer_name}")
    print(f"MXFP4_V2_LAYER name={layer.layer_name} shard={layer._mxfp4_tp_shard}", flush=True)
