"""TP4-aware A4NX routed-expert hook for DeepSeek V4.1 Flash (widths 640 / 512 / 384).

Loads the prebuilt width-specialized libraries from ``A4NX_LIB_DIR``
(default ``/opt/a4nx-tp4/lib``):
  - ``_a4nx_tp4_i640_C.so`` -> ``torch.ops._a4nx_tp4_i640_C`` (default: i8, t1c4)
  - ``_a4nx_tp4_i512_C.so`` -> ``torch.ops._a4nx_tp4_i512_C`` (default: i8, t2c4)
  - ``_a4nx_tp4_i384_C.so`` -> ``torch.ops._a4nx_tp4_i384_C`` (default: i8, t1c4)

Each library is compiled with its own C++ namespace (``-Dexl3=a4nx_i{w}``), so its
static atomic mode state is independent per width. ``set_modes(act, variant)`` is
called strictly once when a width's library is loaded (at model build/load time),
NEVER inside ``apply()`` or CUDA graph capture.

Any shape, rate, alignment, or runtime mismatch raises ``RuntimeError`` — an A4NX
layer never falls back to EXL3 mul1 kernels.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger("vllm.exl3.a4nx_tp4")

HIDDEN = 5120
TOPK = 6
EXPERTS = 384
A4NX_MARKER = -2082680531  # 0x83DCD12D as signed int32
CODEBOOK = 4

SUPPORTED_WIDTHS = (640, 512, 384)
VALID_ACTS = ("i8", "fp16")
VALID_VARIANTS_BY_WIDTH: dict[int, tuple[str, ...]] = {
    640: ("t1c4", "base"),
    512: ("t2c4", "t1c4", "base"),
    384: ("t1c4", "base"),
}
DEFAULT_VARIANT_BY_WIDTH: dict[int, str] = {
    640: "t1c4",
    512: "t2c4",
    384: "t1c4",
}
RATE_KEYS: dict[tuple[int, int, int], int] = {
    (40, 40, 40): 133,  # uniform 2.5 bpw
    (48, 48, 48): 134,  # uniform 3.0 bpw
    (40, 40, 48): 229,  # split 2.5d3.0 (gate/up 2.5, down 3.0)
}

_OPS_BY_WIDTH: dict[int, Any] = {}
_MODE_BY_WIDTH: dict[int, tuple[str, str]] = {}
_WS: dict[int, Any] = {}
_BUILT: list[dict[str, Any]] = []


def lib_dir() -> Path:
    return Path(os.environ.get("A4NX_LIB_DIR", "/opt/a4nx-tp4/lib"))


def lib_name(width: int) -> str:
    if width not in SUPPORTED_WIDTHS:
        raise RuntimeError(f"A4NX TP4: unsupported local intermediate width {width}; expected one of {SUPPORTED_WIDTHS}")
    return f"_a4nx_tp4_i{width}_C"


def resolve_mode(width: int, env: dict[str, str] | None = None) -> tuple[str, str]:
    """Resolve and validate (act, variant) for a given TP4 width."""
    if width not in SUPPORTED_WIDTHS:
        raise RuntimeError(f"A4NX TP4: unsupported width {width}; expected one of {SUPPORTED_WIDTHS}")
    e = os.environ if env is None else env
    act = e.get("A4NX_ACT", "i8").strip().lower()
    if act not in VALID_ACTS:
        raise RuntimeError(f"A4NX TP4: A4NX_ACT must be in {VALID_ACTS}, got {act!r}")
    env_key = f"A4NX_I{width}_VARIANT"
    default_var = "base" if act == "fp16" else DEFAULT_VARIANT_BY_WIDTH[width]
    variant = e.get(env_key, default_var).strip().lower()
    allowed = VALID_VARIANTS_BY_WIDTH[width]
    if variant not in allowed:
        raise RuntimeError(
            f"A4NX TP4: {env_key}={variant!r} is invalid for I={width} (allowed: {allowed})"
        )
    return act, variant


def decode_max_rows(env: dict[str, str] | None = None) -> int:
    e = os.environ if env is None else env
    val = int(e.get("A4NX_DECODE_MAX_ROWS", "64"))
    if val <= 0:
        raise RuntimeError(f"A4NX TP4: A4NX_DECODE_MAX_ROWS must be > 0, got {val}")
    return val


def prefill_max_rows(env: dict[str, str] | None = None) -> int:
    e = os.environ if env is None else env
    val = int(e.get("A4NX_PREFILL_ROWS", e.get("VLLM_EXL3_TC_PREFILL_ROWS", "2048")))
    if val <= 0:
        raise RuntimeError(f"A4NX TP4: A4NX_PREFILL_ROWS must be > 0, got {val}")
    return val


def _apply_common_env(decode_max: int) -> None:
    """Ensure kernel-read common env defaults are set before first launch."""
    common = {
        "VLLM_EXL3_MOE_DECODE_TC_MODE": "full",
        "VLLM_EXL3_MOE_DECODE_TC_MAX_ROWS": str(decode_max),
        "VLLM_EXL3_MOE_COMBINE_WIDE": "1",
        "VLLM_EXL3_ROUTE_CHECK": "0",
    }
    for k, v in common.items():
        os.environ.setdefault(k, v)


def ops_for_width(width: int, *, torch_mod=None) -> Any:
    """Load the width-specific .so once and configure its static atomic modes once."""
    if width in _OPS_BY_WIDTH:
        return _OPS_BY_WIDTH[width]
    if width not in SUPPORTED_WIDTHS:
        raise RuntimeError(f"A4NX TP4: unsupported width {width}; expected one of {SUPPORTED_WIDTHS}")

    if torch_mod is None:
        import torch as torch_mod

    act, variant = resolve_mode(width)
    _apply_common_env(decode_max_rows())

    name = lib_name(width)
    so_path = lib_dir() / f"{name}.so"
    if not so_path.is_file():
        raise RuntimeError(f"A4NX TP4: missing kernel library {so_path}")

    torch_mod.ops.load_library(str(so_path))
    ops = getattr(torch_mod.ops, name)
    # Called strictly once at library load (before CUDA graph capture).
    ops.set_modes(act, variant)
    _OPS_BY_WIDTH[width] = ops
    _MODE_BY_WIDTH[width] = (act, variant)
    logger.info("A4NX TP4 loaded %s (I=%d, act=%s, variant=%s)", so_path, width, act, variant)
    return ops


def _shared_workspace(device, need: int, *, torch_mod=None):
    """One float32 workspace per device shared across all A4NX widths (and TC hook if present).

    Grown in place via Tensor.set_ at build/load time (before CUDA graph capture)
    so every previously built layer keeps pointing at the enlarged storage.
    """
    if torch_mod is None:
        import torch as torch_mod

    key = device.index if getattr(device, "index", None) is not None else 0
    pool = _WS
    try:
        from vllm_exl3 import tc_moe_hook as _tc
        if hasattr(_tc, "_SHARED_WORKSPACE") and isinstance(_tc._SHARED_WORKSPACE, dict):
            pool = _tc._SHARED_WORKSPACE
    except Exception:
        pass

    ws = pool.get(key)
    if ws is None:
        ws = torch_mod.empty(need, dtype=torch_mod.float32, device=device)
        pool[key] = ws
    elif ws.numel() < need:
        ws.set_(torch_mod.empty(need, dtype=torch_mod.float32, device=device))
    _WS[key] = ws
    return ws


def _layer_id(layer) -> int | str:
    for attr in ("layer_name", "prefix", "_prefix"):
        v = getattr(layer, attr, None)
        if isinstance(v, str):
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", v + ".")
            if m:
                return int(m.group(1))
    v = getattr(layer, "layer_idx", None)
    return int(v) if isinstance(v, int) else "?"


def build(layer, inners, *, torch_mod=None) -> None:
    """Build pointer/meta tables for one A4NX layer on this rank's local width."""
    if torch_mod is None:
        import torch as torch_mod

    lid = _layer_id(layer)
    if len(inners) != EXPERTS:
        raise RuntimeError(
            f"A4NX TP4 layer {lid}: {len(inners)} local experts, kernels require {EXPERTS} (TP, not EP)"
        )
    inter = int(getattr(layer, "_exl3_intermediate_local", -1))
    hidden = int(getattr(layer, "_exl3_hidden_size", HIDDEN))
    if hidden != HIDDEN:
        raise RuntimeError(f"A4NX TP4 layer {lid}: hidden={hidden}, expected {HIDDEN}")
    if inter not in SUPPORTED_WIDTHS:
        raise RuntimeError(
            f"A4NX TP4 layer {lid}: intermediate_local={inter} not in {SUPPORTED_WIDTHS}"
        )

    device = inners[0]["gate"].trellis.device
    meta_dev = device.type == "meta"
    words: dict[str, int] = {}
    for e, pack in enumerate(inners):
        for name, (k, n) in (("gate", (HIDDEN, inter)), ("up", (HIDDEN, inter)), ("down", (inter, HIDDEN))):
            lin = pack[name]
            t, suh, svh = lin.trellis, lin.suh, lin.svh
            if t.dtype != torch_mod.int16 or tuple(t.shape[:2]) != (k // 16, n // 16):
                raise RuntimeError(f"A4NX TP4 layer {lid} expert {e} {name}: trellis {t.dtype} {tuple(t.shape)}")
            if (
                suh.dtype != torch_mod.float16
                or svh.dtype != torch_mod.float16
                or suh.numel() != k
                or svh.numel() != n
            ):
                raise RuntimeError(
                    f"A4NX TP4 layer {lid} expert {e} {name}: suh {tuple(suh.shape)} svh {tuple(svh.shape)}"
                )
            w = words.setdefault(name, int(t.shape[-1]))
            if int(t.shape[-1]) != w:
                raise RuntimeError(
                    f"A4NX TP4 layer {lid} {name}: experts disagree on rate ({w} vs {int(t.shape[-1])})"
                )
            if not meta_dev:
                if not (t.is_contiguous() and suh.is_contiguous() and svh.is_contiguous()):
                    raise RuntimeError(f"A4NX TP4 layer {lid} expert {e} {name}: not contiguous")
                if t.data_ptr() % 16 or suh.data_ptr() % 16 or svh.data_ptr() % 16:
                    raise RuntimeError(f"A4NX TP4 layer {lid} expert {e} {name}: not 16-byte aligned")

    rates = (words["gate"], words["up"], words["down"])
    if rates not in RATE_KEYS:
        raise RuntimeError(
            f"A4NX TP4 layer {lid}: unsupported rates {rates} words/tile; supported {sorted(RATE_KEYS)}"
        )
    key = RATE_KEYS[rates]
    bx = {name: w // 8 for name, w in words.items()}

    dec_max = decode_max_rows()
    pre_max = prefill_max_rows()
    ops = ops_for_width(inter, torch_mod=torch_mod)
    act, variant = _MODE_BY_WIDTH[inter]

    n_dec = int(ops.moe_workspace_size_decode_tc(dec_max, HIDDEN, inter, TOPK, EXPERTS))
    n_pre = int(ops.moe_workspace_size_prefill(pre_max, HIDDEN, inter, TOPK, EXPERTS))
    ws = _shared_workspace(device, max(n_dec, n_pre), torch_mod=torch_mod)

    ptrs = torch_mod.empty((EXPERTS, 3, 3), dtype=torch_mod.int64)
    meta = torch_mod.empty((EXPERTS, 3, 4), dtype=torch_mod.int64)
    for e, pack in enumerate(inners):
        for p, name in enumerate(("gate", "up", "down")):
            lin = pack[name]
            if not meta_dev:
                ptrs[e, p, 0] = lin.trellis.data_ptr()
                ptrs[e, p, 1] = lin.suh.data_ptr()
                ptrs[e, p, 2] = lin.svh.data_ptr()
            meta[e, p] = torch_mod.tensor(
                [HIDDEN, inter, bx[name], CODEBOOK] if p < 2 else [inter, HIDDEN, bx[name], CODEBOOK]
            )

    emap = getattr(layer, "expert_map", None)
    if emap is None:
        emap = torch_mod.arange(EXPERTS, dtype=torch_mod.int32)

    st = {
        "ops": ops,
        "inter": inter,
        "act": act,
        "variant": variant,
        "ptrs": ptrs.to(device),
        "meta": meta.to(device),
        "emap": emap.to(device=device, dtype=torch_mod.int32),
        "layer": lid,
        "key": key,
        "bits_x2": bx["gate"],
        "bits_x2_proj": [bx["gate"], bx["up"], bx["down"]],
        "workspace": ws,
        "decode_max": dec_max,
        "prefill_max": pre_max,
        "calls": {"decode": 0, "prefill": 0},
    }
    layer._a4nx = st

    if not meta_dev:
        # Warm up both decode and prefill paths once before CUDA graph capture.
        for rows in (8, dec_max + 1):
            g = torch_mod.Generator(device=device).manual_seed(rows)
            x = (torch_mod.randn(rows, HIDDEN, device=device, generator=g) * 0.1).to(torch_mod.bfloat16)
            ids = torch_mod.arange(rows * TOPK, device=device).reshape(rows, TOPK) % EXPERTS
            w = torch_mod.full((rows, TOPK), 1.0 / TOPK, dtype=torch_mod.float32, device=device)
            y = _launch(st, x, ids, w, torch_mod=torch_mod)
            if not bool(torch_mod.isfinite(y).all()):
                raise RuntimeError(f"A4NX TP4 layer {lid}: warm-up output not finite at rows={rows}")
        st["calls"] = {"decode": 0, "prefill": 0}

    _BUILT.append({"layer": lid, "inter": inter, "key": key, "act": act, "variant": variant})
    logger.info(
        "A4NX_TP4 layer=%s I=%d bits_x2=%s key=%d act=%s variant=%s decode<=%d prefill<=%d ws=%.1fMiB%s",
        lid,
        inter,
        "/".join(str(bx[n]) for n in ("gate", "up", "down")),
        key,
        act,
        variant,
        dec_max,
        pre_max,
        ws.numel() * 4 / 2**20,
        " (meta)" if meta_dev else "",
    )


def _launch(st: dict[str, Any], x2d, ids, w, *, torch_mod=None):
    """Graph-safe kernel launch: zero set_modes calls, zero host syncs."""
    if torch_mod is None:
        import torch as torch_mod

    rows = int(x2d.shape[0])
    out = torch_mod.empty_like(x2d)
    ops = st["ops"]
    if rows <= st["decode_max"]:
        fn = ops.moe_out_decode_tc
        st["calls"]["decode"] += 1
    elif rows <= st["prefill_max"]:
        fn = ops.moe_out_prefill
        st["calls"]["prefill"] += 1
    else:
        raise RuntimeError(
            f"A4NX TP4: {rows} rows exceed prefill workspace ({st['prefill_max']}); "
            "raise A4NX_PREFILL_ROWS / VLLM_EXL3_TC_PREFILL_ROWS"
        )
    fn(x2d, ids, w, st["ptrs"], st["meta"], st["emap"], st["inter"], st["key"], out, st["workspace"])
    return out


def apply(x, topk_ids, topk_weights, layer, limit=None, *, torch_mod=None):
    """Execute one A4NX routed-expert layer. Raises on any mismatch (zero mul1 fallback)."""
    if torch_mod is None:
        import torch as torch_mod

    st = getattr(layer, "_a4nx", None)
    if st is None:
        raise RuntimeError("A4NX TP4 layer was not built after weight load (refusing fallback)")
    if limit is None or abs(float(limit) - 10.0) > 1e-6:
        raise RuntimeError(f"A4NX TP4 kernels clamp SwiGLU at 10.0; layer asked for {limit!r}")
    if x.numel() % HIDDEN != 0:
        raise RuntimeError(f"A4NX TP4: activation numel {x.numel()} is not divisible by hidden={HIDDEN}")
    tokens = x.numel() // HIDDEN
    x2d = x.reshape(tokens, HIDDEN)
    if x2d.dtype != torch_mod.bfloat16:
        raise RuntimeError(f"A4NX TP4: activations {x2d.dtype}, kernels require bfloat16")
    ids = topk_ids.reshape(tokens, -1)
    if ids.shape[-1] != TOPK:
        raise RuntimeError(f"A4NX TP4: top-{ids.shape[-1]} routing, kernels require top-{TOPK}")
    if ids.dtype != torch_mod.int64:
        ids = ids.to(torch_mod.int64)
    w = topk_weights.reshape(tokens, -1)
    if w.dtype != torch_mod.float32:
        w = w.float()
    return _launch(st, x2d.contiguous(), ids.contiguous(), w.contiguous(), torch_mod=torch_mod).to(dtype=x.dtype)


def stats() -> dict[str, Any]:
    return {
        "layers": list(_BUILT),
        "modes": {str(w): list(m) for w, m in sorted(_MODE_BY_WIDTH.items())},
        "decode_max": decode_max_rows(),
        "prefill_max": prefill_max_rows(),
    }


def _reset_for_tests() -> None:
    _OPS_BY_WIDTH.clear()
    _MODE_BY_WIDTH.clear()
    _WS.clear()
    _BUILT.clear()
