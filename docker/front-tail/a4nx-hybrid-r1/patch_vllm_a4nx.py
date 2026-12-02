#!/usr/bin/env python3
"""Anchor-checked patcher to wire TP4 A4NX + native MXFP4 routing + format-aware capmap
into vllm_exl3 inside dsv41:k4-tc-r2.

Targets (under <site-packages>/vllm_exl3/):
  1. exl3.py:
     - Adds "a4nx" suffix and w13_a4nx / w2_a4nx marker parameters
     - Counts markers per layer in Python (meta-safe) and checks _A4NX_MARKER (0x83DCD12D)
     - Allows 8-word trellis steps (A4NX 2.5 = 40 words) at load & prescan, re-enforcing % 16 for non-A4NX
     - Builds lightweight _A4nxInner records and dispatches to a4nx_tp4_hook.build/apply (zero mul1 fallback)
     - Intercepts apply_exl3_experts AFTER dsv41_row_mask.mask_routes (A4NX kernels skip id < 0 safely)
  2. moe_capmap.py:
     - Adds VLLM_EXL3_MOE_TP_SMALL_384_LAYER_IDS ("all" or comma-separated layer IDs) so the small card
       (6658) can take I=384 (5,5,5,3) on every A4NX layer regardless of whether layer_index >= 21,
       fully gathered & verified across TP ranks. Backward-compatible when unset.
  3. deepseek_v41.py:
     - Routes layers listed in quantization_config["dsv41_native_mxfp4_layers"] or
       quantization_config["source_expert_layers"] to Mxfp4Config().get_quant_method(layer, prefix) (Marlin),
       wrapping apply with depth_apply for VLLM_DSV41_MOE_ROW_MASK compatibility (no -1 sentinel in Marlin).

Every anchor must match exactly once; otherwise nothing is written.
Usage:
  patch_vllm_a4nx.py [--check] [--vllm-exl3-dir PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK_EXL3 = "[a4nx-tp4-hybrid]"
MARK_CAPMAP = "[a4nx-tp4-capmap]"
MARK_DSV41 = "[a4nx-tp4-native-mxfp4]"


EXL3_HELPERS = '''


# [a4nx-tp4-hybrid] A4NX TP4 routed experts (patch_vllm_a4nx.py)
_A4NX_MARKER = -2082680531
_A4NX_HOOK = None


def _a4nx_hook():
    global _A4NX_HOOK
    if _A4NX_HOOK is None:
        import importlib.util as _ilu
        path = os.environ.get("A4NX_HOOK", "/opt/a4nx-tp4/a4nx_tp4_hook.py")
        spec = _ilu.spec_from_file_location("a4nx_tp4_hook", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"A4NX TP4: cannot load hook from {path}")
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _A4NX_HOOK = mod
    return _A4NX_HOOK


def _a4nx_layer_kind(layer) -> bool:
    """True when every local expert projection carried the a4nx marker and none mcg / mul1."""
    c = getattr(layer, "_a4nx_marker_loads", None) or {}
    n_a4 = int(c.get("a4nx", 0))
    if n_a4 == 0:
        return False
    n_exp = int(len(layer.gate_trellis))
    if n_a4 != 3 * n_exp or c.get("mcg") or c.get("mul1"):
        raise RuntimeError(
            f"A4NX {getattr(layer, 'layer_name', '?')}: {n_a4} a4nx markers for {n_exp} local experts "
            f"(need {3 * n_exp}), mcg={c.get('mcg', 0)}, mul1={c.get('mul1', 0)}: a layer must be all A4NX or none"
        )
    return True


class _A4nxInner:
    """Plain trellis/suh/svh container for one TP-sliced A4NX projection (no LinearEXL3)."""
    __slots__ = ("trellis", "suh", "svh", "mcg", "mul1")

    def __init__(self, trellis, suh, svh, mcg=None, mul1=None):
        self.trellis = trellis.contiguous()
        self.suh = suh.contiguous()
        self.svh = svh.contiguous()
        self.mcg = None
        self.mul1 = None


def _a4nx_mk(layer):
    return _A4nxInner if getattr(layer, "_a4nx_layer", False) else make_linear_exl3
'''


EXL3_EDITS: list[tuple[str, str, str]] = [
    (
        "exl3:suffixes",
        'EXL3_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1")\n',
        'EXL3_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1", "a4nx")  # [a4nx-tp4-hybrid]\n',
    ),
    (
        "exl3:params",
        '''        w2_mul1 = Parameter(
            torch.zeros(num_experts, 1, dtype=torch.int32),
            requires_grad=False,
        )
''',
        '''        w2_mul1 = Parameter(
            torch.zeros(num_experts, 1, dtype=torch.int32),
            requires_grad=False,
        )
        # [a4nx-tp4-hybrid] A4NX codebook markers
        w13_a4nx = Parameter(torch.zeros(num_experts, 2, 1, dtype=torch.int32), requires_grad=False)
        w2_a4nx = Parameter(torch.zeros(num_experts, 1, dtype=torch.int32), requires_grad=False)
''',
    ),
    (
        "exl3:packed_dict",
        '''            "w2_mul1": w2_mul1,
        }
''',
        '''            "w2_mul1": w2_mul1,
            "w13_a4nx": w13_a4nx,  # [a4nx-tp4-hybrid]
            "w2_a4nx": w2_a4nx,
        }
''',
    ),
    (
        "exl3:marker_load",
        '''        if suffix in ("mcg", "mul1"):
            # Codebook markers are scalars ([] or [1]); keep the value per expert
            # tensor so process_weights_after_loading can pick the codebook.
            if owner_mod is None:
                raise RuntimeError("EXL3 marker load missing owner module")
''',
        '''        if suffix in ("mcg", "mul1", "a4nx"):  # [a4nx-tp4-hybrid]
            # Codebook markers are scalars ([] or [1]); keep the value per expert
            # tensor so process_weights_after_loading can pick the codebook.
            if owner_mod is None:
                raise RuntimeError("EXL3 marker load missing owner module")
            _a4c = owner_mod.__dict__.setdefault("_a4nx_marker_loads", {})  # [a4nx-tp4-hybrid]
            _a4c[suffix] = _a4c.get(suffix, 0) + 1
            if suffix == "a4nx" and loaded.numel() and int(loaded.reshape(-1)[0].item()) != _A4NX_MARKER:
                raise RuntimeError(f"A4NX marker value {int(loaded.reshape(-1)[0].item())} != {_A4NX_MARKER}")
''',
    ),
    (
        "exl3:owner_bind",
        '''            "w2_mcg",
            "w2_mul1",
        ):
            if hasattr(layer, name):
''',
        '''            "w2_mcg",
            "w2_mul1",
            "w13_a4nx",  # [a4nx-tp4-hybrid]
            "w2_a4nx",
        ):
            if hasattr(layer, name):
''',
    ),
    (
        "exl3:process_marker_gate",
        '''        _check_moe_codebook_markers(layer.w2_mcg, layer.w2_mul1, "w2")
        if moe_layer_is_gateless(layer):
''',
        '''        layer._a4nx_layer = _a4nx_layer_kind(layer)  # [a4nx-tp4-hybrid]
        if not layer._a4nx_layer:
            _check_moe_codebook_markers(layer.w2_mcg, layer.w2_mul1, "w2")
            for _pl in (layer.gate_trellis, layer.up_trellis, layer.down_trellis):
                for _t in _pl:
                    if int(_t.shape[-1]) % 16:
                        raise RuntimeError(
                            f"EXL3 trellis K_words not multiple of 16: {tuple(_t.shape)} "
                            "(only A4NX layers take half-bit rates)"
                        )
        if not layer._a4nx_layer and moe_layer_is_gateless(layer):
''',
    ),
    (
        "exl3:process_w13_marker_gate",
        '''        else:
            _check_moe_codebook_markers(layer.w13_mcg, layer.w13_mul1, "w13")
''',
        '''        elif not layer._a4nx_layer:
            _check_moe_codebook_markers(layer.w13_mcg, layer.w13_mul1, "w13")
''',
    ),
    (
        "exl3:sharded_mod8",
        '''            if int(sharded.shape[-1]) % 16 != 0:
                raise RuntimeError(
                    f"EXL3 trellis K_words not multiple of 16 {context}: {tuple(sharded.shape)}"
                )
''',
        '''            if int(sharded.shape[-1]) % 8 != 0:  # [a4nx-tp4-hybrid] A4NX 2.5 = 40 words
                raise RuntimeError(
                    f"EXL3 trellis K_words not multiple of 8 {context}: {tuple(sharded.shape)}"
                )
''',
    ),
    (
        "exl3:prescan_mod8",
        '                        or shape[-1] % 16 or not 2 <= shape[-1] // 16 <= 8\n',
        '                        or shape[-1] % 8 or not 32 <= shape[-1] <= 128  # [a4nx-tp4-hybrid]\n',
    ),
    (
        "exl3:make_gate",
        '''            gate = make_linear_exl3(
                gt,''',
        '''            gate = _a4nx_mk(layer)(  # [a4nx-tp4-hybrid]
                gt,''',
    ),
    (
        "exl3:make_up",
        '''            up = make_linear_exl3(
                ut,''',
        '''            up = _a4nx_mk(layer)(  # [a4nx-tp4-hybrid]
                ut,''',
    ),
    (
        "exl3:make_down",
        '''            down = make_linear_exl3(
                dt,''',
        '''            down = _a4nx_mk(layer)(  # [a4nx-tp4-hybrid]
                dt,''',
    ),
    (
        "exl3:build_early_return",
        '''        fused_ok = False
        fused_err = None
        # Fused/native MoE launches take a single K for gate/up/down across the
''',
        '''        if layer._a4nx_layer:  # [a4nx-tp4-hybrid] A4NX TP4 kernels; no coop/fused/mul1 TC state
            layer._exl3_ptrs = None
            layer._exl3_tc = None
            _a4nx_hook().build(layer, inners)
            gc.collect()
            return
        fused_ok = False
        fused_err = None
        # Fused/native MoE launches take a single K for gate/up/down across the
''',
    ),
    (
        "exl3:apply_experts_dispatch",
        '''    if _route_stats is not None:
        _route_stats.record(layer, topk_ids)
    if getattr(layer, "_exl3_mixed_store", None) is not None:
''',
        '''    if _route_stats is not None:
        _route_stats.record(layer, topk_ids)
    if getattr(layer, "_a4nx_layer", False):  # [a4nx-tp4-hybrid] after row-mask; zero mul1 fallback
        return _a4nx_hook().apply(x, topk_ids, topk_weights, layer, limit)
    if getattr(layer, "_exl3_mixed_store", None) is not None:
''',
    ),
    (
        "exl3:apply_fused_dispatch",
        '''    """One exl3_moe launch per layer, with fat-expert fallback. Supports mixed-K via exl3_moe_mixedk."""
''',
        '''    """One exl3_moe launch per layer, with fat-expert fallback. Supports mixed-K via exl3_moe_mixedk."""
    if getattr(layer, "_a4nx_layer", False):  # [a4nx-tp4-hybrid]
        return _a4nx_hook().apply(x2d, ids, weights, layer, limit)
''',
    ),
]


CAPMAP_EDITS: list[tuple[str, str, str]] = [
    (
        "capmap:env_const",
        'ENV_384 = "VLLM_EXL3_MOE_TP_SMALL_384_LAYERS"\n',
        'ENV_384 = "VLLM_EXL3_MOE_TP_SMALL_384_LAYERS"\n'
        'ENV_384_IDS = "VLLM_EXL3_MOE_TP_SMALL_384_LAYER_IDS"  # [a4nx-tp4-capmap]\n',
    ),
    (
        "capmap:parse_ids",
        '''def small_384_layers(wanted: str | None, num_layers: int | None) -> int:
''',
        '''def small_384_layer_ids(wanted: str | None, num_layers: int | None) -> tuple[str, tuple[int, ...]]:
    """Parse VLLM_EXL3_MOE_TP_SMALL_384_LAYER_IDS: "", "all", or comma-separated layer IDs."""
    raw = os.environ.get(ENV_384_IDS, "").strip()
    if not raw:
        return ("none", ())
    if not wanted:
        raise ValueError(f"{TAG}: {ENV_384_IDS} requires {ENV}")
    if raw.lower() == "all":
        return ("all", ())
    ids: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            idx = int(tok)
        except ValueError as exc:
            raise ValueError(f"{TAG}: {ENV_384_IDS} has non-integer {tok!r}") from exc
        if idx < 0 or (num_layers is not None and idx >= num_layers):
            bound = num_layers if num_layers is not None else "num_moe_layers"
            raise ValueError(f"{TAG}: {ENV_384_IDS} index {idx} out of 0..{bound}")
        ids.append(idx)
    return ("ids", tuple(sorted(set(ids))))


def small_384_layers(wanted: str | None, num_layers: int | None) -> int:
''',
    ),
    (
        "capmap:requested_check",
        '''    if not value:
        small_384_layers(None, None)
    return value or None
''',
        '''    if not value:
        small_384_layers(None, None)
        small_384_layer_ids(None, None)
    return value or None
''',
    ),
    (
        "capmap:rank_blocks_summary",
        '''def rank_blocks(rank: int, small_rank: int, num_layers: int, layers_384: int = 0) -> list[int]:
    """Blocks this rank holds on layers 0..num_layers-1."""
    return [
        (BLOCKS_384 if layer < layers_384 else BLOCKS)[layer_chunks(layer, small_rank)[rank]]
        for layer in range(num_layers)
    ]
''',
        '''def rank_blocks(
    rank: int,
    small_rank: int,
    num_layers: int,
    layers_384: int = 0,
    ids_384_mode: str = "none",
    ids_384: tuple[int, ...] = (),
) -> list[int]:
    """Blocks this rank holds on layers 0..num_layers-1."""
    ids_set = set(ids_384)
    return [
        (
            BLOCKS_384
            if (layer < layers_384 or ids_384_mode == "all" or (ids_384_mode == "ids" and layer in ids_set))
            else BLOCKS
        )[layer_chunks(layer, small_rank)[rank]]
        for layer in range(num_layers)
    ]
''',
    ),
    (
        "capmap:summary_fn",
        '''def summary(rank: int, small_rank: int, ident: dict, num_layers: int | None,
            layers_384: int = 0) -> str:
    shown = num_layers or 3  # the map has period 3 in L
    blocks = rank_blocks(rank, small_rank, shown, layers_384)
    return (
        f"{TAG}: rank {rank}/{TP_SIZE} card uuid={ident.get('uuid')} serial={ident.get('serial')} "
        f"small_rank={small_rank} small={'yes' if rank == small_rank else 'no'} "
        f"layers={num_layers if num_layers else 'unknown (period 3 shown)'} "
        f"five_block_layers={blocks.count(5)}/{shown} blocks={''.join(map(str, blocks))}"
    )
''',
        '''def summary(
    rank: int,
    small_rank: int,
    ident: dict,
    num_layers: int | None,
    layers_384: int = 0,
    ids_384_mode: str = "none",
    ids_384: tuple[int, ...] = (),
) -> str:
    shown = num_layers or 3  # the map has period 3 in L
    blocks = rank_blocks(rank, small_rank, shown, layers_384, ids_384_mode, ids_384)
    ids_note = ""
    if ids_384_mode == "all":
        ids_note = " ids_384=all"
    elif ids_384_mode == "ids":
        ids_note = f" ids_384={','.join(map(str, ids_384))}"
    return (
        f"{TAG}: rank {rank}/{TP_SIZE} card uuid={ident.get('uuid')} serial={ident.get('serial')} "
        f"small_rank={small_rank} small={'yes' if rank == small_rank else 'no'} "
        f"layers={num_layers if num_layers else 'unknown (period 3 shown)'} "
        f"five_block_layers={blocks.count(5)}/{shown} blocks={''.join(map(str, blocks))}{ids_note}"
    )
''',
    ),
    (
        "capmap:resolve_gather",
        '''    try:
        layers_384 = small_384_layers(wanted, num_layers)
        policy_error = None
    except ValueError as exc:
        layers_384 = 0
        policy_error = str(exc)
    mine = dict(local_identity(rank, group.world_size),
                wanted=normalize_id(wanted), geometry=geometry, geometry_error=geometry_error,
                layers_384=layers_384, policy_error=policy_error,
                backbone_layers=num_layers if layers_384 else None)
''',
        '''    try:
        layers_384 = small_384_layers(wanted, num_layers)
        ids_384_mode, ids_384 = small_384_layer_ids(wanted, num_layers)
        policy_error = None
    except ValueError as exc:
        layers_384 = 0
        ids_384_mode, ids_384 = ("none", ())
        policy_error = str(exc)
    mine = dict(local_identity(rank, group.world_size),
                wanted=normalize_id(wanted), geometry=geometry, geometry_error=geometry_error,
                layers_384=layers_384, ids_384_mode=ids_384_mode, ids_384=ids_384,
                policy_error=policy_error,
                backbone_layers=num_layers if (layers_384 or ids_384_mode != "none") else None)
''',
    ),
    (
        "capmap:resolve_agree",
        '''    if any((row["layers_384"], row["backbone_layers"]) !=
           (gathered[0]["layers_384"], gathered[0]["backbone_layers"]) for row in gathered):
        raise RuntimeError(f"{TAG}: TP ranks disagree on {ENV_384} or the backbone layer count")

    small = pick_small_rank(gathered, gathered[0]["wanted"])
    layer_index = agreed["layer_index"]
    chunk = layer_chunks(layer_index, small)[rank]
    shard = None
    if layer_index < layers_384:
        shard = (sum(BLOCKS_384[:chunk]) * ALIGN, BLOCKS_384[chunk] * ALIGN)
    key = (mine["wanted"], rank)
    if log is not None and key not in _LOGGED:
        log(summary(rank, small, mine, num_layers, layers_384))
        _LOGGED.add(key)
''',
        '''    if any((row["layers_384"], row["ids_384_mode"], row["ids_384"], row["backbone_layers"]) !=
           (gathered[0]["layers_384"], gathered[0]["ids_384_mode"], gathered[0]["ids_384"],
            gathered[0]["backbone_layers"]) for row in gathered):
        raise RuntimeError(f"{TAG}: TP ranks disagree on {ENV_384}/{ENV_384_IDS} or the backbone layer count")

    small = pick_small_rank(gathered, gathered[0]["wanted"])
    layer_index = agreed["layer_index"]
    chunk = layer_chunks(layer_index, small)[rank]
    shard = None
    use_384 = (
        layer_index < layers_384
        or ids_384_mode == "all"
        or (ids_384_mode == "ids" and layer_index in ids_384)
    )
    if use_384:
        shard = (sum(BLOCKS_384[:chunk]) * ALIGN, BLOCKS_384[chunk] * ALIGN)
    key = (mine["wanted"], rank)
    if log is not None and key not in _LOGGED:
        log(summary(rank, small, mine, num_layers, layers_384, ids_384_mode, ids_384))
        _LOGGED.add(key)
''',
    ),
]


DSV41_HELPERS = '''


# [a4nx-tp4-native-mxfp4] Route selected main routed-expert layers to native MXFP4/Marlin
def _native_mxfp4_layer_set(config: object) -> frozenset[int]:
    raw = getattr(config, "raw_config", None) or {}
    if not isinstance(raw, Mapping):
        return frozenset()
    a = raw.get("dsv41_native_mxfp4_layers")
    b = raw.get("source_expert_layers")
    if a is not None and b is not None and sorted(set(a)) != sorted(set(b)):
        raise ValueError(
            f"quantization_config mismatch: dsv41_native_mxfp4_layers={a!r} vs source_expert_layers={b!r}"
        )
    chosen = a if a is not None else b
    if not chosen:
        return frozenset()
    if not isinstance(chosen, list) or not all(type(i) is int and 0 <= i < 40 for i in chosen):
        raise ValueError(f"invalid native MXFP4 layer list: {chosen!r}")
    return frozenset(chosen)


def _native_depth_apply(apply, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
    if os.environ.get("VLLM_DSV41_MOE_ROW_MASK"):
        from vllm.utils import dsv41_row_mask

        if dsv41_row_mask.target_enabled(layer):
            ids, weights = dsv41_row_mask.mask_routes(topk_ids, topk_weights, layer)
            dead = ids[:, :1] < 0
            routed = apply(
                layer,
                x.masked_fill(dead, 0),
                weights,
                ids.clamp_min(0),
                shared_experts,
                shared_experts_input,
            )
            return routed.masked_fill(dead, 0)
    return apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
'''


DSV41_EDITS: list[tuple[str, str, str]] = [
    (
        "dsv41:route_native_mxfp4",
        '''            if RoutedExperts and isinstance(layer, RoutedExperts):
                global_num_experts = getattr(layer, "global_num_experts", None)
''',
        '''            if RoutedExperts and isinstance(layer, RoutedExperts):
                _native_ids = _native_mxfp4_layer_set(self)  # [a4nx-tp4-native-mxfp4]
                _lid = _layer_index(prefix)
                if _lid is not None and _lid in _native_ids:
                    from functools import partial as _partial
                    from vllm.model_executor.layers.quantization.mxfp4 import (
                        Mxfp4Config,
                        Mxfp4MoEMethod,
                        Mxfp4MoeBackend,
                    )

                    _method = Mxfp4Config().get_quant_method(layer, prefix)
                    if type(_method) is not Mxfp4MoEMethod or _method.mxfp4_backend is not Mxfp4MoeBackend.MARLIN:
                        raise RuntimeError(f"native MXFP4 layer {_lid}: Marlin backend required, got {_method!r}")
                    _method.apply = _partial(_native_depth_apply, _method.apply)
                    return _method
                global_num_experts = getattr(layer, "global_num_experts", None)
''',
    ),
]


def apply_edits(
    text: str,
    edits: list[tuple[str, str, str]],
    marker: str,
    helpers: str = "",
    *,
    filename: str = "<file>",
) -> tuple[str, bool]:
    """Apply exact-once edits. Returns (new_text, already_patched)."""
    if marker in text:
        return text, True
    missing = []
    for label, old, _ in edits:
        cnt = text.count(old)
        if cnt != 1:
            missing.append((label, cnt))
    if missing:
        raise ValueError(f"{filename}: anchors not found exactly once: {missing}")
    out = text
    for _, old, new in edits:
        out = out.replace(old, new, 1)
    if helpers:
        out = out.rstrip("\n") + helpers + "\n"
    compile(out, filename, "exec")
    return out, False


def patch_directory(vllm_exl3_dir: Path, *, check_only: bool = False) -> dict[str, str]:
    """Patch exl3.py, moe_capmap.py, and deepseek_v41.py (if present) under vllm_exl3_dir."""
    targets = [
        ("exl3.py", EXL3_EDITS, MARK_EXL3, EXL3_HELPERS, True),
        ("moe_capmap.py", CAPMAP_EDITS, MARK_CAPMAP, "", True),
        ("deepseek_v41.py", DSV41_EDITS, MARK_DSV41, DSV41_HELPERS, True),
    ]
    results: dict[str, str] = {}
    planned: list[tuple[Path, str]] = []
    for fname, edits, marker, helpers, required in targets:
        path = vllm_exl3_dir / fname
        if not path.is_file():
            if required:
                raise FileNotFoundError(f"required target missing: {path}")
            results[fname] = "skipped (missing)"
            continue
        before = path.read_text(encoding="utf-8")
        after, already = apply_edits(before, edits, marker, helpers, filename=str(path))
        if already:
            results[fname] = "already_patched"
        else:
            results[fname] = "check_ok" if check_only else f"patched ({len(edits)} edits)"
            if not check_only:
                planned.append((path, after))

    # Write only after ALL targets passed anchor + syntax checks.
    for path, content in planned:
        path.write_text(content, encoding="utf-8")
        pycache = path.parent / "__pycache__"
        if pycache.is_dir():
            for pyc in pycache.glob(f"{path.stem}.*.pyc"):
                pyc.unlink()
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Patch vllm_exl3 for TP4 A4NX + native MXFP4 hybrid serving")
    ap.add_argument("--check", action="store_true", help="Verify all anchors without writing")
    ap.add_argument(
        "--vllm-exl3-dir",
        type=Path,
        default=Path("/usr/local/lib/python3.12/dist-packages/vllm_exl3"),
        help="Path to vllm_exl3 package directory",
    )
    args = ap.parse_args(argv)
    res = patch_directory(args.vllm_exl3_dir, check_only=args.check)
    for k, v in res.items():
        print(f"patch_vllm_a4nx: {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
