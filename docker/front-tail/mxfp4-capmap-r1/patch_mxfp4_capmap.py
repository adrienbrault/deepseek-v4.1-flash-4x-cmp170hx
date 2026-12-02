#!/usr/bin/env python3
"""Anchor-checked patcher enabling uneven TP4 moe_capmap (384/512/640) on vLLM MXFP4 MoE.

Targets (under <site-packages>/vllm/):
  1. model_executor/layers/quantization/mxfp4.py:
     - Adds opt-in VLLM_MXFP4_MOE_CAPMAP=1 (default-off) helper calling
       vllm_exl3.moe_capmap.resolve_layer() with full = layer.moe_config.intermediate_size (2304).
     - Overrides intermediate_size_per_partition (and updates layer + moe_config unpadded/padded
       widths) in Mxfp4MoEMethod.create_weights to exact 128-aligned capmap width (384/512/640),
       recording layer._mxfp4_tp_shard = (offset, width). Zero Marlin padding waste.
  2. model_executor/layers/fused_moe/routed_experts.py:
     - Adds RoutedExperts._capmap_slice_loaded_weight() to slice w1/w3 weights & scales (unit=1),
       FP4-packed w2 weights (unit=2), and UE8M0 w2 scales (unit=32) using layer._mxfp4_tp_shard.
     - Rejects tp_shard_with_padding=True when _mxfp4_tp_shard is active (fail-closed).
     - When VLLM_MXFP4_MOE_CAPMAP != "1", _mxfp4_tp_shard is unset and stock uniform TP4 runs
       completely untouched.

Every anchor must match exactly once; otherwise nothing is written.
Usage:
  patch_mxfp4_capmap.py [--check] [--vllm-dir PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK_MXFP4 = "[mxfp4-moe-capmap]"
ENV_VAR = "VLLM_MXFP4_MOE_CAPMAP"


def compute_capmap_slice(
    dim_size: int,
    full_width: int,
    shard: tuple[int, int],
    expected_shard_size: int | None = None,
) -> tuple[int, int]:
    """Pure-Python slice math for MXFP4 weights & UE8M0 scales along intermediate dim.

    Args:
        dim_size: Checkpoint tensor size along shard_dim (e.g. 2304 for w1/w3 weight/scale,
            1152 for FP4-packed w2 weight, 72 for UE8M0 w2 scale).
        full_width: Unpadded full intermediate size (2304).
        shard: (offset, width) in logical intermediate columns (multiples of 128).
        expected_shard_size: If provided, verify length == expected_shard_size (zero padding).

    Returns:
        (start, length) indices into loaded_weight along shard_dim.
    """
    offset, width = shard
    if dim_size <= 0 or full_width <= 0 or full_width % dim_size != 0:
        raise ValueError(
            f"MXFP4_MOE_CAPMAP: checkpoint dim {dim_size} does not divide full={full_width}"
        )
    unit = full_width // dim_size
    if (
        width <= 0
        or offset < 0
        or offset + width > full_width
        or offset % unit != 0
        or width % unit != 0
    ):
        raise ValueError(
            f"MXFP4_MOE_CAPMAP: invalid shard {shard} for dim_size={dim_size}, "
            f"full={full_width}, unit={unit}"
        )
    start = offset // unit
    length = width // unit
    if expected_shard_size is not None and length != expected_shard_size:
        raise ValueError(
            f"MXFP4_MOE_CAPMAP: sliced length {length} != allocated shard size "
            f"{expected_shard_size} (shard={shard}, unit={unit})"
        )
    return start, length


MXFP4_HELPERS = '''# [mxfp4-moe-capmap] Opt-in uneven TP4 moe_capmap for native MXFP4 MoE (patch_mxfp4_capmap.py)
_MXFP4_CAPMAP_ENV = "VLLM_MXFP4_MOE_CAPMAP"


def _mxfp4_capmap_enabled() -> bool:
    return os.environ.get(_MXFP4_CAPMAP_ENV, "0") == "1"


def _resolve_mxfp4_capmap_shard(layer: RoutedExperts) -> tuple[int, int]:
    """Resolve (offset, width) in logical intermediate columns via vllm_exl3.moe_capmap."""
    import re

    from vllm_exl3 import moe_capmap

    wanted = moe_capmap.requested()
    if not wanted:
        raise RuntimeError(
            f"MXFP4_MOE_CAPMAP: {_MXFP4_CAPMAP_ENV}=1 requires {moe_capmap.ENV}"
        )

    geometry: dict = {}
    error: str | None = None
    try:
        moe = layer.moe_config
        tp_rank = int(moe.tp_rank)
        tp_size = int(moe.tp_size)
        full = int(moe.intermediate_size)
        geometry.update(
            tp_rank=tp_rank,
            tp_size=tp_size,
            full=full,
            align=moe_capmap.ALIGN,
            rotate=os.environ.get("VLLM_EXL3_MOE_TP_ROTATE", "0"),
            use_ep=bool(getattr(layer, "use_ep", False)),
        )
        name = str(getattr(layer, "layer_name", None) or getattr(layer, "prefix", None) or "")
        match = re.search(r"layers\\.(\\d+)", name)
        if not match:
            raise ValueError(f"routed layer {name!r} has no layers.N index")
        geometry["layer_index"] = int(match.group(1))
    except Exception as exc:  # noqa: BLE001 - passed to all_gather so ranks refuse together
        error = repr(exc)

    tp_rank, tp_size, full, align, rotation, shard = moe_capmap.resolve_layer(
        wanted, geometry, error, log=logger.info
    )
    if shard is not None:
        offset, width = shard
    else:
        chunk = (tp_rank + rotation) % tp_size
        blocks = moe_capmap.chunk_blocks(full, tp_size, align)
        offset = sum(blocks[:chunk]) * align
        width = blocks[chunk] * align

    if (
        width <= 0
        or offset < 0
        or offset + width > full
        or offset % align != 0
        or width % align != 0
    ):
        raise RuntimeError(
            f"MXFP4_MOE_CAPMAP: invalid shard ({offset}, {width}) for "
            f"full={full}, align={align}"
        )
    return offset, width


class Mxfp4MoEMethod(FusedMoEMethodBase):
'''


MXFP4_EDITS: list[tuple[str, str, str]] = [
    (
        "mxfp4:helpers",
        "class Mxfp4MoEMethod(FusedMoEMethodBase):\n",
        MXFP4_HELPERS,
    ),
    (
        "mxfp4:create_weights_capmap",
        '''        layer.params_dtype = params_dtype
        layer.num_experts = num_experts
        self.intermediate_size = intermediate_size_per_partition
        self.hidden_size = hidden_size
        weight_loader = extra_weight_attrs.pop("weight_loader")
''',
        '''        if _mxfp4_capmap_enabled() and num_experts == 384:  # backbone only; DSpark has 128 experts. [mxfp4-moe-capmap]
            cap_offset, cap_width = _resolve_mxfp4_capmap_shard(layer)
            intermediate_size_per_partition = cap_width
            layer._mxfp4_tp_shard = (cap_offset, cap_width)
            logger.info("MXFP4_CAPMAP layer=%s offset=%d width=%d", layer.layer_name, cap_offset, cap_width)
            layer.intermediate_size_per_partition = cap_width
            layer.moe_config.intermediate_size_per_partition = cap_width
            layer.moe_config.intermediate_size_per_partition_unpadded = cap_width

        layer.params_dtype = params_dtype
        layer.num_experts = num_experts
        self.intermediate_size = intermediate_size_per_partition
        self.hidden_size = hidden_size
        weight_loader = extra_weight_attrs.pop("weight_loader")
''',
    ),
]


ROUTED_EXPERTS_EDITS: list[tuple[str, str, str]] = [
    (
        "routed_experts:reject_padded_tp",
        '''        padded_tp = self.moe_config.tp_shard_with_padding
        if padded_tp:
''',
        '''        padded_tp = self.moe_config.tp_shard_with_padding
        if padded_tp and getattr(self, "_mxfp4_tp_shard", None) is not None:  # [mxfp4-moe-capmap]
            raise ValueError(
                "MXFP4_MOE_CAPMAP is incompatible with tp_shard_with_padding=True"
            )
        if padded_tp:
''',
    ),
    (
        "routed_experts:capmap_helper_and_w13",
        '''    def _load_w13(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        if self.moe_config.is_act_and_mul:
            shard_size = expert_data.shape[shard_dim] // 2
        else:
            shard_size = expert_data.shape[shard_dim]
        # Only narrow if the loaded_weight is not a scalar (0-dim tensor)
        # and we're not loading the full weight
        if not load_full and loaded_weight.ndim > 0:
            # When the parameter has been padded (e.g. MXFP4 rounding up
            # intermediate_size_per_partition), shard_size is the padded
            # size.  Compute the offset into the checkpoint weight using
            # the *unpadded* per-rank size so that every TP rank lands at
            # the correct slice.
            tp_size = self.moe_config.moe_parallel_config.tp_size
            loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
            start_offset = loaded_per_rank * tp_rank
            available = loaded_weight.shape[shard_dim] - start_offset
            if available <= 0:
                # If there is no available weight to load for this TP rank
                # (can happen on last TP rank with padding), we can skip
                # loading and return early
                return
            narrow_size = min(loaded_per_rank, available)
            loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
''',
        '''    def _capmap_slice_loaded_weight(
        self,
        loaded_weight: torch.Tensor,
        shard_dim: int,
        expected_shard_size: int,
    ) -> torch.Tensor | None:
        """Slice loaded_weight along shard_dim using layer._mxfp4_tp_shard when active."""
        shard = getattr(self, "_mxfp4_tp_shard", None)  # [mxfp4-moe-capmap]
        if shard is None:
            return None
        offset, width = shard
        full = int(self.moe_config.intermediate_size)
        dim_size = int(loaded_weight.shape[shard_dim])
        if dim_size <= 0 or full % dim_size != 0:
            raise ValueError(
                f"MXFP4_MOE_CAPMAP: checkpoint dim {dim_size} does not divide full={full}"
            )
        unit = full // dim_size
        if (
            width <= 0
            or offset < 0
            or offset + width > full
            or offset % unit != 0
            or width % unit != 0
        ):
            raise ValueError(
                f"MXFP4_MOE_CAPMAP: invalid shard {shard} for dim_size={dim_size}, "
                f"full={full}, unit={unit}"
            )
        start = offset // unit
        length = width // unit
        if length != expected_shard_size:
            raise ValueError(
                f"MXFP4_MOE_CAPMAP: sliced length {length} != allocated shard size "
                f"{expected_shard_size} (shard={shard}, unit={unit})"
            )
        return loaded_weight.narrow(shard_dim, start, length)

    def _load_w13(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        if self.moe_config.is_act_and_mul:
            shard_size = expert_data.shape[shard_dim] // 2
        else:
            shard_size = expert_data.shape[shard_dim]
        # Only narrow if the loaded_weight is not a scalar (0-dim tensor)
        # and we're not loading the full weight
        if not load_full and loaded_weight.ndim > 0:
            cap_sliced = self._capmap_slice_loaded_weight(  # [mxfp4-moe-capmap]
                loaded_weight, shard_dim, shard_size
            )
            if cap_sliced is not None:
                loaded_weight = cap_sliced
            else:
                # When the parameter has been padded (e.g. MXFP4 rounding up
                # intermediate_size_per_partition), shard_size is the padded
                # size.  Compute the offset into the checkpoint weight using
                # the *unpadded* per-rank size so that every TP rank lands at
                # the correct slice.
                tp_size = self.moe_config.moe_parallel_config.tp_size
                loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
                start_offset = loaded_per_rank * tp_rank
                available = loaded_weight.shape[shard_dim] - start_offset
                if available <= 0:
                    # If there is no available weight to load for this TP rank
                    # (can happen on last TP rank with padding), we can skip
                    # loading and return early
                    return
                narrow_size = min(loaded_per_rank, available)
                loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
''',
    ),
    (
        "routed_experts:load_w2_capmap",
        '''        if not load_full and loaded_weight.ndim > 0:
            # Same padding fix as _load_w13: use unpadded per-rank size.
            tp_size = self.moe_config.moe_parallel_config.tp_size
            loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
            start_offset = loaded_per_rank * tp_rank
            available = loaded_weight.shape[shard_dim] - start_offset
            if available <= 0:
                # If there is no available weight to load for this TP rank
                # (can happen on last TP rank with padding), we can skip
                # loading and return early
                return
            narrow_size = min(loaded_per_rank, available)
            loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
''',
        '''        if not load_full and loaded_weight.ndim > 0:
            cap_sliced = self._capmap_slice_loaded_weight(  # [mxfp4-moe-capmap]
                loaded_weight, shard_dim, expert_data.shape[shard_dim]
            )
            if cap_sliced is not None:
                loaded_weight = cap_sliced
            else:
                # Same padding fix as _load_w13: use unpadded per-rank size.
                tp_size = self.moe_config.moe_parallel_config.tp_size
                loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
                start_offset = loaded_per_rank * tp_rank
                available = loaded_weight.shape[shard_dim] - start_offset
                if available <= 0:
                    # If there is no available weight to load for this TP rank
                    # (can happen on last TP rank with padding), we can skip
                    # loading and return early
                    return
                narrow_size = min(loaded_per_rank, available)
                loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
''',
    ),
]


def apply_edits(
    path: Path,
    edits: list[tuple[str, str, str]],
    marker: str,
) -> tuple[str, bool]:
    """Validate all anchors in ``path`` and return ``(new_text, changed)``.

    Raises RuntimeError on any anchor miss, duplicate anchor, or partial patch state.
    """
    text = path.read_text(encoding="utf-8")
    if marker in text:
        missing_repls = [name for name, _, repl in edits if repl not in text]
        if missing_repls:
            raise RuntimeError(
                f"{path}: partially patched ({marker} present, missing {missing_repls})"
            )
        return text, False

    updated = text
    for name, anchor, replacement in edits:
        count = updated.count(anchor)
        if count != 1:
            raise RuntimeError(
                f"{path}: anchor {name!r} matched {count} times (expected exactly 1)"
            )
        updated = updated.replace(anchor, replacement, 1)

    if marker not in updated:
        raise RuntimeError(f"{path}: marker {marker!r} missing after applying edits")
    return updated, True


def patch_vllm_tree(vllm_dir: Path, check_only: bool = False) -> dict[str, str]:
    """Patch vllm MXFP4 + RoutedExperts atomically (validate all before any write)."""
    targets = [
        (vllm_dir / "model_executor" / "layers" / "quantization" / "mxfp4.py", MXFP4_EDITS),
        (vllm_dir / "model_executor" / "layers" / "fused_moe" / "routed_experts.py", ROUTED_EXPERTS_EDITS),
    ]
    staged: list[tuple[Path, str, bool]] = []
    for path, edits in targets:
        if not path.is_file():
            raise FileNotFoundError(f"target file not found: {path}")
        new_text, changed = apply_edits(path, edits, MARK_MXFP4)
        staged.append((path, new_text, changed))

    results: dict[str, str] = {}
    for path, new_text, changed in staged:
        if changed and not check_only:
            path.write_text(new_text, encoding="utf-8")
            results[str(path)] = "patched"
        elif changed:
            results[str(path)] = "ok-to-patch"
        else:
            results[str(path)] = "already-patched"
    return results


def _default_vllm_dir() -> Path:
    try:
        import vllm  # type: ignore[import-not-found]

        return Path(vllm.__file__).resolve().parent
    except Exception:
        return Path("/usr/local/lib/python3.12/dist-packages/vllm")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vllm-dir",
        type=Path,
        default=None,
        help="Path to vllm package directory (default: imported vllm or /usr/local/lib/python3.12/dist-packages/vllm)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate anchors without writing files.",
    )
    args = parser.parse_args(argv)
    vllm_dir = args.vllm_dir if args.vllm_dir is not None else _default_vllm_dir()
    results = patch_vllm_tree(vllm_dir, check_only=args.check)
    for path, status in results.items():
        print(f"MXFP4_CAPMAP_PATCH {status}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
