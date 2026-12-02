# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in capacity-aware routed-MoE chunk map (VLLM_EXL3_MOE_TP_SMALL_CARD).

The aligned split (VLLM_EXL3_MOE_TP_ALIGN=128) cuts DSV4.1's 2304-wide expert
intermediate dimension over tp=4 into chunks of 5/5/4/4 Hadamard blocks
(640/640/512/512), and VLLM_EXL3_MOE_TP_ROTATE=1 gives rank r of layer L chunk
(r + L) % 4. Setting VLLM_EXL3_MOE_TP_SMALL_CARD to one card's GPU serial or
UUID (never a TP index: CUDA orders devices fastest first, so rank order moves
with the hardware) gives that card a 4-block chunk on every layer; the three
other ranks rotate the two 5-block chunks and the remaining 4-block chunk, so
each holds a 5-block chunk on two layers in three.

VLLM_EXL3_MOE_TP_SMALL_384_LAYERS gives the small card 3 blocks and the other
ranks 5 each on backbone layers 0..N-1. Every DSV4.1 backbone layer is routed.
The rest keep the original chunk rotation using their absolute layer index.
The optional draft layers follow the original map. N defaults to zero.
"""
from __future__ import annotations

import functools
import os

ENV = "VLLM_EXL3_MOE_TP_SMALL_CARD"
ENV_384 = "VLLM_EXL3_MOE_TP_SMALL_384_LAYERS"
TAG = "EXL3_MOE_CAPMAP"
TP_SIZE = 4
FULL_WIDTH = 2304
ALIGN = 128
BLOCKS = (5, 5, 4, 4)  # chunk index -> 128-column blocks (aligned_tp_split order)
BLOCKS_384 = (5, 5, 5, 3)
SMALL_CHUNK = 3


def requested() -> str | None:
    """The card named by VLLM_EXL3_MOE_TP_SMALL_CARD, or None when unset/empty."""
    value = os.environ.get(ENV, "").strip()
    if not value:
        small_384_layers(None, None)
    return value or None


def small_384_layers(wanted: str | None, num_layers: int | None) -> int:
    raw = os.environ.get(ENV_384, "0")
    try:
        count = int(raw)
    except ValueError as exc:
        raise ValueError(f"{TAG}: {ENV_384} must be an integer, got {raw!r}") from exc
    if count < 0 or (num_layers is not None and count > num_layers):
        bound = num_layers if num_layers is not None else "num_moe_layers"
        raise ValueError(f"{TAG}: {ENV_384} must be in 0..{bound}, got {count}")
    if count and not wanted:
        raise ValueError(f"{TAG}: {ENV_384} requires {ENV}")
    if count and num_layers is None:
        raise ValueError(f"{TAG}: {ENV_384} requires the backbone MoE layer count")
    return count


def normalize_id(value: object) -> str:
    """Compare UUIDs with or without nvidia-smi's ``GPU-`` prefix, any case."""
    text = str(value or "").strip().lower()
    return text[4:] if text.startswith("gpu-") else text


def id_kind(value: str) -> str:
    """A UUID has dashes; a board serial (13 digits) has none."""
    return "uuid" if "-" in normalize_id(value) else "serial"


def chunk_blocks(size: int, tp_size: int, align: int) -> tuple[int, ...]:
    """Blocks per chunk index, exactly as ``exl3.aligned_tp_split`` counts them."""
    if align <= 0 or size % align:
        raise ValueError(f"{TAG}: size {size} is not a multiple of align {align}")
    base, rem = divmod(size // align, tp_size)
    return tuple(base + (1 if r < rem else 0) for r in range(tp_size))


def check_geometry(size: int, tp_size: int, align: int) -> None:
    """Require the exact served split."""
    if (tp_size, size, align) != (TP_SIZE, FULL_WIDTH, ALIGN):
        raise RuntimeError(
            f"{TAG}: {ENV} needs TP={TP_SIZE}, full={FULL_WIDTH}, align={ALIGN}; "
            f"got TP={tp_size}, full={size}, align={align}"
        )


def layer_chunks(layer_index: int, small_rank: int, tp_size: int = TP_SIZE) -> tuple[int, ...]:
    """Chunk index held by each TP rank on one layer.

    The small card always takes chunk 3 (4 blocks). The other ranks, in
    ascending rank order at positions 0..2, take chunk (position + L) % 3, so
    the 4-block chunk 2 visits each of them once every three layers.
    """
    if tp_size != TP_SIZE:
        raise RuntimeError(f"{TAG}: needs tensor parallel size 4, got {tp_size}")
    if isinstance(small_rank, bool) or not isinstance(small_rank, int) or not 0 <= small_rank < tp_size:
        raise RuntimeError(f"{TAG}: small rank {small_rank!r} is not a TP rank")
    if isinstance(layer_index, bool) or not isinstance(layer_index, int) or layer_index < 0:
        raise RuntimeError(f"{TAG}: layer index {layer_index!r} is invalid")
    chunks = [SMALL_CHUNK] * tp_size
    others = [r for r in range(tp_size) if r != small_rank]
    for position, rank in enumerate(others):
        chunks[rank] = (position + layer_index) % 3
    return tuple(chunks)


def rank_blocks(rank: int, small_rank: int, num_layers: int, layers_384: int = 0) -> list[int]:
    """Blocks this rank holds on layers 0..num_layers-1."""
    return [
        (BLOCKS_384 if layer < layers_384 else BLOCKS)[layer_chunks(layer, small_rank)[rank]]
        for layer in range(num_layers)
    ]


def shard_indices(size: int, unit: int, shard: tuple[int, int]) -> tuple[int, int]:
    """Convert an explicit column slice to checkpoint indices for both loaders."""
    offset, width = shard
    if (unit <= 0 or size * unit != FULL_WIDTH or not 0 <= offset < offset + width <= FULL_WIDTH
            or offset % unit or width % unit):
        raise ValueError(f"{TAG}: invalid shard {shard} for {size} units of {unit} columns")
    return offset // unit, width // unit


def pick_small_rank(identities: list[dict], wanted: str) -> int:
    """The single TP rank whose card matches ``wanted``; refuse otherwise.

    ``identities`` holds one gathered record per TP rank in group order, so
    every rank computes the same answer from the same list.
    """
    want = normalize_id(wanted)
    kind = id_kind(wanted)
    problems = []
    for index, ident in enumerate(identities):
        if ident.get("rank") != index or ident.get("size") != len(identities):
            problems.append(
                f"group slot {index} reports rank {ident.get('rank')}/{ident.get('size')}"
            )
        if not ident.get(kind):
            problems.append(f"rank {index} has no {kind}: {ident.get('error') or 'unknown'}")
    if problems:
        raise RuntimeError(f"{TAG}: cannot match {ENV}={wanted}: " + "; ".join(problems))
    matches = [i for i, ident in enumerate(identities) if normalize_id(ident[kind]) == want]
    if len(matches) != 1:
        seen = ", ".join(f"rank {i}={ident.get(kind)}" for i, ident in enumerate(identities))
        raise RuntimeError(
            f"{TAG}: {ENV}={wanted} matches {len(matches)} TP ranks (need exactly 1); {seen}"
        )
    return matches[0]


@functools.cache
def local_identity(rank: int, size: int) -> dict:
    """This process's card UUID (torch) and serial (NVML by UUID, never an NVML index).

    Never raises: a failure travels in ``error`` so every rank still joins the
    gather and all ranks refuse together instead of three hanging.
    """
    ident = {"rank": rank, "size": size, "uuid": None, "serial": None, "error": None}
    errors = []
    try:
        import torch

        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        ident["uuid"] = normalize_id(props.uuid)
    except Exception as exc:  # noqa: BLE001 - reported after the gather
        errors.append(f"uuid: {exc!r}")
    if ident["uuid"]:
        try:
            from vllm.third_party import pynvml

            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + ident["uuid"])
                serial = pynvml.nvmlDeviceGetSerial(handle)
                ident["serial"] = (serial.decode() if isinstance(serial, bytes) else str(serial)).strip()
            finally:
                pynvml.nvmlShutdown()
        except Exception as exc:  # noqa: BLE001 - reported after the gather
            errors.append(f"serial: {exc!r}")
    ident["error"] = "; ".join(errors) or None
    return ident


_LOGGED: set[tuple[str, int]] = set()


def _num_layers() -> int | None:
    try:
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        value = config.model_config.hf_text_config.num_hidden_layers if config else None
        return int(value) if value else None
    except Exception:  # noqa: BLE001 - 1a can still log the period when config is unavailable
        return None


def summary(rank: int, small_rank: int, ident: dict, num_layers: int | None,
            layers_384: int = 0) -> str:
    shown = num_layers or 3  # the map has period 3 in L
    blocks = rank_blocks(rank, small_rank, shown, layers_384)
    return (
        f"{TAG}: rank {rank}/{TP_SIZE} card uuid={ident.get('uuid')} serial={ident.get('serial')} "
        f"small_rank={small_rank} small={'yes' if rank == small_rank else 'no'} "
        f"layers={num_layers if num_layers else 'unknown (period 3 shown)'} "
        f"five_block_layers={blocks.count(5)}/{shown} blocks={''.join(map(str, blocks))}"
    )


def resolve_layer(
    wanted: str, geometry: dict, geometry_error: str | None, log=None,
) -> tuple[int, int, int, int, int, tuple[int, int] | None]:
    """Exchange geometry and card identities once per layer, then agree on the split."""
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    rank = group.rank_in_group
    num_layers = _num_layers()
    try:
        layers_384 = small_384_layers(wanted, num_layers)
        policy_error = None
    except ValueError as exc:
        layers_384 = 0
        policy_error = str(exc)
    mine = dict(local_identity(rank, group.world_size),
                wanted=normalize_id(wanted), geometry=geometry, geometry_error=geometry_error,
                layers_384=layers_384, policy_error=policy_error,
                backbone_layers=num_layers if layers_384 else None)
    gathered: list = [None] * group.world_size
    dist.all_gather_object(gathered, mine, group=group.cpu_group)

    agreed = gathered[0]["geometry"]
    for slot, row in enumerate(gathered):
        if row["geometry_error"] is not None:
            raise RuntimeError(f"{TAG}: group slot {slot} could not read layer geometry: {row['geometry_error']}")
        local = row["geometry"]
        tp_rank, tp_size = local["tp_rank"], local["tp_size"]
        if (tp_rank, tp_size) != (slot, len(gathered)):
            raise RuntimeError(
                f"{TAG}: layer TP {tp_rank}/{tp_size} differs from TP group slot {slot}/{len(gathered)}"
            )
        check_geometry(local["full"], tp_size, local["align"])
        if local["rotate"] != "1" or local["use_ep"]:
            raise RuntimeError(f"{TAG}: {ENV} needs VLLM_EXL3_MOE_TP_ROTATE=1 and use_ep=False; "
                               f"group slot {slot} has rotate={local['rotate']!r}, use_ep={local['use_ep']}")
        if local["layer_index"] != agreed["layer_index"]:
            raise RuntimeError(f"{TAG}: layer index mismatch: group slot 0 has {agreed['layer_index']}, "
                               f"group slot {slot} has {local['layer_index']}")
        if row["wanted"] != gathered[0]["wanted"]:
            raise RuntimeError(f"{TAG}: TP ranks disagree on {ENV}")
        if row["policy_error"] is not None:
            raise RuntimeError(f"{TAG}: group slot {slot}: {row['policy_error']}")
    if any((row["layers_384"], row["backbone_layers"]) !=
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
    return rank, TP_SIZE, agreed["full"], agreed["align"], (chunk - rank) % TP_SIZE, shard
