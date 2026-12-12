"""Checkpoint and startup protocol shared by the builder, child and launcher."""
import math
import re

FIELD = "dsv41_native_mxfp4_layers"
TAG = "DSV41_NATIVE_LOAD "
MAIN, DRAFT = range(40), range(40, 43)
EXPERTS, DRAFT_EXPERTS = 384, 128
HIDDEN, WIDTH, LOGICAL, PADDED = 5120, 2304, 576, 640
IMAGE_LABEL = "dsv41.native-fp4-r1"
TENSORS = re.compile(r"(layers|mtp)\.(\d+)\.ffn\.experts\.(.*)")
PACKED = ("trellis", "suh", "svh", "mul1")
NATIVE = ("weight", "scale")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def layers(value):
    require(isinstance(value, list) and all(type(i) is int and i in MAIN for i in value)
            and value == sorted(set(value)), f"invalid {FIELD}: {value!r}")
    return value


def expert_keys(prefix, count, suffixes):
    return {f"{prefix}.ffn.experts.{e}.{w}.{s}"
            for e in range(count) for w in ("w1", "w2", "w3") for s in suffixes}


def inventory(weights, selected):
    seen = {}
    for key in weights:
        if match := TENSORS.fullmatch(key):
            group, layer, _ = match.groups()
            layer = int(layer) + (40 if group == "mtp" else 0)
            require(layer in (DRAFT if group == "mtp" else MAIN), f"unexpected expert: {key}")
            seen.setdefault(layer, set()).add(key)
    for i in (*MAIN, *DRAFT):
        prefix = f"layers.{i}" if i in MAIN else f"mtp.{i - 40}"
        count = EXPERTS if i in MAIN else DRAFT_EXPERTS
        keys = expert_keys(prefix, count, NATIVE if i in selected or i in DRAFT else PACKED)
        require(seen.get(i) == keys, f"layer {i}: wrong expert tensor inventory")


def native_shape(proj, scale):
    rows, cols = (HIDDEN, WIDTH) if proj == "w2" else (WIDTH, HIDDEN)
    return rows, cols // (32 if scale else 2)


def marlin_shapes(experts, width):
    # Marlin W4 packing and MXFP4 groups. Order is w13, w2, then their scales.
    tile, pack_factor, group = 16, 8, 32
    gate_up = 2 * width
    return [
        [experts, HIDDEN // tile, gate_up * tile // pack_factor],
        [experts, width // tile, HIDDEN * tile // pack_factor],
        [experts, HIDDEN // group, gate_up],
        [experts, width // group, HIDDEN],
    ]


def check_native_header(name, tensor):
    _, proj, suffix = name.rsplit(".", 2)
    scale = suffix == "scale"
    shape = native_shape(proj, scale)
    dtypes = ("F8_E8M0",) if scale else ("I8", "U8")
    start, end = tensor["data_offsets"]
    require(tensor["dtype"] in dtypes and tuple(tensor["shape"]) == shape
            and end - start == math.prod(shape), f"wrong native tensor dtype/shape/size: {name}")
