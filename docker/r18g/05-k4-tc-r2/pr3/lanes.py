"""Pure-Python mirror of the TC-v2 lane geometry of `moe_v2.cu` (PR 3 + 3b).

No torch, no CUDA. `LaneShape` follows the `LaneShape<kIntermediate, kBitsX2>` struct
of the PR 3 overlay, including every static_assert; the instance sets are what that
overlay compiles (served K2/K3 arms plus the three K4 arms). The tests compare these
against the overlay source; the ptxas report (`ptxas_v2.py`) uses them as the
expected TC-v2 instance set and the K4 twins.
"""
from dataclasses import dataclass

HIDDEN = 5120
WIDTHS = (640, 512, 384)
TOPK = 6
EXPERTS = 384
COLUMN_TILES = 4                 # kColumnTiles (column groups of n16 tiles)
LANE_THREADS = 256               # __launch_bounds__(kLaneThreads, 1)
REGISTER_CAP = 255               # 65536 / 256 > 255, so the per-thread maximum binds
ROUTE_INPUT_THREADS = 640
LONG_ASSIGNMENTS = 160           # kLongSliceAssignments == kLongDownAssignments
MAX_ASSIGNMENTS = 1024           # kLaneMaxAssignments
HOOK_ROWS = (43, 64)             # tc_moe_hook.select_path: TC-v2 rows
HOOK_WORKSPACE = (64, 640)       # the hook sizes one v2 workspace at 64 rows, I = 640
# moe_out_v2 dispatch order: the four served arms, then K4.
SERVED_ARMS = ((640, 6), (512, 6), (640, 4), (512, 4))
K4_ARMS = ((640, 8), (512, 8), (384, 8))
ARMS = SERVED_ARMS + K4_ARMS
BITS = (4, 6, 8)


def padded(n):
    """common.h padded_size: round up to whole H128 blocks."""
    return (n + 127) // 128 * 128


def admitted(intermediate, bits_x2):
    """The two LaneShape static_asserts: bits 4/6/8; I 512/640, or 384 at bits 8 only."""
    return bits_x2 in BITS and (intermediate in (512, 640) or (intermediate == 384 and bits_x2 == 8))


@dataclass(frozen=True)
class LaneShape:
    intermediate: int
    bits_x2: int
    gate_up_short_scale_k: int = 5120
    gate_up_short_slice_tiles: int = 20
    gate_up_long_scale_k: int = 1280
    gate_up_long_slice_tiles: int = 40

    @property
    def down_short_slice_tiles(self):
        i = self.intermediate
        return 20 if i == 640 else 16 if i == 512 else 12

    @property
    def down_long_slice_tiles(self):
        return self.intermediate // 16

    @property
    def gate_up_short_slices(self):
        return HIDDEN // (16 * self.gate_up_short_slice_tiles)

    @property
    def gate_up_long_slices(self):
        return HIDDEN // (16 * self.gate_up_long_slice_tiles)

    @property
    def down_short_slices(self):
        return self.intermediate // (16 * self.down_short_slice_tiles)

    @property
    def down_long_slices(self):
        return self.intermediate // (16 * self.down_long_slice_tiles)

    @property
    def activate_blocks(self):
        return self.intermediate // 128

    @property
    def activate_threads(self):
        return self.intermediate // 4

    def check(self):
        """Every static_assert of LaneShape, in source order."""
        i, s = self.intermediate, self
        asserts = [
            ("bits_x2 instance", self.bits_x2 in BITS),
            ("intermediate instance", admitted(i, self.bits_x2)),
            ("gate/up slice counts", s.gate_up_short_slices == 16 and s.gate_up_long_slices == 8),
            ("down slice counts", s.down_short_slices == 2 and s.down_long_slices == 1),
            ("short kSplit", s.gate_up_short_scale_k // (16 * s.gate_up_short_slice_tiles) == 16),
            ("long kSplit", s.gate_up_long_scale_k // (16 * s.gate_up_long_slice_tiles) == 2),
            ("kSplit bound", s.gate_up_short_scale_k // (16 * s.gate_up_short_slice_tiles) <= 32),
            ("scale groups divide K", HIDDEN % s.gate_up_short_scale_k == 0
             and HIDDEN % s.gate_up_long_scale_k == 0),
            ("column groups divide N", HIDDEN % (16 * COLUMN_TILES) == 0 and i % (16 * COLUMN_TILES) == 0),
            ("down short slices", i % (16 * s.down_short_slice_tiles) == 0),
            ("down long slices", i % (16 * s.down_long_slice_tiles) == 0),
            ("workspace covers the short path", s.gate_up_short_slices >= s.gate_up_long_slices
             and s.down_short_slices >= s.down_long_slices and s.down_short_slices <= 32),
            ("two H128 blocks per warp", ROUTE_INPUT_THREADS // 32 * 2 == HIDDEN // 128),
            # Beyond the struct: the activation launch is one warp per H128 block.
            ("activation threads", s.activate_threads == 32 * s.activate_blocks
             and padded(i) == 128 * s.activate_blocks),
        ]
        failed = [name for name, ok in asserts if not ok]
        if failed:
            raise ValueError(f"LaneShape<{i}, {self.bits_x2}>: {failed}")
        return self

    def kkt(self):
        """kKT of each launch_lane call site: gate/up short/long, down short/long."""
        return dict(gate_up_short=self.gate_up_short_slice_tiles, gate_up_long=self.gate_up_long_slice_tiles,
                    down_short=self.down_short_slice_tiles, down_long=self.down_long_slice_tiles)

    def gate_up_column_groups(self):
        return self.intermediate // 16 // COLUMN_TILES


def shapes(arms=ARMS):
    return [LaneShape(i, b).check() for i, b in arms]


def lane_kernels(arms=ARMS):
    """moe_lane_kernel<kNT, kKT, kBits> template arguments (sorted)."""
    return sorted({(COLUMN_TILES, k, s.bits_x2) for s in shapes(arms) for k in s.kkt().values()},
                  key=lambda key: (key[2], key[1]))


def unaligned_functions(arms=ARMS):
    """lane_tiles_unaligned<kGroups, kNT, kKT, kBits> (out of line, one per lane kernel and group count)."""
    return sorted({(g, nt, k, b) for nt, k, b in lane_kernels(arms) for g in (1, 2)},
                  key=lambda key: (key[3], key[2], key[0]))


def route_kernels(arms=ARMS):
    """route_and_gate_up_input<kScaleK, kSplit, kIntermediate, kBitsX2>: short and long gate/up."""
    keys = []
    for s in shapes(arms):
        for scale, tiles in ((s.gate_up_short_scale_k, s.gate_up_short_slice_tiles),
                             (s.gate_up_long_scale_k, s.gate_up_long_slice_tiles)):
            keys.append((scale, scale // (16 * tiles), s.intermediate, s.bits_x2))
    return sorted(set(keys), key=lambda key: (key[3], key[2], -key[0]))


def activate_kernels(arms=ARMS):
    """activate_down_row<kSlices, kRowBlocks>: gate/up slices (short 16, long 8) x H128 blocks."""
    return sorted({(n, s.activate_blocks) for s in shapes(arms)
                   for n in (s.gate_up_short_slices, s.gate_up_long_slices)},
                  key=lambda key: (key[1], -key[0]))


def combine_kernels(arms=ARMS):
    """combine_routes<kSlices>: the down slices of the short and long paths."""
    return sorted({(n,) for s in shapes(arms) for n in (s.down_short_slices, s.down_long_slices)},
                  reverse=True)


KINDS = {
    "moe_lane_kernel": lane_kernels,
    "lane_tiles_unaligned": unaligned_functions,
    "route_and_gate_up_input": route_kernels,
    "activate_down_row": activate_kernels,
    "combine_routes": combine_kernels,
}
# Entry kernels have a "Used N registers" line; lane_tiles_unaligned is a device function.
ENTRY_KINDS = ("moe_lane_kernel", "route_and_gate_up_input", "activate_down_row", "combine_routes")


def instances(arms=ARMS):
    return {kind: fn(arms) for kind, fn in KINDS.items()}


def new_instances():
    """What PR 3 adds to the TC library: instances of ARMS that SERVED_ARMS did not compile."""
    served = instances(SERVED_ARMS)
    return {kind: [k for k in keys if k not in served[kind]] for kind, keys in instances().items()}


def twin(kind, key):
    """The served (K3) instance a new instance is compared with: same arguments at bits 6.

    None when no K3 instance has those arguments (kKT 12 and 24 exist only at I384; the
    I384 route and activation kernels are new shapes). A new instance without a twin is
    FLAGged on any spill.
    """
    served = instances(SERVED_ARMS)[kind]
    if kind == "moe_lane_kernel":
        candidate = key[:2] + (6,)
    elif kind == "lane_tiles_unaligned":
        candidate = key[:3] + (6,)
    elif kind == "route_and_gate_up_input":
        candidate = key[:3] + (6,)
    else:
        candidate = None
    return candidate if candidate in served else None


def path(rows, topk=TOPK):
    """'long' or 'short': moe_out_v2_shaped switches at 160 routed assignments."""
    return "long" if rows * topk >= LONG_ASSIGNMENTS else "short"


def live_lanes(arms=ARMS, rows=range(HOOK_ROWS[0], HOOK_ROWS[1] + 1)):
    """{(I, bits): sorted kKT} the hook's 43..64-row calls actually launch."""
    live = {}
    for s in shapes(arms):
        k = s.kkt()
        used = set()
        for r in rows:
            p = path(r)
            used.add(k[f"gate_up_{p}"])
            used.add(k[f"down_{p}"])
        live[(s.intermediate, s.bits_x2)] = sorted(used)
    return live


def route_ints(assignments):
    """RouteLayout::ints."""
    header = 4
    tiles = header + (assignments + 3) // 4 * 4
    experts = tiles + 4 * assignments
    by_assignment = experts + assignments
    tile_trellis = (by_assignment + assignments + 1) // 2 * 2
    tile_columns = tile_trellis + 2 * 3 * assignments
    return tile_columns + 3 * assignments


def workspace_elements(rows, intermediate, topk=TOPK, experts=EXPERTS):
    """moe_workspace_size_v2 (FP32 elements); raises where the source TORCH_CHECKs."""
    hpad, ipad = padded(HIDDEN), padded(intermediate)
    if hpad != 5120 or ipad not in WIDTHS:
        raise ValueError("EXL3 MoE v2 supports hidden 5120 and intermediate 640, 512 or 384 only")
    if experts == 0:
        return 0
    assignments = rows * topk
    if assignments > MAX_ASSIGNMENTS:
        raise ValueError("at most 1024 routed assignments per call")
    gate_up_slices, down_slices = 16, 2   # kGateUpSlices, kDownSlices of LaneShape<640, 6>
    gate_up = 2 * gate_up_slices * ipad
    down = down_slices * hpad
    operands = 2 * hpad + ipad
    unscale = (assignments * (2 * gate_up_slices + down_slices) + 3) // 4 * 4
    return assignments * (gate_up + down + operands) + unscale + route_ints(assignments)
