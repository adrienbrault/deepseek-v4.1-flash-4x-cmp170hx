"""Pure-Python mirror of the TC prefill and 7b tile arithmetic (PR 1 of DESIGN.md).

No torch, no CUDA. `TileRing` follows `codec.cuh` (both copies), `Shape` follows the
GEMM `Shape` of `moe_prefill.cu` and `moe_prefill_try.cu`, and the instance lists
are the ones the PR 2 overlays compile. The tests compare these against the overlay
sources; the build report (`ptxas_report.py`) uses them as the expected instance set.
"""
from dataclasses import dataclass

HIDDEN = 5120
WIDTHS = (640, 512, 384)
# Kernel constants shared by both prefill files.
TILE_ROWS = 64
WARPS = 8
THREADS = 32 * WARPS
KC = 64
STEPS = KC // 16
STAGES = 3
# GA100 (sm_80): 164 KiB of shared memory per SM, 163 KiB opt-in per block, 1 KiB
# reserved per resident block, 64 Ki 32-bit registers per SM, 255 per thread.
SMEM_PER_SM = 164 * 1024
SMEM_PER_BLOCK = 163 * 1024
SMEM_RESERVED_PER_BLOCK = 1024
REGISTERS_PER_SM = 65536
MAX_REGISTERS_PER_THREAD = 255
# __launch_bounds__(kThreads, minBlocks) of each library's gemm.
MIN_BLOCKS = {"tc_prefill": 1, "prefill_7b": 2}

# bits_x2 of each K: K2 = 4, K3 = 6, K4 = 8.
SERVED_BITS = (6, 4)
K4_BITS = 8
# TC prefill host ladder order (moe_prefill.cu): the six served arms, then K4.
TC_PREFILL_PAIRS = ((640, 6), (512, 6), (384, 6), (640, 4), (512, 4), (384, 4),
                    (640, 8), (512, 8), (384, 8))
# 7b EXL3_MOE_PREFILL_CONFIGS order (moe_prefill_try.cu): served six, then K4.
PREFILL_7B_PAIRS = ((640, 6), (640, 4), (512, 6), (512, 4), (384, 6), (384, 4),
                    (640, 8), (512, 8), (384, 8))


@dataclass(frozen=True)
class TileRing:
    """codec.cuh TileRing<kBitsX2>: one 16x16 trellis tile as a bit ring."""
    bits_x2: int

    @property
    def whole(self):
        return self.bits_x2 // 2

    @property
    def odd(self):
        return bool(self.bits_x2 & 1)

    @property
    def ring_bits(self):
        return 128 * self.bits_x2

    @property
    def words(self):
        return 4 * self.bits_x2

    @property
    def tile_halfwords(self):
        return 8 * self.bits_x2

    @property
    def tile_bytes(self):
        return 2 * self.tile_halfwords

    def rel(self, j):
        return j * self.whole + ((j + 1) // 2 if self.odd else 0)

    @property
    def window_bits(self):
        return self.rel(7) + 16

    @property
    def window_words(self):
        return (self.window_bits + 31) // 32

    @property
    def load_words(self):
        return (31 + self.window_bits + 31) // 32

    def check(self):
        if self.load_words > self.words:
            raise ValueError("window exceeds the ring")
        return self


@dataclass(frozen=True)
class Shape:
    """GEMM Shape<K, N, Projections, First, TPW, Bits> of both prefill files."""
    k: int
    n: int
    projections: int
    first: int
    tpw: int
    bits_x2: int

    @property
    def tile_bytes(self):
        return 16 * self.bits_x2

    @property
    def block_tiles(self):
        return WARPS * self.tpw

    @property
    def chunks(self):
        return self.k // KC

    @property
    def col_blocks(self):
        return self.n // (16 * self.block_tiles)

    @property
    def stage_w(self):
        return 2 * TILE_ROWS * KC * 2

    @property
    def stage_bytes(self):
        return self.stage_w + STEPS * self.block_tiles * self.tile_bytes

    @property
    def smem_bytes(self):
        return STAGES * self.stage_bytes

    @property
    def step_vectors(self):
        return self.block_tiles * self.tile_bytes // 16

    @property
    def w_copies(self):
        return (STEPS * self.step_vectors + THREADS - 1) // THREADS

    def check(self):
        if self.k % KC or self.n % (16 * self.block_tiles) or self.chunks < STAGES - 1:
            raise ValueError(f"GEMM shape {self}")
        if self.stage_bytes % 16 or self.tile_bytes % 16:
            raise ValueError(f"16-byte aligned stages and tiles {self}")
        return self

    @property
    def key(self):
        return (self.k, self.n, self.projections, self.first, self.tpw, self.bits_x2)


def tc_prefill_shapes(intermediate, bits_x2):
    """moe_prefill.cu run_chunk: gate/up (TPW 1) and down (TPW 2)."""
    return (Shape(HIDDEN, intermediate, 2, 0, 1, bits_x2),
            Shape(intermediate, HIDDEN, 1, 2, 2, bits_x2))


def prefill_7b_gate_up_tpw(intermediate):
    """moe_prefill_try.cu GateUpShape: two n16 tiles per warp when I % 256 == 0."""
    return 2 if intermediate % 256 == 0 else 1


def prefill_7b_shapes(intermediate, bits_x2):
    """moe_prefill_try.cu run_rows: joint gate/up, split gate then up, down."""
    tpw = prefill_7b_gate_up_tpw(intermediate)
    return (Shape(HIDDEN, intermediate, 2, 0, tpw, bits_x2),
            Shape(HIDDEN, intermediate, 1, 0, tpw, bits_x2),
            Shape(HIDDEN, intermediate, 1, 1, tpw, bits_x2),
            Shape(intermediate, HIDDEN, 1, 2, 2, bits_x2))


SHAPES = {"tc_prefill": (TC_PREFILL_PAIRS, tc_prefill_shapes),
          "prefill_7b": (PREFILL_7B_PAIRS, prefill_7b_shapes)}


def gemm_instances(library, bits=None):
    """Every gemm Shape key a library compiles, optionally restricted to some bits_x2."""
    pairs, shapes = SHAPES[library]
    keys = []
    for intermediate, b in pairs:
        if bits is None or b in bits:
            keys.extend(s.check().key for s in shapes(intermediate, b))
    return keys


def two_pass(library, shape):
    """Whether a gemm runs the group-split schedule.

    TC prefill: `if constexpr (S::kTPW == 2 && S::kBitsX2 == 4)` (the K2 down kernel).
    7b: never; its group switch is one pass of groups 1..8. K4 adds no split (REVIEW
    P2-5: a split would be a new template and a new review).
    """
    if library == "tc_prefill":
        return shape.tpw == 2 and shape.bits_x2 == 4
    if library == "prefill_7b":
        return False
    raise ValueError(library)


def register_cap(library):
    """Per-thread register ceiling implied by __launch_bounds__(256, min_blocks)."""
    return min(MAX_REGISTERS_PER_THREAD, REGISTERS_PER_SM // (THREADS * MIN_BLOCKS[library]))


def resident_fits(shape, blocks):
    """`blocks` copies of this gemm's dynamic smem fit one SM and one block's opt-in."""
    per_block = shape.smem_bytes
    return (per_block <= SMEM_PER_BLOCK
            and blocks * (per_block + SMEM_RESERVED_PER_BLOCK) <= SMEM_PER_SM)


def smem_table():
    """{tpw: {bits_x2: dynamic smem bytes}} of the DESIGN.md table."""
    return {tpw: {b: Shape(640, HIDDEN, 1, 2, tpw, b).check().smem_bytes for b in (4, 6, 8)}
            for tpw in (1, 2)}
