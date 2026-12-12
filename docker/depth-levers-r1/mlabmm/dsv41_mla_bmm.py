# SPDX-License-Identifier: Apache-2.0
"""SM80 CUDA C++ lossless BF16 Batched GEMM wrapper for DeepSeek MLA `w_uk` and `w_uv`.

Accelerates the 80 MLA decode BMMs/step (`B = 16`, `M in 1..48`):
  - `mla_bmm_uk(a, b, out=None)`:
      `a[B, M, 128] @ b[B, 128, 512] -> [B, M, 512]`
      Supports contiguous `[B, M, 128]` AND strided `[M, B, 128].transpose(0, 1)`.
  - `mla_bmm_uv(a, b, out=None, transpose_out=False, split_k=0)`:
      `a[B, M, 512] @ b[B, 512, 128] -> [B, M, 128]` (or fused `[M, B, 128]` / `[M, 2048]`).

Registered via `torch.library.custom_op` with explicit schemas and `@register_fake`
(`torch.compile` and CUDA-graph safe, zero retained VRAM).
"""

from __future__ import annotations

import importlib.util
import os
import struct
from pathlib import Path
from typing import Any, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python CPU test environment
    torch = None  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent
EXT_NAME = "_dsv41_mla_bmm"
SO_PATH = HERE / f"{EXT_NAME}.so"

VALID_SPLIT_K = (0, 1, 2, 4)

_EXT_MOD: Any = None
_EXT_LOAD_ATTEMPTED = False


# ---------------------------------------------------------------------------
# Pure-Python IEEE-754 BF16/FP32 helpers & exact mirror (zero-dep CPU tests)
# ---------------------------------------------------------------------------


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_bf16_bits(x: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", x))[0]
    if (u32 & 0x7F800000) == 0x7F800000 and (u32 & 0x007FFFFF) != 0:
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def round_bf16(x: float) -> float:
    return bf16_bits_to_f32(f32_to_bf16_bits(x))


def bf16_ulp_diff(a: float, b: float) -> int:
    ba = f32_to_bf16_bits(a)
    bb = f32_to_bf16_bits(b)
    oa = (0x8000 - (ba & 0x7FFF)) if (ba & 0x8000) else (ba + 0x8000)
    ob = (0x8000 - (bb & 0x7FFF)) if (bb & 0x8000) else (bb + 0x8000)
    return abs(oa - ob)


def mla_bmm_py(
    a: Sequence[Sequence[Sequence[float]]],
    b: Sequence[Sequence[Sequence[float]]],
    *,
    transpose_out: bool = False,
    split_k: int = 1,
) -> list[list[list[float]]]:
    """Exact pure-Python BF16-input / FP32-accum / BF16-output Batched GEMM mirror."""
    B = len(a)
    M = len(a[0]) if B > 0 else 0
    K = len(a[0][0]) if M > 0 else (len(b[0]) if B > 0 else 0)
    N = len(b[0][0]) if (B > 0 and K > 0) else 0
    if split_k not in (0, 1, 2, 4):
        raise ValueError(f"split_k must be in (0, 1, 2, 4), got {split_k}")
    eff_s = 1 if split_k == 0 else split_k
    if eff_s > 1 and K % eff_s != 0:
        raise ValueError(f"K={K} must be divisible by split_k={eff_s}")

    a_q = [[[round_bf16(v) for v in row] for row in mat] for mat in a]
    b_q = [[[round_bf16(v) for v in row] for row in mat] for mat in b]

    res_bmn = [[[0.0] * N for _ in range(M)] for _ in range(B)]
    k_slice = K // eff_s if eff_s > 0 else K

    for bi in range(B):
        for mi in range(M):
            for ni in range(N):
                if eff_s == 1:
                    acc = 0.0
                    for ki in range(K):
                        acc = _f32(acc + _f32(a_q[bi][mi][ki] * b_q[bi][ki][ni]))
                    res_bmn[bi][mi][ni] = round_bf16(acc)
                else:
                    partials = []
                    for si in range(eff_s):
                        acc = 0.0
                        k0 = si * k_slice
                        for ki in range(k0, k0 + k_slice):
                            acc = _f32(acc + _f32(a_q[bi][mi][ki] * b_q[bi][ki][ni]))
                        partials.append(acc)
                    total = partials[0]
                    for si in range(1, eff_s):
                        total = _f32(total + partials[si])
                    res_bmn[bi][mi][ni] = round_bf16(total)

    if not transpose_out:
        return res_bmn
    return [[[res_bmn[bi][mi][ni] for ni in range(N)] for bi in range(B)] for mi in range(M)]


def mla_bmm_uk_py(
    a: Sequence[Sequence[Sequence[float]]],
    b: Sequence[Sequence[Sequence[float]]],
) -> list[list[list[float]]]:
    return mla_bmm_py(a, b, transpose_out=False, split_k=1)


def mla_bmm_uv_py(
    a: Sequence[Sequence[Sequence[float]]],
    b: Sequence[Sequence[Sequence[float]]],
    *,
    transpose_out: bool = False,
    split_k: int = 1,
) -> list[list[list[float]]]:
    return mla_bmm_py(a, b, transpose_out=transpose_out, split_k=split_k)


# ---------------------------------------------------------------------------
# Pure-PyTorch References (BF16 `torch.bmm` and FP32 exact)
# ---------------------------------------------------------------------------


def mla_bmm_uk_ref(
    a: "torch.Tensor",
    b: "torch.Tensor",
    out: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Pure-PyTorch BF16 reference for `w_uk`: `a[B, M, K] @ b[B, K, N] -> [B, M, N]`."""
    res = torch.bmm(a, b)
    if out is not None:
        out.copy_(res)
        return out
    return res


def mla_bmm_uk_ref_f32(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
    """Pure-PyTorch FP32-accumulated reference (cast to BF16) for `w_uk`."""
    return torch.bmm(a.float(), b.float()).to(torch.bfloat16)


def mla_bmm_uv_ref(
    a: "torch.Tensor",
    b: "torch.Tensor",
    out: "torch.Tensor | None" = None,
    transpose_out: bool = False,
) -> "torch.Tensor":
    """Pure-PyTorch BF16 reference for `w_uv`: `a[B, M, K] @ b[B, K, N]` (+ optional transpose)."""
    res = torch.bmm(a, b)
    if transpose_out:
        res = res.transpose(0, 1).contiguous()
        if out is not None and out.dim() == 2:
            res = res.view(res.shape[0], res.shape[1] * res.shape[2])
    if out is not None:
        out.copy_(res)
        return out
    return res


def mla_bmm_uv_ref_f32(
    a: "torch.Tensor",
    b: "torch.Tensor",
    transpose_out: bool = False,
) -> "torch.Tensor":
    """Pure-PyTorch FP32-accumulated reference (cast to BF16) for `w_uv`."""
    res = torch.bmm(a.float(), b.float()).to(torch.bfloat16)
    if transpose_out:
        res = res.transpose(0, 1).contiguous()
    return res


# ---------------------------------------------------------------------------
# Compiled SM80 Extension Loader
# ---------------------------------------------------------------------------


def load_extension(*, auto_build: bool = False, verbose: bool = False) -> Any:
    global _EXT_MOD, _EXT_LOAD_ATTEMPTED
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _EXT_LOAD_ATTEMPTED and not auto_build:
        return None
    _EXT_LOAD_ATTEMPTED = True

    if torch is None:
        return None

    so_path = SO_PATH
    if not so_path.is_file() and (
        auto_build or os.environ.get("DSV41_MLA_BMM_AUTO_BUILD", "0") == "1"
    ):
        from build import build as _build_ext

        so_path = _build_ext(HERE, verbose=verbose)

    if not so_path.is_file():
        return None

    spec = importlib.util.spec_from_file_location(EXT_NAME, str(so_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MOD = mod
    return _EXT_MOD


def is_cuda_ext_available() -> bool:
    return load_extension(auto_build=False) is not None


# ---------------------------------------------------------------------------
# `torch.library.custom_op` Registrations (`torch.compile` + CUDA-graph safe)
# ---------------------------------------------------------------------------

if torch is not None and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op(
        "dsv41_mla_bmm::mla_bmm_uk",
        mutates_args=(),
        schema="(Tensor a, Tensor b) -> Tensor",
    )
    def _mla_bmm_uk_op(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        ext = load_extension(auto_build=False)
        if ext is not None and a.is_cuda:
            return ext.mla_bmm_uk_cuda(a, b, None)
        return mla_bmm_uk_ref(a, b, out=None)

    @_mla_bmm_uk_op.register_fake
    def _mla_bmm_uk_fake(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return a.new_empty((a.shape[0], a.shape[1], b.shape[2]))

    @torch.library.custom_op(
        "dsv41_mla_bmm::mla_bmm_uk_out",
        mutates_args=("out",),
        schema="(Tensor a, Tensor b, Tensor(a!) out) -> ()",
    )
    def _mla_bmm_uk_out_op(
        a: "torch.Tensor", b: "torch.Tensor", out: "torch.Tensor"
    ) -> None:
        ext = load_extension(auto_build=False)
        if ext is not None and a.is_cuda:
            ext.mla_bmm_uk_cuda(a, b, out)
            return
        mla_bmm_uk_ref(a, b, out=out)

    @_mla_bmm_uk_out_op.register_fake
    def _mla_bmm_uk_out_fake(
        a: "torch.Tensor", b: "torch.Tensor", out: "torch.Tensor"
    ) -> None:
        return None

    @torch.library.custom_op(
        "dsv41_mla_bmm::mla_bmm_uv",
        mutates_args=(),
        schema="(Tensor a, Tensor b, bool transpose_out=False, int split_k=0) -> Tensor",
    )
    def _mla_bmm_uv_op(
        a: "torch.Tensor",
        b: "torch.Tensor",
        transpose_out: bool = False,
        split_k: int = 0,
    ) -> "torch.Tensor":
        ext = load_extension(auto_build=False)
        if ext is not None and a.is_cuda:
            return ext.mla_bmm_uv_cuda(a, b, None, bool(transpose_out), int(split_k))
        return mla_bmm_uv_ref(a, b, out=None, transpose_out=bool(transpose_out))

    @_mla_bmm_uv_op.register_fake
    def _mla_bmm_uv_fake(
        a: "torch.Tensor",
        b: "torch.Tensor",
        transpose_out: bool = False,
        split_k: int = 0,
    ) -> "torch.Tensor":
        B, M, _ = a.shape
        N = b.shape[2]
        if transpose_out:
            return a.new_empty((M, B, N))
        return a.new_empty((B, M, N))

    @torch.library.custom_op(
        "dsv41_mla_bmm::mla_bmm_uv_out",
        mutates_args=("out",),
        schema=(
            "(Tensor a, Tensor b, Tensor(a!) out, bool transpose_out=False, int split_k=0) -> ()"
        ),
    )
    def _mla_bmm_uv_out_op(
        a: "torch.Tensor",
        b: "torch.Tensor",
        out: "torch.Tensor",
        transpose_out: bool = False,
        split_k: int = 0,
    ) -> None:
        ext = load_extension(auto_build=False)
        if ext is not None and a.is_cuda:
            ext.mla_bmm_uv_cuda(a, b, out, bool(transpose_out), int(split_k))
            return
        mla_bmm_uv_ref(a, b, out=out, transpose_out=bool(transpose_out))

    @_mla_bmm_uv_out_op.register_fake
    def _mla_bmm_uv_out_fake(
        a: "torch.Tensor",
        b: "torch.Tensor",
        out: "torch.Tensor",
        transpose_out: bool = False,
        split_k: int = 0,
    ) -> None:
        return None

else:
    _mla_bmm_uk_op = None
    _mla_bmm_uk_out_op = None
    _mla_bmm_uv_op = None
    _mla_bmm_uv_out_op = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def mla_bmm_uk(
    a: "torch.Tensor",
    b: "torch.Tensor",
    out: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """SM80 BF16 Batched GEMM for MLA `w_uk`: `[B, M, 128] @ [B, 128, 512] -> [B, M, 512]`."""
    if _mla_bmm_uk_op is not None:
        if out is not None:
            _mla_bmm_uk_out_op(a, b, out)
            return out
        return _mla_bmm_uk_op(a, b)
    return mla_bmm_uk_ref(a, b, out=out)


def mla_bmm_uv(
    a: "torch.Tensor",
    b: "torch.Tensor",
    out: "torch.Tensor | None" = None,
    transpose_out: bool = False,
    *,
    split_k: int = 0,
) -> "torch.Tensor":
    """SM80 BF16 Batched GEMM for MLA `w_uv`: `[B, M, 512] @ [B, 512, 128] -> [B, M, 128]`
    (or fused `[M, B, 128]` / `[M, B*128]` when `transpose_out=True`).
    """
    if split_k not in VALID_SPLIT_K:
        raise ValueError(f"split_k must be in {VALID_SPLIT_K}, got {split_k}")
    if _mla_bmm_uv_op is not None:
        if out is not None:
            _mla_bmm_uv_out_op(a, b, out, bool(transpose_out), int(split_k))
            return out
        return _mla_bmm_uv_op(a, b, bool(transpose_out), int(split_k))
    return mla_bmm_uv_ref(a, b, out=out, transpose_out=bool(transpose_out))
