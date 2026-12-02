"""Build the SM80 extension offline and add the child startup hook."""

import hashlib
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
EXTENSION = "_dsv41_mxfp4_v2_r1"
STACK_SHA256 = "ec57611930cc8cf6443d983529aaeba82c51c77a313e838fc8d6b30f4b0c749e"
INVENTORY_CALL = "        emit_inventory(self)\n"
STARTUP_HOOK = """
        from dsv41_mxfp4_v2_runtime import install_for_runner

        install_for_runner(self)
"""


def install_startup_hook(path):
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != STACK_SHA256:
        raise RuntimeError(f"unexpected native-fp4-r1 stack plugin: {path}")
    source = original.decode("utf-8")
    if source.count(INVENTORY_CALL) != 1:
        raise RuntimeError(f"expected one native inventory call in {path}")
    patched = source.replace(INVENTORY_CALL, INVENTORY_CALL + STARTUP_HOOK)
    compile(patched, str(path), "exec")
    path.write_text(patched)
    for pyc in path.with_name("__pycache__").glob(f"{path.stem}.*.pyc"):
        pyc.unlink()


def build_extension(destination):
    import torch
    from torch.utils.cpp_extension import load

    with tempfile.TemporaryDirectory() as build_dir:
        binary = load(
            name=EXTENSION,
            sources=[str(HERE / "mxfp4_decode_v2.cu")],
            build_directory=build_dir,
            is_python_module=False,
            extra_cuda_cflags=[
                "-O3", "-std=c++20", "--expt-relaxed-constexpr",
                "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
            ],
            verbose=True,
        )
        if torch.ops._dsv4_moe2.abi() != 1:
            raise RuntimeError("unexpected _dsv4_moe2 ABI")
        for op in ("align", "gemm"):
            if not torch._C._dispatch_has_kernel_for_dispatch_key(f"_dsv4_moe2::{op}", "CUDA"):
                raise RuntimeError(f"missing CUDA registration for _dsv4_moe2::{op}")
        if torch.cuda.is_initialized():
            raise RuntimeError("the driverless build initialized CUDA")
        shutil.copyfile(binary, destination)


def main():
    spec = find_spec("dsv41_moe_stack")
    if spec is None or spec.origin is None:
        raise RuntimeError("cannot locate native-fp4-r1's installed stack")
    stack = Path(spec.origin).resolve().parent
    site = stack.parent
    install_startup_hook(stack / "stack_plugin.py")
    build_extension(site / f"{EXTENSION}.so")
    for source, target in (
        ("mxfp4_v2_runtime.py", "dsv41_mxfp4_v2_runtime.py"),
        ("LICENSE", "dsv41_mxfp4_v2.LICENSE"),
        ("NOTICE", "dsv41_mxfp4_v2.NOTICE"),
    ):
        shutil.copyfile(HERE / source, site / target)


if __name__ == "__main__":
    main()
