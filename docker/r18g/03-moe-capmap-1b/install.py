"""Install the child overlay and build the two prefill libraries without GPUs."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
KIT = Path("/opt/dsv41")
LAYERS = Path("/opt/prefill-bitwise/layers.py")
PREFILL_DIR = LAYERS.parent / "out/lib"
TC_DIR = Path("/opt/dsv41-tc-moe")
TC_SOURCE = KIT / "vendor/vllm-exl3/src/vllm_exl3/tc_moe"
NATIVE_SOURCE = KIT / "native/runtime/prefill"

PINS = {
    "vllm_exl3/exl3.py": (
        "e738e66ce8a9541132376487478b69bfd20bd514289a74ac7eadc4680e7ba61e",
        "8c88ebfded193b815267024ee16066e3fe0511f02275a704b460f1de23b0bdaf",
    ),
    "vllm_exl3/mixed_k_guard.py": (
        "305802356c3ea695150d7a256f71552d1caabdf2c0889139d63006c4c905f4e5",
        "0d8ae08c80e12397316382000b9d7cf6f7a319bf3c9d6954debb670810da620a",
    ),
    "vllm_exl3/tc_moe_hook.py": (
        "41f5894553591457b200499f923c5b9bfb824caf1a6955fa6cdf6c76831f63ff",
        "0df07496dbc473463bbe9dad1bcfb79528ba2ab305bc0c874bea4a7155e6ad37",
    ),
    "opt/prefill-bitwise/layers.py": (
        "728c820ebe4f7cdcfa2a8f43fb2deeeb225fd71a3c8f1bc7c81259c327d822d9",
        "ec84f04bdf38dde52da2f9d5f460da448fc4c0f8f0a65ff372b80be2da13afe8",
    ),
}


def install_plugin(site: Path, fuse: Path, layers: Path) -> None:
    from apply_moe_capmap import AFTER, CAPMAP, EXL3, dispatch_pin, drop_pyc, function_source, sha

    installed = {rel: site / rel for rel in PINS}
    installed["opt/prefill-bitwise/layers.py"] = layers
    capmap = site / CAPMAP
    if sha(capmap) != AFTER[CAPMAP]:
        raise RuntimeError(f"{capmap} differs from the 1a parent")
    dispatch = fuse.read_bytes()
    old_exl3, new_exl3 = PINS[EXL3]
    dispatch_pin(dispatch, old_exl3)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rel, path in installed.items():
            if sha(path) != PINS[rel][0]:
                raise RuntimeError(f"{path} differs from the pinned parent")
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(HERE / "plugin.patch")],
                       cwd=stage, check=True)
        for rel in installed:
            if sha(stage / rel) != PINS[rel][1]:
                raise RuntimeError(f"unexpected patched bytes for {rel}")
        coop = "apply_exl3_fused_moe"
        if function_source(stage / EXL3, coop) != function_source(installed[EXL3], coop):
            raise RuntimeError("plugin overlay changed the fused dispatch body")
        old_digest = old_exl3.encode()
        if dispatch.count(old_digest) != 1:
            raise RuntimeError("expected one EXL3 digest in the dispatch-fuse source")
        updated_dispatch = dispatch.replace(old_digest, new_exl3.encode())
        dispatch_pin(updated_dispatch, new_exl3)
        for rel, path in installed.items():
            shutil.copyfile(stage / rel, path)
            drop_pyc(path)
        shutil.copyfile(HERE / "src/moe_capmap.py", capmap)
        drop_pyc(capmap)
        fuse.write_bytes(updated_dispatch)
        drop_pyc(fuse)


def build_native() -> None:
    import torch
    from build_runtime_native import build_prefill

    for directory, filename in ((NATIVE_SOURCE, "moe_prefill_try.cu"),
                                (TC_SOURCE, "moe_prefill.cu")):
        target = directory / filename
        if not target.is_file():
            raise RuntimeError(f"missing parent CUDA source {target}")
        shutil.copyfile(HERE / "src" / filename, target)

    with tempfile.TemporaryDirectory() as build_dir:
        cmd = [sys.executable, "-B", str(TC_SOURCE / "build_standalone.py"),
               "--out", str(TC_DIR), "--build-dir", build_dir, "--verbose"]
        with subprocess.Popen(cmd) as tc:
            build_prefill(torch)
            if tc.wait():
                raise subprocess.CalledProcessError(tc.returncode, cmd)

    for path in (PREFILL_DIR / "_dsv41_mm_try.abi3.so", TC_DIR / "_dsv41_tc_moe_C.abi3.so"):
        torch.ops.load_library(str(path))
    for namespace, suffix in (("_dsv41_mm_try", "_try"), ("_dsv41_tc_moe_C", "")):
        name = f"{namespace}::moe_out_prefill{suffix}"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "CUDA"):
            raise RuntimeError(f"missing CUDA registration for {name}")
        workspace = getattr(getattr(torch.ops, namespace), "moe_workspace_size_prefill" + suffix)
        sizes = [workspace(256, 5120, width, 6, 384) for width in (384, 512, 640)]
        if not 0 < sizes[0] < sizes[1] < sizes[2]:
            raise RuntimeError(f"{namespace}: unexpected prefill workspace sizes {sizes}")
        print(f"{namespace}: workspace elements for I=384/512/640: {sizes}")
    tc_v2 = "_dsv41_tc_moe_C::moe_out_v2"
    if not torch._C._dispatch_has_kernel_for_dispatch_key(tc_v2, "CUDA"):
        raise RuntimeError(f"missing CUDA registration for {tc_v2}")
    if torch.cuda.is_initialized():
        raise RuntimeError("the CPU build initialized CUDA")


def main() -> None:
    sys.path.insert(0, str(KIT / "tools"))
    from apply_moe_capmap import FUSE, site_of

    install_plugin(site_of("vllm_exl3"), site_of("dsv41_dispatch_fuse") / FUSE, LAYERS)
    build_native()


if __name__ == "__main__":
    main()
