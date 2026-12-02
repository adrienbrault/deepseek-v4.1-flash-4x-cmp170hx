"""Install the K4 TC prefill + 7b overlays (PR 2) and rebuild both libraries without GPUs.

Runs inside `docker build` on the parent image `dsv41:moe-capmap-1b-r1` (Dockerfile).
Every served file it replaces is pinned parent -> child (PINS); every other compile
input and runtime consumer the design relies on is pinned unchanged (UNCHANGED, from
the snapshot's SHA256SUMS). The native seal covers only the indexer DSO; it must stay
byte-identical, so nothing is resealed. The two library receipts are rewritten by the
existing builders and are checked against the child pins. The ptxas report lands in
/opt/dsv41-k4-tc/ inside the image; build.sh copies it out.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gates  # noqa: E402
import ptxas_report  # noqa: E402

PARENT_IMAGE = "sha256:4cc57ea801a6cb619859d84b27a68cb5d1a2e5523490b2ea23850f12127df278"
CHILD_TAG = "dsv41:k4-tc-r1"
SITE = "usr/local/lib/python3.12/dist-packages"
TC_SOURCE = "opt/dsv41/vendor/vllm-exl3/src/vllm_exl3/tc_moe"
NATIVE_SOURCE = "opt/dsv41/native/runtime/prefill"
KIT_TOOLS = "opt/dsv41/tools"
TC_DIR = "opt/dsv41-tc-moe"
PREFILL_DIR = "opt/prefill-bitwise/out/lib"
REPORT_DIR = "opt/dsv41-k4-tc"
TC_LIB = f"{TC_DIR}/_dsv41_tc_moe_C.abi3.so"
PREFILL_LIB = f"{PREFILL_DIR}/_dsv41_mm_try.abi3.so"
HOOK = f"{SITE}/vllm_exl3/tc_moe_hook.py"
LAYERS = "opt/prefill-bitwise/layers.py"
TC_PREFILL = f"{TC_SOURCE}/moe_prefill.cu"
PREFILL_7B = f"{NATIVE_SOURCE}/moe_prefill_try.cu"
TC_V2 = f"{TC_SOURCE}/moe_v2.cu"
SEAL = "opt/qv/native-seal.json"
SEAL_DIGEST = "opt/qv/native-seal.sha256"
INDEXER_DIR = "opt/indexer-native"

# Served path -> (parent sha256, child sha256). The child bytes are src/<served path>.
PINS = {
    TC_PREFILL: ("9d93698c38e36cbf7063d16704e5c540af72d1c49d920cda009d3ec65e74d186",
                 "e770d8e0ba0eb53851c019bc3a0b97a8f9e9a87425bc0550cfade40af3032829"),
    PREFILL_7B: ("cda73642ceaefa065cc50f9ebd4ec32cadd768dfeb6f4dc16d9036fbf2ce9251",
                 "130275252491c5cde62a892498a826af77a8fa17b67472868d2c918616033adf"),
    HOOK: ("0df07496dbc473463bbe9dad1bcfb79528ba2ab305bc0c874bea4a7155e6ad37",
           "bfd718f9d64dfd7d09215c4af4f411c64f6979376ae36e8489df5a75183b07f7"),
    LAYERS: ("ec84f04bdf38dde52da2f9d5f460da448fc4c0f8f0a65ff372b80be2da13afe8",
             "0f90cb41187e7f8835e5b43e111ad0dabf60e6ee6f59477c831d03f959fd14d8"),
}

# Served files that must keep their parent bytes (external/capmap-1b-r1-kernels/SHA256SUMS):
# the other compile inputs of both libraries, both builders, TC-v2 (PR 3), exl3.py
# (whole-file pin of dsv41_dispatch_fuse), the 7b runtime and boot identity gate, and the seal.
UNCHANGED = {
    f"{TC_SOURCE}/build_standalone.py": "18780a53ad2780390fe603d1efb0bac2421c9d2282ed82a2f0fbbfcac8d4d354",
    f"{TC_SOURCE}/LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    f"{TC_SOURCE}/NOTICE.md": "cfdee6060b4d0084f32012a48e5f15628141399cc165479878499cb628d31894",
    f"{TC_SOURCE}/codec.cuh": "0b24bd09f73a118af2c673d7f4d193dc08f0d74024b352d950b5327be1951805",
    f"{TC_SOURCE}/codec_moe_v2.cuh": "2eb328dbacdb781b0ff0e47cfa21526608a4a293d8c37b58177577abe02edc68",
    f"{TC_SOURCE}/common.h": "7c5e4c6aee249fe91333cfa51c5c010dbee0bb0ce99a8ae99b541513409d4893",
    f"{TC_SOURCE}/module.cpp": "9ef6ca8c81e152972786e72cc2b5ab974aa60d33196dca3e929163f60d8cd4fc",
    f"{TC_SOURCE}/moe_prefill.h": "93fdd2a27ce58e5da00ec3d4d804676040835ce7c65ae3387a0c93a017c7d3a5",
    TC_V2: "b3b041cea133a9ec5f87536891a715b78c2cfe7e5053e561b960d9b65a1761b8",
    f"{TC_SOURCE}/moe_v2.h": "2f8c8e9dd412507f81af3ae009636ae69b059c5a5183466a7412c707efbc4b40",
    f"{NATIVE_SOURCE}/LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    f"{NATIVE_SOURCE}/NOTICE.md": "ff4226c47daddde14271d1599d9980827b226eaed1db688ef665f45b254f545b",
    f"{NATIVE_SOURCE}/build_try.py": "3a0addf096d01be5a1c6127c825c3267aec10c7e32795f75d8d674898f8436e5",
    f"{NATIVE_SOURCE}/codec.cuh": "c361768eb333292d1061c68ac7baa87bdbee00fe2dc267af06af0971fc8ddf3c",
    f"{NATIVE_SOURCE}/common.h": "cb4f948604821c24f56c21c69f165f01c15f0ac40b34179f6db03041ad2ca455",
    f"{NATIVE_SOURCE}/moe_prefill_try.h": "49fb78f0d0a3a5cf933585a9df906ab0e7495df0fd74161cf02b831634aa9bdd",
    f"{SITE}/vllm_exl3/exl3.py": "8c88ebfded193b815267024ee16066e3fe0511f02275a704b460f1de23b0bdaf",
    f"{SITE}/vllm_exl3/coop_kernel.py": "ce7e37df66fd6489b0a7f9a9d29da1ba0340629b0d4197c665fe1a0fb944e73a",
    "opt/prefill-bitwise/common.py": "eb296627bf6790003d4303d89cef9227fb685725ad60f6d40bf784a1df1d71d7",
    "opt/prefill-bitwise/runtime.py": "bfd06542ddfadecf80f7560cfa17d4a4ec18cfbfc3f5abc2a0549de253e281e7",
    "opt/qv/borrowed_workspace.py": "9a20b1413fdc1c0cf940cb36bdc5c56da743c22cfbd4ef42ac5a035ab26ded18",
    "opt/qv/prefill_7b_owner.py": "7705bab977a1573d16fef5823907e06afdc510b3b4bc024a0e968483d4347c45",
    "opt/qv/prefill_7b_candidate.py": "4f138e4954c11d8933c527c306c39f40b40c1156e4dc62943a3be0f4fc257ddf",
    "opt/qv/native_build.py": "faf987804f6e66aaa088fcce9ffb12d4cc098cd31acff1c6740c2fdd9bc4cd02",
    SEAL: "6b6274b2991694b7679b0ebf4d1c427498a820cc3638e75c19b4e834cd1b0017",
    SEAL_DIGEST: "5a5e3932d9fe1affdc6a06522ec6141088bc3d0ff1a8923a9ffd3f7dffa9240b",
}
# The parent's TC receipt (rewritten by build_standalone.py).
PARENT_TC_RECEIPT = "27aefc6aa50f6734ee88ea4b42a3321d504230f55d7ee7ed9950fc63327be5c8"
# Files each builder hashes into its receipt.
TC_RECEIPT_SOURCES = ("moe_prefill.cu", "moe_prefill.h", "moe_v2.cu", "module.cpp", "moe_v2.h",
                      "codec_moe_v2.cuh", "common.h", "codec.cuh")
NATIVE_RECEIPT_SOURCES = ("LICENSE", "NOTICE.md", "build_try.py", "codec.cuh", "common.h",
                          "moe_prefill_try.cu", "moe_prefill_try.h")
# build_runtime_native.build_prefill is the parent's 7b build and receipt writer.
BUILD_PREFILL = ("import sys; sys.path.insert(0, sys.argv[1]); import torch; "
                 "from build_runtime_native import build_prefill; build_prefill(torch)")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


def drop_pyc(path):
    for cache in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
        cache.unlink()


def check_environment():
    """CPU-only build: no visible GPU, sm_80 only, the snapshot's site-packages layout."""
    want = {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void", "TORCH_CUDA_ARCH_LIST": "8.0"}
    got = {k: os.environ.get(k) for k in want}
    if got != want:
        raise RuntimeError(f"CPU-only build environment expected {want}, got {got}")
    spec = importlib.util.find_spec("vllm_exl3")  # locates, does not import
    if spec is None or Path(spec.origin).resolve().parent.parent != Path("/") / SITE:
        raise RuntimeError(f"vllm_exl3 is not installed under /{SITE}")


def verify(root, pins, what):
    bad = {rel: (want, sha(root / rel)) for rel, want in pins.items() if sha(root / rel) != want}
    if bad:
        raise RuntimeError(f"{what}: " + "; ".join(f"{rel} is {got}, pinned {want}"
                                                  for rel, (want, got) in sorted(bad.items())))


def check_seal(root):
    """The indexer seal is untouched and self-consistent (verified, never rewritten)."""
    verify(root, {SEAL: UNCHANGED[SEAL], SEAL_DIGEST: UNCHANGED[SEAL_DIGEST]}, "native seal")
    seal = json.loads((root / SEAL).read_text())
    if (root / SEAL_DIGEST).read_text().strip() != sha(root / SEAL):
        raise RuntimeError("native-seal.sha256 does not name native-seal.json")
    binary = root / INDEXER_DIR / seal["binary"]
    if sha(binary) != seal["binary_sha256"]:
        raise RuntimeError(f"{binary} differs from the native seal")
    return dict(seal_sha256=sha(root / SEAL), binary=seal["binary"], binary_sha256=seal["binary_sha256"])


def install_overlays(root, src=HERE / "src"):
    """Check every parent and child pin first, then copy the overlays in place."""
    verify(root, {rel: parent for rel, (parent, _) in PINS.items()}, "parent bytes")
    verify(src, {rel: child for rel, (_, child) in PINS.items()}, "overlay bytes")
    for rel in PINS:
        target = root / rel
        shutil.copyfile(src / rel, target)
        if target.suffix == ".py":
            drop_pyc(target)
    verify(root, {rel: child for rel, (_, child) in PINS.items()}, "installed bytes")


def admitted(root):
    """The hook, layers.py and both libraries admit one set (REVIEW P2-1)."""
    read = lambda rel: (root / rel).read_text()  # noqa: E731
    return gates.agreement(read(HOOK), read(LAYERS), read(TC_PREFILL), read(PREFILL_7B), read(TC_V2))


def receipt_sources(directory, names, child=True):
    """Pinned hashes a builder's receipt must list for its source directory."""
    pins = {Path(rel).name: digest for rel, digest in UNCHANGED.items() if Path(rel).parent == Path(directory)}
    pins.update({Path(rel).name: c if child else p for rel, (p, c) in PINS.items()
                 if Path(rel).parent == Path(directory)})
    return {name: pins[name] for name in names}


def read_parent_receipts(root):
    """Before compiling: the parent receipts list the parent pins and describe the parent libraries."""
    verify(root, {f"{TC_DIR}/build.json": PARENT_TC_RECEIPT}, "parent TC receipt")
    tc = json.loads((root / TC_DIR / "build.json").read_text())
    native = json.loads((root / PREFILL_DIR / "build.json").read_text())
    problems = []
    if tc.get("sources") != receipt_sources(TC_SOURCE, TC_RECEIPT_SOURCES, child=False):
        problems.append(f"parent TC receipt sources {tc.get('sources')}")
    if tc.get("sha256") != sha(root / TC_LIB):
        problems.append("parent TC receipt does not describe the installed TC library")
    if native.get("sources") != receipt_sources(NATIVE_SOURCE, NATIVE_RECEIPT_SOURCES, child=False):
        problems.append(f"parent 7b receipt sources {native.get('sources')}")
    if native.get("binary_sha256") != sha(root / PREFILL_LIB):
        problems.append("parent 7b receipt does not describe the installed 7b library")
    if problems:
        raise RuntimeError("parent receipts: " + "; ".join(problems))
    return tc, native


def build(root, out):
    """Run both builders concurrently, each into its own log; return {library: log text}."""
    logs = {"tc_prefill": out / "build-tc_prefill.log", "prefill_7b": out / "build-prefill_7b.log"}
    with tempfile.TemporaryDirectory() as build_dir:
        commands = {
            "tc_prefill": [sys.executable, "-B", str(root / TC_SOURCE / "build_standalone.py"),
                           "--out", str(root / TC_DIR), "--build-dir", build_dir, "--verbose"],
            "prefill_7b": [sys.executable, "-B", "-c", BUILD_PREFILL, str(root / KIT_TOOLS)],
        }
        streams = {lib: open(path, "wb") for lib, path in logs.items()}
        try:
            procs = {lib: subprocess.Popen(cmd, stdout=streams[lib], stderr=subprocess.STDOUT)
                     for lib, cmd in commands.items()}
            codes = {lib: proc.wait() for lib, proc in procs.items()}
        finally:
            for stream in streams.values():
                stream.close()
    texts = {lib: path.read_text(errors="replace") for lib, path in logs.items()}
    if any(codes.values()):
        for lib, text in texts.items():
            print(f"===== {lib} build log (exit {codes[lib]}) =====\n{text}", flush=True)
        raise RuntimeError(f"library build failed: {codes}")
    for lib, text in texts.items():
        tail = "\n".join(text.splitlines()[-15:])
        print(f"===== {lib} build log tail (full log in /{REPORT_DIR}) =====\n{tail}", flush=True)
    return texts


def print_logs(texts):
    for lib, text in texts.items():
        print(f"===== {lib} build log =====\n{text}", flush=True)


def write_report(texts, out, demangle):
    """Write and print the ptxas report; on FAIL or any parse error print both full logs first."""
    try:
        rep = ptxas_report.report(texts, demangle)
        rendered = ptxas_report.text(rep)
    except Exception:
        print_logs(texts)  # a failed RUN discards the layer: the docker log is the only copy
        raise
    (out / "ptxas-report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (out / "ptxas-report.txt").write_text(rendered)
    print(rendered, flush=True)
    if rep["status"] == "FAIL":
        print_logs(texts)
        raise RuntimeError("ptxas report FAIL: " + "; ".join(rep["errors"]))
    return rep


def load_and_check(root, torch):
    for path in (root / PREFILL_LIB, root / TC_LIB):
        torch.ops.load_library(str(path))
    sizes = {}
    for namespace, suffix in (("_dsv41_mm_try", "_try"), ("_dsv41_tc_moe_C", "")):
        name = f"{namespace}::moe_out_prefill{suffix}"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "CUDA"):
            raise RuntimeError(f"missing CUDA registration for {name}")
        workspace = getattr(getattr(torch.ops, namespace), "moe_workspace_size_prefill" + suffix)
        sizes[namespace] = [workspace(256, 5120, width, 6, 384) for width in (384, 512, 640)]
        if not 0 < sizes[namespace][0] < sizes[namespace][1] < sizes[namespace][2]:
            raise RuntimeError(f"{namespace}: unexpected prefill workspace sizes {sizes[namespace]}")
        print(f"{namespace}: workspace elements for I=384/512/640: {sizes[namespace]}")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("_dsv41_tc_moe_C::moe_out_v2", "CUDA"):
        raise RuntimeError("missing CUDA registration for _dsv41_tc_moe_C::moe_out_v2")
    return sizes


def check_receipts(root, parent_tc, parent_native):
    """The builders' receipts name the child sources and the built binaries."""
    tc = json.loads((root / TC_DIR / "build.json").read_text())
    native = json.loads((root / PREFILL_DIR / "build.json").read_text())
    problems = []
    if tc.get("sources") != receipt_sources(TC_SOURCE, TC_RECEIPT_SOURCES):
        problems.append(f"TC receipt sources {tc.get('sources')}")
    if tc.get("sha256") != sha(root / TC_LIB):
        problems.append("TC receipt sha256 does not match the library")
    for key in ("torch", "cuda", "nvcc", "arch", "cxx11_abi"):
        if tc.get(key) != parent_tc.get(key):
            problems.append(f"TC receipt {key} {tc.get(key)!r} differs from the parent {parent_tc.get(key)!r}")
    if native.get("sources") != receipt_sources(NATIVE_SOURCE, NATIVE_RECEIPT_SOURCES):
        problems.append(f"7b receipt sources {native.get('sources')}")
    if native.get("binary_sha256") != sha(root / PREFILL_LIB):
        problems.append("7b receipt binary_sha256 does not match the library")
    if native.get("abi") != parent_native.get("abi") or native.get("gpu_qualification") != "PENDING":
        problems.append(f"7b receipt abi/qualification {native.get('abi')} {native.get('gpu_qualification')}")
    if problems:
        raise RuntimeError("library receipts: " + "; ".join(problems))
    return dict(tc_prefill=tc["sha256"], prefill_7b=native["binary_sha256"])


def main(root=Path("/")):
    start = time.time()
    check_environment()
    import torch

    out = root / REPORT_DIR
    out.mkdir(parents=True, exist_ok=False)
    verify(root, UNCHANGED, "unchanged served files")
    seal = check_seal(root)
    parent_tc, parent_native = read_parent_receipts(root)
    install_overlays(root)
    gates_summary = admitted(root)
    print(f"K4TC_GATES {json.dumps(gates_summary)}", flush=True)
    texts = build(root, out)
    rep = write_report(texts, out, ptxas_report.cxxfilt())
    sizes = load_and_check(root, torch)
    libraries = check_receipts(root, parent_tc, parent_native)
    verify(root, UNCHANGED, "unchanged served files after the build")
    if check_seal(root) != seal:
        raise RuntimeError("native seal changed during the build")
    if torch.cuda.is_initialized():
        raise RuntimeError("the CPU build initialized CUDA")
    receipt = dict(schema="k4-tc-build/1", parent_image=PARENT_IMAGE, tag=CHILD_TAG,
                   pins={rel: dict(parent=p, child=c) for rel, (p, c) in PINS.items()},
                   unchanged=UNCHANGED, native_seal=seal, gates=gates_summary, libraries=libraries,
                   workspace_sizes=sizes, ptxas=dict(status=rep["status"], flags=rep["flags"]),
                   elapsed_s=round(time.time() - start, 1), gpu_qualification="PENDING")
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"K4TC_BUILD ptxas={rep['status']} flags={len(rep['flags'])} "
          f"elapsed_s={receipt['elapsed_s']} report=/{REPORT_DIR}/ptxas-report.txt", flush=True)


if __name__ == "__main__":
    main()
