"""Install the K4 TC-v2 overlays (PR 3 + 3b) on dsv41:k4-tc-r1 and rebuild only the TC library, without GPUs.

Runs inside `docker build` on PR 2's child image (`pr3/Dockerfile`, `FROM dsv41:k4-tc-r1`).
It replaces two files, each pinned from the bytes PR 2's image holds to the new bytes:
`moe_v2.cu` (served, PR 2 left it alone) and `tc_moe_hook.py` (PR 2's child). It then
rebuilds `_dsv41_tc_moe_C` (TC-v2 + TC prefill, one library) with the served builder.

Unchanged and checked before and after: PR 2's other overlays (at PR 2's child bytes),
the 26 served files PR 2 pinned unchanged (minus `moe_v2.cu`), the native seal, and,
byte for byte, PR 2's 7b library, its receipt and everything under `/opt/dsv41-k4-tc/`.
The TC library's `build.json` is rewritten by `build_standalone.py` and must list the
new sources. The ptxas report and this build's receipt land in `/opt/dsv41-k4-tc-v2/`.

PR 2's modules (`install.py`, `gates.py`, `ptxas_report.py`, `tile.py`) are imported from
the round directory and pinned by sha256 before they execute.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent          # pr3/
ROUND = HERE.parent                              # k4-tc-r0/: PR 2's modules
PR2_MODULES = {
    "install.py": "900f49eceddb3fe26035c6c8048649202c60aa066f531dd56489397d3129b8ef",
    "gates.py": "be9c6351666a93a31b01bc7768c9f9ed3d2c24a92c2b5dd96c6216c8bc927b5d",
    "ptxas_report.py": "6faf9171a4ac47260264e385531db1a56715558d8b4879ae20fa2987faf9d081",
    "tile.py": "ae7c73ed158dce76b520908f5da4d6c249db4da012cefa53e3a3b9895b1d1944",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


def _load_pr2():
    bad = {name: sha(ROUND / name) for name, want in PR2_MODULES.items() if sha(ROUND / name) != want}
    if bad:
        raise RuntimeError(f"PR 2 modules differ from their pins: {bad}")
    for path in (HERE, ROUND):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("k4tc_r1_install", ROUND / "install.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pr2 = _load_pr2()
import gates  # noqa: E402  (PR 2)
import ptxas_report  # noqa: E402  (PR 2)
import lanes  # noqa: E402
import gates_v2  # noqa: E402
import ptxas_v2  # noqa: E402

PR2_TAG = "dsv41:k4-tc-r1"
CHILD_TAG = "dsv41:k4-tc-r2"
REPORT_DIR = "opt/dsv41-k4-tc-v2"
PR2_REPORT_DIR = pr2.REPORT_DIR                  # opt/dsv41-k4-tc
TC_V2, HOOK = pr2.TC_V2, pr2.HOOK
BUILD_LOG = "build-tc_moe.log"

# Served path -> (bytes in dsv41:k4-tc-r1, child bytes). The child bytes are pr3/src/<served path>.
PINS = {
    TC_V2: ("b3b041cea133a9ec5f87536891a715b78c2cfe7e5053e561b960d9b65a1761b8",   # served (PR 2 left it)
            "b62ff7733296b2e4e51940bc5c27cb2458d21b4e860882b19aa0a8e3514c421d"),
    HOOK: ("bfd718f9d64dfd7d09215c4af4f411c64f6979376ae36e8489df5a75183b07f7",    # PR 2 child
           "4d2109da21eab5ad53e1cf5750cc1b4c15aad3e15eb7b4b41ee2d61ad81e9100"),
}
if PINS[TC_V2][0] != pr2.UNCHANGED[TC_V2] or PINS[HOOK][0] != pr2.PINS[HOOK][1]:
    raise RuntimeError("PR 3 parent pins disagree with PR 2's install.py")
# PR 2's other overlays stay at its child bytes; PR 2's unchanged set minus moe_v2.cu stays served.
PR2_KEPT = {rel: child for rel, (_, child) in pr2.PINS.items() if rel not in PINS}
UNCHANGED = {rel: digest for rel, digest in pr2.UNCHANGED.items() if rel not in PINS}
FROZEN_FILES = (pr2.PREFILL_LIB, f"{pr2.PREFILL_DIR}/build.json")


def check_environment():
    pr2.check_environment()


def frozen(root):
    """sha256 of PR 2's 7b library, its receipt, and every file under /opt/dsv41-k4-tc/."""
    files = {rel: sha(root / rel) for rel in FROZEN_FILES}
    for path in sorted((root / PR2_REPORT_DIR).rglob("*")):
        if path.is_file():
            files[str(path.relative_to(root))] = sha(path)
    missing = [rel for rel, digest in files.items() if digest is None]
    if missing or len(files) <= len(FROZEN_FILES):
        raise RuntimeError(f"PR 2 state incomplete: missing {missing or [PR2_REPORT_DIR]}")
    return files


def tc_sources(child=True):
    """The TC receipt's source hashes: PR 2's child set, with moe_v2.cu at this PR's child bytes."""
    sources = dict(pr2.receipt_sources(pr2.TC_SOURCE, pr2.TC_RECEIPT_SOURCES))
    if child:
        sources[Path(TC_V2).name] = PINS[TC_V2][1]
    return sources


def read_pr2_state(root):
    """Before anything is copied: the image is PR 2's child, and its receipts describe its libraries."""
    receipt_path = root / PR2_REPORT_DIR / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    previous = json.loads((root / PR2_REPORT_DIR / "ptxas-report.json").read_text())
    tc = json.loads((root / pr2.TC_DIR / "build.json").read_text())
    native = json.loads((root / pr2.PREFILL_DIR / "build.json").read_text())
    libs = receipt.get("libraries", {})
    problems = []
    if (receipt.get("schema"), receipt.get("tag"), receipt.get("parent_image")) != (
            "k4-tc-build/1", PR2_TAG, pr2.PARENT_IMAGE):
        problems.append(f"PR 2 receipt names {receipt.get('schema')} {receipt.get('tag')} "
                        f"from {receipt.get('parent_image')}")
    if receipt.get("pins") != {rel: dict(parent=p, child=c) for rel, (p, c) in pr2.PINS.items()}:
        problems.append("PR 2 receipt pins differ from PR 2's install.py")
    if receipt.get("gates", {}).get("tc_v2_bits") != [4, 6]:
        problems.append(f"PR 2 receipt TC-v2 bits {receipt.get('gates', {}).get('tc_v2_bits')}")
    if receipt.get("ptxas", {}).get("status") not in ("OK", "FLAG"):
        problems.append(f"PR 2 ptxas status {receipt.get('ptxas', {}).get('status')}")
    if previous.get("schema") != ptxas_report.SCHEMA:
        problems.append(f"PR 2 ptxas report schema {previous.get('schema')}")
    if libs.get("tc_prefill") is None or libs.get("tc_prefill") != sha(root / pr2.TC_LIB):
        problems.append("PR 2 receipt does not describe the installed TC library")
    if libs.get("prefill_7b") is None or libs.get("prefill_7b") != sha(root / pr2.PREFILL_LIB):
        problems.append("PR 2 receipt does not describe the installed 7b library")
    if tc.get("sources") != tc_sources(child=False) or tc.get("sha256") != libs.get("tc_prefill"):
        problems.append(f"TC receipt is not PR 2's: sources {tc.get('sources')}")
    if (native.get("sources") != pr2.receipt_sources(pr2.NATIVE_SOURCE, pr2.NATIVE_RECEIPT_SOURCES)
            or native.get("binary_sha256") != libs.get("prefill_7b")):
        problems.append(f"7b receipt is not PR 2's: sources {native.get('sources')}")
    if problems:
        raise RuntimeError("parent is not PR 2's child image: " + "; ".join(problems))
    return dict(receipt=receipt, receipt_sha256=sha(receipt_path), previous=previous, tc=tc, native=native)


def install_overlays(root, src=HERE / "src"):
    """Check every parent and child pin first, then copy the overlays in place."""
    pr2.verify(root, {rel: parent for rel, (parent, _) in PINS.items()}, "PR 2 image bytes")
    pr2.verify(src, {rel: child for rel, (_, child) in PINS.items()}, "overlay bytes")
    for rel in PINS:
        target = root / rel
        target.write_bytes((src / rel).read_bytes())
        if target.suffix == ".py":
            pr2.drop_pyc(target)
    pr2.verify(root, {rel: child for rel, (_, child) in PINS.items()}, "installed bytes")


def admitted(root):
    """PR 2's five-source bits agreement, then the TC-v2 width agreement of the hook and moe_v2.cu."""
    read = lambda rel: (root / rel).read_text()  # noqa: E731
    summary = gates.agreement(read(HOOK), read(pr2.LAYERS), read(pr2.TC_PREFILL), read(pr2.PREFILL_7B),
                              read(TC_V2))
    summary.update(gates_v2.agreement_v2(read(HOOK), read(TC_V2)))
    return summary


def build(root, out):
    """Rebuild only the TC library (build_standalone.py); return its -Xptxas=-v log."""
    log = out / BUILD_LOG
    with tempfile.TemporaryDirectory() as build_dir, open(log, "wb") as stream:
        command = [sys.executable, "-B", str(root / pr2.TC_SOURCE / "build_standalone.py"),
                   "--out", str(root / pr2.TC_DIR), "--build-dir", build_dir, "--verbose"]
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace")
    if code:
        print(f"===== TC library build log (exit {code}) =====\n{text}", flush=True)
        raise RuntimeError(f"TC library build failed: exit {code}")
    tail = "\n".join(text.splitlines()[-15:])
    print(f"===== TC library build log tail (full log in /{REPORT_DIR}) =====\n{tail}", flush=True)
    return text


def write_report(text, out, demangle, previous):
    """Write and print the ptxas report; on FAIL or any parse error print the full log first."""
    try:
        rep = ptxas_v2.report(text, demangle, previous)
        rendered = ptxas_v2.text(rep)
    except Exception:
        print(f"===== TC library build log =====\n{text}", flush=True)
        raise
    (out / "ptxas-report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (out / "ptxas-report.txt").write_text(rendered)
    print(rendered, flush=True)
    if rep["status"] == "FAIL":
        print(f"===== TC library build log =====\n{text}", flush=True)
        raise RuntimeError("ptxas report FAIL: " + "; ".join(rep["errors"]))
    return rep


def load_and_check(root, torch, state):
    """Load the new TC library: dispatch keys, TC-v2 workspace at all three widths, prefill unchanged."""
    torch.ops.load_library(str(root / pr2.TC_LIB))
    for op in ("moe_out_v2", "moe_out_prefill"):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(f"_dsv41_tc_moe_C::{op}", "CUDA"):
            raise RuntimeError(f"missing CUDA registration for _dsv41_tc_moe_C::{op}")
    ops = torch.ops._dsv41_tc_moe_C
    rows, width = lanes.HOOK_WORKSPACE
    v2 = {w: int(ops.moe_workspace_size_v2(rows, lanes.HIDDEN, w, lanes.TOPK, lanes.EXPERTS))
          for w in (384, 512, 640)}
    if not 0 < v2[384] < v2[512] < v2[640]:
        raise RuntimeError(f"unexpected TC-v2 workspace sizes {v2}")
    if v2[384] > v2[width]:
        raise RuntimeError(f"the hook's I{width} TC-v2 workspace does not cover I384: {v2}")
    prefill = [int(ops.moe_workspace_size_prefill(256, lanes.HIDDEN, w, lanes.TOPK, lanes.EXPERTS))
               for w in (384, 512, 640)]
    if prefill != state["receipt"]["workspace_sizes"]["_dsv41_tc_moe_C"]:
        raise RuntimeError(f"TC prefill workspace sizes {prefill} differ from PR 2's build "
                           f"{state['receipt']['workspace_sizes']['_dsv41_tc_moe_C']}")
    mirror = {w: lanes.workspace_elements(rows, w) for w in (384, 512, 640)}
    notes = [] if mirror == v2 else [f"FLAG TC-v2 workspace {v2} differs from the lanes.py mirror {mirror}"]
    for note in notes:
        print(note, flush=True)
    print(f"_dsv41_tc_moe_C: TC-v2 workspace elements at {rows} rows for I=384/512/640: "
          f"{[v2[w] for w in (384, 512, 640)]}; TC prefill (256 rows): {prefill}", flush=True)
    return dict(tc_v2={str(w): n for w, n in v2.items()}, tc_prefill=prefill), notes


def check_receipt(root, state):
    """The TC library receipt names the child sources, the new binary and PR 2's toolchain."""
    tc = json.loads((root / pr2.TC_DIR / "build.json").read_text())
    problems = []
    if tc.get("sources") != tc_sources():
        problems.append(f"TC receipt sources {tc.get('sources')}")
    if tc.get("sha256") != sha(root / pr2.TC_LIB):
        problems.append("TC receipt sha256 does not match the library")
    if tc.get("sha256") == state["receipt"]["libraries"]["tc_prefill"]:
        problems.append("the TC library is byte-identical to PR 2's (no K4 TC-v2 instance was built)")
    for key in ("torch", "cuda", "nvcc", "arch", "cxx11_abi"):
        if tc.get(key) != state["tc"].get(key):
            problems.append(f"TC receipt {key} {tc.get(key)!r} differs from PR 2's {state['tc'].get(key)!r}")
    if problems:
        raise RuntimeError("TC library receipt: " + "; ".join(problems))
    return tc["sha256"]


def main(root=Path("/")):
    start = time.time()
    check_environment()
    import torch

    out = root / REPORT_DIR
    out.mkdir(parents=True, exist_ok=False)
    pr2.verify(root, UNCHANGED, "unchanged served files")
    pr2.verify(root, PR2_KEPT, "PR 2 overlays")
    seal = pr2.check_seal(root)
    state = read_pr2_state(root)
    before = frozen(root)
    install_overlays(root)
    gates_summary = admitted(root)
    print(f"K4TC_V2_GATES {json.dumps(gates_summary)}", flush=True)
    text = build(root, out)
    rep = write_report(text, out, ptxas_report.cxxfilt(), state["previous"])
    sizes, notes = load_and_check(root, torch, state)
    tc_library = check_receipt(root, state)
    pr2.verify(root, UNCHANGED, "unchanged served files after the build")
    pr2.verify(root, PR2_KEPT, "PR 2 overlays after the build")
    pr2.verify(root, {rel: child for rel, (_, child) in PINS.items()}, "installed bytes after the build")
    after = frozen(root)
    if after != before:
        changed = sorted(rel for rel in set(before) | set(after) if before.get(rel) != after.get(rel))
        raise RuntimeError(f"PR 2's 7b library, receipts or report changed: {changed}")
    if pr2.check_seal(root) != seal:
        raise RuntimeError("native seal changed during the build")
    if torch.cuda.is_initialized():
        raise RuntimeError("the CPU build initialized CUDA")
    receipt = dict(schema="k4-tc-v2-build/1", tag=CHILD_TAG, parent_tag=PR2_TAG,
                   parent_receipt=dict(path=f"/{PR2_REPORT_DIR}/receipt.json", sha256=state["receipt_sha256"],
                                       libraries=state["receipt"]["libraries"]),
                   pins={rel: dict(parent=p, child=c) for rel, (p, c) in PINS.items()},
                   pr2_modules=PR2_MODULES, pr2_kept=PR2_KEPT, unchanged=UNCHANGED, frozen=before,
                   native_seal=seal, gates=gates_summary,
                   libraries=dict(tc_moe=tc_library, prefill_7b=state["receipt"]["libraries"]["prefill_7b"]),
                   workspace_sizes=sizes, notes=notes, ptxas=dict(status=rep["status"], flags=rep["flags"]),
                   elapsed_s=round(time.time() - start, 1), gpu_qualification="PENDING")
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"K4TC_V2_BUILD ptxas={rep['status']} flags={len(rep['flags'])} notes={len(notes)} "
          f"elapsed_s={receipt['elapsed_s']} report=/{REPORT_DIR}/ptxas-report.txt", flush=True)


if __name__ == "__main__":
    main()
