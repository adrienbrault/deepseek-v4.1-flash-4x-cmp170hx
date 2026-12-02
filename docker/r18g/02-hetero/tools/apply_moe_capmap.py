#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Apply plugin patch 0012 to the installed vllm_exl3 package, with before/after pins.

The installed exl3.py is the post-0011 plugin plus overlay 0003-moe-gap-r2
(0266eb56...). dsv41_dispatch_fuse pins that file's sha256 (written by
repin_overlays.py at image build) and refuses at boot on any other bytes, so
its pin is moved to the patched file here. 0012 leaves apply_exl3_fused_moe,
the coop branch that wrapper reproduces, byte-identical; this is checked.
"""
import ast
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

PATCH = Path("/opt/dsv41/patches/vllm-exl3/0012-capacity-aware-moe-rotation.patch")
EXL3 = "vllm_exl3/exl3.py"
CAPMAP = "vllm_exl3/moe_capmap.py"
FUSE = "dsv41_dispatch_fuse/hooks.py"
EXL3_MODULE = "vllm_exl3.exl3"
BEFORE = {EXL3: "0266eb56cdfc78c4e529332000157ddbf060d4853d94124abd565f56f2a617cf", CAPMAP: None}
AFTER = {EXL3: "e738e66ce8a9541132376487478b69bfd20bd514289a74ac7eadc4680e7ba61e",
         CAPMAP: "86e04e8b5664f099e059c768d91f83979e9dd7e0932f3cd7604283e5bc82f54f"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def site_of(name):
    spec = importlib.util.find_spec(name)  # locates, does not import, the package
    if spec is None or spec.origin is None:
        raise SystemExit(f"installed {name} package is missing")
    return Path(spec.origin).resolve().parent.parent


def function_source(path, name):
    text = path.read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, node)


def dispatch_pin(source, expected):
    """Locate the digest for EXL3 in the installed literal PINS dictionary."""
    assignments = [node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "PINS" for t in node.targets)]
    if len(assignments) != 1 or not isinstance(assignments[0], ast.Dict):
        raise SystemExit(f"{FUSE} needs one literal PINS dictionary")
    pins = assignments[0]
    if any(not isinstance(key, ast.Constant) for key in pins.keys):
        raise SystemExit(f"{FUSE} needs literal PINS keys")
    matches = [value for key, value in zip(pins.keys, pins.values) if key.value == EXL3_MODULE]
    if len(matches) != 1 or not isinstance(matches[0], ast.Constant) or matches[0].value != expected:
        raise SystemExit(f"{FUSE} must pin PINS[{EXL3_MODULE!r}] to {expected} exactly once")
    return matches[0]


def drop_pyc(path):
    for cache in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
        cache.unlink()


def main():
    site = site_of("vllm_exl3")
    for rel, want in BEFORE.items():
        if sha(site / rel) != want:
            raise SystemExit(f"{rel} is not the r18 image plugin (sha {sha(site / rel)})")
    fuse = site_of("dsv41_dispatch_fuse") / FUSE
    fuse_source = fuse.read_bytes()
    pin = dispatch_pin(fuse_source, BEFORE[EXL3])
    lines = fuse_source.splitlines(keepends=True)
    start = sum(map(len, lines[:pin.lineno - 1])) + pin.col_offset
    end = sum(map(len, lines[:pin.end_lineno - 1])) + pin.end_col_offset
    coop_before = function_source(site / EXL3, "apply_exl3_fused_moe")
    text = PATCH.read_text()
    for mode in (["--dry-run"], []):  # patch paths are a/src/vllm_exl3/...; site holds vllm_exl3/
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p2", *mode], input=text, text=True,
                       cwd=site, check=True)
    for rel, want in AFTER.items():
        if sha(site / rel) != want:
            raise SystemExit(f"{rel} after 0012 has sha {sha(site / rel)}, expected {want}")
    if function_source(site / EXL3, "apply_exl3_fused_moe") != coop_before:
        raise SystemExit("0012 changed apply_exl3_fused_moe; the dispatch-fuse pin cannot move")
    fuse.write_bytes(fuse_source[:start] + repr(AFTER[EXL3]).encode() + fuse_source[end:])
    dispatch_pin(fuse.read_bytes(), AFTER[EXL3])
    drop_pyc(site / EXL3)
    drop_pyc(fuse)
    print(f"PASS plugin 0012 applied at {site}; dispatch-fuse exl3 pin {BEFORE[EXL3][:8]} -> {AFTER[EXL3][:8]}")


if __name__ == "__main__":
    sys.exit(main())
