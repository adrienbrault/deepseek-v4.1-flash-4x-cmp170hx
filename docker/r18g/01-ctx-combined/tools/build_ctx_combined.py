#!/usr/bin/env python3
"""Build both ctx overlays in series from the sealed r18b package."""

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

import build_ctx_bucket as bucket
import build_ctx_workspace as workspace
from ctx_receipts import install_sources, write_receipt

SERIES = bucket.KIT / "patches/ctx/series.json"


def workspace_pins():
    first, second = json.loads(SERIES.read_text())
    if first != {"patch": bucket.PATCH.name} or second["patch"] != workspace.PATCH.name:
        raise ValueError("Expected ctx bucket then workspace in the combined series")
    overrides = second["files"]
    if overrides.keys() != bucket.FILES.keys() & workspace.FILES.keys():
        raise ValueError("Combined pins must cover the shared patch inputs")
    for path, (before, _) in overrides.items():
        if before != bucket.FILES[path][1]:
            raise ValueError(f"Combined input pin differs from the bucket result: {path}")
    return workspace.FILES | overrides


def project(roots, scratch):
    sources = bucket.project(roots, scratch)
    pins = workspace_pins()
    for rel in pins.keys() - sources.keys():
        original = bucket.source_at(roots, rel)
        if original is not None:
            target = scratch / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(original.read_bytes())
    return sources | workspace.patched_sources(scratch, files=pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("apply", help="apply to the installed r18b package")
    check = sub.add_parser("check-local", help="replay both patches against the read-only port")
    check.add_argument("--work", type=Path, default=bucket.KIT.parent / "work")
    args = parser.parse_args()
    if args.action == "apply":
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise RuntimeError("Installed r18b vLLM package is missing")
        site = Path(spec.origin).resolve().parent.parent
        roots = (site,)
    else:
        roots = (args.work / "ported-overlays", args.work / "ported")
    with tempfile.TemporaryDirectory(prefix="ctx-combined-") as tmp:
        sources = project(roots, Path(tmp))
    if args.action == "apply":
        install_sources(site, sources)
        write_receipt(bucket.KIT, "combined")
    print(f"PASS combined patch series and source pins for {len(sources)} files on {bucket.R18B_IMAGE}")


if __name__ == "__main__":
    main()
