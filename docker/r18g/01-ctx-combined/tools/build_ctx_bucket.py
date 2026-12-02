#!/usr/bin/env python3
"""Apply and verify the P3 child overlay without importing vLLM or Torch."""

import argparse
import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess
import tempfile

from ctx_receipts import install_sources, write_receipt


KIT = Path(__file__).resolve().parents[1]
PATCH = KIT / "patches/overlay-packages/0010-ctx-bucket-r2.patch"
R18B_IMAGE = "sha256:f3027769f90387db0c6f6d0cbd2f05348a8e74023094f9c0d4ec4946d1ea206c"

# Effective ported sources, after the existing r18 overlays, and the child
# result. Refuse a different source even if patch could apply with offsets.
FILES = {
    "vllm/model_executor/layers/sparse_attn_indexer.py": (
        "556754666f867696d703b158a7911a01da5dbb9797ce777c8028372dd4cf1d65",
        "204eafc49f699f0067bc22c6bcb295333a635d69ecf4e2cb245c66cbdf5038a7",
    ),
    "vllm/v1/attention/backend.py": (
        "cb68440245b012fa6121d19033d75935121033d22697799ae9577dde9002be7d",
        "f00bac32b32d5b62ddaaac778f59d8b63d054e2686fbdf3d2008a5400001cd35",
    ),
    "vllm/v1/attention/backends/mla/indexer.py": (
        "302d0a4688bc60b7b5be1019229830d2468790e106252668f6b8f13a5c628e3f",
        "1c74112d68c8958c42af8a771b6b01c59f00796f03d900a42bca40509c16846d",
    ),
    "vllm/v1/worker/gpu/attn_utils.py": (
        "517775bdd900c94152fb288d1074a8278c7dd95312d2b037fc8a46e3012692fb",
        "730ffd515593ff3cd8388d63127d397d43a104714a70f3a108b5ad5c84cad1d0",
    ),
    "vllm/v1/worker/gpu/cudagraph_utils.py": (
        "dc0ba39a6be898a979890cb3e0c0327b6bf4a054d27e1e7de0c68f855e38ba44",
        "81eb8384c586ebf62eacd1223a32bc94b52040895b06e690ba7826a570276bfd",
    ),
    "vllm/v1/worker/gpu/dsv41_ctx_bucket.py": (
        None,
        "f7b820032efdd1ed3543e128c7a0f6f20835a8de02c76e0f2228b722c6fa112a",
    ),
    "vllm/v1/worker/gpu/input_batch.py": (
        "ada7b6827bcd5a1df8d7ba855d9d423a073745f3fbde4673417ad203016a4d54",
        "5066ab501e2c87cd0d058b5b4970ba9e3f7119b219d6ba11310adfc50c7323c2",
    ),
    "vllm/v1/worker/gpu/model_runner.py": (
        "db5f35d56d45156f2663fc291ad1f1e7d1ee8dfc40cea5971a7ec8e12c9a1193",
        "384466e69403c718ef566d276fc42bd993783a0f7d1c506186048109d8551e0f",
    ),
    "vllm/v1/worker/gpu/model_states/default.py": (
        "bb56dd4064fbef708ae09117c6b39adc168f70f1adc32e777ad1d9907812f1c9",
        "29e7728b04d92d610f74744e433fe721c1165707df6c0b71c57bce6f20d66a6e",
    ),
}


def source_at(roots, rel):
    return next((root / rel for root in roots if (root / rel).is_file()), None)


def project(roots, scratch):
    """Validate the parent and return the verified patched sources."""
    data = PATCH.read_bytes()
    paths = re.findall(rb"(?m)^diff --git a/(\S+) b/\1$", data)
    if [path.decode() for path in paths] != list(FILES):
        raise ValueError("P3 overlay file inventory differs")

    for rel, (expected, _) in FILES.items():
        source = source_at(roots, rel)
        content = source.read_bytes() if source is not None else None
        digest = hashlib.sha256(content).hexdigest() if content is not None else None
        if digest != expected:
            raise ValueError(f"P3 parent SHA-256 mismatch for {rel}: {digest}")
        target = scratch / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if content is not None:
            target.write_bytes(content)

    result = subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
        input=data, capture_output=True, cwd=scratch,
    )
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr).decode())
    if {p.relative_to(scratch).as_posix() for p in scratch.rglob("*") if p.is_file()} != set(FILES):
        raise ValueError("Unexpected paths after applying the P3 overlay")

    sources = {}
    for rel, (_, expected) in FILES.items():
        content = (scratch / rel).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"P3 result SHA-256 mismatch for {rel}")
        compile(content, rel, "exec")
        sources[rel] = content
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("apply", help="apply to the installed r18b package in the child build")
    check = sub.add_parser("check-local", help="replay the overlay against the read-only port")
    check.add_argument("--work", type=Path, default=KIT.parent / "work")
    args = parser.parse_args()
    if args.action == "apply":
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise RuntimeError("Installed r18b vLLM package is missing")
        site = Path(spec.origin).resolve().parent.parent
        roots = (site,)
    else:
        roots = (args.work / "ported-overlays", args.work / "ported")

    with tempfile.TemporaryDirectory(prefix="ctx-bucket-", dir=KIT) as tmp:
        sources = project(roots, Path(tmp))
    if args.action == "apply":
        install_sources(site, sources)
        write_receipt(KIT, "bucket")
    print(f"PASS P3 patch and source pins for {len(sources)} files on {R18B_IMAGE}")


if __name__ == "__main__":
    main()
