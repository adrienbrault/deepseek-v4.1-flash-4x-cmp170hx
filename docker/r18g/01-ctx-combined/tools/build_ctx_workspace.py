#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Apply the fixed prefill workspace overlay to the sealed r18b sources."""

import argparse
import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess

from ctx_receipts import install_sources, write_receipt

R18B_IMAGE = "sha256:f3027769f90387db0c6f6d0cbd2f05348a8e74023094f9c0d4ec4946d1ea206c"
KIT = Path(__file__).resolve().parents[1]
PATCH = KIT / "patches/overlay-packages/0009-ctx-workspace.patch"
# Input and output SHA-256 in the standalone r18b child image.
FILES = {
    "vllm/models/deepseek_v41/amd/rocm.py": (
        "d1e13fdea126d2183290a5d59aea695216d11bc485a81224e69e0d9ba9dc2915",
        "174059f88b18579aa556f83e6cfdc371957a9d99030b03fa4d4fccf5a94de5bb",
    ),
    "vllm/models/deepseek_v41/ampere/ampere_sparse.py": (
        "8d142aefd386db049a017d821615ed7380d92510c2c4fff31aab4d035f6ea3aa",
        "eb96a0b5599e2624217168c5242ca25061853e0242f12126095a9333e2bd1526",
    ),
    "vllm/models/deepseek_v41/attention.py": (
        "3b802abf7f769c23b55ee9cc87e3ab2f278661c855586280fdea917573bb2139",
        "ae4da91c7198879de32f88847e6f87c2627a4e1b5eb5f8888d8188acfe16c5c6",
    ),
    "vllm/v1/attention/backends/mla/ctx_workspace.py": (
        None,
        "de8bca942b1b5d97321d7d4d78c4a742ac3c9c9058658bfd3fd00f9b4995fb70",
    ),
    "vllm/v1/attention/backends/mla/indexer.py": (
        "302d0a4688bc60b7b5be1019229830d2468790e106252668f6b8f13a5c628e3f",
        "2dc59cbc87e1aef77fe865f122093d8851a1425c25ae3d1021adc75186ac4ed8",
    ),
    "vllm/v1/attention/backends/mla/sparse_swa.py": (
        "76e948f2a6d25e32c1a97352faedaa2982de69ccaa682d7ad950fde95045118e",
        "cc67a7d4b7ec0ce2b043c21927dc139b6bbb60e2c4c05baa7ab0851f1fbbef2b",
    ),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def patched_sources(root, *, files=FILES):
    """Validate and render every change before the image installation begins."""
    rendered = {}
    for section in re.split(rb"(?m)(?=^diff --git )", PATCH.read_bytes()):
        if not section:
            continue
        header = re.fullmatch(rb"diff --git a/(vllm/\S+\.py) b/\1", section.splitlines()[0])
        if header is None:
            raise ValueError("Unexpected ctx-workspace patch header")
        rel = header[1].decode()
        if rel not in files or rel in rendered:
            raise ValueError(f"Unexpected or duplicate ctx-workspace patch path {rel}")
        before, after = files[rel]
        path = root / rel
        if before is None:
            if path.exists():
                raise ValueError(f"ctx-workspace expected a new file at {rel}")
            lines = section.splitlines(keepends=True)
            if (lines[2:4] != [b"--- /dev/null\n", f"+++ b/{rel}\n".encode()]
                or lines[4] != f"@@ -0,0 +1,{len(lines) - 5} @@\n".encode()
                or not all(line.startswith(b"+") for line in lines[5:])):
                raise ValueError(f"Expected a single addition hunk for {rel}")
            data = b"".join(line[1:] for line in lines[5:])
        else:
            if sha(path.read_bytes()) != before:
                raise ValueError(f"r18b source SHA-256 mismatch for {rel}")
            data = subprocess.run(
                ["patch", "--silent", "--batch", "--forward", "--fuzz=0",
                 "-p1", "-o", "-", "-r", "-"],
                cwd=root, input=section, stdout=subprocess.PIPE, check=True,
            ).stdout
        if sha(data) != after:
            raise ValueError(f"ctx-workspace output SHA-256 mismatch for {rel}")
        compile(data, rel, "exec")
        rendered[rel] = data
    if rendered.keys() != files.keys():
        raise ValueError("ctx-workspace patch inventory differs")
    return rendered


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=f"Expected parent image ID {R18B_IMAGE}"
    )
    parser.add_argument("--package-root", type=Path, help="root containing the vllm package")
    parser.add_argument("--check", action="store_true", help="verify and render without installing")
    args = parser.parse_args()
    root = args.package_root
    if root is None:
        root = Path(importlib.util.find_spec("vllm").origin).resolve().parent.parent
    sources = patched_sources(root.resolve())
    if not args.check:
        install_sources(root, sources)
        write_receipt(KIT, "workspace")
    for rel, data in sources.items():
        print(f"{sha(data)}  {rel}")


if __name__ == "__main__":
    main()
