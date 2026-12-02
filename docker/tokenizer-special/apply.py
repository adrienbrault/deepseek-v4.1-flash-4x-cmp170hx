#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Apply the three-file backport during an image build, verifying all input and output bytes."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "pins.json").read_text())
PATCH = ROOT / "0001-tokenize-client-content-as-text.patch"


def matches(root, field):
    return all(hashlib.sha256((root / p).read_bytes()).hexdigest() == item[field]
               for p, item in PINS.items())


def install(root, verify=False):
    if matches(root, "after"):
        return "verified"
    if verify or not matches(root, "before"):
        raise ValueError("the installed files differ from the expected three-file set")
    with tempfile.TemporaryDirectory(prefix=".dsv41-tokenizer-", dir=root) as work:
        work = Path(work)
        staged, backup = work / "staged", work / "backup"
        for name in PINS:
            for dest in (staged, backup):
                (dest / name).parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(root / name, dest / name)
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(PATCH)], check=True, cwd=staged)
        if not matches(staged, "after"):
            raise ValueError("the backport produced unexpected bytes")
        for name in PINS:
            ast.parse((staged / name).read_text(), filename=name)
        replaced = []
        try:
            for name in PINS:
                os.replace(staged / name, root / name)
                replaced.append(name)
            if not matches(root, "after"):
                raise ValueError("post-install verification failed")
        except BaseException:
            for name in reversed(replaced):
                os.replace(backup / name, root / name)
            raise
    return "installed and verified"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/usr/local/lib/python3.12/dist-packages"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(install(args.root, args.verify))
