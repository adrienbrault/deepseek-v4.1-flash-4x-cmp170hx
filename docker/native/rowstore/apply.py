#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Apply only this bounded native row-read change to an exact source base."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source_root', type=Path)
args = parser.parse_args()
manifest = json.loads((here / 'MANIFEST.json').read_text())
source = args.source_root / manifest['base_file']
if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['base_sha256']:
    raise SystemExit('wrong row_store.cpp base; refusing application')
patch = here / manifest['candidate']
if hashlib.sha256(patch.read_bytes()).hexdigest() != manifest['patch_sha256']:
    raise SystemExit('patch differs from manifest; refusing application')
subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', str(patch)], cwd=args.source_root, check=True)
if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['patched_sha256']:
    raise SystemExit('patched source differs from manifest')
print('ROW_STORE_PATCH_APPLY_EXACT PASS')
