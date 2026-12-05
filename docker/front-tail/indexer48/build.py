#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the bounded indexer top-k extension for decode steps of up to 48 rows (image build step, CPU only).

The image's sealed sources (/opt/dsv41/native/runtime/indexer) and runtime modules (/opt/qv) are copied to a work
directory and patched with 0036-bounded-indexer-48-rows.patch: the native input guard admits 3..48 rows instead of
3..24, the runtime registers every row count from 3 to 48, and the five per-row-count workspaces become prefix views
of one workspace per kind sized for 48 rows. The extension is compiled with the flags of the image's own build
receipt under the same module name. The build replaces seven files: the extension, its build file and receipt in
/opt/indexer-native, and the seal, its digest and the two patched runtime modules in /opt/qv. The new seal records
the replaced seal's digest. The image's source tree is left unchanged.

usage: python3 -B build.py PATCH
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path('/opt/dsv41/native/runtime/indexer')
QV = Path('/opt/qv')
NATIVE = Path('/opt/indexer-native')
NAME = 'indexer_bounded_k1b'
SOURCES = ('bounded.cpp', 'bounded.cu', 'sort.inc')
MODULES = ('indexer_common.py', 'indexer_runtime.py')
BUILD_FIELDS = ('abi', 'torch_libraries', 'arch', 'cflags', 'cuda_flags', 'cub_header_sha256')


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def need(ok, msg):
    if not ok:
        raise SystemExit(f'indexer48: {msg}')


def write(p: Path, obj):
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def main(patch: Path):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from torch.utils.cpp_extension import load

    seal_path = QV / 'native-seal.json'
    parent = sha(seal_path)
    need(parent == (QV / 'native-seal.sha256').read_text().strip(), 'image seal digest file differs')
    seal = json.loads(seal_path.read_text())
    old = json.loads((NATIVE / 'build-receipt.json').read_text())
    need(seal['source_sha256'] == old['sources'] == {n: sha(SRC / n) for n in SOURCES}, 'image sources differ from seal')
    cccl = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda')) / 'targets/x86_64-linux/include/cccl'
    need(not torch.cuda.is_initialized() and os.environ.get('TORCH_CUDA_ARCH_LIST') == old['arch'] == '8.0'
         and sha(cccl / 'cub/version.cuh') == old['cub_header_sha256'], 'sealed SM80 compile environment differs')

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src, qv, native = work / SRC.relative_to('/'), work / QV.relative_to('/'), work / 'native'
        for d in (src, qv, native):
            d.mkdir(parents=True)
        for n in SOURCES:
            shutil.copyfile(SRC / n, src / n)
        for n in MODULES:
            shutil.copyfile(QV / n, qv / n)
        subprocess.run(['patch', '-d', str(work), '-p1', '--batch', '--fuzz=0', '-i', str(patch.resolve())], check=True)
        module = load(name=NAME, sources=[str(src / n) for n in SOURCES[:2]], build_directory=str(native),
                      extra_cflags=old['cflags'], extra_cuda_cflags=old['cuda_flags'], extra_include_paths=[str(cccl)],
                      verbose=True)
        lib = native / f'{NAME}.so'
        need(Path(module.__file__) == lib and callable(module.run), 'module path or ABI differs')
        for name in (lib.name, 'build.ninja'):
            shutil.copyfile(native / name, NATIVE / name)
        (NATIVE / lib.name).chmod(0o755)
        receipt = NATIVE / 'build-receipt.json'
        write(receipt, dict(schema='r18-indexer-build/1', sources={n: sha(src / n) for n in SOURCES},
                            artifacts={n: sha(NATIVE / n) for n in (lib.name, 'build.ninja')},
                            **{k: old[k] for k in BUILD_FIELDS}))
        write(seal_path, seal | dict(binary=lib.name, binary_sha256=sha(NATIVE / lib.name), receipt_sha256=sha(receipt),
                                     source_sha256=json.loads(receipt.read_text())['sources'],
                                     parent_seal_sha256=parent))
        (QV / 'native-seal.sha256').write_text(sha(seal_path) + '\n')
        for n in MODULES:
            shutil.copyfile(qv / n, QV / n)

    # The runtime's own checks against the installed files, without CUDA.
    sys.path.insert(0, str(QV))
    import indexer_runtime
    need(indexer_runtime.ROWS == tuple(range(3, 49)), 'runtime did not pick up the new row counts')
    op = indexer_runtime.native(NATIVE, seal_path, sha(seal_path))
    need(callable(op.run) and not torch.cuda.is_initialized(), 'native load')
    print(f'indexer48: binary={sha(NATIVE / f"{NAME}.so")[:16]} seal={sha(seal_path)[:16]} parent={parent[:16]}')


if __name__ == '__main__':
    need(len(sys.argv) == 2, 'usage: build.py PATCH')
    main(Path(sys.argv[1]))
