#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the files and registrations of a built image with CUDA devices hidden."""
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import serve


def check_registration(expected_count):
    from vllm import plugins
    import torch

    enabled = set(os.environ['VLLM_PLUGINS'].split(','))
    installed = {ep.name for ep in metadata.entry_points(group=plugins.DEFAULT_PLUGINS_GROUP)}
    if len(enabled) != expected_count or enabled - installed:
        raise ValueError(f'expected {expected_count} plugins, missing {sorted(enabled - installed)}')
    loaded = plugins.load_plugins_by_group(plugins.DEFAULT_PLUGINS_GROUP)
    if set(loaded) != enabled:
        raise ValueError(f'plugin load mismatch: {set(loaded) ^ enabled}')
    for register in loaded.values():
        register()
    for package in ('dsv41_draft_argmax', 'dsv41_rowstats'):
        import_module(package + '.hooks').check_sources()
    for width in (384, 512, 640):
        namespace = f'_a4nx_tp4_i{width}_C'
        torch.ops.load_library(f'/opt/a4nx-tp4/lib/{namespace}.so')
        for operation in ('moe_out_decode_tc', 'moe_out_prefill'):
            if not torch._C._dispatch_has_kernel_for_dispatch_key(f'{namespace}::{operation}', 'CUDA'):
                raise ValueError(f'missing native registration: {namespace}::{operation}')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU test initialized CUDA')
    print(f'Registered {len(loaded)}/{expected_count}: {", ".join(sorted(loaded))}', flush=True)


def check_image():
    plan = json.loads((serve.ROOT / 'config/served.json').read_text())
    serve.validate_plan(plan)
    pinned = {dest: cfg['sha256'] for dest, cfg in plan['bind_inputs'].items() if 'sha256' in cfg}
    for path, digest in pinned.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'image profile mismatch: {path}')
    print(f'Verified {len(pinned)} installed profile files', flush=True)
    for adapter, count in ((False, 8), (True, 9)):
        _, env = serve.model_profile(plan, adapter)
        subprocess.run([sys.executable, '-B', __file__, str(count)], check=True,
                       env={**os.environ, **env})


if __name__ == '__main__':
    if list(Path('/dev').glob('nvidia[0-9]*')):
        sys.exit('CPU verification requires hidden GPUs')
    if len(sys.argv) == 1:
        check_image()
    else:
        check_registration(int(sys.argv[1]))
