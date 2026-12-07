#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inspect or start the four-card DeepSeek serving profile."""
import argparse
import csv
import re
import subprocess
from string import Template
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = 'ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:b3b6d52126f0801d6a526dab8450d8f86025dba1a846c4bd96a1d49cb50a8b76'
INPUTS = ('MODEL_ROOT', 'OFFICIAL_ROOT', 'ADAPTER_ROOT', 'CACHE_ROOT',
          'SERVE_IMAGE', 'HOST_RAM_CAP_GIB', 'PORT')


def validate_plan(plan):
    """Keep the front+tail launch settings and adaptive verification receipt aligned."""
    if plan['definition'] != 'front-tail-24-c16-idxshard-512k-api':
        raise ValueError('unsupported serving export definition')
    for mount in plan['bind_inputs'].values():
        if 'sha256' in mount:
            file = ROOT / mount['source'].removeprefix('${RECIPE_ROOT}/')
            if hashlib.sha256(file.read_bytes()).hexdigest() != mount['sha256']:
                raise ValueError('input digest mismatch: ' + str(file))
    options = plan['docker_options']
    for flag in ('--memory', '--memory-swap'):
        if options[options.index(flag) + 1] != '55834574848':
            raise ValueError('selected definition requires the exact 52 GiB memory pair')
    env = plan['environment']
    if env.get('DSV41_CTX_BUCKET_WIDE') != '1' or env.get('DSV41_CTX_BUCKET') != '1':
        raise ValueError('selected definition requires both decode context buckets')
    if env.get('VLLM_DSV41_PREFILL_SHARE') != plan['policy']['prefill_share'] or env['VLLM_DSV41_PREFILL_SHARE'] != 'half':
        raise ValueError('selected definition requires half-share prefill')
    if env.get('DSV41_TRUE_RING') != '1' or env.get('VLLM_DSV41_ADAPTIVE_VERIFY_POLICY') != '/configs-hav/policy.json':
        raise ValueError('selected definition requires the true ring and adaptive verification')
    if hashlib.sha256((ROOT / 'config/adaptive-verify.json').read_bytes()).hexdigest() != plan['policy']['adaptive_verify_sha256']:
        raise ValueError('adaptive verification policy hash differs')


def local_inputs():
    values = {}
    file = ROOT / 'scripts/host.env'
    if file.exists():
        for line in file.read_text().splitlines():
            words = shlex.split(line, comments=True)
            if not words:
                continue
            if len(words) != 1 or '=' not in words[0]:
                raise ValueError('host.env accepts only NAME=value assignments')
            key, value = words[0].split('=', 1)
            if key not in INPUTS:
                raise ValueError('unknown host.env input: ' + key)
            values[key] = value
    return {key: os.environ.get(key, values.get(key, '')) for key in INPUTS}


def topology(inventory, sys_root=Path('/sys')):
    pci_root = sys_root / 'bus/pci/devices'
    cards = []
    for name, bus, serial, mib in csv.reader(inventory.splitlines(), skipinitialspace=True):
        match = re.fullmatch(r'([0-9a-f]{4,8}):([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])', bus.strip().lower())
        if not match or 'CMP 170HX' not in name:
            raise ValueError(f'expected CMP 170HX and PCI bus ID, found {name}, {bus}')
        bdf = f'{int(match[1], 16):04x}:{match[2]}'
        device = pci_root / bdf
        if not device.is_dir():
            raise ValueError(f'PCI device missing from sysfs: {bdf}')
        numa = device / 'numa_node'
        node = int(numa.read_text()) if numa.exists() else -1
        cards.append((bdf, serial.strip(), int(mib), node))
    # CUDA_DEVICE_ORDER=PCI_BUS_ID makes this the actual TP rank order.
    cards.sort()
    small = [s for _, s, size, _ in cards if 59 * 1024 <= size <= 66 * 1024]
    large = sum(74 * 1024 <= size <= 82 * 1024 for _, _, size, _ in cards)
    if (len(small), large) not in ((1, 3), (0, 4)) or len(cards) != 4 or len({c[0] for c in cards}) != 4:
        raise ValueError('expected three 80 GiB and one 64 GiB CMP, or four 80 GiB CMPs')
    if small and not re.fullmatch(r'[A-Za-z0-9-]+', small[0]):
        raise ValueError(f'the 64 GiB card reports no usable nvidia-smi serial: {small[0]!r}')
    if small and sum(c[1] == small[0] for c in cards) != 1:
        raise ValueError('the 64 GiB card needs a unique nvidia-smi serial')
    nodes = [node for *_, node in cards]
    online = sys_root / 'devices/system/node/online'
    # Linux also supports kernels without NUMA sysfs. Those report -1 per GPU.
    domains = online.read_text().strip() if online.exists() else ''
    ranges = [part.split('-') for part in domains.split(',') if part]
    multiple = len(set(nodes)) > 1 or len(ranges) > 1 or any(r[0] != r[-1] for r in ranges)
    if multiple and min(nodes) < 0:
        raise ValueError('incomplete per-GPU NUMA map in sysfs')
    return (small[0] if small else None), (nodes if multiple else [])


def model_profile(plan, adapter_enabled):
    cmd = plan['command'].copy()
    env = plan['environment'].copy()
    if not adapter_enabled:
        # The four-name plugin shares a LoRA request between its two adapter names.
        # The portable base-only profile does not install its sampler wrappers.
        start, end = cmd.index('-cc.cudagraph_specialize_lora=false'), cmd.index('--block-size')
        flags = [arg for arg in cmd[start + 1:end] if arg.startswith('--')]
        if not flags or any('lora' not in flag for flag in flags):
            raise ValueError(f'expected only LoRA flags before --block-size, found {flags}')
        del cmd[start:end]
        cmd.remove(json.loads(env.pop('DSV41_FLY_NAMES'))['raw'] + '-fast')
        env.update(DSV41_DENSE_LORA='0', DSV41_ABLIT_R7='0', DSV41_FLY_SERVING='0')
        plugins = env['VLLM_PLUGINS'].split(',')
        plugins.remove('dsv41_fly_names')
        # With an adapter, ablit_r7 registers draft_argmax on its behalf.
        plugins[plugins.index('dsv41_ablit_r7')] = 'dsv41_draft_argmax'
        env['VLLM_PLUGINS'] = ','.join(plugins)
        # Without the adapter, 0.97 sizes a larger KV pool and leaves too little free memory after a 300K prompt.
        cmd[cmd.index('--gpu-memory-utilization') + 1] = plan['base_only']['gpu_memory_utilization']
    return cmd, env


def launch(plan, settings, small, nodes, *, run=False):
    paths = {'RECIPE_ROOT': str(ROOT), 'SERVING_CONFIG_ROOT': str(ROOT / 'config')}
    for key in ('MODEL_ROOT', 'OFFICIAL_ROOT', 'CACHE_ROOT', 'ADAPTER_ROOT'):
        value = settings[key]
        if key == 'ADAPTER_ROOT' and not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f'{key} needs an existing absolute directory')
        paths[key] = str(path.resolve())
    model = Path(paths['MODEL_ROOT'])
    official = Path(paths['OFFICIAL_ROOT'])
    index = 'model.safetensors.index.json'
    files = {r['path']: r['bytes'] for r in json.loads((ROOT / 'config/front-tail-model/shards.json').read_text())}
    view = json.loads((model / index).read_text())['weight_map']
    if set(view.values()) != files.keys() or any((model / f).stat().st_size != n for f, n in files.items()):
        raise ValueError('model view differs from the verified front+tail shard inventory')
    for f in ('quantization_config.json', 'config.json', 'tokenizer.json', 'tokenizer_config.json'):
        if not (model / f).is_file():
            raise ValueError(f'missing model input {f}')
    weights = json.loads((official / index).read_text())['weight_map']
    for layer in (1, 14):
        for suffix in ('scale', 'weight'):
            name = weights[f'layers.{layer}.engram.embed.{suffix}']
            if Path(name).name != name or not (official / name).is_file():
                raise ValueError(f'missing official Engram input {name}')
    adapter = paths.get('ADAPTER_ROOT')
    if adapter and not all((Path(adapter) / f).is_file() for f in ('adapter_config.json', 'adapter_model.safetensors')):
        raise ValueError('adapter_config.json and adapter_model.safetensors are required in ADAPTER_ROOT')

    port = int(settings['PORT'] or '8001')
    cap = int(settings['HOST_RAM_CAP_GIB'] or '52')
    image = settings['SERVE_IMAGE'] or DEFAULT_IMAGE
    if not 1 <= port <= 65535 or cap < 0 or image.startswith('-'):
        raise ValueError('invalid port, host RAM cap or image reference')
    opts = plan['docker_options'].copy()
    for flag in ('--memory', '--memory-swap'):
        idx = opts.index(flag)
        if cap:
            opts[idx + 1] = str(cap << 30)
        else:
            del opts[idx:idx + 2]
    args = ['docker', 'run', '--rm', '--init', '--network', 'host', *opts]
    cmd, env = model_profile(plan, bool(adapter))
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if small:
        env['VLLM_EXL3_MOE_TP_SMALL_CARD'] = small
    else:
        env.pop('VLLM_EXL3_MOE_TP_SMALL_CARD')
        env.pop('VLLM_EXL3_MOE_TP_SMALL_384_LAYERS')
        env['VLLM_MXFP4_MOE_CAPMAP'] = '0'
    idx = cmd.index('--numa-bind-nodes')
    cmd[idx:idx + 5] = ['--numa-bind-nodes', *map(str, nodes)] if nodes else []
    cmd[cmd.index('--port') + 1] = str(port)
    for dest, mount in plan['bind_inputs'].items():
        if mount['source'] == '${ADAPTER_ROOT}' and not adapter:
            continue
        path = Path(Template(mount['source']).substitute(paths))
        if mount['mode'] == 'rw' and run:
            path.mkdir(parents=True, exist_ok=True)
        if ',' in str(path):
            raise ValueError('Docker bind paths must be free of commas')
        args.extend(('--mount', f'type=bind,src={path},dst={dest}' + (',readonly' if mount['mode'] == 'ro' else '')))
    for key, value in env.items():
        args.extend(('--env', f'{key}={value}'))
    return [*args, '--entrypoint', 'vllm', image, 'serve', *cmd]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--print', action='store_true', help='print the qualified reference settings (default)')
    mode.add_argument('--check', action='store_true', help='validate inputs and print the resolved command')
    mode.add_argument('--run', action='store_true', help='start the server on loopback')
    args = parser.parse_args()
    plan = json.loads((ROOT / 'config/served.json').read_text())
    validate_plan(plan)
    if not (args.check or args.run):
        print(json.dumps(plan, indent=2))
        return 0
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=name,pci.bus_id,serial,memory.total',
                                         '--format=csv,noheader,nounits'], text=True)
    command = launch(plan, local_inputs(), *topology(inventory), run=args.run)
    if args.run:
        os.execvp(command[0], command)
    print(shlex.join(command))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit('serve: ' + str(exc))
