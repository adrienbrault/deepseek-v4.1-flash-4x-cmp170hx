# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import serve


class Serving(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = json.loads((serve.ROOT / 'config/served.json').read_text())
        serve.validate_plan(self.plan)
        self.settings = dict.fromkeys(serve.INPUTS, '')
        for key in ('MODEL_ROOT', 'OFFICIAL_ROOT', 'CACHE_ROOT'):
            path = self.root / key
            path.mkdir()
            self.settings[key] = str(path)
        repo = self.root / 'repo'
        conf = repo / 'config/front-tail-model'
        conf.mkdir(parents=True)
        (conf / 'shards.json').write_text('[{"path":"sample","bytes":3}]')
        p = patch.object(serve, 'ROOT', repo)
        p.start()
        self.addCleanup(p.stop)
        official = self.root / 'OFFICIAL_ROOT'
        model = self.root / 'MODEL_ROOT'
        (model / 'sample').write_bytes(b'123')
        index = 'model.safetensors.index.json'
        (model / index).write_text(json.dumps({'weight_map': {'x': 'sample'}}))
        for f in ('config.json', 'quantization_config.json', 'tokenizer.json', 'tokenizer_config.json'):
            (model / f).write_text('{}')
        keys = {f'layers.{i}.engram.embed.{k}': 'tables' for i in (1, 14) for k in ('scale', 'weight')}
        (official / index).write_text(json.dumps({'weight_map': keys}))
        (official / 'tables').touch()

    def detect(self, sizes=(81500, 64000, 81500, 81500), nodes=(2, 0, 1, 3), serials=None):
        inventory = []
        serials = serials or [str(101 + i) for i in range(len(sizes))]
        for i, size in enumerate(sizes):
            bus = f'0000:{i+1:02x}:00.0'
            sys = self.root / 'bus/pci/devices' / bus
            sys.mkdir(parents=True, exist_ok=True)
            if nodes[i] is not None:
                (sys / 'numa_node').write_text(str(nodes[i]))
            inventory.append(f'NVIDIA CMP 170HX, 0000{bus.upper()}, {serials[i]}, {size}')
        return serve.topology('\n'.join(reversed(inventory)), self.root)

    def test_asymmetric_rank_order_and_52_gib(self):
        small, nodes = self.detect()
        self.assertEqual((small, nodes), ('102', [2, 0, 1, 3]))
        args = serve.launch(self.plan, self.settings, small, nodes)
        self.assertIn('VLLM_EXL3_MOE_TP_SMALL_CARD=102', args)
        self.assertIn('VLLM_MXFP4_MOE_CAPMAP=1', args)
        ix = args.index('--numa-bind-nodes')
        self.assertEqual(args[ix+1:ix+5], ['2', '0', '1', '3'])
        self.assertEqual(args[args.index('--memory')+1], str(52 << 30))
        self.assertEqual(args[args.index('--memory-swap')+1], str(52 << 30))

    def test_remote_default_and_local_source_override(self):
        self.assertRegex(serve.DEFAULT_IMAGE, r'^ghcr\.io/adrienbrault/deepseek-v4\.1-flash-4x-cmp170hx@sha256:[0-9a-f]{64}$')
        args = serve.launch(self.plan, dict(self.settings, SERVE_IMAGE='deepseek-cmp170hx:local'), *self.detect())
        self.assertEqual(args[args.index('--entrypoint')+2], 'deepseek-cmp170hx:local')

    def test_four_equal_cards_and_unbounded_ram(self):
        topo = self.detect((81500,) * 4)
        args = serve.launch(self.plan, dict(self.settings, HOST_RAM_CAP_GIB='0'), *topo)
        self.assertFalse(any('SMALL_CARD' in s or 'SMALL_384' in s for s in args))
        self.assertIn('VLLM_MXFP4_MOE_CAPMAP=0', args)
        self.assertNotIn('--memory', args)
        self.assertNotIn('--memory-swap', args)

    def test_single_numa_and_base_only(self):
        for nodes in ((0,) * 4, (-1,) * 4):
            args = serve.launch(self.plan, self.settings, *self.detect(nodes=nodes))
            self.assertNotIn('--numa-bind-nodes', args)
            self.assertFalse(any('/lora/' in s or 'abliterated' in s or s == '--enable-lora' for s in args))
            self.assertEqual(args[args.index('--served-model-name')+2], '--limit-mm-per-prompt')
            self.assertIn('DSV41_FLY_SERVING=0', args)
            plugins = next(arg.split('=', 1)[1] for arg in args if arg.startswith('VLLM_PLUGINS='))
            self.assertIn('dsv41_draft_argmax', plugins.split(','))
            self.assertIn('DSV41_RANK_CHECK=3', args)
            self.assertFalse((self.root / 'CACHE_ROOT/cache').exists())

    def test_host_without_numa_sysfs(self):
        self.assertEqual(self.detect(nodes=(None,) * 4)[1], [])

    def test_same_gpu_domain_on_multi_numa_host(self):
        online = self.root / 'devices/system/node/online'
        online.parent.mkdir(parents=True)
        online.write_text('0-3\n')
        self.assertEqual(self.detect(nodes=(2,) * 4)[1], [2] * 4)

    def test_cli_executes_docker_foreground(self):
        cmd = ['docker', 'run', '--rm', 'image', 'serve']
        with patch.object(serve, 'ROOT', Path(__file__).resolve().parents[1]), \
                patch('sys.argv', ['serve.py', '--run']), \
                patch.object(serve.subprocess, 'check_output', return_value='inventory'), \
                patch.object(serve, 'local_inputs', return_value=self.settings), \
                patch.object(serve, 'topology', return_value=('102', [])), \
                patch.object(serve, 'launch', return_value=cmd) as build, \
                patch.object(serve.os, 'execvp', side_effect=SystemExit) as execute:
            with self.assertRaises(SystemExit):
                serve.main()
        build.assert_called_once_with(self.plan, self.settings, '102', [], run=True)
        execute.assert_called_once_with('docker', cmd)

    def test_optional_adapter_and_run(self):
        adapter = self.root / 'rank one'
        adapter.mkdir()
        self.settings['ADAPTER_ROOT'] = str(adapter)
        with self.assertRaisesRegex(ValueError, 'adapter_config'):
            serve.launch(self.plan, self.settings, *self.detect())
        for f in ('adapter_config.json', 'adapter_model.safetensors'):
            (adapter / f).touch()
        args = serve.launch(self.plan, self.settings, *self.detect(), run=True)
        self.assertIn('--enable-lora', args)
        self.assertIn('DSV41_FLY_SERVING=1', args)
        self.assertTrue(any(f'src={adapter.resolve()},dst=/lora/' in s for s in args))
        self.assertTrue((self.root / 'CACHE_ROOT/cache').is_dir())
        self.assertEqual(args[args.index('--entrypoint')+1:][:3], ['vllm', serve.DEFAULT_IMAGE, 'serve'])

    def test_small_card_serial_must_be_usable_and_unique(self):
        self.assertEqual(self.detect(serials=('101', 'AB12-3', '103', '104'))[0], 'AB12-3')
        with self.assertRaisesRegex(ValueError, 'no usable nvidia-smi serial'):
            self.detect(serials=('101', '[N/A]', '103', '104'))
        with self.assertRaisesRegex(ValueError, 'unique nvidia-smi serial'):
            self.detect(serials=('102', '102', '103', '104'))

    def test_base_only_profile_removes_only_lora_flags(self):
        cmd, _ = serve.model_profile(self.plan, False)
        self.assertNotIn('-cc.cudagraph_specialize_lora=false', cmd)
        self.assertEqual(cmd[cmd.index('--gpu-memory-utilization') + 1], '0.965')
        cmd, _ = serve.model_profile(self.plan, True)
        self.assertEqual(cmd[cmd.index('--gpu-memory-utilization') + 1], '0.97')
        cmd, _ = serve.model_profile(self.plan, False)
        self.assertIn('--block-size', cmd)
        start = self.plan['command'].index('-cc.cudagraph_specialize_lora=false')
        plan = dict(self.plan, command=[*self.plan['command'][:start + 1], '--enforce-eager',
                                        *self.plan['command'][start + 1:]])
        with self.assertRaisesRegex(ValueError, 'expected only LoRA flags'):
            serve.model_profile(plan, False)

    def test_reject_partial_topology_and_truncated_shard(self):
        with self.assertRaisesRegex(ValueError, 'incomplete per-GPU'):
            self.detect(nodes=(0, 1, -1, 2))
        with self.assertRaisesRegex(ValueError, 'expected three'):
            self.detect((64000,) * 4)
        (self.root / 'MODEL_ROOT/sample').touch()
        (self.root / 'MODEL_ROOT/sample').write_bytes(b'X')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            serve.launch(self.plan, self.settings, *self.detect())
