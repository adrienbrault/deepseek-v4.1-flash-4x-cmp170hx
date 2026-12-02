# SPDX-License-Identifier: MIT
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import assemble_front_tail as assembly


class Assembly(unittest.TestCase):
    def test_retained_ranges_native_order_and_digest(self):
        header = {'z': dict(shape=[2], dtype='U8', data_offsets=[0, 2]),
                  'routed': dict(shape=[5], dtype='U8', data_offsets=[2, 7]),
                  'a': dict(shape=[2], dtype='U8', data_offsets=[7, 9]),
                  '__metadata__': {'format': 'pt'}}
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source = assembly.Source(folder / 'source')
            packed = json.dumps(header).encode()
            source.path.write_bytes(struct.pack('<Q', len(packed)) + packed + b'zzSKIPPaa')
            original, start = source.header()
            for native, data in ((False, b'zzaa'), (True, b'aazz')):
                out = folder / str(native)
                with patch.object(source, 'span', wraps=source.span) as read:
                    assembly.extract(source, original, start, ['z', 'a'], out, native=native)
                self.assertEqual(sorted(call.args for call in read.call_args_list), [(start, 2), (start + 7, 2)])
                restored, payload = assembly.Source(out).header()
                self.assertEqual(out.read_bytes()[payload:], data)
                self.assertEqual(set(restored), {'z', 'a', '__metadata__'})
                row = dict(bytes=out.stat().st_size, sha256=hashlib.sha256(out.read_bytes()).hexdigest())
                assembly.verified(out, row)
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    assembly.verified(out, {**row, 'sha256': 'wrong'})

    def test_refuse_ignored_http_range(self):
        response = MagicMock(status=200)
        response.__enter__.return_value = response
        with patch.object(assembly.urllib.request, 'urlopen', return_value=response):
            with self.assertRaisesRegex(ValueError, 'byte range'):
                with assembly.Source(Path('missing-shard'), True).span(8, 24):
                    self.fail('accepted whole-file response')

    def test_pinned_download_selection(self):
        masks = json.loads((assembly.CONFIG / 'quantization_config.json').read_text())['a4nx_layers']
        hub = types.SimpleNamespace(snapshot_download=MagicMock(), hf_hub_download=MagicMock())
        with tempfile.TemporaryDirectory() as work, patch.dict('sys.modules', huggingface_hub=hub):
            folder = Path(work)
            rows = {f'layers.{i}.ffn.experts.x' if i < 40 else f'aux.{i}': f'file-{i}' for i in range(48)}
            (folder / assembly.INDEX).write_text(json.dumps({'weight_map': rows}))
            assembly.download(folder, folder / 'a4nx')
        official, a4nx = hub.snapshot_download.call_args_list
        self.assertEqual(official.args, (assembly.OFFICIAL,))
        self.assertEqual(official.kwargs['revision'], assembly.OFFICIAL_REV)
        files = set(official.kwargs['allow_patterns']) - set(assembly.META)
        self.assertEqual(files, {f'file-{i}' for i in range(48) if str(i) not in masks})
        self.assertEqual(a4nx.args, (assembly.PACK,))
        self.assertEqual(a4nx.kwargs['revision'], assembly.PACK_REV)
        self.assertEqual(set(a4nx.kwargs['allow_patterns']), {'LICENSE', 'NOTICE.md'} |
                         {f'shards/L{int(k):02}-{v}.safetensors' for k, v in masks.items()})
