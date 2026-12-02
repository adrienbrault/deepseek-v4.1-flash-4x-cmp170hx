"""Exercise the image's final overlay install without a GPU or a container."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('install_profile', ROOT / 'docker/install_profile.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ImageProfile(unittest.TestCase):
    def test_all_pinned_files_match_in_fresh_root(self):
        mounts = json.loads((ROOT / 'config/served.json').read_text())['bind_inputs']
        pinned = {dest: cfg['sha256'] for dest, cfg in mounts.items() if 'sha256' in cfg}
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp)
            self.assertEqual(module.install_profile(ROOT, image), len(pinned))
            for dest, digest in pinned.items():
                self.assertEqual(hashlib.sha256((image / dest.lstrip('/')).read_bytes()).hexdigest(), digest)
            self.assertFalse((image / 'model-view').exists())

    def test_rejects_bad_digest_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / 'recipe'
            image = Path(tmp) / 'image'
            (recipe / 'config').mkdir(parents=True)
            data = b'payload'
            (recipe / 'file.py').write_bytes(data)
            good = {'source': '${RECIPE_ROOT}/file.py', 'sha256': hashlib.sha256(data).hexdigest()}
            plan = {'bind_inputs': {'/valid': good, '/bad': dict(good, sha256='wrong')}}
            (recipe / 'config/served.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                module.install_profile(recipe, image)
            self.assertFalse(image.exists())
