"""Run the release script against a local Docker CLI double."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAKE_DOCKER = '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with Path(os.environ["CALLS"]).open("a") as out:
    print(json.dumps(args), file=out)
if args[:2] != ["-H", "ssh://example.invalid"]:
    sys.exit(21)
args = args[2:]
if args[0] == "--config":
    assert json.loads((Path(args[1]) / "config.json").read_text()) == {"auths": {"https://index.docker.io/v1/": {}}}
    args = args[2:]
    assert args[0] == "build"
if args[0] == "build":
    assert "--platform" in args and "linux/amd64" in args
    assert "IMAGE_REVISION=" + os.environ["REVISION"] in args
    Path(args[args.index("--iidfile") + 1]).write_text("sha256:" + "a"*64)
elif args[0] == "image":
    print("linux/amd64", os.environ["REVISION"])
elif args[0] == "run":
    assert "none" in args and "--gpus" not in args and "NVIDIA_VISIBLE_DEVICES=void" in args
    assert sys.stdin.buffer.read(1); sys.stdin.buffer.read()
    sys.exit(int(os.environ.get("CHECK_RC", 0)))
elif args[0] == "push":
    suffix = "c" if args[-1].endswith(":latest") and os.environ.get("MISMATCH") else "b"
    print("tag: digest: sha256:" + suffix*64 + " size: 1024")
else:
    assert args[0] == "tag"
'''


class Publisher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for src in ('Dockerfile', '.dockerignore', 'LICENSE', 'NOTICE', 'THIRD_PARTY.md',
                    'scripts/publish-image.sh', 'scripts/serve.py', 'scripts/test_image_profile.py',
                    'scripts/check_image_registration.py', 'docker/install_profile.py'):
            target = self.root / src
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / src, target)
        for folder in ('config', 'licenses', 'patches', 'docker/front-tail/admission',
                       'docker/front-tail/long-decode', 'docker/front-tail/piecewise',
                       'docker/front-tail/kv-offload', 'docker/front-tail/c16',
                       'docker/front-tail/adaptive-verify', 'docker/front-tail/mhc64',
                       'docker/front-tail/idxshard'):
            dest = self.root / folder
            dest.mkdir(parents=True)
            (dest / 'fixture').touch()
        def git(*args):
            return subprocess.check_output(['git', *args], cwd=self.root, text=True)
        git('init', '-q')
        git('add', '--', 'Dockerfile', '.dockerignore', 'LICENSE', 'NOTICE', 'THIRD_PARTY.md',
            'scripts', 'docker', 'config', 'licenses', 'patches')
        git('-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'Fixture')
        cli = self.root / 'docker-cli'
        cli.mkdir()
        (cli / 'docker').write_text(FAKE_DOCKER)
        (cli / 'docker').chmod(0o755)
        self.calls = self.root / 'calls'
        self.env = dict(os.environ, PATH=str(cli) + os.pathsep + os.environ['PATH'],
                        REVISION=git('rev-parse', 'HEAD').strip(), CALLS=str(self.calls),
                        DOCKER_HOST='ssh://example.invalid')

    def publish(self, args=(), **env):
        result = subprocess.run(['bash', 'scripts/publish-image.sh', *args], cwd=self.root,
                                capture_output=True, text=True, env={**self.env, **env})
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        return result, [row[4] if row[2] == '--config' else row[2] for row in calls]

    def test_build_only_verifies_and_tags(self):
        result, calls = self.publish(['--build-only'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, ['build', 'image', 'run', 'tag', 'tag'])

    def test_pushes_both_tags_and_prints_registry_digest(self):
        result, calls = self.publish()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[-2:], ['push', 'push'])
        self.assertIn('@sha256:' + 'b'*64, result.stdout)

    def test_failed_checks_leave_tags_untouched(self):
        result, calls = self.publish(CHECK_RC='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, ['build', 'image', 'run'])

    def test_differing_registry_digests_fail(self):
        result, _ = self.publish(MISMATCH='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('digests differ', result.stderr)
