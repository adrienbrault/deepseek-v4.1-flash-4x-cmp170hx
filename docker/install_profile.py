"""Install the digest-pinned parts of the measured profile during the image build."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def install_profile(recipe: Path, image: Path) -> int:
    plan = json.loads((recipe / 'config/served.json').read_text())
    prefix = '${RECIPE_ROOT}/'
    files = []
    for destination, mount in plan['bind_inputs'].items():
        source = mount['source']
        if not source.startswith(prefix):
            continue
        path = (recipe / source.removeprefix(prefix)).resolve()
        target = (image / Path(destination).relative_to('/')).resolve()
        if not path.is_relative_to(recipe.resolve()) or not target.is_relative_to(image.resolve()):
            raise ValueError(f'profile path escapes its root: {destination}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != mount['sha256']:
            raise ValueError(f'profile digest mismatch: {destination}')
        files.append((path, target))
    for path, target in files:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if target.suffix == '.py':
            for cached in (target.parent / '__pycache__').glob(target.stem + '.*.pyc'):
                cached.unlink()
    return len(files)


if __name__ == '__main__':
    print(f'Installed {install_profile(Path(sys.argv[1]), Path("/"))} pinned profile files')
