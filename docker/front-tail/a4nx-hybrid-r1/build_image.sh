#!/usr/bin/env bash
# Build dsv41:a4nx-hybrid-r1 on top of dsv41:k4-tc-r2 (CPU-only, ~30s, zero recompile).
# Stages prebuilt _a4nx_tp4_i{640,512,384}_C.so from A4NX_LIB_SRC (default: latest
# a4nx-rung1-r1/out/*-build/ directory) and verifies SHA-256 against BUILD-RECEIPT.json.
set -euo pipefail

DIR=$(cd -- "$(dirname -- "$0")" && pwd)
RUNG1_DIR=$(cd -- "$DIR/../a4nx-rung1-r1" && pwd)
BASE=${A4NX_BASE_IMAGE:-dsv41:k4-tc-r2}
TAG=${A4NX_OUT_IMAGE:-dsv41:a4nx-hybrid-r1}

if [[ -z "${A4NX_LIB_SRC:-}" ]]; then
    A4NX_LIB_SRC=$(ls -1dt "$RUNG1_DIR"/out/*-build 2>/dev/null | head -n 1 || true)
fi
if [[ -z "${A4NX_LIB_SRC:-}" || ! -d "$A4NX_LIB_SRC" ]]; then
    echo "ERROR: set A4NX_LIB_SRC to the directory containing _a4nx_tp4_i{640,512,384}_C.so" >&2
    exit 1
fi

# Verify base image exists locally
docker image inspect "$BASE" >/dev/null

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/a4nx-hybrid-r1-ctx.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/lib"
cp "$DIR/Dockerfile" "$DIR/a4nx_tp4_hook.py" "$DIR/patch_vllm_a4nx.py" "$STAGE/"

# Verify and stage the 3 TP4 .so libraries against BUILD-RECEIPT.json
python3 -B - "$RUNG1_DIR/BUILD-RECEIPT.json" "$A4NX_LIB_SRC" "$STAGE/lib" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path

receipt = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
src_dir = Path(sys.argv[2])
dst_dir = Path(sys.argv[3])
expected = {row["so"]: row["sha256"] for row in receipt["libraries"] if row.get("so")}

for width in (640, 512, 384):
    name = f"_a4nx_tp4_i{width}_C.so"
    src = src_dir / name
    if not src.is_file():
        raise SystemExit(f"ERROR: missing {src}")
    got = hashlib.sha256(src.read_bytes()).hexdigest()
    want = expected.get(name)
    if not want or got != want:
        raise SystemExit(f"ERROR: SHA-256 mismatch for {name}: got {got}, want {want!r}")
    shutil.copy2(src, dst_dir / name)
    print(f"staged {name} sha256={got[:12]} OK")
PY

start=$SECONDS
DOCKER_BUILDKIT=0 docker build --platform linux/amd64 --pull=false --network=none \
    --build-arg "BASE=$BASE" \
    -t "$TAG" -f "$STAGE/Dockerfile" "$STAGE"
elapsed=$((SECONDS - start))
id=$(docker image inspect -f '{{.Id}}' "$TAG")
echo "BUILT $TAG $id parent=$BASE elapsed_s=$elapsed"
echo "PIN_IMAGE=$id"
