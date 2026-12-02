#!/bin/sh
# CPU-only build of the 5 A4NX libraries inside dsv41:k4-tc-r2 (no GPU required).
# Outputs: out/<UTC>-build/{_a4nx_ds41_C.so, _a4nx_tp4_i{768,640,512,384}_C.so,
#                           ptxas-*.txt, build-*.log, sha256.txt, receipt.json}
# Usage: sh build.sh [--jobs N]
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
IMAGE=${A4NX_IMAGE:-dsv41:k4-tc-r2}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${A4NX_BUILD_OUT:-$ROOT/out/$STAMP-build}
mkdir -p "$OUT"
NAME="dsv41-a4nx-build-$$"

echo "A4NX build image: $IMAGE"
echo "A4NX build out:   $OUT"

cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

set +e
docker run --rm --name "$NAME" \
  --pull=never --network=none \
  -e CUDA_VISIBLE_DEVICES= \
  -e NVIDIA_VISIBLE_DEVICES=void \
  -e TORCH_CUDA_ARCH_LIST=8.0 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,source=$ROOT,target=/work,readonly" \
  --mount "type=bind,source=$OUT,target=/out" \
  --entrypoint python3 \
  "$IMAGE" \
  -uB /work/build_libs.py --out /out --build-root /tmp/a4nx-build "$@"
rc=$?
set -e
echo "A4NX build finished rc=$rc receipt=$OUT/receipt.json"
exit "$rc"
