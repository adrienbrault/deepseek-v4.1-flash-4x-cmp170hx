#!/usr/bin/env bash
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
cp "$R"/{Dockerfile,patch_mxfp4_capmap.py,install_decode.py} "$ctx/"
cp "$R"/../mxfp4-v2-r1/{mxfp4_decode_v2.cu,mxfp4_v2_runtime.py,install.py,LICENSE,NOTICE} "$ctx/"
cp "$R/../native-fp4-r1/native_contract.py" "$ctx/"
DOCKER_BUILDKIT=0 docker build --build-arg "BASE=${A4NX_BASE_IMAGE:-dsv41:a4nx-hybrid-r1}" --pull=false --network=none -t dsv41:a4nx-hybrid-r2 "$ctx"
docker image inspect -f '{{.Id}}' dsv41:a4nx-hybrid-r2
