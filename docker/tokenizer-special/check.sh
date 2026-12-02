#!/usr/bin/env bash
# Record ordinary r2 IDs and check the child in CPU-only, offline containers.
set -euo pipefail
round=$(cd -- "$(dirname -- "$0")" && pwd)
model=$(cd -- "${1:?supply model directory}" && pwd)
out=${2:?supply output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
parent=sha256:29a2de2d093f5d8e35e067e7a64c404a0e39bb800a56e0498676e43b8a3ec7c3
child=$(docker image inspect -f '{{.Id}}' dsv41:front-tail-pw-tokenizer-r1)
label=$(docker image inspect -f '{{index .Config.Labels "dsv41.tokenizer.upstream"}}' "$child")
[[ $label == 6cddaa4dd48c6494433765f318ff6efcbc5e9be0 ]]
common=(--rm --pull=never --network=none --runtime=runc --cpus=2 --memory=6g --memory-swap=6g
        -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false
        -e OMP_NUM_THREADS=1 -v "$round:/round:ro" -v "$model:/model:ro" -v "$out:/out" --entrypoint python3)
docker run "${common[@]}" "$parent" -Bu /round/check.py --record-reference /out/reference.json
docker run "${common[@]}" "$child" -Bu /round/check.py --reference /out/reference.json | tee "$out/check.log"
