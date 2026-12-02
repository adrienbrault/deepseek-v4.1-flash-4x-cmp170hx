#!/usr/bin/env bash
# Build the tokenizer child offline. No weights or host directories enter the image.
set -euo pipefail
round=$(cd -- "$(dirname -- "$0")" && pwd)
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
cp "$round"/{Dockerfile,apply.py,pins.json,0001-tokenize-client-content-as-text.patch} "$context/"
DOCKER_BUILDKIT=0 docker build --pull=false --network=none --tag dsv41:front-tail-pw-tokenizer-r1 "$context"
docker image inspect -f '{{.Id}}' dsv41:front-tail-pw-tokenizer-r1
