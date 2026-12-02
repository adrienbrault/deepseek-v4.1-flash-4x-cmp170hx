#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
base=sha256:7667cdf462de740fe3f38e1a785738362890bef19ea9edaf812adddc5002a62f
tag=dsv41:moe-capmap-1b-r1
[[ $(docker image inspect -f '{{.Id}} {{.Os}}/{{.Architecture}}' "$base") == "$base linux/amd64" ]]
# The parent is a local image ID, with no registry reference.
DOCKER_BUILDKIT=0 docker build --platform linux/amd64 --pull=false --network=none \
    -t "$tag" -f "$dir/Dockerfile" "$dir"
docker image inspect -f '{{.Id}} {{index .RepoTags 0}}' "$tag"
