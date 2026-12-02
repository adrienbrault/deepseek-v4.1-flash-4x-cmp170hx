#!/usr/bin/env bash
# Build dsv41:k4-tc-r1 (K4 TC prefill + 7b, PR 2) from the served parent image, CPU only.
# Leaves dsv41:moe-capmap-1b-r1 on the parent digest. Writes out/build-<UTC>/ with the
# docker build log and the image's /opt/dsv41-k4-tc/ (ptxas report, build logs, receipt).
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
base=sha256:4cc57ea801a6cb619859d84b27a68cb5d1a2e5523490b2ea23850f12127df278
served=dsv41:moe-capmap-1b-r1
tag=dsv41:k4-tc-r1
[[ $(docker image inspect -f '{{.Id}} {{.Os}}/{{.Architecture}}' "$base") == "$base linux/amd64" ]]
[[ $(docker image inspect -f '{{.Id}}' "$served") == "$base" ]]
out="$dir/out/build-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out/image"
start=$SECONDS
# The parent is a local image ID, with no registry reference.
DOCKER_BUILDKIT=0 docker build --platform linux/amd64 --pull=false --network=none \
    -t "$tag" -f "$dir/Dockerfile" "$dir" 2>&1 | tee "$out/docker-build.log"
elapsed=$((SECONDS - start))
id=$(docker image inspect -f '{{.Id}}' "$tag")
[[ $id != "$base" ]]
[[ $(docker image inspect -f '{{.Id}}' "$served") == "$base" ]]
cid=$(docker create --network=none --entrypoint /bin/true "$tag")
trap 'docker rm -f "$cid" >/dev/null 2>&1 || true' EXIT
docker cp "$cid:/opt/dsv41-k4-tc/." "$out/image/"
printf '%s %s parent=%s elapsed_s=%s\n' "$id" "$tag" "$base" "$elapsed" | tee "$out/image-id.txt"
grep '^K4TC_PTXAS ' "$out/image/ptxas-report.txt"
grep -E '^(FLAG|ERROR) ' "$out/image/ptxas-report.txt" || true
if (( elapsed > 2700 )); then
    echo "FLAG build took ${elapsed}s, over the design's 45-minute CPU budget (a flag, not a stop)"
fi
echo "report: $out/image/ptxas-report.txt"
