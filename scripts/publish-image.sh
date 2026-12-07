#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

case "${1:-}" in
  '') build_only=0 ;;
  --build-only) build_only=1 ;;
  *) echo "Usage: $0 [--build-only]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo "Usage: $0 [--build-only]" >&2; exit 2; }

cd "$(dirname "$0")/.."
repo=ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx
revision=$(git rev-parse HEAD)
version="$(date -u +%F)-${revision:0:12}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/source"
# Build and test exactly the labeled commit, including when the checkout has local inputs.
git archive "$revision" Dockerfile .dockerignore LICENSE NOTICE THIRD_PARTY.md config docker licenses patches scripts |
  tar -xf - -C "$work/source"

engine=(docker)
if [[ -n ${DOCKER_HOST:-} ]]; then engine+=(-H "$DOCKER_HOST"); fi
builder=("${engine[@]}")
if [[ ${DOCKER_HOST:-} == ssh://* ]]; then
  # The legacy build API otherwise sends the client's registry configuration.
  mkdir "$work/anonymous"
  printf '%s\n' '{"auths":{"https://index.docker.io/v1/":{}}}' > "$work/anonymous/config.json"
  builder+=(--config "$work/anonymous")
fi
build_args=(--platform linux/amd64 --build-arg "IMAGE_REVISION=$revision" --build-arg "MAX_JOBS=${MAX_JOBS:-2}")
# PROFILE_BASE=<published image by digest> rebuilds only the serving profile stage on that image.
if [[ -n ${PROFILE_BASE:-} ]]; then build_args+=(--build-arg "PROFILE_BASE=$PROFILE_BASE"); fi
if [[ -n ${BUILD_MEMORY:-} ]]; then build_args+=(--memory "$BUILD_MEMORY" --memory-swap "$BUILD_MEMORY"); fi
if [[ -n ${BUILD_CPU_QUOTA:-} ]]; then build_args+=(--cpu-period 100000 --cpu-quota "$BUILD_CPU_QUOTA"); fi
"${builder[@]}" build "${build_args[@]}" --iidfile "$work/image-id" "$work/source"
image=$(cat "$work/image-id")
identity=$("${engine[@]}" image inspect --format '{{.Os}}/{{.Architecture}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")
[[ $identity == "linux/amd64 $revision" ]] || { echo "Image identity mismatch: $identity" >&2; exit 1; }

# Stream public test inputs from the client. A remote daemon has no access to client paths.
tar -C "$work/source" -cf - config docker/install_profile.py \
  docker/front-tail/admission docker/front-tail/piecewise docker/front-tail/long-decode \
  docker/front-tail/kv-offload docker/front-tail/c16 docker/front-tail/adaptive-verify docker/front-tail/mhc64 docker/front-tail/idxshard \
  scripts/test_image_profile.py scripts/check_image_registration.py scripts/serve.py |
  "${engine[@]}" run --rm -i --platform linux/amd64 --runtime runc --network none \
    --cpus 1 --memory 3g --memory-swap 3g -e NVIDIA_VISIBLE_DEVICES=void \
    -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu --entrypoint bash "$image" -ceu '
      cd "$(mktemp -d)"
      tar -xf -
      python3 -Bm unittest discover -s scripts -p test_image_profile.py
      bash /opt/dsv41/tools/with_cuda_link_stub.sh python3 -B scripts/check_image_registration.py
    '

"${engine[@]}" tag "$image" "$repo:$version"
"${engine[@]}" tag "$image" "$repo:latest"
printf 'Verified %s and %s\n' "$repo:$version" "$repo:latest"
if [[ $build_only == 1 ]]; then exit 0; fi

for tag in "$version" latest; do
  "${engine[@]}" push "$repo:$tag" | tee "$work/push-$tag.log"
  digest=$(sed -nE 's/.*digest: (sha256:[0-9a-f]{64}) .*/\1/p' "$work/push-$tag.log" | tail -1)
  [[ -n $digest ]] || { echo "Missing registry digest for $tag" >&2; exit 1; }
  if [[ $tag == "$version" ]]; then version_digest=$digest; fi
  [[ $digest == "$version_digest" ]] || { echo "Registry digests differ" >&2; exit 1; }
done
printf 'Published %s@%s\n' "$repo" "$version_digest"
