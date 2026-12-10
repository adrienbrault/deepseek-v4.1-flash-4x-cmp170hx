# Serve the December 2 front+tail model

## Host prerequisites

- Use Linux x86-64, Docker with the NVIDIA Container Toolkit, and four memory-unlocked CMP 170HX cards. The launcher supports three 80 GiB cards plus one 64 GiB card, or four 80 GiB cards. The published measurements used the mixed-capacity host.
- Enable the CMP mailbox unlock and BAR1 peer access. Check all six GPU pairs for read/write P2P with `nvidia-smi topo -p2p r` and `nvidia-smi topo -p2p w`. The reference host used four Gen3 ×16 links, its tested per-card 170tune settings, and a 225 W power limit per card. [Hardware details](../README.md#hardware) · [cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) · [170tune](https://github.com/cachenetics/170tune).
- Use local NVMe for model storage. Allow at least 700 GB of free space on one filesystem for the selected downloads and assembled view, plus space for the Docker image. The two official Engram shards account for 203 GB. Install Python 3.10+ and `huggingface_hub` in your Python environment.

## 1. Prepare the model

From the repository root, choose a storage directory on your model drive. The script downloads into its `official` and `a4nx` subdirectories, reuses completed downloads there and refuses to overwrite an existing `front-tail` view. It verifies SHA-256 for all 88 output shards, both original Engram shards and the tokenizer before publishing the view.

```sh
python3 -m pip install huggingface_hub
scripts/prepare-model.sh /data/deepseek
```

The two inputs are the pinned official DeepSeek checkpoint and Matt Belli’s A4NX pack. Sixteen official shard files mix discarded expert weights with required tensors. The script fetches only the headers and retained byte ranges from those files. It downloads the other 32 official files and exactly 16 A4NX expert shards. The model metadata comes from this checkout. All 72 reconstructed headers and their tensor mappings were checked against the served view. The 16 packed shard hashes were checked against the pinned model repository. Keep the two original Engram shards and the official index available to the running server. [Model configuration and shard hashes](../config/front-tail-model) · [Checkpoint revisions and licences](../THIRD_PARTY.md).

## 2. Set host paths

```sh
cp scripts/host.env.example scripts/host.env
```

Set `MODEL_ROOT` to the assembled `front-tail` directory, `OFFICIAL_ROOT` to its sibling `official` directory, and `CACHE_ROOT` to a writable directory. Leave `SERVE_IMAGE` blank to use the published Linux amd64 image. Docker pulls it on first launch. To download it ahead of time, run `docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:036040aa46f6fbb1e69b9ff11244e80ddb629c3854412f0a60e551e42b0ed4eb`.

The default exposes the base model. Set `ADAPTER_ROOT` only if you have the rank-one `wo_b` adapter and want the four published aliases. The optional adapter is external to this distribution. The default `HOST_RAM_CAP_GIB=52` bounds memory and swap for NVMe-backed Engram. Set it to `0` for an unbounded container on a larger host. Engram still reads from the official files, with host memory available for the page cache. The 8 GiB host-RAM KV tier lives in the container's 12 GiB `/dev/shm` and counts against that cap, so a fresh container holds about 15 GB of anonymous memory plus 9.3 GB of shared memory before page cache.

## 3. Check and start serving

```sh
scripts/serve.sh --check
scripts/serve.sh --run
```

The launcher orders GPUs by PCI bus, selects the 64 GiB card’s serial when present, and binds workers to the corresponding NUMA nodes on multi-node hosts. Four equal cards use normal rotated A4NX sharding and stock Marlin. A single NUMA node needs no binding flag. The server runs in the foreground on loopback port 8001 by default. From another terminal, use `curl -fsS http://127.0.0.1:8001/health` and `curl -fsS http://127.0.0.1:8001/v1/models`. Each request can use 524,288 tokens across prompt and output. Use `scripts/serve.sh --print` to inspect the measured reference profile on any machine.

The container runs as root with host networking, `CAP_SYS_NICE` and an unlimited memlock limit, and the API binds to `127.0.0.1`. The launch settings assume a single-tenant host.

The December 10 release passed the base-only launcher’s input and command checks on the four-card host. Its qualification used the serving stack’s launcher with the adapter mounted. The December 5 image passed a GPU screen using this base-only launch on three 80 GiB cards and one 64 GiB card. With an empty runtime cache and existing assembled weights it served its first requests after about eight minutes. It reached 352.8 / 488.4 wall tok/s at Spec-Bench c4/c8, 772.8 aggregate decode tok/s on cached code at c8, 5,524 input tok/s on a cold 64K prompt, and 274.3 server decode tok/s at 300K. The KV pool held 2,235,359 tokens at `--gpu-memory-utilization 0.965`. All four short greedy outputs matched the daily, and the 64-token output at 300K matched the frozen reference. The rebuilt bounded indexer runtime modules are byte-identical to the daily's. [Full measurement and validation scope](../bench/results/2026-12-05-sixteen-sessions/NOTES.md).

The image build's Linux CPU checks verified all 34 installed file digests, eight base and nine adapter plugin registrations, and the three SM80 A4NX widths. The December 2 comparison of stock vLLM libraries and SM80 instruction bytes with the daily covers the previous image; the rebuilt bounded indexer extension in this image comes from its own compilation of the same patched sources and flags.

## Optional source build

The root Dockerfile builds the SM80 native libraries from the digest-pinned public vLLM 0.34.0 image. Build from the repository root, then set `SERVE_IMAGE=deepseek-cmp170hx:local` in `scripts/host.env`. [Dockerfile](../Dockerfile).

```sh
docker build --platform linux/amd64 --build-arg MAX_JOBS=2 -t deepseek-cmp170hx:local .
```

A change confined to the serving profile (the overlay files and configuration that `config/served.json` mounts from the recipe) needs only the last stage. `PROFILE_BASE` names a published image of this recipe by digest. The build then installs the profile on that image on a CPU and skips the native builds. `scripts/publish-image.sh` passes `PROFILE_BASE` through from the environment.

```sh
docker build --platform linux/amd64 --build-arg PROFILE_BASE=ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:b3b6d52126f0801d6a526dab8450d8f86025dba1a846c4bd96a1d49cb50a8b76 -t deepseek-cmp170hx:local .
```

## Publish an image

Run `scripts/publish-image.sh --build-only` to build the committed root Dockerfile for Linux amd64, verify the installed profile and both plugin configurations with GPUs hidden, and create the local date-and-revision and `latest` tags. Run `scripts/publish-image.sh` to also publish both tags to GHCR and print their common registry digest. Use `DOCKER_HOST=ssh://user@builder` to build on a remote Docker daemon. Authenticate to GHCR on the client machine. The SSH build uses an anonymous registry configuration, and the push uses the client’s Docker credential store.
