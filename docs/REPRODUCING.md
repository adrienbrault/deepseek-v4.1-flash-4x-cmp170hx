# Serve the 1214 FITQ 2.0 `3.25 bpw` Option A F6 model

## Host prerequisites

- Use Linux x86-64, Docker with the NVIDIA Container Toolkit, and four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`). Published measurements used the mixed-capacity host (`304 GiB` total HBM2e).
- Enable the CMP mailbox unlock and BAR1 peer access. Verify read/write P2P across all six GPU pairs with `nvidia-smi topo -p2p r` and `nvidia-smi topo -p2p w` (required for the true-ring all-reduce and BAR1 P2P IPC AllGather). The reference host runs four Gen3 ×16 links, tested per-card `170tune` settings, and a `225 W` power limit per card. [Hardware details](../README.md#hardware) · [cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) · [170tune](https://github.com/cachenetics/170tune).
- Use local NVMe for model storage and Engram reads. Allow at least `760 GB` free on one filesystem for downloads and assembled weights (excluding the standalone `int8row` Engram shards `model-00064*`/`model-00065*` from the FITQ2 repo; the two official MXFP8 Engram shards account for `203 GB`), plus space for the Docker image and optional `74 GiB` NVMe L3 KV tier. Install Python 3.10+ and `huggingface_hub`.

## 1. Pull the qualified FITQ 2.0 F6 image

The published Linux amd64 GHCR image contains the complete FITQ 2.0 Option A F6 runtime (`M=4096` stack with Prefill MoE-TETRIS 16-bin SMEM tile packing, `MHC_F5_CTAS=40`, `DraftBridge v2`, post-`</think>` dynamic 1-step loop-breaker, 1:1 fair prefill, RAM-pinned L1 Engram scales, Zero-SM CE-DMA all-gather, and `5,254,572` GPU KV):

```sh
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:707efb1118b2905358259577081bedee1abf70b562439d0e03a343e83e2c40e8
```

## 2. Download the 1214 FITQ 2.0 model inputs

The current served checkpoint combines two MIT-licensed Hugging Face repositories:

1. **Official `1214` checkpoint:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) — supplies non-routed weights (attention, shared experts, lm_head, DSpark drafter) and the two `203 GB` official MXFP8 Engram shards.
2. **FITQ 2.0 `3.25 bpw` Healed routed experts:** [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) — supplies FITQ 2.0 `3.25 bpw` healed (`rot_in=1024`) routed experts for all 40 layers (`L00–L39`).
3. **Optional `-ablit` rank-1 LoRA:** [NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1/tree/9947707210a139c610e923229c65fadac5a1698f) (`0.83 MB`, MIT) if you want the per-request `deepseek-v4.1-flash-1214-ablit` and `-ablit-fast` aliases alongside the unmodified base model.

[Checkpoint revisions and licences](../THIRD_PARTY.md) · [Exported G1 launch plan](../config/served.json).

## 3. Configure and launch

[config/served.json](../config/served.json) exports the complete FITQ 2.0 G1 environment (`295` env vars), container options (`52 GiB` memory cap, `12 GiB` `/dev/shm` for the `8 GiB` host-RAM KV tier, host networking, `CAP_SYS_NICE`, unlimited memlock), and vLLM CLI flags (`786,432`-token API budget via `DSV41_API_MAX_TOKENS=786432`, `16` concurrent slots, `--max-num-batched-tokens 4096`, `fp8_ds_mla` KV cache).

- Mount the assembled all-40L FITQ 2.0 view at `/model-view`, the official `1214` directory (containing the Engram shards) at `/official`, and (optionally) the `NEAR-AI` adapter at `/lora/deepseek-v4.1-flash-1214-ablit`.
- Bind each TP worker to its local NUMA node (`--numa-bind-nodes ...`), pin `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and set `VLLM_EXL3_MOE_TP_SMALL_CARD` to the `nvidia-smi` serial of your `64 GiB` card (or unset it and set `VLLM_MXFP4_MOE_CAPMAP=0` on four equal `80 GiB` cards).
- Check health on loopback after boot with `curl -fsS http://127.0.0.1:8001/health` and `curl -fsS http://127.0.0.1:8001/v1/models`.

## Scope of the checked-in `Dockerfile` and legacy `1017` helper scripts

Be explicit about what the checked-in build/assembly scripts target today:

- **`Dockerfile` and `scripts/publish-image.sh`** reproduce the **December 2–11 `vLLM 0.34.0` + SM80 base image** (`1017` A4NX + bounded 48-row indexer + serving profile). Subsequent Wave 1–16, FITQ 2.0 Option A Waves 6–10, CG1, AB1, F3, and G1 layers were baked as thin release images directly onto that qualified base and published to GHCR by digest (`sha256:0c54aad7…`).
- **`scripts/prepare-model.sh` (`assemble_front_tail.py`) and `scripts/serve.py` (`config/front-tail-model/shards.json`)** still target the earlier December 2 `1017` `24 MXFP4 + 16 A4NX` shard inventory; for the current `1214` FITQ 2.0 Option A G1 stack, pull the digest-pinned GHCR image above and use the settings exported in [config/served.json](../config/served.json).

For the historical December 2–11 source-build instructions:

```sh
docker build --platform linux/amd64 --build-arg MAX_JOBS=2 -t deepseek-cmp170hx:local .
```

`PROFILE_BASE` can still be passed to `docker build` to rebuild only the final profile stage on CPU against a published digest. [Dockerfile](../Dockerfile) · [Patch series](../docs/PATCHES.md).
