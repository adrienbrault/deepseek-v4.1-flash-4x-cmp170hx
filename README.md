# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2026-12-20](docs/img/recipe-card-5ea9d956.png)

<!-- sonde-llm:card:end -->

Serving configuration, image sources, launch settings and benchmarks for DeepSeek-V4.1-Flash-1214 on four NVIDIA CMP 170HX cards.

**Goal.** Run up to sixteen concurrent coding agents on four CMP 170HX cards and 64 GB of host RAM, balancing quality, speed, and concurrency.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (238.3 GiB VRAM with model buffers + 203 GB Engram tables on NVMe)
    - Official MXFP4 routed experts on 10 high-sensitivity layers (`10-split`: front cascade `L00–L03` plus core sensitivity peaks `L09`, `L24–L26`, `L28–L29`)
    - [FITQ 1.0 SyAv 3.0 bpw (t3, rot_in=1024)](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) routed experts on the remaining 30 layers (`L04–L08`, `L10–L23`, `L27`, `L30–L39`)
    - Official attention, shared experts, head and Engram tables
  - Paired with the checkpoint's own DSpark drafter
- **Engine** ([Dockerfile](Dockerfile) · [Patch series](docs/PATCHES.md))
  - [vllm/vllm-openai:v0.34.0](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.34.0) (TP4) with our patch series, published as a pinned GHCR image:
    - Custom SM80 register-direct MXFP4 decode (`mxfp4_decode_v2` r3, `SMEM=0`, zero spills) and zero-spill FITQ 1.0 SyAv r2 (`Codebook=5`, paired `K=128` prefill on `I=512/640`) fused MoE kernels on a balanced asymmetric capmap with fused 0-ULP `rot1024+H128+INT8` shared prep, `det_align_v2`, capmap split-list Marlin prefill with standalone CUDA `split_align`, SM80 `BK=32 ns=3 exp2` sparse prefill v2, exact-FP32 MXFP8 prefill dequant, one-pass CUDA SM80 K-gather, and deterministic Split-K Ozaki-3 `hc_prenorm_gemm`
    - PCIe Gen3 true-ring all-reduce with asymmetric `4:drafter` ring-DMA pacing, INT8 prefill Copy-Engine DMA (`M>=1024` pre-RS barrier), prefill `VocabParallelEmbedding` token-ID deduplication, 1-AllGather static-buffer Engram WKV, packed layer-20 AllGather (`5.9–7.5×` smaller), and GPU rank voting
    - Full and piecewise mixed CUDA graphs with `c1–c16` wide FULL decode graphs up to `786,432` tokens, uniform-decode metadata prep CUDA graphs (`DSV41_PREP_GRAPH=1`), `M=48 ksplit_nobarrier` dense MXFP8, zero-sync fused Triton greedy direct (`DSV41_TARGET_ARGMAX_DIRECT=1`) and 2-stage BF16-radix exact top-p (`DSV41_TARGET_SAMPLED_RADIX=1`), static-scratch multi-CTA `topk_u64` + 4-way BSI L20 indexer, producer-side SM80 KV NaN scrub, policy-capped DSpark drafting, fair prefill, and scheduler repetition detection (`2,32,16`)
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers, NVMe-backed Engram inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **786,432** tokens per request (`768K`, input plus requested output)
  - **16** concurrent slots (`c1–c16` wide FULL decode graphs across the full `768K` window)
  - **4,837,270** FP8 MLA KV tokens on the GPUs (`6.15×` 768K window; `9.23×` 512K) plus **4,709,376** in an 8 GiB host-RAM L2 tier and **~43.5M** in a 74 GiB persistent NVMe L3 tier
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, verification width from step costs measured on the box)
  - Prefix caching with the host-RAM and NVMe KV tiers, fair prefill
  - Vision inputs (CPU-offloaded on demand via `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`), reasoning and tool calls; optional per-request `-ablit` rank-1 LoRA ([Quick start](#optional--ablit-lora))

## Numbers

Measured on 2026-12-20 UTC at a `225 W` cap per card (`T=0`, thinking off) on `deepseek-v4.1-flash-1214` (Wave 5f `sha256:daa40464`, optional rank-1 `-ablit` LoRA mounted alongside unmodified base). [Qualify receipt][qualify-json] · [Gate report][gate-txt] · [768K check][ctx768k] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode, where speculative acceptance is lowest) and a **ceiling** (66K cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 769K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full table (2026-12-20 UTC)</summary>

**Fresh prompts (floor cells):** ~2,097-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one 393K cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~65.8K cached code prompts per stream, 2,048 forced output tokens. [Qualify receipt][qualify-json]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 194.0 | 209.9 | 187.8 | 0.6 / 0.7 |
| Fresh prompts | 4 | 40 | 108.8 | 442.0 | 397.7 | 0.7 / 1.9 |
| Fresh prompts | 8 | 40 | 74.0 | 579.1 | 511.5 | 0.7 / 2.9 |
| Fresh prompts | 16 | 40 | 47.4 | 739.4 | 648.0 | 0.8 / 6.4 |
| Fresh + 1 long stream (`393K`) | 16 | 42 | 45.0 | 689.4 | 604.8 | 1.0 / 5.3 |
| Cached code (`66K`) | 1 | 1 | 314.8 | 314.8 | 288.8 | 0.6 / 0.6 |
| Cached code (`66K`) | 16 | 16 | 77.4 | 1,250.1 | 1,123.5 | 2.1 / 3.6 |

Per-stream p50 is the median rate from a request's first to last output frame. Aggregate decode sums the rates of the streams decoding together and is never a per-stream rate multiplied by concurrency. Burst is every generated token over the cell's wall time, prefill and queueing included.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-20 UTC)</summary>

One prompt grown in doubling steps from 4K to 769K tokens, each a prefix of the next, so each step prefills only the appended tokens; each step then decodes 256 tokens at one stream. [Qualify receipt][qualify-json]

| Prompt | TTFT (s) | Appended tok/s | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| 4K | 0.7 | 5,696.2 | 169.6 |
| 8K | 0.8 | 5,012.1 | 153.6 |
| 16K | 1.5 | 5,488.7 | 165.9 |
| 32K | 2.7 | 6,201.3 | 160.4 |
| 64K | 5.3 | 6,187.3 | 177.3 |
| 128K | 9.9 | 6,639.4 | 160.7 |
| 256K | 19.6 | 6,678.2 | 163.3 |
| 512K | 42.9 | 6,104.8 | 156.7 |
| 769K | 51.1 | 4,800.4 | 131.7 |

Appended prefill holds **5,012–6,678 tok/s** from 4K to 512K (**6,678 tok/s** at 256K, `19.6 s` TTFT; **6,105 tok/s** at 512K, `42.9 s`) and **4,800 tok/s** at 769K (`51.1 s`), while single-stream decode holds **177.3 tok/s** at 64K, **156.7 tok/s** at 512K, and **131.7 tok/s** at 769K ([Qualify receipt][qualify-json]).

</details>

### Quality and downstream evals

End-to-end live-server **`sonde-llm kl`** against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (1,648 positions across `code`, `math`, `prose`, `structured`, top-20, measuring the actual served vLLM stack including `a4nx` + fused SM80 kernels + `fp8_ds_mla` KV cache; [KL report][kl-json]), alongside weight-only `fitq eval` (52,259 tokens, 6 domains, BF16 KV; [HF quant card](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)):

| Checkpoint | Harness / KV | Forward KL | Top-1 | Code KL / Top-1 | GPU KV pool |
| --- | --- | ---: | ---: | ---: | ---: |
| **Served (`10-split` + Wave 5f)** | **Live vLLM `sonde-llm kl` (FP8 KV)** | **0.0238** | **94.90%** | **0.0132 / 98.19%** | **4.84M** |
| Wave 3d (`10-split`, prior release) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0226 | 94.78% | 0.0105 / 98.00% | 4.83M |
| Optional `-ablit` (`NEAR-AI r=1 wo_b`) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0287 | 94.36% | 0.0131 / 97.28% | 4.84M |
| 1214 `10-split` + Wave 1 (earlier 1214) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0239 | 94.96% | 0.0151 / 97.28% | 4.66M |
| 1214 `17 MXFP4 + 23 FITQ` (earlier 1214 mix) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0226 | 94.72% | 0.0118 / 96.73% | 3.17M |
| 1017 `17 MXFP4 + 23 FITQ` (prior checkpoint) | Live vLLM 102.4K (FP8 KV) | 0.0321 | 93.30% | — | 3.47M |
| 1017 `24 MXFP4 + 16 A4NX` (earlier release) | Live vLLM 102.4K (FP8 KV) | 0.0299 | 93.67% | — | 2.53M |
| *Weight-only ref:* `10-split` (`10 MXFP4 + 30 FITQ`) | `fitq eval` 52.3K A8 (BF16 KV) | `0.0097` | `97.05%` | `0.0026 / 98.95%` | 4.83M |
| *Weight-only ref:* all-40L `t3` standalone | `fitq eval` 52.3K A8 (BF16 KV) | `0.0134` | `96.57%` | `0.0037 / 98.80%` | — |

- **Why `10-split` (`L00–03, L09, L24–26, L28–29`):** live-vLLM `sonde-llm kl` stays within measurement noise of `17 MXFP4` (`0.0238` vs `0.0226`, `98.19%` code Top-1, and **0 / 31,237** high-confidence flips in weight-only `fitq eval`), while expanding GPU KV by **+52.8%** (`3.17M → 4.84M`) and lifting `floor@c16` to **739.4**, `floor-long@c16` (`393K`) to **689.4**, and `ceiling@c16` to **1,250.1 tok/s**.

- **Terminal-Bench 4.1** (2026-12-16 UTC, served `1214` `10-split` + Fused SM80 `H_8`, `sha256:d64421d4`; [Summary][tb41])
  - **51.5%** (`34 / 66` full-suite lower bound with 3 GPU tasks skipped; **54.0%** / `34 / 63` on the 63 CPU tasks, `0` errors; **55.7%** / `34 / 61` excluding 2 `AgentTimeoutError`s) vs DeepSeek's `61.1%` 10-repeat official reference (and up from `39.2%` on `1017`)
  - *Failure audit (uncredited in the raw score above):* two failures were strict-grader false negatives (`cumulative-layout-shift` scored `0.0000` CLS and passed 12/12 visual comparisons but failed a `.border-b` DOM class selector; `glycan-ms2-elucidation` passed all 11 chemistry/MS1/MS2/format checks and missed only exact golden-string equality), plus one verifier worker timeout (`formal-crypto`, 18/19 passed) — crediting those would put the non-timeout CPU score at **59.0–60.7%** (`36–37 / 61`)
  - Harbor `0.28.0` + Claude Code CLI (`--effort max`, auto-compaction `400K @ 60%`) directly against the served `fp8_ds_mla` stack; **46 / 63** tasks (`73%`) triggered auto-compaction (`25 / 46` / **54.3%** PASS); 0 failed tasks retried (only 7 container/network infra errors retried)
  - **10h 18m soak telemetry:** **1.226B** prompt tokens (**98.61%** prefix-cache hit rate), **20.90M** generated tokens across **10,645** requests (`0` errors, `0` aborts, `0` repetition loops), **0** KV preemptions, **0** Xids, and **0** volatile ECC errors
- **Terminal-Bench 4.0** (2026-12-04 UTC, 1017 24 MXFP4 + 16 A4NX reference; [Notes][tb4-notes] · [Summary][tb4])
  - **42.4%** (`28 / 66` with 3 GPU tasks skipped; **44.4%** on the 63 CPU tasks) against DeepSeek's official FP8 Claude Code reference of `42.3%`

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-txt] · [768K check][ctx768k])
  - **689.4 tok/s** aggregate across 16 concurrent streams with one at 393K (`739.4 tok/s` short-only); wide FULL decode graphs cover all 16 sessions up to `786,432` tokens (`DSV41_CTX_BUCKET_WIDE_MAX_REQS=16`, `DSV41_CTX_BUCKET_WIDE_LEN=786432`)
  - **355 ms** p99 inter-token gap (`692 ms` max) across 15 decoding streams during a 32,830-token cold prefill (`10.0 s`); the 64 GiB card kept **1,223 MiB** free across 150 samples during the `769K` deep prefill
  - **1.04 s** TTFT for a 65-screenshot multi-turn vision history with on-demand CPU vision offload (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`)
- **Host-RAM KV tier** (2026-12-05 UTC; [Notes][kv-notes] · [Evidence][evidence])
  - **1.51 s** to restore a 300K prefix from host RAM (`299,904` cached tokens, matching the GPU control; `60–78 s` cold)
  - Twelve 250K sessions at c8 hit **100%** prefix cache on turns 2 and 3 (median turn-3 wall **12.6 s** vs `97.6 s` without single-copy offload)
- **Verification gate** ([Gate report][gate-txt])
  - **87 / 87** checks passed on the qualify boot (0 fail, 0 warn, repeatable greedy determinism, publishable): tool calls, reasoning history, vision inputs, 16-agent replay, prefix-cache reuse (0 preemptions), mixed prefill, and host memory (`29.2 GiB` available)
  - **0** Xids and **0** volatile ECC errors during the qualify run and live `768K` serving

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with the CMP mailbox unlock and BAR1 peer access, 64 GB host RAM, and at least 700 GB free on local NVMe. The launcher serves the base model on loopback port 8001 from the pinned GHCR image.

```sh
python3 -m pip install huggingface_hub
scripts/prepare-model.sh /data/deepseek        # official MXFP4 + FITQ 3.0 bpw shards, SHA-256 verified
cp scripts/host.env.example scripts/host.env   # set MODEL_ROOT, OFFICIAL_ROOT, CACHE_ROOT
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:daa40464d530c3f2f69d715c332e06cc9ce04cc01d21b03521f3e1084974ad0d
scripts/serve.sh --check
scripts/serve.sh --run                          # listens on 127.0.0.1:8001
```

### Optional `-ablit` LoRA

The published image includes the `dsv41_ablit_r7` + `dsv41_fly_names` rank-1 `wo_b` LoRA plugins, which run a **public, MIT-licensed** rank-1 refusal-orthogonalization adapter side-by-side with the unmodified base model (`zero` MoE weights touched):

- **Adapter:** [NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1) (`r=1`, `lora_alpha=1`, BF16, `0.83 MB`, `wo_b` `L2–L32`, general KL `0.0252`, IFEval `95.5%` vs `95.7%` base).
- **Enable:** mount the downloaded adapter directory at `/lora/deepseek-v4.1-flash-1214-ablit`, add `dsv41_lora_argmax,dsv41_ablit_r7,dsv41_fly_names` to `VLLM_PLUGINS`, set `DSV41_ABLIT_R7=1` and `DSV41_DENSE_LORA=1`, and pass `-cc.cudagraph_specialize_lora=false --enable-lora --max-lora-rank 1 --max-loras 1 --lora-dtype bfloat16 --lora-target-modules wo_b --lora-modules '{"name":"deepseek-v4.1-flash-1214-ablit","path":"/lora/deepseek-v4.1-flash-1214-ablit","base_model_name":"deepseek-v4.1-flash-1214"}'`.
- **Measured tradeoff (`86/86` strict gate + determinism PASS):** exposes opt-in `deepseek-v4.1-flash-1214-ablit` and `-ablit-fast` alongside unmodified base (`3/3` prompt-injection resistance probes passed), expands GPU KV to **5,014,656** tokens via shared rank-1 graphs, holds `floor@c16` at **698.5** and `ceiling@c16` at **1,174.2 tok/s**, and costs ~`10%` on eager prefill (`wo_b` LoRA wrapper path).

To rebuild the image or change launch settings, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server sets `drop_thinking=false` by default to retain prior reasoning turns in multi-turn agent loops.

## Changes, configs, and patches applied

Every change to the stack and the box, newest first ([Dockerfile](Dockerfile) · [patches](docs/PATCHES.md) · [all switches](docs/CONFIGURATION.md) · [history](docs/HISTORY.md)):

- **Wave 5f SM80 prefill + decode + `768K` full qualify (`sha256:daa40464`, 2026-12-20)** ([Qualify receipt][qualify-json] · [KL report][kl-json] · [Published image](bench/results/2026-12-20-dsv41-1214-wave5f/publish.json))
  - Kernels: producer-side NaN scrub + SM80 `BK=32 ns=3 exp2` sparse prefill v2, exact-FP32 MXFP8 prefill dequant (5 shapes, `qkv_a` excluded), zero-sync BF16-radix exact top-p (`+8.4%` sampled `c=16`), 4-way BSI L20 indexer, 0-spill `K=128` FITQ prefill (`I=512/640`), capmap split-list Marlin prefill + CUDA `_dsv41_split_align.so`, embed token-ID dedup, `M>=1024` INT8 prefill pre-RS barrier, `M=48 ksplit_nobarrier`, `constexpr`/`exp2` sparse decode, static multi-CTA `topk_u64`, and `1 MiB` `per_graph` cap
  - Results (`87/87` PASS, `KL 0.0238` / `98.19%` code Top-1, **4,837,270** GPU KV, `1,223 MiB` min free @769K): `floor@c4` **442.0**, `c16` **739.4**, `ceiling@c16` **1,250.1**, `floor-long@c16` (`393K`) **689.4**, prefill **6,639** at 128K, **6,678** at 256K (`+18.0%`), **6,105** at 512K (`+4.4%`), and **4,800 tok/s** at 769K (`51.1 s`)
- **Wave 3d kernels + `768K` API / `c16` wide graphs (`sha256:c80425e0`, 2026-12-20)** ([Qualify receipt](bench/results/2026-12-20-dsv41-1214-wave3d/qualify.json) · [768K check][ctx768k] · [Published image](bench/results/2026-12-20-dsv41-1214-wave3d/publish.json))
  - Added CUDA SM80 one-pass K-gather, Split-K `SK=10` Ozaki-3 `hc_prenorm_gemm`, 1-AllGather static-buffer Engram WKV, zero-sync Triton greedy direct (`num_reqs >= 1`), and `786,432`-token API/wide-graph ceiling (`87/87` PASS, `KL 0.0226`, `4.83M` KV, `floor@c1` **217.1**, `c8` **587.3**, `c16` **733.2**, `prefill@501k` **5,845**)
- **Wave 2 unified SM80 + `c16` wide graphs (`sha256:97b15ec1`, 2026-12-20)** ([Qualify receipt](bench/results/2026-12-20-dsv41-1214-wave2/qualify.json))
  - Expanded wide FULL decode graphs from `c8` to `c16` (`floor-long@c16` **280.8 → 716.8 tok/s**, `+155%`), fused `rot1024+H128+INT8` shared prep (`-20 MiB/GPU`), enabled INT8 prefill Copy-Engine DMA, balanced the 126-SM capmap, and baked SM80 KV NaN sanitization (`87/87` PASS, `4.84M` KV, `KL 0.0240`, `prefill@501k` `4,954 tok/s`)
- **Wave 1 SM80 + vision offload + optional `-ablit` (`sha256:96818c02`, 2026-12-17)** ([Qualify receipt](bench/results/2026-12-17-dsv41-1214-wave1/qualify.json))
  - Added Apache-2.0 SM80 kernels from [HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80) (`det_align_v2`, `moe_prefill` split-list, on-demand CPU vision offload, post-KV expandable segments) and optional `-ablit` rank-1 LoRA (`85/85` PASS, `floor@c16` **701.8**, `ceiling@c16` **1,177.5**, `4.66M` KV)
- **1214 `10-split` + fused SM80 `H_8` (`sha256:d64421d4`, 2026-12-15)** ([Fused receipt](bench/results/2026-12-15-dsv41-1214-10split-fused/qualify.json) · [10-split receipt](bench/results/2026-12-15-dsv41-1214-10split/qualify.json))
  - Moved served daily to `DeepSeek-V4.1-Flash-1214` (`10 MXFP4 + 30 FITQ 3.0`, weights `251.8 → 238.3 GiB`, GPU KV `3.17M → 4.59M`) and replaced 4-op `einsum` pre-rotate with coalesced SM80 `librot1024_h8.so` (`12–15×` faster; `floor@c8` **567.4**, `prefill@64k` **5,239**, `86/86` PASS)
- **Earlier 1017 waves & bring-up (2026-10-19 – 2026-12-13):** `4:drafter` ring-DMA pacing + prep-graph capture + register-direct MXFP4 r3 ([Wave 10b](bench/results/2026-12-13-wave10b/NOTES.md)), zero-spill FITQ r2 + 3-tier NVMe L3 KV ([Wave 9](bench/results/2026-12-12-fitq-wave9/NOTES.md)), dense MXFP8 + packed top-K + block-split indexer ([Dec 11–12](bench/results/2026-12-12-qualify/NOTES.md)), 16 sessions + host-RAM KV tier ([Dec 5][notes-1205]), and initial 4× CMP 170HX bring-up — full details in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results).

## Progression across served configurations

![DeepSeek serving history from November 16 to December 20, with decode at 1, 4, 8 and 16 streams, time to first token, prefill, GPU KV capacity and KL](docs/img/release-history.svg)

Hollow dashed points are legacy cached-code summaries (64K+8K, mean per-stream decode, cold prefill). Two gaps are estimated and flagged in their JSON descriptions: `r18b` c8 TTFT p99 (`~24.3 s`) and `Front-tail` cold 64K prefill (`~5,490 tok/s`); `r7f` cold 8K prefill (`3,680 tok/s`) and KV pool (`1.59M`) come from identical `r7e` kernels. Solid points (Dec 7–20) are fresh-prompt qualification receipts. [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json)

The quick start pulls the qualified December 20 Wave 5f image by digest. [December 20 receipt][qualify-json] · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-wave5f**<br>`26-12-20` | 209.9 (194.0) | 442.0 (108.8) | 579.1 (74.0) | 739.4 (47.4) | 0.59<br>0.79 | 5.89k | 4.84M | `8f932b73` | 1214 10-split Wave 5f + ctx768k (SM80 sparse prefill v2, exact-FP32 MXFP8 prefill dequant, zero-sync BF16-radix sampled top-p, 0-spill FITQ k128, CUDA split-list Marlin prefill, embed dedup, M48 ksplit_nobarrier, static multi-CTA topk_u64, 4.84M GPU KV) |
| *Workload changed between the rows above and below (floor\_long.context\_tokens, prefill.depths): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave3d**<br>`26-12-20` | 217.1 (224.6) | 432.4 (111.5) | 587.3 (73.6) | 733.2 (47.8) | 0.56<br>0.87 | 5.65k | 4.83M | `9efddaa8` | 1214 10-split Wave 3d + ctx768k (one-pass CUDA K-gather, Split-K Ozaki-3 hc_prenorm_gemm, 1-AG static-buf Engram WKV, zero-sync Triton greedy direct, 768K c16 wide graphs) |
| **1214-wave2**<br>`26-12-20` | 197.1 (195.5) | 431.5 (110.2) | 572.1 (72.3) | 734.0 (44.8) | 0.58<br>0.79 | 5.31k | 4.84M | `9c407328` | 1214 10-split Wave 2 (c16 wide FULL graphs, fitq-shared-prep, INT8 prefill DMA, indexer_tp_shard_min_rows=1024, balanced 126-SM capmap, KV NaN guard) |
| **1214-wave1**<br>`26-12-17` | 214.3 (227.6) | 431.0 (106.9) | 526.7 (68.1) | 701.8 (43.0) | 0.59<br>0.67 | 4.40k | — | `3de15414` | 1214 10-split + fused H8 + Deepinfer-SM80 (det_align_v2, moe_prefill_split, vision offload, expandable_after_kv) |
| **d64421d48b7a**<br>`26-12-15` | 211.4 (210.6) | 430.1 (107.8) | 567.4 (71.0) | 660.3 (42.2) | 0.57<br>0.91 | 4.57k | 4.53M | `0211480e` | — |

<details>
<summary>Earlier releases (2)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **8302d53c02f9**<br>`26-12-15` | 213.4 (225.2) | 421.0 (108.2) | 539.4 (70.0) | 692.6 (43.6) | 0.74<br>0.95 | 4.47k | 4.59M | `7b372b5c` | — |
| **thin-4dd8318ce0e3**<br>`26-12-15` | 206.7 (226.2) | 401.9 (102.9) | 527.2 (67.2) | 634.0 (40.6) | 0.71<br>1.03 | 4.37k | 3.17M | `d6abfeb7` | — |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

<details>
<summary>Earlier milestones (Spec-Bench and cached 64K + 8K code, 2026-10-19 to 2026-12-05)</summary>

| Release | Spec-Bench (tok/s)<br>c4<br>c8 | Code 64K + 8K<br>c8 | KV pool | Description |
| --- | ---: | ---: | ---: | --- |
| **Sixteen sessions**<br>`26-12-05` | 352.8<br>488.4³ | 772.8³ | 2.24M | 16 decode slots, verification step costs measured on the box, fused mHC and bounded indexer up to 48 rows; 48-row steps **−7.3%** |
| **Host-RAM KV tier**<br>`26-12-05` | 327.4<br>429.2² | 744.6² | 2.69M | 8 GiB native KV offload with one copy per block (+4.71M host-RAM tokens), wide FULL graphs for one to eight sessions; 300K prefix restored in **1.5 s** |
| **Public GHCR image**<br>`26-12-02` | 355.1<br>484.7 | 730.8 | 2.90M | Optional LoRA disabled, GPUs in PCI order; 276.7 tok/s at 300K |
| **Long-context decode graphs**<br>`26-12-02` | 339.9<br>441.5 | 708.5¹ | 2.98M | Eight FULL graphs for small decode batches above 262K; 300K decode **27 → 273 tok/s** |
| **Solo prefill + 512K API**<br>`26-12-02` | 339.1<br>438.2 | 752.2 | — | Eager solo prefill between mixed graph sizes, tokenizer child and combined 512K API admission; 5.4k cold prefill |
| **24 MXFP4 + 16 A4NX**<br>`26-12-02` | 330.8<br>422.8 | 709.7 | 2.98M | Front-and-tail official MXFP4 (unpadded Marlin), 16 A4NX INT8-TC layers, full + piecewise CUDA graphs; KL **0.0299** |
| **r18g-vote**<br>`26-11-30` | 286.9<br>356.8 | 650.4 | 3.32M | LibertAI 3.5 bpw EXL3, K4 tensor-core kernels, mode-3 GPU rank voting, `tp0` overclock backoff; KL `0.0626 → 0.0374` |
| **r18f**<br>`26-11-28` | 289.9<br>354.1 | — | 8.51M | All four cards at Gen3 x16, strict per-rank NUMA membind, batched ring-gate skip; cold prefill ~4.9k tok/s |
| **r18d + r18e**<br>`26-11-27` | 272.3<br>335.9 | — | 8.51M | Per-SKU sparse tables (108/126 SM), `moe-capmap` (384/512/640), power cap 175 W → 225 W |
| **Fuse unlock + Gen3**<br>`26-11-26` | — | — | — | Fuse unlock (74 → 108/126 SM, 3 × 80 GiB + 1 × 64 GiB) and PCIe Gen3 boot walk; +48 GiB VRAM, +120 SMs |
| **r18b**<br>`26-11-24` | 240.0<br>291.8 | 456.3 | 2.48M | EAQ 2.9 bpw EXL3 rebased onto vLLM 0.34.0, fair prefill, half-share prefill, adaptive c8 verify cap (Gen2 x16, 175 W); +12.9% long-context code |
| **r7f**<br>`26-11-16` | 244.1<br>291.4 | 404.3 | 2.48M | `Fixed640` MoE, bounded indexer, rows-family kernels, eager prefill MoE, 52 GiB container cap; first full headline |
| **r6**<br>`26-11-10` | — | — | — | PCIe x4 → x16 AC-coupling capacitor rework on all four cards (Gen2 x16); fused dispatch and row stats |
| **Host CPU and RAM**<br>`26-11-02` | — | — | — | EPYC 7401P → 7371 and 64 GB DDR4-2667 across all 8 channels |
| **BAR1 P2P + true-ring**<br>`26-10-28` | — | — | — | Custom BAR1 P2P driver (`SYS` P2P/IPC across all 6 pairs) and PCIe true-ring all-reduce |
| **Initial bring-up**<br>`26-10-19` | — | — | — | 4 × 64 GiB (74 SM), PCIe Gen2 x4, 175 W, `170tune` overclock, NVMe RAID0 Engram (EAQ 2.9 bpw EXL3, 0.0626 KL) |

¹ Cached Code 64K + 8K at c8 took 37.27 ms per verify step, down from 37.67 ms. The previous profile delivered 752.2 tok/s on its first control and 722.0 tok/s on the repeat. [December 2 workload and repeated control](bench/results/2026-12-02-long-decode/NOTES.md#repeated-short-workload-control).

² Measured with the optional rank-1 LoRA mounted (base model name requests). A same-day boot without the tier ran 335.5 / 428.2 and 749.0. [December 5 notes][kv-notes].

³ Published image `sha256:b3b6d521…` with the public launcher and no adapter. Two runs of the daily with the adapter on the same afternoon ran 351.3–353.3 / 458.1–465.6 and 751.0–759.0. [Notes][notes-1205].

</details>

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Four NVIDIA CMP 170HX (GA100), memory-unlocked with <code>cmpunlocker</code> (CMP mailbox unlock) to <code>3 × 80 GiB</code> + <code>1 × 64 GiB</code> HBM2e (<code>304 GiB</code>) and 108/126 SMs, NVIDIA driver 615.71.09</li><li>PCIe Gen3 x16 per card, <strong>PCIe P2P enabled</strong> through the BAR1 P2P driver on all six GPU pairs, no NVLink</li><li><code>225 W</code> cap per card and <code>170tune</code> boot profile (per-card clocks below)</li></ul> |
| Host and memory | <ul><li>AMD EPYC 7371 (16 cores, SMT off, 4 NUMA dies, one TP worker per die), 64 GB DDR4-2667 (8 × 8 GB RDIMM)</li><li>Two Samsung 970 EVO Plus 2 TB NVMe drives in RAID0 for model shards and the 203 GB Engram tables (<code>6.5 GB/s</code> sequential read)</li><li><code>performance</code> governor, C2 off, <code>mitigations=off</code>, <code>iomem=relaxed</code> for 170tune, Above 4G Decoding with 64 GiB BAR1 per card (<a href="docs/CONFIGURATION.md#host-and-os-tuning">full tuning</a>)</li></ul> |

### Per-GPU specs, clocks and TP4 allocation

The public launcher uses PCI bus order and binds each worker to its local EPYC NUMA node. On this host the 64 GiB card is tp0 and the 126 SM card is tp2. Stock CMP 170HX clocks are 1728 MHz HBM2e (NDIV 64), REFRESH 6, and 0 MHz SM offset (250 W stock cap).

| TP Rank | SMs | VRAM | HBM2e Bandwidth (170tune) | Power Cap | PCIe Link | MoE TP4 Width |
| --- | ---: | ---: | --- | ---: | --- | --- |
| **tp0** | **108**<br>+150&nbsp;MHz | **64&nbsp;GiB** | **1,865&nbsp;GB/s**<br>+162&nbsp;MHz (NDIV 70, REFRESH 24) | 225&nbsp;W | Gen3&nbsp;x16 | 384 / 512 cols |
| **tp1** | **108**<br>+150&nbsp;MHz | **80&nbsp;GiB** | **2,237&nbsp;GB/s**<br>+162&nbsp;MHz (NDIV 70, REFRESH 24) | 225&nbsp;W | Gen3&nbsp;x16 | 640 / 512 cols |
| **tp2** | **126**<br>+105&nbsp;MHz | **80&nbsp;GiB** | **~2,170&nbsp;GB/s**<br>+108&nbsp;MHz (NDIV 68, REFRESH 6) | 225&nbsp;W | Gen3&nbsp;x16 | 640 / 512 cols |
| **tp3** | **108**<br>+105&nbsp;MHz | **80&nbsp;GiB** | **~2,170&nbsp;GB/s**<br>+108&nbsp;MHz (NDIV 68, REFRESH 6) | 225&nbsp;W | Gen3&nbsp;x16 | 640 / 512 cols |

Cards tp2 and tp3 run at NDIV 68, REFRESH 6 and +105 MHz SM offset for stability. The 64 GiB card has factory-disabled FBPAs. Across layers, the capmap assigns it 384 or 512 expert columns and assigns each 80 GiB card 512 or 640. The December 7 qualify boot with the adapter reported 4.63 GiB of KV budget per rank, and model loading took 53.08 GiB on the 64 GiB card and 68.45–68.56 GiB on the 80 GiB cards. [Boot audit][boot-audit]

## Method, caveats and repository map

- **Method** ([Notes][notes] · [Benchmark archive](bench/results))
  - `## Numbers` comes from one 2026-12-20 UTC qualify run of sonde-llm 0.1.0 on the served Wave 5f image (`sha256:daa40464`). The same receipt fed the image's promotion and this README's numbers, charts, card and progression row.
- **Public launcher**
  - The base-only launcher passed its input and command checks on the target hardware. The December 10 qualification used the serving stack’s launcher with the adapter mounted ([Reproducing](docs/REPRODUCING.md)).
- **Prefill ramp and fresh prompts**
  - From 8K on, each step of the prefill ramp appends to the cached prefix of the step before; its rate is appended tokens over time to first token. Fresh-prompt cells use a new prefix per request.
- **Run-to-run variation**
  - Temperature-zero decode does not repeat run to run on this stack, so acceptance length and the aggregate rates move between runs; a same-boot A/A left c4 and c8 step time unresolved to `±2.1–2.6%` after nine pairs.
- **Repository map**
  - **Config and launch:** [Serving config](config/served.json) · [Launcher](scripts/serve.sh) · [Model config](config/front-tail-model/quantization_config.json) · [Switches](docs/CONFIGURATION.md)
  - **Image and benchmarks:** [Image lineage](docker/r18g/chain.json) · [Front-and-tail overlays](docker/front-tail) · [Build guide](docs/REPRODUCING.md) · [Benchmark archive](bench/results) · [History](docs/HISTORY.md) · [Third-party licences](THIRD_PARTY.md)

Original recipe work uses the [MIT licence](LICENSE). Third-party code and model assets carry their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) (including `vllm-exl3` under AGPL-3.0-only and A4NX kernels under Apache-2.0).

[notes]: bench/results/2026-12-15-dsv41-1214/NOTES.md
[qualify-json]: bench/results/2026-12-20-dsv41-1214-wave5f/qualify.json
[qualify-txt]: bench/results/2026-12-13-wave10b/qualify.txt
[gate-txt]: bench/results/2026-12-20-dsv41-1214-wave5f/gate.json
[kl-json]: bench/results/2026-12-20-dsv41-1214-wave5f/kl.json
[ctx768k]: bench/results/2026-12-20-dsv41-1214-wave3d/ctx768k-results.json
[boot-audit]: bench/results/2026-12-15-dsv41-1214-10split-fused/boot-audit.json
[notes-1205]: bench/results/2026-12-05-sixteen-sessions/NOTES.md
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[ft-notes]: bench/results/2026-12-02-front-tail/NOTES.md
[quality]: bench/results/2026-12-02-front-tail/quality.json
[tb41]: bench/results/2026-12-16-terminal-bench-4-1/summary.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
[tb4-notes]: bench/results/2026-12-04-terminal-bench-4/NOTES.md
