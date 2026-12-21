# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2026-12-21](docs/img/recipe-card-fb141968.png)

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
    - Custom SM80 register-direct MXFP4 decode (`mxfp4_decode_v2` r4, `PAIRED_GU KS=1` + `TW=1` W2, zero spills), zero-spill FITQ 1.0 SyAv r2 (`Codebook=5`, paired `K=128` prefill on `I=512/640`) on a zero-KV-loss straggler-aware capmap, SM-aware split-list Marlin prefill (`skip-384` on 108-SM) with standalone CUDA `split_align`, bit-exact zero-spill sparse MLA decode v3 (`BH=16 BK=32 w=8 s=2` partial and `M=48` single-pass), hoisted-interior MQA K-reuse, SM80 `BK=32 ns=3 exp2` sparse prefill v2, exact-FP32 MXFP8 prefill dequant, one-pass CUDA SM80 K-gather, and deterministic Split-K Ozaki-3 `hc_prenorm_gemm`
    - PCIe Gen3 true-ring all-reduce with asymmetric `4:drafter` ring-DMA pacing and cut-through Block-16 INT8 compression at `M=20..48` (`M<20` stays BF16), INT8 prefill Copy-Engine DMA (`M>=1024` pre-RS barrier), prefill `VocabParallelEmbedding` token-ID deduplication, parallel `pread_all` Engram `row_store_v2` with decode L14 deferral, 1-AllGather static-buffer Engram WKV with packed FP8 `u8[264]` AllGather, retained compressed KV (`38 -> 4` gathers), packed layer-20 AllGather (`5.9–7.5×` smaller), and GPU rank voting
    - Full and piecewise mixed CUDA graphs with `c1–c16` wide FULL decode graphs up to `786,432` tokens, uniform-decode metadata prep CUDA graphs (`DSV41_PREP_GRAPH=1`), `M=48 ksplit_nobarrier` dense MXFP8, zero-sync fused Triton greedy direct (`DSV41_TARGET_ARGMAX_DIRECT=1`) and 2-stage BF16-radix exact top-p (`DSV41_TARGET_SAMPLED_RADIX=1`), zero-sync SM80 radix prefill top-k, static-scratch multi-CTA `topk_u64`, SM-weighted Layer-20 `candidate_write` TP4 sharding + 4-way BSI L20 indexer, producer-side SM80 KV NaN scrub, policy-capped DSpark drafting, fair prefill, and scheduler repetition detection (`2,32,16`)
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers, NVMe-backed Engram inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **786,432** tokens per request (`768K`, input plus requested output)
  - **16** concurrent slots (`c1–c16` wide FULL decode graphs across the full `768K` window)
  - **4,841,717** FP8 MLA KV tokens on the GPUs (`6.16×` 768K window; `9.23×` 512K) plus **4,709,376** in an 8 GiB host-RAM L2 tier and **~43.5M** in a 74 GiB persistent NVMe L3 tier
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, verification width from step costs measured on the box)
  - Prefix caching with the host-RAM and NVMe KV tiers, fair prefill
  - Vision inputs (CPU-offloaded on demand via `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`), reasoning and tool calls; optional per-request `-ablit` rank-1 LoRA ([Quick start](#optional--ablit-lora))

## Numbers

Measured on 2026-12-21 UTC at a `225 W` cap per card (`T=0`, thinking off) on `deepseek-v4.1-flash-1214` (Wave 8D `sha256:817127f1`, optional rank-1 `-ablit` LoRA mounted alongside unmodified base). [Qualify receipt][qualify-json] · [Gate report][gate-txt] · [768K check][ctx768k] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode, where speculative acceptance is lowest) and a **ceiling** (66K cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 769K tokens" width="49%" />
</p>

<!-- sonde-llm:numbers:start variant=base receipt=bench/results/2026-12-21-dsv41-1214-wave8d/qualify.json -->

Measured 2026-12-21 with sonde-llm 0.1.0 in qualify mode on `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:817127f1402368d9990757a3e72dac9cd2e9b8f76404dd54a03bae6c02654faf`, variant `base`, receipt sha256 `c72f3e55`. Hardware: NVIDIA CMP 170HX (65,536 MiB, 225 W) · 3 × NVIDIA CMP 170HX (81,920 MiB, 225 W) · 4x NVIDIA CMP 170HX (3x 80 GiB + 1x 64 GiB HBM2e), PCIe Gen3 x16, 225 W cap per card · AMD EPYC 7371 (16 cores), 64 GB DDR4-2667, Engram tables on NVMe RAID0 · Daily configuration: optional rank-1 LoRA mounted, requests on the base model name.

| Headline | Value |
| --- | ---: |
| 1 agent · fresh prompts | 222.3 tok/s |
| 1 agent · cached code | 318.1 tok/s |
| 1 agent · first token | 535 ms |
| 1 agent · request time | 5.14 s |
| 16 agents · fresh prompts, summed | 784.6 tok/s |
| 16 agents · fresh prompts, each | 46.9 tok/s |
| 16 agents · first token | 865 ms |
| 16 agents · request time | 22.7 s |
| Cold prefill · 4K | 5,292.1 tok/s |
| Append prefill · 8K | 4,939.7 tok/s |
| Append prefill · 16K | 6,183.6 tok/s |
| Append prefill · 32K | 6,790.6 tok/s |
| Append prefill · 64K | 7,629.2 tok/s |
| Append prefill · 128K | 5,470.6 tok/s |
| Append prefill · 256K | 7,947.6 tok/s |
| Append prefill · 512K | 7,667.3 tok/s |
| Append prefill · 752K | 7,033.1 tok/s |

One-agent rates are per-stream decode p50 at one stream; the summed rate is the decode aggregate of the floor cell with the most streams, and each is its per-stream p50. First token is TTFT p50; request time is TTFT p50 plus median generated tokens over decode p50. These are the numbers of card-data.json, rounded the same way.

<details>
<summary>Every cell</summary>

| Cell | Depth | Requests | Errors | Prompt tokens p50 | Long prompt tokens | Cached tokens p50 | Max tokens | Generated p50 | Early stops | Decode p50 (tok/s) | Decode p10 (tok/s) | Decode aggregate (tok/s) | Burst, end to end (tok/s) | TTFT p50 (s) | TTFT p99 (s) | Request time p50 (s) | Step p50 (ms) | Tokens per step | Prefill (tok/s) | Peak KV (%) | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor · 1 stream | — | 12 | 0 | 2,106 | — | — | 1,024 | 1,024 | 0 | 222.3 | 161.2 | 212.1 | 191.5 | 0.54 | 0.58 | 5.14 | 13.5 | 2.89 | — | 0.7 | 0 |
| Floor · 4 streams | — | 40 | 0 | 2,106 | — | — | 1,024 | 1,024 | 0 | 117.0 | 86.3 | 455.4 | 411.7 | 0.69 | 1.83 | 9.44 | 20.6 | 2.91 | — | 1.5 | 0 |
| Floor · 8 streams | — | 40 | 0 | 2,108 | — | — | 1,024 | 1,024 | 0 | 76.1 | 58.5 | 608.0 | 531.7 | 0.71 | 2.99 | 14.2 | 26.5 | 2.53 | — | 1.9 | 0 |
| Floor · 16 streams | — | 40 | 0 | 2,102 | — | — | 1,024 | 1,024 | 0 | 46.9 | 39.0 | 784.6 | 674.9 | 0.86 | 5.92 | 22.7 | 35.4 | 2.32 | — | 2.7 | 0 |
| Floor + long context · 16 streams | — | 42 | 0 | 2,106 | 394,886 | — | 1,024 | 1,024 | 0 | 47.1 | 38.6 | 743.0 | 645.4 | 1.00 | 5.40 | 22.7 | 39.8 | 2.35 | — | 10.3 | 0 |
| Ceiling · 1 stream | — | 1 | 0 | 65,265 | — | — | 2,048 | 2,048 | 0 | 318.1 | 318.1 | 318.1 | 297.4 | 0.45 | 0.45 | 6.89 | 14.1 | 4.46 | — | 1.4 | 0 |
| Ceiling · 16 streams | — | 16 | 0 | 64,524 | — | — | 2,048 | 2,048 | 0 | 81.1 | 78.5 | 1,310.4 | 1,191.4 | 1.77 | 3.14 | 27.0 | 32.2 | 2.72 | — | 21.5 | 0 |
| Cold prefill · 4K | 4K | 1 | 0 | 4,152 | — | — | 256 | 256 | 0 | 170.0 | — | — | — | 0.79 | 0.79 | 2.29 | 13.4 | 2.31 | 5,292.1 | 1.4 | 0 |
| Append prefill · 8K | 8K | 1 | 0 | 8,277 | — | 4,096 | 256 | 256 | 0 | 164.6 | — | — | — | 0.85 | 0.85 | 2.40 | 13.5 | 2.25 | 4,939.7 | 1.4 | 0 |
| Append prefill · 16K | 16K | 1 | 0 | 16,508 | — | 8,192 | 256 | 256 | 0 | 160.0 | — | — | — | 1.34 | 1.34 | 2.94 | 13.5 | 2.17 | 6,183.6 | 1.6 | 0 |
| Append prefill · 32K | 32K | 1 | 0 | 32,979 | — | 16,384 | 256 | 256 | 0 | 173.1 | — | — | — | 2.44 | 2.44 | 3.92 | 13.6 | 2.35 | 6,790.6 | 2.0 | 0 |
| Append prefill · 64K | 64K | 1 | 0 | 65,912 | — | 32,896 | 256 | 256 | 0 | 168.2 | — | — | — | 4.33 | 4.33 | 5.85 | 13.6 | 2.29 | 7,629.2 | 2.5 | 0 |
| Append prefill · 128K | 128K | 1 | 0 | 131,760 | — | 65,792 | 256 | 256 | 0 | 160.2 | — | — | — | 12.1 | 12.1 | 13.7 | 13.8 | 2.21 | 5,470.6 | 3.9 | 0 |
| Append prefill · 256K | 256K | 1 | 0 | 263,408 | — | 131,712 | 256 | 256 | 0 | 145.0 | — | — | — | 16.6 | 16.6 | 18.3 | 15.7 | 2.27 | 7,947.6 | 6.4 | 0 |
| Append prefill · 512K | 512K | 1 | 0 | 526,483 | — | 263,296 | 256 | 256 | 0 | 144.7 | — | — | — | 34.3 | 34.3 | 36.1 | 16.8 | 2.42 | 7,667.3 | 11.5 | 0 |
| Append prefill · 752K | 752K | 1 | 0 | 772,575 | — | 526,464 | 256 | 256 | 0 | 152.0 | — | — | — | 35.0 | 35.0 | 36.7 | 17.7 | 2.67 | 7,033.1 | 16.3 | 0 |

Decode p50 and p10 are per-stream rates (tokens after the first over first-to-last frame time). Decode aggregate sums concurrent stream rates while all streams decode together. Burst is total generated tokens over cell wall time, including prefill and queueing. TTFT is time to the first output frame; request time is TTFT p50 plus median generated tokens over decode p50. Early stops are answers that ended before max tokens.

Peak KV is the highest KV-cache usage the server's metrics reported while the cell ran; preemptions is the growth of its preemption counter from just before the cell to just after it. A cell that preempted recomputed the evicted requests inside its own time, so its rates read lower at the same step time.

</details>

<!-- sonde-llm:numbers:end -->

### Quality and downstream evals

End-to-end live-server **`sonde-llm kl`** against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (1,648 positions across `code`, `math`, `prose`, `structured`, top-20, measuring the actual served vLLM stack including `a4nx` + fused SM80 kernels + `fp8_ds_mla` KV cache; [KL report][kl-json]), alongside weight-only `fitq eval` (52,259 tokens, 6 domains, BF16 KV; [HF quant card](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)):

| Checkpoint | Harness / KV | Forward KL | Top-1 | Code KL / Top-1 | GPU KV pool |
| --- | --- | ---: | ---: | ---: | ---: |
| **Served (`10-split` + Wave 8D)** | **Live vLLM `sonde-llm kl` (FP8 KV)** | **0.0248** | **94.54%** | **0.0133 / 98.19%** | **4.84M** |
| Wave 7B (`10-split` + INT8 AR) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0240 | 94.96% | 0.0132 / 98.19% | 4.84M |
| Wave 5f (`10-split`, prior public) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0238 | 94.90% | 0.0132 / 98.19% | 4.84M |
| Optional `-ablit` (`NEAR-AI r=1 wo_b`) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0287 | 94.36% | 0.0131 / 97.28% | 4.84M |
| 1214 `10-split` + Wave 1 (earlier 1214) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0239 | 94.96% | 0.0151 / 97.28% | 4.66M |
| 1214 `17 MXFP4 + 23 FITQ` (earlier 1214 mix) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0226 | 94.72% | 0.0118 / 96.73% | 3.17M |
| 1017 `17 MXFP4 + 23 FITQ` (prior checkpoint) | Live vLLM 102.4K (FP8 KV) | 0.0321 | 93.30% | — | 3.47M |
| 1017 `24 MXFP4 + 16 A4NX` (earlier release) | Live vLLM 102.4K (FP8 KV) | 0.0299 | 93.67% | — | 2.53M |
| *Weight-only ref:* `10-split` (`10 MXFP4 + 30 FITQ`) | `fitq eval` 52.3K A8 (BF16 KV) | `0.0097` | `97.05%` | `0.0026 / 98.95%` | 4.84M |
| *Weight-only ref:* all-40L `t3` standalone | `fitq eval` 52.3K A8 (BF16 KV) | `0.0134` | `96.57%` | `0.0037 / 98.80%` | — |

- **Why `10-split` (`L00–03, L09, L24–26, L28–29`):** live-vLLM `sonde-llm kl` stays within noise of `17 MXFP4` (`0.0248` vs `0.0226`, `98.19%` code Top-1, calibrated `c8` decode `sonde-llm numerics` `WITHIN_FLOOR`, and **0 / 31,237** high-confidence flips in weight-only `fitq eval`), while expanding GPU KV by **+52.9%** (`3.17M → 4.84M`) and lifting `floor@c16` to **784.6**, `floor-long@c16` (`393K`) to **743.0**, and `ceiling@c16` to **1,310.4 tok/s**.

- **Terminal-Bench 4.1** (2026-12-16 UTC, served `1214` `10-split` + Fused SM80 `H_8`, `sha256:d64421d4`; [Summary][tb41])
  - **51.5%** (`34 / 66` full-suite lower bound with 3 GPU tasks skipped; **54.0%** / `34 / 63` on the 63 CPU tasks, `0` errors; **55.7%** / `34 / 61` excluding 2 `AgentTimeoutError`s) vs DeepSeek's `61.1%` 10-repeat official reference (and up from `39.2%` on `1017`)
  - *Failure audit (uncredited in the raw score above):* two failures were strict-grader false negatives (`cumulative-layout-shift` scored `0.0000` CLS and passed 12/12 visual comparisons but failed a `.border-b` DOM class selector; `glycan-ms2-elucidation` passed all 11 chemistry/MS1/MS2/format checks and missed only exact golden-string equality), plus one verifier worker timeout (`formal-crypto`, 18/19 passed) — crediting those would put the non-timeout CPU score at **59.0–60.7%** (`36–37 / 61`)
  - Harbor `0.28.0` + Claude Code CLI (`--effort max`, auto-compaction `400K @ 60%`) directly against the served `fp8_ds_mla` stack; **46 / 63** tasks (`73%`) triggered auto-compaction (`25 / 46` / **54.3%** PASS); 0 failed tasks retried (only 7 container/network infra errors retried)
  - **10h 18m soak telemetry:** **1.226B** prompt tokens (**98.61%** prefix-cache hit rate), **20.90M** generated tokens across **10,645** requests (`0` errors, `0` aborts, `0` repetition loops), **0** KV preemptions, **0** Xids, and **0** volatile ECC errors
- **Terminal-Bench 4.0** (2026-12-04 UTC, 1017 24 MXFP4 + 16 A4NX reference; [Notes][tb4-notes] · [Summary][tb4])
  - **42.4%** (`28 / 66` with 3 GPU tasks skipped; **44.4%** on the 63 CPU tasks) against DeepSeek's official FP8 Claude Code reference of `42.3%`

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-txt] · [768K check][ctx768k])
  - **743.0 tok/s** aggregate across 16 concurrent streams with one at 393K (`784.6 tok/s` short-only); wide FULL decode graphs cover all 16 sessions up to `786,432` tokens (`DSV41_CTX_BUCKET_WIDE_MAX_REQS=16`, `DSV41_CTX_BUCKET_WIDE_LEN=786432`)
  - **384 ms** p99 inter-token gap (`563 ms` max) across 15 decoding streams during a 33,012-token cold prefill (`9.3 s`); the 64 GiB card kept **1,205 MiB** free across 123 samples during the `773K` deep prefill
  - **1.04 s** TTFT for a 65-screenshot multi-turn vision history with on-demand CPU vision offload (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`)
- **Host-RAM KV tier** (2026-12-05 UTC; [Notes][kv-notes] · [Evidence][evidence])
  - **1.51 s** to restore a 300K prefix from host RAM (`299,904` cached tokens, matching the GPU control; `60–78 s` cold)
  - Twelve 250K sessions at c8 hit **100%** prefix cache on turns 2 and 3 (median turn-3 wall **12.6 s** vs `97.6 s` without single-copy offload)
- **Verification gate** ([Gate report][gate-txt])
  - **87 / 87** checks passed on the qualify boot (0 fail, 0 warn, repeatable greedy determinism, publishable): tool calls, reasoning history, vision inputs, 16-agent replay, prefix-cache reuse (0 preemptions), mixed prefill, and host memory (`28.8 GiB` available, `0 MiB` swap growth)
  - **0** Xids and **0** volatile ECC errors during the qualify run and live `768K` serving

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with the CMP mailbox unlock and BAR1 peer access, 64 GB host RAM, and at least 700 GB free on local NVMe. The launcher serves the base model on loopback port 8001 from the pinned GHCR image.

```sh
python3 -m pip install huggingface_hub
scripts/prepare-model.sh /data/deepseek        # official MXFP4 + FITQ 3.0 bpw shards, SHA-256 verified
cp scripts/host.env.example scripts/host.env   # set MODEL_ROOT, OFFICIAL_ROOT, CACHE_ROOT
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:817127f1402368d9990757a3e72dac9cd2e9b8f76404dd54a03bae6c02654faf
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

- **Wave 8D lossless decode + prefill stack (`sha256:817127f1`, 2026-12-21)** ([Qualify receipt][qualify-json] · [KL report][kl-json] · [Published image](bench/results/2026-12-21-dsv41-1214-wave8d/publish.json))
  - Added bit-exact zero-spill sparse MLA decode v3 (`BH=16 BK=32 w=8 s=2` partial + `M=48` single-pass), Engram `row_store_v2` parallel `pread_all` + decode L14 deferral, `mxfp4-v2-r4` (`PAIRED_GU KS=1` / `TW=1` W2), zero-KV-loss straggler capmap, hoisted-interior MQA K-reuse, SM-aware MXFP4 prefill skip-384, and SM-weighted Layer-20 `candidate_write` TP4 sharding
  - Results (`87/87` PASS, `KL 0.0248` / `98.19%` code Top-1, **4,841,717** GPU KV, `0 MiB` swap growth): `floor@c4` **455.4**, `c16` **784.6**, `floor-long@c16` (`393K`) **743.0**, `ceiling@c16` **1,310.4**, prefill **7,629** at 64K, **7,948** at 256K, **7,667** at 512K, and **7,033 tok/s** at 773K (`SUM TTFT 107.6 s`, `-20.0%` vs Wave 5f)
- **Wave 7B (`sha256:b576379d`, 2026-12-21):** cut-through `kTrueRing` INT8 Block-16 all-reduce (`M=20..48`, `M<20` BF16) + zero-sync SM80 radix prefill top-k ([receipt](bench/results/2026-12-21-dsv41-1214-wave7b/qualify.json) · [KL](bench/results/2026-12-21-dsv41-1214-wave7b/kl.json))
- **Wave 6B (`sha256:9bd006dc`, 2026-12-21):** retained compressed KV (`38 -> 4` gathers), 1M compact `u64` candidate reader, K-reuse MQA, hoisted predecode, and packed `u8[264]` Engram FP8 AllGather ([receipt](bench/results/2026-12-21-dsv41-1214-wave6b/qualify.json))
- **Wave 5f (`sha256:daa40464`, 2026-12-20):** producer-side NaN scrub, SM80 sparse prefill v2, exact-FP32 MXFP8 prefill dequant, zero-sync BF16-radix top-p, 4-way BSI L20 indexer, 0-spill `K=128` FITQ prefill, CUDA split-list Marlin prefill, embed dedup, and `M=48 ksplit_nobarrier` ([receipt](bench/results/2026-12-20-dsv41-1214-wave5f/qualify.json) · [KL](bench/results/2026-12-20-dsv41-1214-wave5f/kl.json) · [image](bench/results/2026-12-20-dsv41-1214-wave5f/publish.json))
- **Earlier 1214 & 1017 waves (2026-10-19 – 2026-12-20):** [Wave 3d](bench/results/2026-12-20-dsv41-1214-wave3d/qualify.json) (`768K` API, one-pass K-gather, Ozaki-3 `hc_prenorm`), [Wave 2](bench/results/2026-12-20-dsv41-1214-wave2/qualify.json) (`c16` wide FULL graphs), [Wave 1](bench/results/2026-12-17-dsv41-1214-wave1/qualify.json) ([Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80), `-ablit` LoRA), [1214 10-split](bench/results/2026-12-15-dsv41-1214-10split-fused/qualify.json), [Wave 10b](bench/results/2026-12-13-wave10b/NOTES.md), [Wave 9](bench/results/2026-12-12-fitq-wave9/NOTES.md), and [Dec 5–12](bench/results/2026-12-12-qualify/NOTES.md) — full archive in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results).

## Progression across served configurations

![DeepSeek serving history from November 16 to December 21, with decode at 1, 4, 8 and 16 streams, time to first token, prefill, GPU KV capacity and KL](docs/img/release-history.svg)

Hollow dashed points are legacy cached-code summaries (64K+8K, mean per-stream decode, cold prefill). Two gaps are estimated and flagged in their JSON descriptions: `r18b` c8 TTFT p99 (`~24.3 s`) and `Front-tail` cold 64K prefill (`~5,490 tok/s`); `r7f` cold 8K prefill (`3,680 tok/s`) and KV pool (`1.59M`) come from identical `r7e` kernels. Solid points (Dec 7–21) are fresh-prompt qualification receipts. [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json)

The quick start pulls the qualified December 21 Wave 8D image by digest. [December 21 receipt][qualify-json] · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-wave8d**<br>`26-12-21` | 212.1 (222.3) | 455.4 (117.0) | 608.0 (76.1) | 784.6 (46.9) | 0.54<br>0.86 | 6.71k | 4.84M | `c72f3e55` | 1214 10-split Wave 8D + ctx768k (0-spill bit-exact sparse decode v3 partial+single-pass, Engram row_store_v2 parallel pread + L14 decode deferral, mxfp4-v2-r4 PAIRED_GU KS=1/TW=1, zero-KV-loss straggler capmap, hoisted MQA K-reuse, L20 SM-weighted TP4 sharding, 4.84M GPU KV) |
| **1214-wave7b**<br>`26-12-21` | 214.5 (211.0) | 453.0 (116.3) | 619.0 (76.3) | 773.4 (50.9) | 0.52<br>0.88 | 6.53k | 4.84M | `c7ca7058` | 1214 10-split Wave 7B + ctx768k (cut-through kTrueRing INT8 Block-16 all-reduce at M=20..48, zero-sync SM80 radix prefill top-k, 4.84M GPU KV) |
| **1214-wave6b**<br>`26-12-21` | 204.9 (202.7) | 443.9 (115.8) | 595.8 (76.8) | 753.2 (47.3) | 0.60<br>0.90 | 6.53k | 4.84M | `ef98d35d` | 1214 10-split Wave 6B + ctx768k (1M compact u64 cand reader, K-reuse MQA, hoisted predecode, RETAIN_COMPRESSED_KV 38->4 gathers, packed u8[264] Engram FP8 AG, 4.84M GPU KV) |
| **1214-wave5f**<br>`26-12-20` | 209.9 (194.0) | 442.0 (108.8) | 579.1 (74.0) | 739.4 (47.4) | 0.59<br>0.79 | 5.89k | 4.84M | `8f932b73` | 1214 10-split Wave 5f + ctx768k (SM80 sparse prefill v2, exact-FP32 MXFP8 prefill dequant, zero-sync BF16-radix sampled top-p, 0-spill FITQ k128, CUDA split-list Marlin prefill, embed dedup, M48 ksplit_nobarrier, static multi-CTA topk_u64, 4.84M GPU KV) |
| *Workload changed between the rows above and below (floor\_long.context\_tokens, prefill.depths): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave3d**<br>`26-12-20` | 217.1 (224.6) | 432.4 (111.5) | 587.3 (73.6) | 733.2 (47.8) | 0.56<br>0.87 | 5.65k | 4.83M | `9efddaa8` | 1214 10-split Wave 3d + ctx768k (one-pass CUDA K-gather, Split-K Ozaki-3 hc_prenorm_gemm, 1-AG static-buf Engram WKV, zero-sync Triton greedy direct, 768K c16 wide graphs) |

<details>
<summary>Earlier releases (5)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-wave2**<br>`26-12-20` | 197.1 (195.5) | 431.5 (110.2) | 572.1 (72.3) | 734.0 (44.8) | 0.58<br>0.79 | 5.31k | 4.84M | `9c407328` | 1214 10-split Wave 2 (c16 wide FULL graphs, fitq-shared-prep, INT8 prefill DMA, indexer_tp_shard_min_rows=1024, balanced 126-SM capmap, KV NaN guard) |
| **1214-wave1**<br>`26-12-17` | 214.3 (227.6) | 431.0 (106.9) | 526.7 (68.1) | 701.8 (43.0) | 0.59<br>0.67 | 4.40k | — | `3de15414` | 1214 10-split + fused H8 + Deepinfer-SM80 (det_align_v2, moe_prefill_split, vision offload, expandable_after_kv) |
| **d64421d48b7a**<br>`26-12-15` | 211.4 (210.6) | 430.1 (107.8) | 567.4 (71.0) | 660.3 (42.2) | 0.57<br>0.91 | 4.57k | 4.53M | `0211480e` | — |
| **8302d53c02f9**<br>`26-12-15` | 213.4 (225.2) | 421.0 (108.2) | 539.4 (70.0) | 692.6 (43.6) | 0.74<br>0.95 | 4.47k | 4.59M | `7b372b5c` | — |
| **thin-4dd8318ce0e3**<br>`26-12-15` | 206.7 (226.2) | 401.9 (102.9) | 527.2 (67.2) | 634.0 (40.6) | 0.71<br>1.03 | 4.37k | 3.17M | `d6abfeb7` | — |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

Earlier pre-qualification milestones (2026-10-19 to 2026-12-05, Spec-Bench and cached 64K + 8K code) are archived in [docs/HISTORY.md](docs/HISTORY.md) and plotted as hollow points in the history chart above.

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
  - `## Numbers` comes from one 2026-12-21 UTC qualify run of sonde-llm 0.1.0 on the served Wave 8D image (`sha256:817127f1`). The same receipt fed the image's promotion and this README's numbers, charts, card and progression row.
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
[qualify-json]: bench/results/2026-12-21-dsv41-1214-wave8d/qualify.json
[qualify-txt]: bench/results/2026-12-13-wave10b/qualify.txt
[gate-txt]: bench/results/2026-12-21-dsv41-1214-wave8d/gate.json
[kl-json]: bench/results/2026-12-21-dsv41-1214-wave8d/kl.json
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
