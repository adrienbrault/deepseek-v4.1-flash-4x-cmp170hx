# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-1214, measured 2026-12-17](docs/img/recipe-card-2735366f.png)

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
    - Custom SM80 register-direct MXFP4 decode (hybrid `mxfp4_decode_v2` r3, `SMEM=0`, zero spills) and zero-spill FITQ 1.0 SyAv r2 (`Codebook=5`) fused MoE kernels on an asymmetric capmap with exact `H_1024 = H_128 o H_8` pre-rotation, plus custom SM80 dense MXFP8 (`dense-mxfp8` on target + DSpark) and packed top-K (`topk-u64`)
    - PCIe Gen3 true-ring all-reduce with asymmetric `4:drafter` ring-DMA pacing, packed layer-20 AllGather (5.9–7.5× smaller), and GPU rank voting
    - Full and piecewise mixed CUDA graphs, uniform-decode metadata prep CUDA graphs (`DSV41_PREP_GRAPH=1`), compact top-K + block-split indexer, policy-capped DSpark drafting, fair prefill, and scheduler repetition detection (`2,32,16`)
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers, NVMe-backed Engram inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **524,288** tokens per request (input plus requested output)
  - **16** concurrent slots
  - **4,662,888** FP8 MLA KV tokens on the GPUs (8.89× window; **5,014,656** with the optional `dsv41_ablit_r7` LoRA plugin) plus **4,709,376** in an 8 GiB host-RAM L2 tier and **~43.5M** in a 74 GiB persistent NVMe L3 tier
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, verification width from step costs measured on the box)
  - Prefix caching with the host-RAM and NVMe KV tiers, fair prefill
  - Vision inputs (CPU-offloaded on demand via `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`), reasoning and tool calls; optional per-request `-ablit` rank-1 LoRA ([Quick start](#optional--ablit-lora))

## Numbers

Measured on 2026-12-17 UTC at a `225 W` cap per card (`T=0`, thinking off) on `deepseek-v4.1-flash-1214` (base-only, no LoRA mounted). [Qualify receipt][qualify-json] · [Gate report][gate-txt] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode, where speculative acceptance is lowest) and a **ceiling** (67K cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 512K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full table (2026-12-15 UTC)</summary>

**Fresh prompts (floor cells):** ~2,102-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~66K cached code prompts per stream, 2,048 forced output tokens. [Qualify receipt][qualify-json]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 210.6 | 211.4 | 188.0 | 0.6 / 0.7 |
| Fresh prompts | 4 | 40 | 107.8 | 430.1 | 393.9 | 0.6 / 1.7 |
| Fresh prompts | 8 | 40 | 71.0 | 567.4 | 504.6 | 0.6 / 3.1 |
| Fresh prompts | 16 | 40 | 42.2 | 660.3 | 565.2 | 0.9 / 6.4 |
| Fresh + 1 long stream | 16 | 43 | 18.9 | 286.9 | 271.5 | 0.9 / 5.8 |
| Cached code (`65K`) | 1 | 1 | 318.5 | 318.5 | 291.9 | 0.6 / 0.6 |
| Cached code (`65K`) | 16 | 16 | 68.6 | 1,116.5 | 1,025.2 | 1.7 / 3.3 |

Per-stream p50 is the median rate from a request's first to last output frame. Aggregate decode sums the rates of the streams decoding together and is never a per-stream rate multiplied by concurrency. Burst is every generated token over the cell's wall time, prefill and queueing included.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-15 UTC)</summary>

One prompt grown in doubling steps from 4K to 501K tokens, each a prefix of the next, so each step prefills only the appended tokens; each step then decodes 256 tokens at one stream. [Qualify receipt][qualify-json]

| Prompt | TTFT (s) | Appended tok/s | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| 4K | 0.9 | 4,484.8 | 166.7 |
| 8K | 1.1 | 3,713.2 | 150.5 |
| 16K | 1.8 | 4,424.7 | 157.2 |
| 32K | 3.3 | 4,929.7 | 171.6 |
| 64K | 6.2 | 5,238.7 | 170.3 |
| 128K | 12.6 | 5,183.6 | 166.9 |
| 256K | 27.7 | 4,709.1 | 161.4 |
| 501K | 66.1 | 3,769.3 | 187.6 |

Appended prefill holds **3,713–5,239 tok/s** from 4K to 501K context, and single-stream decode holds **170.3 tok/s** at 64K and **187.6 tok/s** at 501K ([Qualify receipt][qualify-json]).

</details>

### Quality and downstream evals

Held-out full-vocabulary `fitq eval` against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` across 52,259 scored tokens (48 documents × 2,048 tokens across 6 domains, A8 rotated INT8 activations), comparing our served `10-split` (`10 MXFP4 + 30 FITQ 3.0`) hybrid against `17 MXFP4 + 23 FITQ 3.0` and the standalone all-`t3` ([AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)) checkpoint:

| Checkpoint | Harness / KV | Forward KL (mean / macro) | Top-1 / Top-5 | HC Flips (`p >= 0.90`) | Perplexity (`dPPL`) | GPU KV pool |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Served (`10-split`: 10 MXFP4 + 30 FITQ 3.0)** | `fitq eval` 52.3K A8 (BF16 KV) | **0.0097 / 0.0076** | **97.05% / 99.97%** | **0.0000% (`0 / 31,237`)** | **2.553 (`+0.15%`)** | **4.53M** |
| 1214 17 MXFP4 + 23 FITQ 3.0 (earlier 1214 mix) | `fitq eval` 52.3K A8 (BF16 KV) | 0.0079 / 0.0063 | 97.34% / 99.97% | 0.0032% (`1 / 31,221`) | 2.551 (`+0.09%`) | 3.17M |
| 1214 FITQ 1.0 `t3` (all-40L standalone) | `fitq eval` 52.3K A8 (BF16 KV) | 0.0134 / 0.0107 | 96.57% / 99.95% | 0.0096% (`3 / 31,235`) | 2.554 (`+0.16%`) | — |
| 1214 17 MXFP4 + 23 FITQ 3.0 (live server check) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0226 | 94.72% | — | — | 3.17M |
| 1017 17 MXFP4 + 23 FITQ 3.0 (prior checkpoint) | Live vLLM 102.4K (FP8 KV) | 0.0321 | 93.30% | — | — | 3.47M |
| 1017 24 MXFP4 + 16 A4NX (earlier release) | Live vLLM 102.4K (FP8 KV) | 0.0299 | 93.67% | — | — | 2.53M |

*Note: `fitq eval` measures weight + A8 activation quantization in PyTorch BF16 KV and is not directly comparable to the historical `1017` live-vLLM FP8-KV rows (which also include FP8 MLA KV cache and cross-engine kernel differences; see the live vLLM `0.0226` row above for an end-to-end reference).*

- **Why `10-split` (`L00–03, L09, L24–26, L28–29`):** keeps Forward KL under `0.010` (`0.00974`, `code` **0.00264** / **98.95%** Top-1, `stem` **0.00318**, `agentic` **0.00617**) with **0 / 31,237** high-confidence flips (beating naive `10-front` `L00–09` at `0.01020` KL on every domain), while expanding GPU KV by **+44.8%** (`3.17M → 4.59M`) and lifting every single decode cell (`floor@c16` **+9.2%** to `692.6 tok/s`, `ceiling@c1` **+14.0%** to `341.9 tok/s`, `ceiling@c16` **1,157.2 tok/s**).
- **Live vLLM end-to-end check (`sonde-llm kl`, 8 frozen prompts, 1,648 tokens, top-20):** **0.0226 nats** mean KL / **94.72%** Top-1 (`code` **0.0118** / **96.73%**) against official `1214` (includes cross-engine vLLM `a4nx` + $H_8$ pre-rotate + FP8 MLA KV + pos-1 prompt boundary differences).

- **Terminal-Bench 4.1** (2026-12-16 UTC, served `1214` `10-split` + Fused SM80 `H_8`, `sha256:d64421d4`; [Summary][tb41])
  - **51.5%** (`34 / 66` full-suite lower bound with 3 GPU tasks skipped; **54.0%** / `34 / 63` on the 63 CPU tasks, `0` errors; **55.7%** / `34 / 61` excluding 2 `AgentTimeoutError`s) vs DeepSeek's `61.1%` official reference (and up from `39.2%` on `1017`)
  - Harbor `0.28.0` + Claude Code CLI (`--effort max`, auto-compaction `400K @ 60%`) directly against the served `fp8_ds_mla` stack; **46 / 63** tasks (`73%`) triggered auto-compaction (`25 / 46` / **54.3%** PASS); 0 failed tasks retried (only 7 container/network infra errors retried)
  - **10h 18m soak telemetry:** **1.226B** prompt tokens (**98.61%** prefix-cache hit rate), **20.90M** generated tokens across **10,645** requests (`0` errors, `0` aborts, `0` repetition loops), **0** KV preemptions, **0** Xids, and **0** volatile ECC errors
- **Terminal-Bench 4.0** (2026-12-04 UTC, 1017 24 MXFP4 + 16 A4NX reference; [Notes][tb4-notes] · [Summary][tb4])
  - **42.4%** (`28 / 66` with 3 GPU tasks skipped; **44.4%** on the 63 CPU tasks) against DeepSeek's official FP8 Claude Code reference of `42.3%`

### Serving checks and probes

- **Long context and prefill contention** ([Gate report][gate-txt])
  - **58.7 s** cold 268K prefill (`4,555 tok/s`), **1.13 s** resent (`267,520` cached tokens), with a code stated at 10% depth recalled
  - **185.9 tok/s** aggregate across 16 streams with one at 268K (`915.4 tok/s` for 16 short streams alone); decode graphs above 262,144 tokens cover one to eight sessions
  - **557 ms** p99 inter-token gap (`690 ms` max) across 15 decoding streams during a 32,894-token cold prefill (`10.8 s`); the 64 GiB card kept **1,281 MiB** free
- **Host-RAM KV tier** (2026-12-05 UTC; [Notes][kv-notes] · [Evidence][evidence])
  - **1.51 s** to restore a 300K prefix from host RAM (`299,904` cached tokens, matching the GPU control; `60–78 s` cold)
  - Twelve 250K sessions at c8 hit **100%** prefix cache on turns 2 and 3 (median turn-3 wall **12.6 s** vs `97.6 s` without single-copy offload)
- **Verification gate** ([Gate report][gate-txt])
  - **87 / 87** checks passed on the qualify boot (0 fail, 0 warn, publishable) and **23 / 23** live `sonde-llm check` probes passed post-promotion: tool calls, reasoning history, vision inputs, 16-agent replay, prefix-cache reuse (including persistent NVMe L3 warm-hit `0.92 s` vs `5.78 s` cold across reboot), mixed prefill, and host memory
  - **0** rank-vote corrections across 20,402 steps per rank, with zero Xids and zero volatile ECC errors during the run

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with the CMP mailbox unlock and BAR1 peer access, 64 GB host RAM, and at least 700 GB free on local NVMe. The launcher serves the base model on loopback port 8001 from the pinned GHCR image.

```sh
python3 -m pip install huggingface_hub
scripts/prepare-model.sh /data/deepseek        # official MXFP4 + FITQ 3.0 bpw shards, SHA-256 verified
cp scripts/host.env.example scripts/host.env   # set MODEL_ROOT, OFFICIAL_ROOT, CACHE_ROOT
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:96818c02ec6479ce43c597846c7bc00095027cae426b4fdac9aeedd3196a8051
scripts/serve.sh --check
scripts/serve.sh --run                          # listens on 127.0.0.1:8001
```

### Optional `-ablit` LoRA

The published image includes the `dsv41_ablit_r7` + `dsv41_fly_names` rank-1 `wo_b` LoRA plugins, which run a **public, MIT-licensed** rank-1 refusal-orthogonalization adapter side-by-side with the unmodified base model (`zero` MoE weights touched):

- **Adapter:** [`NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1`](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1) (`r=1`, `lora_alpha=1`, BF16, `0.83 MB`, `wo_b` `L2–L32`, general KL `0.0252`, IFEval `95.5%` vs `95.7%` base).
- **Enable:** mount the downloaded adapter directory at `/lora/deepseek-v4.1-flash-1214-ablit`, add `dsv41_lora_argmax,dsv41_ablit_r7,dsv41_fly_names` to `VLLM_PLUGINS`, set `DSV41_ABLIT_R7=1` and `DSV41_DENSE_LORA=1`, and pass `-cc.cudagraph_specialize_lora=false --enable-lora --max-lora-rank 1 --max-loras 1 --lora-dtype bfloat16 --lora-target-modules wo_b --lora-modules '{"name":"deepseek-v4.1-flash-1214-ablit","path":"/lora/deepseek-v4.1-flash-1214-ablit","base_model_name":"deepseek-v4.1-flash-1214"}'`.
- **Measured tradeoff (`86/86` strict gate + determinism PASS):** exposes opt-in `deepseek-v4.1-flash-1214-ablit` and `-ablit-fast` alongside unmodified base (`3/3` prompt-injection resistance probes passed), expands GPU KV to **5,014,656** tokens via shared rank-1 graphs, holds `floor@c16` at **698.5** and `ceiling@c16` at **1,174.2 tok/s**, and costs ~`10%` on eager prefill (`wo_b` LoRA wrapper path).

To rebuild the image or change launch settings, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server sets `drop_thinking=false` by default to retain prior reasoning turns in multi-turn agent loops.

## Changes, configs, and patches applied

Every change to the stack and the box, newest first ([Dockerfile](Dockerfile) · [patches](docs/PATCHES.md) · [all switches](docs/CONFIGURATION.md) · [history](docs/HISTORY.md)):

- **Wave 1 SM80 kernels + vision CPU offload + optional `-ablit` (`sha256:96818c02`, 2026-12-17)** ([Qualify receipt][qualify-json])
  - Cherry-picked Apache-2.0 SM80 optimizations from [HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80): `det_align_v2` (`VLLM_DSV41_FAST_DET_ALIGN=1`, 3.0× faster bit-exact MoE align for `M <= 256`), `moe_prefill` split-list Marlin (`VLLM_DSV41_MOE_PREFILL_SPLIT=1`), on-demand CPU vision offload (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`), and post-KV expandable segments (`VLLM_DSV41_EXPANDABLE_AFTER_KV=1`)
  - Base-only qualify (`85/85` strict gate, `0` warn, `0` Xid, `0` ECC): lifted `floor@c1` p50 to **227.6** (`214.3` agg), broke **701.8 tok/s** on `floor@c16` (`+6.3%`, TTFT p50 **0.7 s**), hit **1,177.5 tok/s** on `ceiling@c16` (`73.5` p50, `+5.5%`), expanded GPU KV to **4.66M** (`1,759 MiB` min free on the 64 GiB card during 501K prefill, `+478 MiB` headroom), and verified 65-screenshot vision history in `1.25 s`
- **Fused SM80 CUDA `rot_in=1024` `H_8` pre-rotate (`sha256:d64421d4`, 2026-12-15)** ([Qualify receipt](bench/results/2026-12-15-dsv41-1214-10split-fused/qualify.json))
  - Kernel & speed: replaced the 4-op PyTorch `einsum` pre-rotate across all 30 FITQ layers with a single coalesced SM80 butterfly kernel (`librot1024_h8.so`, 12.2–15.2× faster in microbench), cutting decode `step_ms_p50` by **−2.0% to −5.4%** (`floor@c4` **430.1**, `c8` **567.4** `+5.2%`, `floor-long@c16` **286.9** `+4.4%` with TTFT p99 **12.5 → 5.8 s**), pushing prefill to **5,239 tok/s** at 64K and **5,184** at 128K, and lifting 501K decode to **187.6 tok/s** (`+14.5%`); **86/86** PASS (incl. repeatable determinism, `0` warn, `4.53M` GPU KV)
- **1214 `10-split` (`10 MXFP4 + 30 FITQ 3.0`, 2026-12-15)** ([Qualify receipt](bench/results/2026-12-15-dsv41-1214-10split/qualify.json))
  - Capacity & speed: trimming MXFP4 to the 10 highest-sensitivity layers (`L00–03, L09, L24–26, L28–29`) cut GPU weights from `251.8 → 238.3 GiB`, expanded GPU KV **3.17M → 4.59M** (**+44.8%**, `8.75×` 512K window), and beat `17 MXFP4` on every qualify cell (`floor@c1` **213.4**, `c4` **421.0**, `c8` **539.4**, `c16` **692.6** `+9.2%`, `ceiling@c1` **341.9** `+14.0%`, `ceiling@c16` **1,157.2**, `prefill@64K` **4,949 tok/s**, `501K` decode **163.9 tok/s**) with **85/85** strict gate PASS (`0` warn, `0` Xids, `0` ECC)
  - Quality: `0.00974` Forward KL (`0.00764` macro), `97.05%` Top-1 / `99.97%` Top-5, **`0 / 31,237`** high-confidence flips across all 17 sub-domains
- **DeepSeek-V4.1-Flash-1214 + FITQ 1.0 `t3` (`rot_in=1024`) overlay (2026-12-15)** ([Qualify notes][notes] · [Published image](bench/results/2026-12-15-dsv41-1214/publish.json))
  - Model and quality: moved served daily to `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`17 MXFP4 + 23 FITQ 3.0 bpw` exported from [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)); standalone all-`t3` `fitq eval` (`52,259` tokens, A8) achieved `0.0134` Forward KL (`0.0107` macro), `96.57%` top-1, `99.95%` top-5, `3 / 31,235` HC flips (`0.0096%`), `+0.16%` PPL
  - Engine and throughput: added 1-layer exact `H_1024 = H_128 o H_8` pre-rotate in `a4nx_tp4_hook.py` (`rot1024-suh.st`) on top of Wave 10b (`sha256:8302d53c`), passing **87/87** strict gate (`0` warn, repeatable determinism `b3f380e17c2e`) with **226.2 tok/s** fresh c1 p50 (`3.02` tok/step), **634.0 tok/s** fresh c16, **1,125.7 tok/s** cached-code c16, and **4,861 tok/s** peak appended prefill at 128K
- **Asymmetric `4:drafter` ring-DMA pacing unlocked by prep-graph capture (2026-12-13)** ([Qualify notes](bench/results/2026-12-13-wave10b/NOTES.md) · [Published image](bench/results/2026-12-13-wave10b/publish.json))
  - Speed: fresh 2K floor **388.8 → 416.5 tok/s** at c4 (+7.1%, step −3.9%), **528.8 → 554.0** at c8 (+4.8%, 69.6 p50, step −6.5%), **680.1 → 689.3** at c16 (+1.3%; 43.4 p50), mixed long-context c16 **260.3 → 262.8** (+1.0%), and all 8/8 prefill lengths faster (peak **4,858 tok/s** at 128K, +2.6%)
  - Change: lowered `DSV41_RING_DMA_FIX` from `8:drafter` to `4:drafter` on the exact same image digest (`sha256:eee9a99e`, 100% bit-exact), unlocked by `DSV41_PREP_GRAPH=1` removing the eager metadata prep bubble at `b = 4..7`; **87/87** clean publishable gate, **23/23** live checks
- **Prep-graph decode capture + register-direct MXFP4 r3 + repetition detection (2026-12-13)** ([Qualify notes](bench/results/2026-12-13-wave10/NOTES.md) · [Published image](bench/results/2026-12-13-wave10/publish.json))
  - Speed: fresh 2K floor **198.4 → 204.0 tok/s** at c1 (+2.8%), **662.8 → 680.1** at c16 (+2.6%; TTFT p50 1.27 → 0.84 s), per-stream p50 **96.3 → 104.1** at c4 (+8.1%) and **64.9 → 67.8** at c8 (+4.4%), mixed long-context c16 **248.1 → 260.3 tok/s** (+4.9%; 17.5 p50, +9.4%), cached-code c16 **1,142.5 → 1,168.6 tok/s** (+2.3%; 73.3 p50, +4.2%), and boot-calibrated step latency down **−2.2% to −4.3%** across `b >= 8`
  - Features: uniform-decode CUDA-graph capture of `build_attn_metadata()` (`DSV41_PREP_GRAPH=1`, 24-entry LRU cap), bit-exact register-direct SM80 MXFP4 MoE (`mxfp4-v2-r3`, `SMEM=0`, zero spills across 76/76 kernels, hybrid `r1/r3` dispatch), and scheduler repetition detection (`2,32,16`) with Anthropic `end_turn` parity; **87/87** clean publishable gate, **23/23** live checks
- **FITQ r2 zero-spill + 3-tier NVMe L3 KV + runtime waves (2026-12-12)** ([Qualify notes](bench/results/2026-12-12-fitq-wave9/NOTES.md) · [Published image](bench/results/2026-12-12-fitq-wave9/publish.json))
  - Speed: fresh 2K floor **514.8 → 530.2 tok/s** at c8 (+3.0%; 64.9 p50), **639.9 → 662.8** at c16 (+3.6%; 42.7 p50, +4.9%), cached-code c16 **1,034.4 → 1,142.5 tok/s** (+10.5%; 70.3 p50), 501K decode **163.6 → 185.5 tok/s** (+13.4%)
  - Features: zero-spill FITQ r2 kernels (~45% fewer regs), 3-tier KV cache (`3.48M` GPU + `8 GiB` RAM L2 + `74 GiB` persistent NVMe L3), `dense-mxfp8` on DSpark + policy-capped drafting (+34K GPU KV), packed layer-20 indexer AllGather (5.9–7.5× smaller), and asymmetric `8:drafter` ring-DMA pacing; **87/87** clean publishable gate, 100% lossless (`0.0321` KL)
- **FITQ 1.0 SyAv 3.0 bpw hybrid (17 MXFP4 + 23 FITQ, 2026-12-12)** ([Qualify notes](bench/results/2026-12-12-fitq-qualify/NOTES.md) · [Published image](bench/results/2026-12-12-fitq-qualify/publish.json))
  - Speed: fresh 2K floor **165.1 → 197.9 tok/s** at c1 (+19.9%; 205.6 p50), **394.1 → 401.9** at c4 (107.9 p50, +11.3%), **487.7 → 514.8** at c8 (+5.5%), **626.2 → 639.9** at c16 (+2.2%; 40.7 p50), long-context c16 **242.0 → 250.0** (+3.3%), cached-code c1 **304.3 → 358.0** (+17.7%), 64K appended prefill **4,854 → 5,083 tok/s**
  - Capacity and quality: ported Matt Belli's Apache-2.0 FITQ 1.0 `SyAv` (`Codebook=5`) fused MoE kernels to the asymmetric TP4 capmap (`384/512/640`), keeping all ten front layers `L00–L09` in native MXFP4; GPU KV pool **2.53M → 3.44M** (+36.0%, 6.56× window), 102.4K KL **0.0321**, next-token accuracy **63.59%**
- **SM80 MXFP4 decode v2 + dense MXFP8 + packed top-K + depth-aware verify (2026-12-12)** ([Qualify notes](bench/results/2026-12-12-qualify/NOTES.md) · [Published image](bench/results/2026-12-12-qualify/publish.json))
  - Speed: fresh 2K floor **366.9 → 394.1 tok/s** at c4 (+7.4%; 97.0 p50 each), **462.6 → 487.7** at c8 (+5.4%), **601.0 → 626.2** at c16 (+4.2%), 256K decode **153.9 → 174.5** (+13.4%), 501K decode **152.4 → 168.8** (+10.8%), 67K cached code **1,063.8 tok/s** at c16 (+7.6%)
  - Features: `mxfp4_decode_v2` on all 24 MXFP4 layers, `dense-mxfp8` on shared experts and drafter, exact packed-uint64 `topk-u64`, compact top-512 (`rows >= 12`), fused layer-20 all-gather, active depth-aware verify; KV pool **2.53M**, 90/90 strict gate, **1,281 MiB** min free on the 64 GiB card (+164 MiB), 16-stream deep decode-KL parity verified
- **Deep-context indexer stack + 4-way block-split indexer (2026-12-11)** ([Qualify notes](bench/results/2026-12-11-qualify/NOTES.md) · [Published image](bench/results/2026-12-11-qualify/publish.json))
  - Speed: mixed 16-stream long-context floor **216.7 → 248.2 tok/s** (+14.5%), single-stream 256K decode **132.7 → 153.9 tok/s** (+16.0%), 501K decode **144.8 → 152.4 tok/s** (+5.2%)
  - Features: candidate-only decode and prefill indexer readers, native WIDE-bucket top-512 selector, exact 4-way block-split indexer with transient workspaces, c1 greedy Markov drafter, dark depth-aware verification table; KV pool **2.52M** (90/90 strict gate, 1,117 MiB min free on the 64 GiB card)
- **Decode indexer sharding from 12 rows (2026-12-10)** ([December 10 notes](bench/results/2026-12-10-indexer-12/NOTES.md) · [Published image](bench/results/2026-12-10-indexer-12/publish.json))
  - The four ranks split evenly divisible decode batches from 12 rows, down from 24
- **Thin profile image + decode indexer split (2026-12-07)** ([December 7 notes](bench/results/2026-12-07-qualify/NOTES.md) · [Patch 0037](patches/vllm/0037-indexer-decode-row-shard.patch))
  - Speed: decode steps of 24–48 rows **−1.8 to −3.6 ms** (5–7%) at 59K context; single-session steps unchanged
  - Image: the serving profile as one layer on the December 5 image; KV pool **2.54M** with the adapter
- **Sixteen sessions + 48-row kernels (2026-12-05)** ([Notes][notes-1205] · [Patch 0033](patches/vllm/0033-sixteen-session-decode.patch))
  - Concurrency: **8 → 16** decode slots, verification step costs measured on the box, fused mHC and bounded indexer up to 48 rows
  - Speed: 48-row decode steps **−7.3%**; Spec-Bench **352.8** c4 and **488.4** c8 on the published image
- **Host-RAM KV tier + eight-session long-decode graphs (2026-12-05)** ([Notes][kv-notes] · [Patch 0032](patches/vllm/0032-replicated-mla-kv-specs.patch))
  - KV: 8 GiB native offload with one copy per block holds **4.71M** tokens beside **2.69M** on the GPUs
  - Latency: 300K prefix restored in **1.5 s** instead of `60–78 s` cold
- **Earlier bring-up (2026-10-19 – 2026-12-02):** initial 4×64 GiB bring-up, BAR1 P2P + true-ring, EPYC 7371 + 8-ch DDR4-2667, PCIe x4→x16 capacitor rework, fuse unlock (108/126 SMs, 3×80 + 1×64 GiB, Gen3 x16), vLLM 0.34.0 rebase, 24 MXFP4 + 16 A4NX front-and-tail hybrid (KL `0.0374 → 0.0299`), solo prefill + 512K API budget, and long-context decode graphs — see [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results) for full details.

## Progression across served configurations

![DeepSeek serving history from November 16 to December 15, with decode at 1, 4, 8 and 16 streams, time to first token, prefill and GPU KV capacity](docs/img/release-history.svg)

Hollow dashed points are legacy cached-code summaries (64K+8K, mean per-stream decode, cold prefill). Two gaps are estimated and flagged in their JSON descriptions: `r18b` c8 TTFT p99 (`~24.3 s`) and `Front-tail` cold 64K prefill (`~5,490 tok/s`); `r7f` cold 8K prefill (`3,680 tok/s`) and KV pool (`1.59M`) come from identical `r7e` kernels. Solid points (Dec 7–15) are fresh-prompt qualification receipts. [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json)

The quick start pulls the qualified December 15 1214 image by digest. [December 15 receipt][qualify-json] · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-fused-h8**<br>`26-12-15` | 211.4 (210.6) | 430.1 (107.8) | 567.4 (71.0) | 660.3 (42.2) | 0.57<br>0.91 | 4.56k | 4.53M | `0211480e` | Fused SM80 CUDA `rot_in=1024` `H_8` kernel on `10-split` (`5,239` prefill, `187.6` 501K decode, `86/86` PASS) |
| **1214-10split**<br>`26-12-15` | 213.4 (225.2) | 421.0 (108.2) | 539.4 (70.0) | 692.6 (43.6) | 0.74<br>0.96 | 4.38k | 4.59M | `7b372b5c` | DeepSeek-V4.1-Flash-1214 `10-split` (10 MXFP4 + 30 FITQ 3.0 `rot_in=1024`), `0.0097` KL / `0` HC flips |
| **1214-rot1024**<br>`26-12-15` | 206.7 (226.2) | 401.9 (102.9) | 527.2 (67.2) | 634.0 (40.6) | 0.71<br>1.03 | 4.27k | 3.17M | `d6abfeb7` | DeepSeek-V4.1-Flash-1214 (17 MXFP4 + 23 FITQ 3.0 `rot_in=1024`), exact `H_8` pre-rotate overlay on Wave 10b |
| **thin-37554ad-4d**<br>`26-12-13` | 207.4 (219.8) | 416.5 (101.9) | 554.0 (69.6) | 689.2 (43.4) | 0.71<br>1.03 | 4.38k | 3.47M | `4f25726f` | 4:drafter ring-DMA pacing unlocked by prep-graph decode capture, register-direct MXFP4 r3, repetition detection |
| **thin-4dd8318ce0e3**<br>`26-12-13` | 204.0 (199.5) | 388.8 (104.1) | 528.8 (67.8) | 680.1 (42.6) | 0.71<br>0.84 | 4.26k | 3.47M | `4170d4ac` | — |
| **thin-4dd8318ce0e3**<br>`26-12-12` | 198.4 (196.3) | 405.8 (96.3) | 530.2 (64.9) | 662.8 (42.7) | 0.77<br>1.27 | 4.36k | 3.48M | `ebe11c94` | — |
| **thin-6473df9ea00a**<br>`26-12-12` | 165.1 (167.4) | 394.1 (97.0) | 487.7 (60.3) | 626.2 (38.3) | 0.69<br>1.07 | 4.25k | 2.53M | `483578d4` | — |
| **thin-dba125623d34**<br>`26-12-11` | 170.2 (160.8) | 366.9 (90.2) | 462.6 (58.7) | 601.0 (36.3) | 0.76<br>1.20 | 4.12k | 2.54M | `bae93960` | Candidate-only decode/prefill readers, WIDE top-k, 4-way block-split indexer, c1 Markov drafter |

<details>
<summary>Earlier releases (2)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **thin-15950dea268a**<br>`26-12-10` | 181.3 (183.8) | 381.5 (91.6) | 481.4 (61.1) | 590.8 (36.8) | 0.67<br>0.88 | 4.21k | 2.54M | `9865229c` | Decode indexer sharded from 12 rows, down from 24 |
| **thin-4dd8318ce0e3**<br>`26-12-07` | 187.2 (183.1) | 369.3 (91.4) | 481.8 (56.2) | 619.3 (39.0) | 0.73<br>1.08 | 4.49k | 2.54M | `ba56a8d1` | Serving profile as one image layer, decode indexer split across ranks |

</details>

<details>
<summary>Earlier measurements, before qualification receipts (8)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **16-sessions**<br>`26-12-05` | 288.3 | 622.7 | 772.8 | 973.1 | 1.96<br>23.7 | 5.52k | 2.24M | — | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,523.9 tok/s) |
| **RAM-tier**<br>`26-12-05` | 293.5 | 661.5 | 744.6 | — | 1.96<br>— | 5.38k | 2.69M | — | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,380.2 tok/s) |
| **Public-image**<br>`26-12-02` | 341.1 | 663.0 | 730.8 | — | 1.92<br>— | 5.60k | 2.90M | — | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,600.4 tok/s) |
| **Long-graphs**<br>`26-12-02` | 336.8 | 693.6 | 708.5 | — | 1.98<br>— | 5.56k | 2.98M | — | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,564.0 tok/s) |
| **512K-API**<br>`26-12-02` | 289.7 | 571.5 | 752.2 | — | 2.00<br>— | 5.42k | 2.98M | — | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,417.5 tok/s) |
| **Front-tail**<br>`26-12-02` | 323.1 | 604.1 | 709.7 | — | 1.95<br>— | 5.49k | 2.98M | — | Cached code 64K+8K (mean per-stream); cold 64K prefill (~5,490 tok/s) estimated from same-day 512K-API (5,417.5) and Long-graphs (5,564.0) on identical weights/kernels |
| **r18b**<br>`26-11-24` | 260.6 | 398.7 | 456.3 | — | 2.59<br>— | 3.74k | 2.48M | — | Cached code 64K+8K (mean per-stream); cold 60K prefill from 2026-11-23 r18b curve (3,738.2 tok/s); c8 TTFT p99 (~24.3 s) estimated from r7f Gen2 p99/p50 ratio (1.735x) |
| **r7f**<br>`26-11-16` | 265.6 | 387.6 | 404.3 | — | 2.71<br>— | 3.68k | 1.59M | — | Cached code 64K+8K (mean per-stream); cold 8K prefill (3,680 tok/s) and KV pool (1,586,372) carried from identical r7e kernels |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.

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
| **tp3** | **108**<br>+150&nbsp;MHz | **80&nbsp;GiB** | **2,236&nbsp;GB/s**<br>+162&nbsp;MHz (NDIV 70, REFRESH 24) | 225&nbsp;W | Gen3&nbsp;x16 | 640 / 512 cols |

The 126 SM card runs at NDIV 68, REFRESH 6 and +105 MHz SM offset for stability. The 64 GiB card has factory-disabled FBPAs. Across layers, the capmap assigns it 384 or 512 expert columns and assigns each 80 GiB card 512 or 640. The December 7 qualify boot with the adapter reported 4.63 GiB of KV budget per rank, and model loading took 53.08 GiB on the 64 GiB card and 68.45–68.56 GiB on the 80 GiB cards. [Boot audit][boot-audit]

## Method, caveats and repository map

- **Method** ([Notes][notes] · [Benchmark archive](bench/results))
  - `## Numbers` comes from one 2026-12-15 UTC qualify run of sonde-llm 0.1.0 on the served image (base model, no LoRA adapter). The same receipt fed the image's promotion and this README's numbers, charts, card and progression row.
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
[qualify-json]: bench/results/2026-12-17-dsv41-1214-wave1/qualify.json
[qualify-txt]: bench/results/2026-12-13-wave10b/qualify.txt
[gate-txt]: bench/results/2026-12-17-dsv41-1214-wave1/gate.json
[boot-audit]: bench/results/2026-12-15-dsv41-1214-10split-fused/boot-audit.json
[notes-1205]: bench/results/2026-12-05-sixteen-sessions/NOTES.md
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[ft-notes]: bench/results/2026-12-02-front-tail/NOTES.md
[quality]: bench/results/2026-12-02-front-tail/quality.json
[tb41]: bench/results/2026-12-16-terminal-bench-4-1/summary.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
[tb4-notes]: bench/results/2026-12-04-terminal-bench-4/NOTES.md
