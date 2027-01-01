# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2027-01-01](docs/img/recipe-card-611d6cff.png)

<!-- sonde-llm:card:end -->

Serving configuration, vLLM image overlay, launch scripts, and benchmarks for DeepSeek-V4.1-Flash-1214 on four NVIDIA CMP 170HX cards.

**Goal.** Run up to sixteen concurrent coding agents on four CMP 170HX cards and 64 GB of host RAM, balancing quality, speed, and concurrency.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`238.0 GiB` VRAM incl. runtime + `203 GB` official MXFP8 Engram tables on NVMe)
    - [FITQ 2.0 3.25 bpw Healed](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) routed experts across all 40 layers (`L00–L39`, adaptive 3.0–3.5 bpw)
    - Official attention, shared experts, head, DSpark drafter, and Engram tables
  - Paired with the checkpoint’s own DSpark drafter
- **Engine** ([Dockerfile](Dockerfile) · [Patch series](docs/PATCHES.md))
  - [vllm/vllm-openai:v0.34.0](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.34.0) (`TP=4`) extended with our pinned GHCR overlay:
    - Custom SM80 kernels: zero-spill FITQ 2.0 decode/prefill with 16-bin SMEM prefill tile packing, CuTe sparse MLA and SM80 manifold hyper-connection (`mHC`), 4,096-token boundary prefill overlap, asymmetric L2 output projection, hoisted-K balanced indexer, and Coupled Stateless Gumbel-Max top-p (`T_d_scale=0.70`)
    - PCIe Gen3 collectives and IO: INT8 true-ring all-reduce, BAR1 P2P & Zero-SM Copy-Engine DMA all-gather, RAM-pinned L1 Engram scales with overlapped draft prefetch, 3-tier KV control plane, and varlen `c1–c16` FULL graphs to `786,432` tokens
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **786,432** tokens per request (`768K`, input plus output)
  - **16** concurrent slots (`c1–c16` wide FULL decode graphs across the full window)
  - **5,254,572** GPU FP8 MLA KV tokens (`6.68×` window, `5.01×` 1M) plus **4.71M** host-RAM L2 and **~43.5M** NVMe L3 KV tiers
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, calibrated verification width, Coupled Stateless Gumbel-Max sampling at `T_d_scale=0.70`, and prompt-seeded draft bridge)
  - Prefix caching with host-RAM and NVMe KV tiers, 1:1 fair prefill with short-waiter reserve
  - On-demand CPU-offloaded vision, reasoning and tool calls with `<think>` budget guardrails and post-`</think>` dynamic 1-step loop-breaker, plus optional `-ablit` rank-1 LoRA

## Numbers

Measured on 2027-01-01 UTC at `225 W`/card (`T=1.0, top_p=0.95`, thinking off on fresh prompts and thinking on for deep 128K) on FITQ 2.0 `3.25 bpw` F6 (`M=4096`, `sha256:707efb11`, optional rank-1 `-ablit` LoRA mounted alongside unmodified base). [Qualify receipt][qualify-json] · [Gate report][gate-txt] · [768K check][ctx768k] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (`64K` cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg?v=1e177e30" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=403eab37" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 752K tokens" width="49%" />
</p>

<!-- sonde-llm:numbers:start variant=base receipt=bench/results/2027-01-01-dsv41-1214-fitq2-f6/qualify.json -->

Measured 2027-01-01 with sonde-llm 0.1.12 in qualify mode on `deepseek-v4.1-flash-4x-cmp170hx@sha256:707efb1118b2905358259577081bedee1abf70b562439d0e03a343e83e2c40e8`, variant `base`, receipt sha256 `83db63a8`.

| KL report | Reference | Mean KL (nats) | Top-1 agreement | Status |
| --- | --- | ---: | ---: | --- |
| kl | deepseek-ai/DeepSeek-V4.1-Flash-1214 (1214-official-mxfp4-ref-sampled-v2) | 0.0094 | 97.12 % | PASS |

<details>
<summary>Fresh prompts and cached code full table (2027-01-01 UTC)</summary>

| Cell | Requests | Decode p50 (tok/s) | Decode p10 (tok/s) | Decode aggregate (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor · 1 stream | 12 | 239.8 | 180.9 | 245.5 | 227.0 | 0.34 / 0.35 | 11.9 |
| Floor · 4 streams | 40 | 122.7 | 100.9 | 485.5 | 448.8 | 0.44 / 1.36 | 18.3 |
| Floor · 8 streams | 40 | 86.3 | 67.8 | 682.0 | 605.7 | 0.46 / 2.83 | 24.9 |
| Floor · 16 streams | 40 | 54.5 | 45.9 | 858.7 | 754.4 | 0.69 / 5.69 | 32.6 |
| Floor (deep · 128K) · 1 stream | 8 | 199.5 | 191.4 | 205.6 | 181.4 | 0.65 / 0.77 | 12.4 |
| Floor (deep · 128K) · 8 streams | 16 | 94.3 | 86.6 | 740.0 | 631.5 | 0.92 / 3.28 | 22.6 |
| Floor + long context · 16 streams | 43 | 53.4 | 45.3 | 836.7 | 735.2 | 0.71 / 5.15 | 33.7 |
| Ceiling · 1 stream | 1 | 373.3 | 373.3 | 373.3 | 348.2 | 0.40 / 0.40 | 12.6 |
| Ceiling · 16 streams | 16 | 91.4 | 88.4 | 1,459.4 | 1,323.8 | 1.79 / 3.32 | 29.0 |

Decode p50 and p10 are per-stream rates (tokens after the first over first-to-last frame time). Decode aggregate sums concurrent stream rates while all streams decode together. Burst is total generated tokens over cell wall time, including prefill and queueing. TTFT is time to the first output frame; request time is TTFT p50 plus median generated tokens over decode p50. Early stops are answers that ended before max tokens.

</details>

<details>
<summary>Prefill and decode at depth full table (2027-01-01 UTC)</summary>

| Depth | Prompt tokens | TTFT p50 (s) | Prefill (tok/s) | Decode p50 (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 4K | 4,153 | 0.76 | 5,434.9 | 191.6 |
| 8K | 8,241 | 0.71 | 5,832.0 | 212.2 |
| 16K | 16,449 | 1.02 | 8,127.7 | 178.2 |
| 32K | 32,872 | 1.67 | 9,848.1 | 204.2 |
| 64K | 65,714 | 2.80 | 11,776.9 | 176.6 |
| 128K | 131,289 | 5.46 | 12,010.5 | 178.2 |
| 256K | 262,429 | 10.6 | 12,401.3 | 181.7 |
| 512K | 524,653 | 22.3 | 11,784.0 | 202.6 |
| 752K | 769,841 | 23.1 | 10,633.5 | 171.3 |

</details>

<!-- sonde-llm:numbers:end -->

### Quality against official

End-to-end live-server `sonde-llm kl` against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` on chat-templated `sampled/v2` (`3,752` completion tokens across 7 domains including 6K–7.4K sparse attention and tool calls, top-20, FP8 KV; [sampled/v2 report][kl-v2-json] · [Wave 10 raw frozen report][kl-json]), paired with weight-only `fitq eval` ([HF quant card](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw)):

![Teacher-forced KL divergence of served FITQ 2.0 3.25 bpw F6 against official DeepSeek-V4.1-Flash-1214 on chat-templated sampled/v2: 0.0094 nats mean KL, 97.12% top-1 agreement, 2/2,546 high-confidence flips (p >= 0.90), 4/3,117 margin >= 1 nat flips](docs/img/kl.png?v=0835475d)

| Measurement (served `FITQ 2.0 3.25 bpw` 40L + F6) | Forward KL | Top-1 | Code KL / Top-1 | HC flips (`p ≥ 0.90`) |
| --- | ---: | ---: | ---: | ---: |
| **Live TP=4 vLLM (`sampled/v2`, 3,752 chat tokens, FP8 KV)** | **0.0094** | **97.12%** | **0.0013 / 99.41%** | **2 / 2,546** |
| Weight-only (`fitq eval`, 90.1K dynamic-A8 tokens, BF16 KV) | `0.0090` | `97.30%` | `0.0026 / 98.92%` | `5 / 58,768` |

<details>
<summary>Cross-checkpoint comparison on legacy raw frozen corpus (1,648 BOS-less tokens, FP8 KV)</summary>

| Checkpoint (live TP=4 vLLM, identical raw corpus) | Forward KL | Top-1 | Code KL / Top-1 | GPU KV pool |
| --- | ---: | ---: | ---: | ---: |
| **FITQ 2.0 `3.25 bpw` 40L (Wave 10, identical target weights/logits)** | **0.0251** | **94.96%** | **0.0121 / 97.10%** | **4.98M** |
| Wave 16 (`10-split`, prior public) | 0.0244 | 94.72% | 0.0140 / 96.91% | 4.82M |
| Optional `-ablit` (`NEAR-AI r=1 wo_b`) | 0.0287 | 94.36% | 0.0131 / 97.28% | 4.84M |

Raw-corpus totals include a `0.37–0.61` nat `pos 1..5` startup spike shared by all runs because the model sets `add_bos_token: false` (`pos 51+` steady-state KL is `0.0089`, matching `sampled/v2`).

</details>

- **Live serving fidelity (`FITQ 2.0 3.25 bpw` + F6):** `sampled/v2` live TP=4 vLLM (`0.0094` nats, `97.12%` top-1, `0.0010` tools, `0.0013` code, `2 / 2,546` HC flips at `p ≥ 0.90`; card shows `4 / 3,117` at `margin ≥ 1 nat`) matches weight-only `fitq eval` (`0.0090`) and keeps `c8` fused-decode numerics `WITHIN_FLOOR` ([Numerics][numerics-json]).
- **Terminal-Bench (earlier checkpoints):** 4.1 (`1214`, Dec 16 `10-split` FITQ 1.0) scored **54.0%** (`34 / 63` CPU; [Summary][tb41]) vs `61.1%` official; 4.0 (Dec 4 `1017`) scored **44.4%** vs `42.3%` ([Summary][tb4]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-txt] · [768K check (Dec 20)][ctx768k]): **836.7 tok/s** across 16 streams with long-context load; `128K`/`256K`/`512K` prefill hits **`12.01k`/`12.40k`/`11.78k tok/s`**; **`0.24 s`** warm TTFT (`15.0 ms/img`) on 16 screenshots.
- **Host-RAM KV tier (Dec 5 measurement)** ([KV notes][kv-notes] · [Evidence][evidence]): **1.51 s** to restore 300K from host RAM (`60–78 s` cold on Dec 5 stack); 12× 250K at `c8` hit **100%** cache on turns 2–3.
- **Verification gate** ([Gate report][gate-txt] · [Numerics][numerics-json]): **89 / 89** strict checks passed (incl. `tools-repetitive-write`; `0` fail/warn/Xids/ECC; `c8` decode numerics `WITHIN_FLOOR` at `0.00251` KL, `98.43%` top-1).

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with BAR1 P2P access, 64 GB host RAM, and ~760 GB free NVMe (when excluding the standalone `int8row` Engram shards from the FITQ2 download).

```sh
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:707efb1118b2905358259577081bedee1abf70b562439d0e03a343e83e2c40e8
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw --revision 9879873a --exclude "model-00064*" "model-00065*"
# Launch with the flags and env in config/served.json (see docs/REPRODUCING.md)
```

For rebuilding from source or mounting the optional MIT-licensed rank-1 `-ablit` LoRA ([NEAR-AI adapter](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1), `0.83 MB`, `wo_b`), see [docs/REPRODUCING.md](docs/REPRODUCING.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server keeps `drop_thinking=false` by default to retain prior reasoning turns.

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](Dockerfile) · [patches](docs/PATCHES.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **FITQ 2.0 3.25 bpw F6 (`sha256:707efb11`, 2027-01-01)** ([Qualify][qualify-json] · [KL][kl-v2-json] · [Image](bench/results/2027-01-01-dsv41-1214-fitq2-f6/publish.json)): Prefill MoE-TETRIS 16-bin SMEM tile packer, `MHC_F5_CTAS=40`, and `DraftBridge v2` on Wave G2 (`5.25M` KV, `c1 245.5 +9.1%`, `c8 682.0 +2.2%`, `prefill 16K–752K` `+2.3..+13.6%`, `89/89` PASS)
- **FITQ 2.0 3.25 bpw G2 & F5 (`2026-12-31`)** ([G2](bench/results/2026-12-31-dsv41-1214-fitq2-g2/qualify.json) · [F5](bench/results/2026-12-31-dsv41-1214-fitq2-f5/qualify.json)): post-`</think>` 1-step loop-breaker for tool JSON, 1:1 fair prefill with short-waiter reserve, SM80 mHC F5, and overlapped draft Engram prefetch
- **FITQ 2.0 3.25 bpw F4 & G1 (`2026-12-30–31`)** ([F4](bench/results/2026-12-31-dsv41-1214-fitq2-f4/qualify.json) · [G1](bench/results/2026-12-30-dsv41-1214-fitq2-g1/qualify.json)): RAM-pinned L1 Engram scales, Zero-SM CE-DMA all-gather, hoisted-K indexer, `PREFILL_OVERLAP_V4`, and `<think>` budget guardrails
- **Earlier waves (`2026-10-19 – 2026-12-30`):** F3, AB1, Coupled Gumbel-Max (`CG1`), FITQ 2.0 Waves 6–10, and archive in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![DeepSeek serving history from November 16 to January 1, with decode at 1, 4, 8 and 16 streams, time to first token, prefill, GPU KV capacity and KL](docs/img/release-history.svg?v=eb27c360)

Hollow points are legacy cached-code summaries; solid points (Dec 7 – Jan 1) are fresh-prompt qualifications (`T=1.0, top_p=0.95` from Dec 27 onward). [Wide PNG](docs/img/release-history-wide.png?v=18b92c0f) · [Wide SVG](docs/img/release-history-wide.svg?v=8fd19dd0) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **2027-01-01-fitq2-f6**<br>`27-01-01` | 245.5 (239.8) | 485.5 (122.7) | 682.0 (86.3) | 858.7 (54.5) | 0.34<br>0.69 | 10.3k | 5.25M | `83db63a8` | Wave F6: Prefill MoE-TETRIS (16-bin SMEM tile packer) + MHC_F5_CTAS=40 + DraftBridge v2 on Wave G2 (5.25M KV, c1 245.5 +9.1%, c8 682.0 +2.2%, prefill 16K-752K +2.3..+13.6%, 89/89 PASS) |
| **2026-12-31-fitq2-g2**<br>`26-12-31` | 225.1 (232.2) | 495.0 (126.6) | 667.6 (87.5) | 860.0 (54.5) | 0.34<br>0.71 | 9.71k | 5.25M | `2d6c36e3` | Wave G2 on F5: post-</think> dynamic 1-step loop-breaker (penalizes repeating token at repeat #4 instead of hard-aborting streaming tool-call JSON; 5.25M KV, c8 667.6 tok/s, c16 860.0 tok/s, 88/88 PASS) |
| **2026-12-31-fitq2-f5**<br>`26-12-31` | 230.8 (236.7) | 505.5 (134.1) | 651.7 (81.8) | 853.4 (56.3) | 0.34<br>0.68 | 10.2k | 5.25M | `03e854f1` | Wave F5 (M=4096): 1:1 fair prefill interleaving + short-waiter reserve, SM80 mHC F5 CUDA C++ (CTAS=20), overlapped draft Engram prefetch (5.25M KV, +6.5% c4, +5.6% c8/c16, 2.75x faster prefill contention, 88/88 PASS) |
| **1214-fitq2-f4**<br>`26-12-31` | 241.1 (255.9) | 474.7 (121.4) | 616.9 (76.4) | 808.4 (51.7) | 0.34<br>1.07 | 9.82k | 5.23M | `25106c26` | FITQ 2.0 3.25 bpw 40L F4 (M=4096): pinned L1 Engram scales, CE-DMA AG, V4 overlap (+15% 256K prefill, 1,514 ceil@c16) |
| **1214-fitq2-g1**<br>`26-12-30` | 236.8 (234.7) | 475.5 (118.2) | 647.8 (79.8) | 808.7 (50.3) | 0.35<br>1.01 | 9.11k | 5.23M | `0ab32b03` | FITQ 2.0 3.25 bpw 40L G1 (M=4096): F3 + server-side <think> reserve/loop guardrails (0 ms overhead) |

<details>
<summary>Earlier releases (19; workload changed: floor_deep.concurrency)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-fitq2-f3**<br>`26-12-30` | 236.1 (229.2) | 476.4 (119.0) | 642.2 (77.7) | 803.7 (51.3) | 0.35<br>0.69 | 9.62k | 5.23M | `70bf8894` | FITQ 2.0 3.25 bpw 40L F3 (M=4096): V3 overlap, wo_a A3a, D2 KV (10.1k@752K +35%, 1,503 ceil@c16) |
| **1214-fitq2-ab1**<br>`26-12-29` | 239.4 (246.2) | 480.7 (128.5) | 633.4 (77.3) | 812.6 (51.0) | 0.47<br>0.79 | 7.76k | 5.53M | `3e2197f6` | FITQ 2.0 3.25 bpw 40L AB1: CG1 + shared workspace (5.53M KV +11.6%), 3.58x 512K/752K decode rescue, KV store pacer |
| **1214-fitq2-cg1**<br>`26-12-29` | 231.9 (245.6) | 462.0 (114.2) | 629.4 (78.4) | 801.3 (50.9) | 0.52<br>0.83 | 7.15k | 4.95M | `031a01f7` | FITQ 2.0 3.25 bpw 40L CG1: Wave 10 + clean-room Coupled Stateless Gumbel-Max (T_d=0.70, Philox4x32-10, 0.000% KL bias, 0.000 ms overhead) |
| **1214-fitq2-w10**<br>`26-12-28` | 233.8 (224.5) | 463.2 (116.4) | 623.3 (75.5) | 807.2 (50.7) | 0.49<br>0.85 | 7.77k | 4.98M | `00a76aa6` | FITQ 2.0 3.25 bpw 40L Wave 10: 0-VRAM in-place mHC decode & prefill CuTe, D=512 split sparse prefill V3, surgical all-7 FITQ2 prefill, 0-VRAM chunked true-ring INT8 V6 (M<=1024) & P2P AG V3 (<=512 KiB), 512 MiB/store Engram row cache |
| **1214-fitq2-w8**<br>`26-12-28` | 226.0 (226.1) | 454.8 (116.0) | 630.7 (78.3) | 787.7 (50.0) | 0.58<br>0.71 | 7.30k | 4.99M | `eafb134f` | FITQ 2.0 3.25 bpw 40L Wave 8: CUDA Split-V top-p, bit-exact indexer FP8 ALU, Dense .cg flag, Engram L1->L14 chain |
| **1214-fitq2-w6**<br>`26-12-27` | 228.7 (234.8) | 448.6 (111.8) | 589.0 (74.5) | 749.2 (47.0) | 0.54<br>0.79 | 7.27k | 4.99M | `c4c1a292` | 1214 FITQ 2.0 3.25bpw Healed Option A Wave 6 + ctx768k (100% FITQ 2.0 L00-L39 experts, W9b --use_fast_math 0-spill mB7 decode, native int32 topk_ids, 0-gpu_memset L20 TopK v2, in-place BF16 inv_rope, balanced capmap 4.99M GPU KV, T=1.0 p=0.95) |
| *Workload changed between the rows above and below (floor\_deep, generator, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave16**<br>`26-12-24` | 232.0 (223.1) | 518.2 (134.9) | 697.4 (91.6) | 878.5 (54.5) | 0.52<br>0.78 | 7.46k | 4.82M | `a92d6da8` | 1214 10-split Wave 16 + ctx768k (1-launch SM80 CUDA wo_a BF16 grouped GEMM, MXFP4 W13 PAIRED_GU KS=4 I=640/384, true-ring INT8 V5a M=16..256, FITQ PairedGU Split-K=2 + fused route/rot1024, CuTe sparse MLA L2::128B, dense MXFP8 bar5 M=48, 4.82M GPU KV) |
| **1214-wave10a**<br>`26-12-23` | 238.1 (238.2) | 483.4 (126.6) | 641.5 (84.2) | 834.9 (53.0) | 0.51<br>0.74 | 7.36k | 4.82M | `1ee00f00` | 1214 10-split Wave 10A + ctx768k (100% bit-exact BAR1 P2P IPC AllGather V2 <=256 KiB + CuTe DSL sparse MLA decode + overlapped CuTe DSL mHC + 4x-sharded TC Markov + Engram lookahead=2 + dense MXFP8 SwiGLU M<=32, 4.82M GPU KV) |
| **1214-wave9c**<br>`26-12-23` | 244.4 (255.1) | 470.6 (118.4) | 629.8 (78.7) | 824.7 (51.1) | 0.54<br>1.02 | 7.32k | 4.82M | `ca3cd715` | 1214 10-split Wave 9C + ctx768k (CuTe DSL sparse MLA decode + overlapped CuTe DSL mHC stream + 4x-sharded TC Markov + cross-chunk Engram lookahead=2 + dense MXFP8 SwiGLU M<=32, 4.82M GPU KV) |
| **1214-wave8d**<br>`26-12-21` | 212.1 (222.3) | 455.4 (117.0) | 608.0 (76.1) | 784.6 (46.9) | 0.54<br>0.86 | 6.71k | 4.84M | `c72f3e55` | 1214 10-split Wave 8D + ctx768k (0-spill bit-exact sparse decode v3 partial+single-pass, Engram row_store_v2 parallel pread + L14 decode deferral, mxfp4-v2-r4 PAIRED_GU KS=1/TW=1, zero-KV-loss straggler capmap, hoisted MQA K-reuse, L20 SM-weighted TP4 sharding, 4.84M GPU KV) |
| **1214-wave7b**<br>`26-12-21` | 214.5 (211.0) | 453.0 (116.3) | 619.0 (76.3) | 773.4 (50.9) | 0.52<br>0.88 | 6.53k | 4.84M | `c7ca7058` | 1214 10-split Wave 7B + ctx768k (cut-through kTrueRing INT8 Block-16 all-reduce at M=20..48, zero-sync SM80 radix prefill top-k, 4.84M GPU KV) |
| **1214-wave6b**<br>`26-12-21` | 204.9 (202.7) | 443.9 (115.8) | 595.8 (76.8) | 753.2 (47.3) | 0.60<br>0.90 | 6.53k | 4.84M | `ef98d35d` | 1214 10-split Wave 6B + ctx768k (1M compact u64 cand reader, K-reuse MQA, hoisted predecode, RETAIN_COMPRESSED_KV 38->4 gathers, packed u8[264] Engram FP8 AG, 4.84M GPU KV) |
| **1214-wave5f**<br>`26-12-20` | 209.9 (194.0) | 442.0 (108.8) | 579.1 (74.0) | 739.4 (47.4) | 0.59<br>0.79 | 5.89k | 4.84M | `8f932b73` | 1214 10-split Wave 5f + ctx768k (SM80 sparse prefill v2, exact-FP32 MXFP8 prefill dequant, zero-sync BF16-radix sampled top-p, 0-spill FITQ k128, CUDA split-list Marlin prefill, embed dedup, M48 ksplit_nobarrier, static multi-CTA topk_u64, 4.84M GPU KV) |
| *Workload changed between the rows above and below (floor\_long.context\_tokens, prefill.depths): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave3d**<br>`26-12-20` | 217.1 (224.6) | 432.4 (111.5) | 587.3 (73.6) | 733.2 (47.8) | 0.56<br>0.87 | 5.65k | 4.83M | `9efddaa8` | 1214 10-split Wave 3d + ctx768k (one-pass CUDA K-gather, Split-K Ozaki-3 hc_prenorm_gemm, 1-AG static-buf Engram WKV, zero-sync Triton greedy direct, 768K c16 wide graphs) |
| **1214-wave2**<br>`26-12-20` | 197.1 (195.5) | 431.5 (110.2) | 572.1 (72.3) | 734.0 (44.8) | 0.58<br>0.79 | 5.31k | 4.84M | `9c407328` | 1214 10-split Wave 2 (c16 wide FULL graphs, fitq-shared-prep, INT8 prefill DMA, indexer_tp_shard_min_rows=1024, balanced 126-SM capmap, KV NaN guard) |
| **1214-wave1**<br>`26-12-17` | 214.3 (227.6) | 431.0 (106.9) | 526.7 (68.1) | 701.8 (43.0) | 0.59<br>0.67 | 4.40k | — | `3de15414` | 1214 10-split + fused H8 + Deepinfer-SM80 (det_align_v2, moe_prefill_split, vision offload, expandable_after_kv) |
| **d64421d48b7a**<br>`26-12-15` | 211.4 (210.6) | 430.1 (107.8) | 567.4 (71.0) | 660.3 (42.2) | 0.57<br>0.91 | 4.57k | 4.53M | `0211480e` | — |
| **8302d53c02f9**<br>`26-12-15` | 213.4 (225.2) | 421.0 (108.2) | 539.4 (70.0) | 692.6 (43.6) | 0.74<br>0.95 | 4.47k | 4.59M | `7b372b5c` | — |
| **thin-4dd8318ce0e3**<br>`26-12-15` | 206.7 (226.2) | 401.9 (102.9) | 527.2 (67.2) | 634.0 (40.6) | 0.71<br>1.03 | 4.37k | 3.17M | `d6abfeb7` | — |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Four NVIDIA CMP 170HX (GA100), memory-unlocked (`3 × 80 GiB` + `1 × 64 GiB` = `304 GiB` HBM2e, 108/126 SMs, driver 615.71.09)</li><li>PCIe Gen3 x16 per card, <strong>PCIe P2P enabled</strong> via BAR1 P2P driver, `225 W` cap (`170tune`: `1,865–2,237 GB/s` HBM2e)</li></ul> |
| Host and memory | <ul><li>AMD EPYC 7371 (16 cores, 4 NUMA dies, one TP worker per die), `64 GB` DDR4-2667</li><li>Two Samsung 970 EVO Plus 2 TB NVMe drives in RAID0 (`6.5 GB/s`, model shards and `203 GB` Engram tables; <a href="docs/CONFIGURATION.md#host-and-os-tuning">host tuning</a>)</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from one 2027-01-01 UTC `sonde-llm` qualify run (`T=1.0, top_p=0.95`) on `sha256:707efb11`, feeding the card, charts, and progression row ([Notes][notes] · [Benchmark archive](bench/results))
- **Prefill ramp and fresh prompts:** from 8K onward each ramp step appends to the cached prefix of the step before; fresh-prompt cells use a new prefix per request
- **Run-to-run variation:** greedy decode does not repeat bit-for-bit across runs (`±2.1–2.6%` c4/c8 step spread); daily qualifications mount the optional `-ablit` adapter alongside the base model ([Reproducing](docs/REPRODUCING.md))
- **Repository map**
  - **Config and launch:** [Serving config](config/served.json) · [Launcher](scripts/serve.sh) · [Switches](docs/CONFIGURATION.md) · [Gotchas](docs/GOTCHAS.md)
  - **Build and benchmarks:** [Build guide](docs/REPRODUCING.md) · [Patches](docs/PATCHES.md) · [History](docs/HISTORY.md) · [Benchmark archive](bench/results) · [Third-party licences](THIRD_PARTY.md)

Original recipe work uses the [MIT licence](LICENSE). Third-party code and model assets carry their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) (including `vllm-exl3` under AGPL-3.0-only and A4NX kernels under Apache-2.0).

[notes]: bench/results/2026-12-15-dsv41-1214/NOTES.md
[qualify-json]: bench/results/2027-01-01-dsv41-1214-fitq2-f6/qualify.json
[gate-txt]: bench/results/2027-01-01-dsv41-1214-fitq2-f6/gate.json
[numerics-json]: bench/results/2027-01-01-dsv41-1214-fitq2-f6/numerics.json
[kl-json]: bench/results/2026-12-28-dsv41-1214-fitq2-w10/kl.json
[kl-v2-json]: bench/results/2027-01-01-dsv41-1214-fitq2-f6/kl.json
[ctx768k]: bench/results/2026-12-20-dsv41-1214-wave3d/ctx768k-results.json
[boot-audit]: bench/results/2027-01-01-dsv41-1214-fitq2-f6/boot-audit.json
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[tb41]: bench/results/2026-12-16-terminal-bench-4-1/summary.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
