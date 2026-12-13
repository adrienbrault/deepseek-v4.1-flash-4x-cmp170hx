# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2026-12-13](docs/img/recipe-card-37b727cc.png)

<!-- sonde-llm:card:end -->

Serving configuration, image sources, launch settings and benchmarks for DeepSeek-V4.1-Flash-1017 on four NVIDIA CMP 170HX cards.

**Goal.** Run up to sixteen concurrent coding agents on four CMP 170HX cards and 64 GB of host RAM, balancing quality, speed, and concurrency.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (251.8 GiB VRAM with model buffers + 203 GB Engram tables on NVMe)
    - Official MXFP4 routed experts on 17 layers (all 10 front layers L00–L09 plus core layers L24–L26, L28–L29, L31–L32)
    - [Matt Belli's FITQ 1.0 SyAv 3.0 bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) routed experts on the remaining 23 layers (L10–L23, L27, L30, L33–L39)
    - Official attention, shared experts, head and Engram tables
  - Paired with the checkpoint's own DSpark drafter
- **Engine** ([Dockerfile](Dockerfile) · [Patch series](docs/PATCHES.md))
  - [vllm/vllm-openai:v0.34.0](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.34.0) (TP4) with our patch series, published as a pinned GHCR image:
    - Custom SM80 register-direct MXFP4 decode (hybrid `mxfp4_decode_v2` r3, `SMEM=0`, zero spills) and zero-spill FITQ 1.0 SyAv r2 (`Codebook=5`) fused MoE kernels on an asymmetric capmap, plus custom SM80 dense MXFP8 (`dense-mxfp8` on target + DSpark) and packed top-K (`topk-u64`)
    - PCIe Gen3 true-ring all-reduce with asymmetric `8:drafter` ring-DMA pacing, packed layer-20 AllGather (5.9–7.5× smaller), and GPU rank voting
    - Full and piecewise mixed CUDA graphs, uniform-decode metadata prep CUDA graphs (`DSV41_PREP_GRAPH=1`), compact top-K + block-split indexer, policy-capped DSpark drafting, fair prefill, and scheduler repetition detection (`2,32,16`)
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers, NVMe-backed Engram inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **524,288** tokens per request (input plus requested output)
  - **16** concurrent slots
  - **3,474,422** FP8 MLA KV tokens on the GPUs (6.63× window) plus **4,709,376** in an 8 GiB host-RAM L2 tier and **~43.5M** in a 74 GiB persistent NVMe L3 tier
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, verification width from step costs measured on the box)
  - Prefix caching with the host-RAM KV tier, fair prefill
  - Vision inputs, reasoning and tool calls; optional per-request `-abliterated` rank-1 LoRA (not distributed)

## Numbers

Measured on 2026-12-13 UTC at a `225 W` cap per card (`T=0`, thinking off), with the optional rank-1 adapter mounted and every request on the base model name. [Qualify receipt][qualify-json] · [Full table][qualify-txt] · [Gate report][gate-txt] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode, where speculative acceptance is lowest) and a **ceiling** (67K cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 512K tokens" width="49%" />
</p>

<details>
<summary>Fresh prompts and cached code full table (2026-12-13 UTC)</summary>

**Fresh prompts (floor cells):** ~2,096-token uncached writing and reasoning prompts, 1,024 forced output tokens (`floor-long@c16` mixes one long cached stream into the 16 concurrent streams). **Cached code (ceiling cells):** ~67K cached code prompts per stream, 2,048 forced output tokens. [Full table][qualify-txt]

| Workload | Streams | Requests | Per-stream p50 (tok/s) | Aggregate decode (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 199.5 | 204.0 | 179.1 | 0.7 / 0.8 |
| Fresh prompts | 4 | 40 | 104.1 | 388.8 | 349.6 | 0.8 / 2.3 |
| Fresh prompts | 8 | 40 | 67.8 | 528.8 | 465.8 | 0.8 / 3.8 |
| Fresh prompts | 16 | 40 | 42.6 | 680.1 | 584.6 | 0.8 / 7.5 |
| Fresh + 1 long stream | 16 | 42 | 17.5 | 260.3 | 246.8 | 1.1 / 7.1 |
| Cached code (`62K`) | 1 | 1 | 310.7 | 310.7 | 286.6 | 0.6 / 0.6 |
| Cached code (`62K`) | 16 | 16 | 73.3 | 1,168.6 | 1,068.7 | 1.9 / 3.3 |

Per-stream p50 is the median rate from a request's first to last output frame. Aggregate decode sums the rates of the streams decoding together and is never a per-stream rate multiplied by concurrency. Burst is every generated token over the cell's wall time, prefill and queueing included.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-13 UTC)</summary>

One prompt grown in doubling steps from 4K to 501K tokens, each a prefix of the next, so each step prefills only the appended tokens; each step then decodes 256 tokens at one stream. [Full table][qualify-txt]

| Prompt | TTFT (s) | Appended tok/s | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| 4K | 1.2 | 3,514.4 | 167.3 |
| 8K | 1.2 | 3,505.0 | 147.5 |
| 16K | 2.0 | 4,249.1 | 150.6 |
| 32K | 3.6 | 4,604.0 | 158.3 |
| 64K | 6.9 | 4,770.8 | 165.8 |
| 128K | 14.0 | 4,732.7 | 164.3 |
| 256K | 29.9 | 4,402.7 | 155.9 |
| 501K | 71.0 | 3,551.1 | 162.3 |

Appended prefill holds **3,505–4,771 tok/s** from 4K to 501K context, and single-stream decode holds **165.8 tok/s** at 64K and **162.3 tok/s** at 501K ([Full table][qualify-txt]).

</details>

### Quality and downstream evals

Teacher-forced forward KL (nats, lower is better), top-1 agreement and next-token accuracy against official DeepSeek-V4.1-Flash logits on 102,400 positions (50 frozen rows of 2,048 tokens) ([Qualify notes][notes] · [Prior receipt][quality]).

| Checkpoint | Forward KL | Top-1 agreement | Next-token accuracy | GPU KV pool |
| --- | ---: | ---: | ---: | ---: |
| **Served (17 MXFP4 + 23 FITQ 3.0)** | **0.0321** | **93.30%** | **63.59%** | **3.48M** |
| 24 MXFP4 + 16 A4NX (prior release) | 0.0299 | 93.67% | 63.55% | 2.53M |
| LibertAI 3.5 bpw EXL3 (2026-11-30) | 0.0374 | 93.16% | 63.54% | 3.32M |

- **Tradeoff vs 24 MXFP4 + 16 A4NX** ([Qualify notes][notes])
  - **+36.0%** GPU KV pool (`2.53M → 3.44M`, 6.56× of the 524K window) and **+0.04 pp** next-token accuracy (`63.59%`, within 0.04 pp of official FP16)
  - Fresh 2K decode **+19.9%** at c1 (`165.1 → 197.9`), **+11.3%** per-stream p50 at c4 (`97.0 → 107.9`), **+5.5%** at c8 (`487.7 → 514.8`), and **+17.7%** cached-code c1 (`304.3 → 358.0`)
  - Keeps all ten front layers `L00–L09` in native MXFP4; **+0.0022** nats KL (`0.0299 → 0.0321`)
- **Terminal-Bench 4.0** (2026-12-04 UTC, 24 MXFP4 + 16 A4NX reference; [Notes][tb4-notes] · [Summary][tb4])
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
  - **0** rank-vote corrections across 20,281 steps per rank, with zero Xids and zero volatile ECC errors during the run

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with the CMP mailbox unlock and BAR1 peer access, 64 GB host RAM, and at least 700 GB free on local NVMe. The launcher serves the base model on loopback port 8001 from the pinned GHCR image.

```sh
python3 -m pip install huggingface_hub
scripts/prepare-model.sh /data/deepseek        # official + A4NX shards, SHA-256 verified
cp scripts/host.env.example scripts/host.env   # set MODEL_ROOT, OFFICIAL_ROOT, CACHE_ROOT
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:eee9a99e0f7441d20585435d99edef8a38b239bc2b84c276cc0e9d6ace710f07
scripts/serve.sh --check
scripts/serve.sh --run                          # listens on 127.0.0.1:8001
```

To rebuild the image, mount the optional adapter or change launch settings, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server sets `drop_thinking=false` by default to retain prior reasoning turns in multi-turn agent loops.

## Changes, configs, and patches applied

Every change to the stack and the box, newest first ([Dockerfile](Dockerfile) · [patches](docs/PATCHES.md) · [all switches](docs/CONFIGURATION.md) · [history](docs/HISTORY.md)):

- **Prep-graph decode capture + register-direct MXFP4 r3 + repetition detection (2026-12-13)** ([Qualify notes][notes] · [Published image](bench/results/2026-12-13-wave10/publish.json))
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
- **Public GHCR image, base-only default (2026-12-02)** ([Notes](bench/results/2026-12-02-public-image/NOTES.md))
  - Spec-Bench **355.1** c4 and **484.7** c8, 300K decode **276.7 tok/s**, KV pool **2.90M**
- **Long-context decode graphs (2026-12-02)** ([Notes](bench/results/2026-12-02-long-decode/NOTES.md) · [Patch 0031](patches/vllm/0031-c8-long-decode-graphs.patch))
  - 300K decode **27 → 273 tok/s** with FULL graphs for small decode batches above 262K; KV pool **2.98M**
- **Solo prefill + 512K API budget (2026-12-02)** ([Checks](bench/results/2026-12-02-512k-api/production.json))
  - Eager solo prefill between mixed graph sizes, **5.4k tok/s** cold prefill, enforced 524,288-token admission
- **Front-and-tail 24 MXFP4 + 16 A4NX + piecewise graphs (2026-12-02)** ([Notes][ft-notes] · [Quality][quality])
  - Quality: forward KL **0.0374 → 0.0299** (−20.1%)
  - Speed: Spec-Bench **+15.3%** c4 and **+18.5%** c8; KV pool **−10.4%** (`3.32M → 2.98M`)
- **r18g-vote — LibertAI 3.5 bpw EXL3 + rank voting (2026-11-30)**
  - Quality: KL `0.0626 → 0.0374`; K4 tensor-core kernels and mode-3 GPU rank voting; KV pool **3.32M**
- **r18f — four Gen3 x16 links + strict NUMA (2026-11-28)**
  - All four cards at Gen3 x16 with per-rank NUMA membind; cold prefill **~4.9k tok/s**
- **r18d / r18e — per-SKU sparse tables, capmap, 225 W (2026-11-27)**
  - 108/126-SM sparse tables, `384`/`512`/`640` MoE capmap, power cap `175 → 225 W`; KV pool **8.51M** (3.4×)
- **Fuse unlock + PCIe Gen3 (2026-11-26)**
  - `74 → 108/126` SMs and `3 × 80 GiB + 1 × 64 GiB` (**+48 GiB** VRAM), PCIe Gen3 boot walk
- **r18b — vLLM 0.34.0 rebase (2026-11-24)** ([Headline](bench/results/2026-11-24-current-r18b-headline/NOTES.md))
  - Fair prefill, half-share prefill and adaptive c8 verify cap; long-context code **+12.9%**; KV pool **2.48M**
- **r7f — Fixed640 MoE and bounded indexer (2026-11-16)** ([Headline](bench/results/2026-11-16-current-r7f-headline))
  - Rows-family kernels, eager prefill MoE and a 52 GiB container cap; first full headline
- **r6 — PCIe x4 → x16 rework (2026-11-10)**
  - AC-coupling capacitor rework on all four cards (Gen2 x16); fused dispatch and row stats
- **Host CPU and RAM (2026-11-02)**
  - EPYC 7401P → 7371 and 64 GB DDR4-2667 across all eight channels
- **BAR1 P2P + true-ring (2026-10-28)**
  - Custom BAR1 P2P driver (P2P and IPC across all six GPU pairs) and PCIe true-ring all-reduce
- **Base — initial bring-up (2026-10-19)** ([Historical measurements](bench/results))
  - `4 × 64 GiB` (74 SMs), PCIe Gen2 x4, 175 W, 170tune overclock, NVMe RAID0 Engram, EAQ 2.9 bpw EXL3

## Progression across served configurations

![DeepSeek serving history from November 16 to December 13, with decode at 1, 4, 8 and 16 streams, time to first token, prefill and GPU KV capacity](docs/img/release-history.svg)

Hollow dashed points are legacy cached-code summaries (64K+8K, mean per-stream decode, cold prefill). Two gaps are estimated and flagged in their JSON descriptions: `r18b` c8 TTFT p99 (`~24.3 s`) and `Front-tail` cold 64K prefill (`~5,490 tok/s`); `r7f` cold 8K prefill (`3,680 tok/s`) and KV pool (`1.59M`) come from identical `r7e` kernels. Solid points (Dec 7–13) are fresh-prompt qualification receipts. [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json)

The quick start pulls the qualified December 13 Wave 10 image by digest. [December 13 Wave 10 receipt][qualify-json] · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **thin-37554ad72608**<br>`26-12-13` | 204.0 (199.5) | 388.8 (104.1) | 528.8 (67.8) | 680.1 (42.6) | 0.71<br>0.84 | 4.17k | 3.47M | `4170d4ac` | Uniform-decode prep CUDA graphs, bit-exact register-direct MXFP4 r3, scheduler repetition detection |
| **thin-6a16dfe**<br>`26-12-12` | 198.4 (196.3) | 405.8 (96.3) | 530.2 (64.9) | 662.8 (42.7) | 0.77<br>1.27 | 4.33k | 3.48M | `ebe11c94` | FITQ r2 zero-spill kernels, 3-tier NVMe L3 KV, DSpark dense-mxfp8, packed L20 AG, 8:drafter ring-DMA pacing |
| **thin-d65ed99e9392**<br>`26-12-12` | 197.9 (205.6) | 401.9 (107.9) | 514.8 (63.4) | 639.9 (40.7) | 0.64<br>0.88 | 4.38k | 3.44M | `d96ad3ad` | FITQ 1.0 SyAv 3.0 bpw hybrid (17 MXFP4 keeping L00–L09 + 23 FITQ) on SM80 TP4 capmap |
| **thin-6473df9ea00a**<br>`26-12-12` | 165.1 (167.4) | 394.1 (97.0) | 487.7 (60.3) | 626.2 (38.3) | 0.69<br>1.07 | 4.25k | 2.53M | `483578d4` | SM80 mxfp4_decode_v2, dense-mxfp8, topk-u64, compact-topk, fused L20 AG, active depth-aware verify |
| **thin-dba125623d34**<br>`26-12-11` | 170.2 (160.8) | 366.9 (90.2) | 462.6 (58.7) | 601.0 (36.3) | 0.76<br>1.20 | 4.12k | 2.54M | `bae93960` | Candidate-only decode/prefill readers, WIDE top-k, 4-way block-split indexer, c1 Markov drafter |

<details>
<summary>Earlier measurements, before qualification receipts (8)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **16-sessions**<br>`26-12-05` | 288.3 (288.3) | 622.7 (155.7) | 772.8 (96.6) | 973.1 (60.8) | 1.96<br>23.7 | 5.52k | 2.24M | — | Cold 64K prefill measured |
| **RAM-tier**<br>`26-12-05` | 293.5 (293.5) | 661.5 (165.4) | 744.6 (93.1) | — | 1.96<br>— | 5.38k | 2.69M | — | Cold 64K prefill measured |
| **Public-image**<br>`26-12-02` | 341.1 (341.1) | 663.0 (165.7) | 730.8 (91.4) | — | 1.92<br>— | 5.60k | 2.90M | — | Cold 64K prefill measured |
| **Long-graphs**<br>`26-12-02` | 336.8 (336.8) | 693.6 (173.4) | 708.5 (88.6) | — | 1.98<br>— | 5.56k | 2.98M | — | Cold 64K prefill measured |
| **512K-API**<br>`26-12-02` | 289.7 (289.7) | 571.5 (142.9) | 752.2 (94.0) | — | 2.00<br>— | 5.42k | 2.98M | — | Cold 64K prefill measured |
| **Front-tail**<br>`26-12-02` | 323.1 (323.1) | 604.1 (151.0) | 709.7 (88.7) | — | 1.95<br>— | ~5.49k (est.) | 2.98M | — | Cold 64K prefill est. from same-day 512K-API & Long-graphs |
| **r18b**<br>`26-11-24` | 260.6 (260.6) | 398.7 (99.7) | 456.3 (57.0) | — | 2.59<br>— | 3.74k | 2.48M | — | Cold 60K prefill from Nov 23 curve; c8 TTFT p99 ~24.3 s (est.) |
| **r7f**<br>`26-11-16` | 265.6 (265.6) | 387.6 (96.9) | 404.3 (50.5) | — | 2.71<br>— | 3.68k | 1.59M | — | Cold 8K prefill & KV carried from identical r7e kernels |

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
  - `## Numbers` comes from one 2026-12-13 UTC qualify run of sonde-llm 0.1.0 on the served image, started by the serving stack's own launcher with the rank-1 adapter mounted and every request on the base model name. The same receipt fed the image's promotion and this README's numbers, charts, card and progression row.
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

[notes]: bench/results/2026-12-13-wave10/NOTES.md
[qualify-json]: bench/results/2026-12-13-wave10/qualify.json
[qualify-txt]: bench/results/2026-12-13-wave10/qualify.txt
[gate-txt]: bench/results/2026-12-13-wave10/gate.txt
[boot-audit]: bench/results/2026-12-13-wave10/boot-audit.json
[notes-1205]: bench/results/2026-12-05-sixteen-sessions/NOTES.md
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[ft-notes]: bench/results/2026-12-02-front-tail/NOTES.md
[quality]: bench/results/2026-12-02-front-tail/quality.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
[tb4-notes]: bench/results/2026-12-04-terminal-bench-4/NOTES.md
