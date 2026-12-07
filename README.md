# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2026-12-07](docs/img/recipe-card-99306681.png)

<!-- sonde-llm:card:end -->

Serving configuration, image sources, launch settings and benchmarks for DeepSeek-V4.1-Flash-1017 on four NVIDIA CMP 170HX cards.

**Goal.** Run up to sixteen concurrent coding agents from one desktop box with 64 GB of host RAM and asymmetric GPU memory (`3 × 80 GiB` plus `1 × 64 GiB`). Four-way tensor parallelism distributes the model across all four GPUs with unpadded per-card expert shards, prefix caching reuses shared repository context, fair prefill schedules long appends alongside ongoing generation, and NVMe holds the 203 GB Engram lookup tables outside host RAM.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - Official [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) everywhere, except 16 middle routed-expert layers from Matt Belli’s A4NX INT8-TC shards ([`Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB`](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB)).
- **Engine** ([Serving plan](config/served.json))
  - Patched vLLM 0.34.0 (TP4), unpadded stock Marlin + A4NX INT8-TC kernels, mixed CUDA graphs, and NVMe-backed Engram.
- **Window and KV pool** ([Boot audit][boot-audit])
  - `524,288` rendered input plus requested output tokens per API request, across `16` concurrent slots sharing `2.54M` FP8 MLA KV tokens on the GPUs with the optional adapter mounted (fits nine `256K` sessions, or four `524K` plus one `256K`).
  - An 8 GiB host-RAM tier keeps `4.71M` more tokens of evicted prefixes. On December 5 it loaded a 300K prefix back in about `1.5 s`; a cold 269K prefill took `54.2 s` on December 7.
- **Enabled features** ([Served configuration](#served-configuration))
  - DSpark speculative decoding, prefix caching with the host-RAM KV tier, fair prefill, vision inputs, reasoning (`drop_thinking=false`), and tool calls.
  - **Opt-in `-abliterated` model ID:** Mount an optional rank-1 LoRA (`ADAPTER_ROOT`) to serve both the untouched base model and `-abliterated` simultaneously per request from one server with negligible VRAM overhead. The adapter is not distributed with this recipe.

## Numbers

The served release ran on December 7, 2026 UTC on image `sha256:7588e8bf4185ac4ff733924e604dee61848948423ccfafb01206ffbb2970b965`, which installs the serving profile as one layer on the December 5 published image. The serving stack's own launcher started it with the optional rank-1 adapter mounted (`gpu_memory_utilization=0.97`); every request used the base model name. All four cards ran at PCIe Gen3 x16 and 225 W. The boot held 2,537,373 GPU KV tokens beside the 8 GiB host-RAM tier, its rank-vote counter read zero corrections at 20,000 steps, and the run recorded zero Xids and volatile ECC errors. The cells come from sonde-llm 0.1.0 in qualify mode at temperature zero with thinking off, from 14:03 to 14:19 UTC. Per-stream decode is the median rate from first to last output frame; aggregate decode sums the rates of the streams decoding together and is never a per-stream rate multiplied by concurrency. [Qualify receipt][qualify-json] · [Full table][qualify-txt] · [Gate report][gate-txt] · [Notes][notes]

Fresh 2K writing and reasoning prompts with 1,024 forced output tokens, aggregate decode and median engine step: `369.3 tok/s · 23.24 ms` at c4, `481.8 tok/s · 30.50 ms` at c8, `619.3 tok/s · 45.60 ms` at c16 and `187.2 tok/s · 15.61 ms` at c1. About 66K tokens of cached code with 2,048 output tokens: `985.7 tok/s · 42.84 ms` at c16 and `275.8 tok/s · 16.27 ms` at c1. One prompt grown from 4,179 to 516,673 tokens, each step appending to the cached prefix of the one before, prefilled at `3,621–5,044 tok/s` and then decoded 256 tokens at one stream with engine steps of `15.58–19.02 ms`.

<p align="center">
  <img src="docs/img/decode.svg" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for fresh 2K prompts, fresh prompts beside one long-context stream, and cached 66K code" width="49%" />
  <img src="docs/img/prefill.svg" alt="Prefill and decode by context depth: appended prefill tok/s (left axis) and single-stream decode tok/s (right axis) from 4K to 517K tokens" width="49%" />
</p>

<!-- sonde-llm:numbers:start variant=base -->

Measured 2026-12-07 with sonde-llm 0.1.0 in qualify mode on `deepseek-v4.1-flash-4x-cmp170hx@sha256:7588e8bf4185ac4ff733924e604dee61848948423ccfafb01206ffbb2970b965`, variant `base`, receipt sha256 `ba56a8d1`. Hardware: NVIDIA CMP 170HX (65,536 MiB, 225 W) · 3 × NVIDIA CMP 170HX (81,920 MiB, 225 W) · 4x NVIDIA CMP 170HX (3x 80 GiB + 1x 64 GiB HBM2e), PCIe Gen3 x16, 225 W cap per card · AMD EPYC 7371 (16 cores), 64 GB DDR4-2667, Engram tables on NVMe RAID0 · Daily configuration: optional rank-1 LoRA mounted, requests on the base model name.

| Headline | Value |
| --- | ---: |
| 1 agent · fresh prompts | 183.1 tok/s |
| 1 agent · cached code | 275.8 tok/s |
| 1 agent · first token | 732 ms |
| 16 agents · fresh prompts, summed | 619.3 tok/s |
| 16 agents · fresh prompts, each | 39.0 tok/s |
| 16 agents · first token | 1.08 s |
| Cold prefill · 4,179 tokens | 3,919.2 tok/s |
| Append prefill · 8,322 tokens (4,096 cached) | 3,725.2 tok/s |
| Append prefill · 16,535 tokens (8,320 cached) | 4,504.4 tok/s |
| Append prefill · 33,044 tokens (16,512 cached) | 4,819.3 tok/s |
| Append prefill · 66,056 tokens (33,024 cached) | 5,037.4 tok/s |
| Append prefill · 132,006 tokens (66,048 cached) | 5,043.6 tok/s |
| Append prefill · 264,016 tokens (131,968 cached) | 4,646.0 tok/s |
| Append prefill · 516,673 tokens (263,936 cached) | 3,621.1 tok/s |

One-agent rates are per-stream decode p50 at one stream; the summed rate is the decode aggregate of the floor cell with the most streams, and each is its per-stream p50. First token is TTFT p50. These are the numbers of card-data.json, rounded the same way.

<details>
<summary>Every cell</summary>

| Cell | Requests | Errors | Prompt tokens p50 | Cached tokens p50 | Max tokens | Generated p50 | Early stops | Decode p50 (tok/s) | Decode p10 (tok/s) | Decode aggregate (tok/s) | Burst, end to end (tok/s) | TTFT p50 (s) | TTFT p99 (s) | Step p50 (ms) | Tokens per step | Prefill (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor · 1 stream | 12 | 0 | 2,114 | — | 1,024 | 1,024 | 0 | 183.1 | 137.3 | 187.2 | 165.2 | 0.73 | 0.77 | 15.6 | 2.93 | — |
| Floor · 4 streams | 40 | 0 | 2,114 | — | 1,024 | 1,024 | 0 | 91.4 | 79.1 | 369.3 | 335.8 | 0.75 | 2.21 | 23.2 | 2.61 | — |
| Floor · 8 streams | 40 | 0 | 2,113 | — | 1,024 | 1,024 | 0 | 56.2 | 49.9 | 481.8 | 430.7 | 0.73 | 3.88 | 30.5 | 2.38 | — |
| Floor · 16 streams | 40 | 0 | 2,116 | — | 1,024 | 1,024 | 0 | 39.0 | 31.7 | 619.3 | 534.8 | 1.08 | 7.16 | 45.6 | 2.24 | — |
| Floor + long context · 16 streams | 44 | 0 | 2,117 | — | 1,024 | 1,024 | 0 | 14.2 | 11.5 | 219.3 | 211.7 | 1.01 | 6.71 | 147.1 | 2.35 | — |
| Ceiling · 1 stream | 1 | 0 | 66,440 | — | 2,048 | 2,048 | 0 | 275.8 | 275.8 | 275.8 | 256.1 | 0.56 | 0.56 | 16.3 | 4.46 | — |
| Ceiling · 16 streams | 16 | 0 | 66,188 | — | 2,048 | 2,048 | 0 | 61.7 | 59.7 | 985.7 | 917.6 | 1.89 | 3.23 | 42.8 | 2.71 | — |
| Cold prefill · 4,179 tokens | 1 | 0 | 4,179 | — | 256 | 256 | 0 | 132.5 | — | — | — | 1.07 | 1.07 | 15.6 | 2.06 | 3,919.2 |
| Append prefill · 8,322 tokens (4,096 cached) | 1 | 0 | 8,322 | 4,096 | 256 | 256 | 0 | 135.5 | — | — | — | 1.13 | 1.13 | 15.8 | 2.13 | 3,725.2 |
| Append prefill · 16,535 tokens (8,320 cached) | 1 | 0 | 16,535 | 8,320 | 256 | 256 | 0 | 137.6 | — | — | — | 1.82 | 1.82 | 15.7 | 2.15 | 4,504.4 |
| Append prefill · 33,044 tokens (16,512 cached) | 1 | 0 | 33,044 | 16,512 | 256 | 256 | 0 | 150.2 | — | — | — | 3.43 | 3.43 | 15.9 | 2.39 | 4,819.3 |
| Append prefill · 66,056 tokens (33,024 cached) | 1 | 0 | 66,056 | 33,024 | 256 | 256 | 0 | 134.9 | — | — | — | 6.56 | 6.56 | 16.0 | 2.15 | 5,037.4 |
| Append prefill · 132,006 tokens (66,048 cached) | 1 | 0 | 132,006 | 66,048 | 256 | 256 | 0 | 154.9 | — | — | — | 13.1 | 13.1 | 16.3 | 2.46 | 5,043.6 |
| Append prefill · 264,016 tokens (131,968 cached) | 1 | 0 | 264,016 | 131,968 | 256 | 256 | 0 | 116.6 | — | — | — | 28.4 | 28.4 | 17.5 | 2.03 | 4,646.0 |
| Append prefill · 516,673 tokens (263,936 cached) | 1 | 0 | 516,673 | 263,936 | 256 | 256 | 0 | 128.8 | — | — | — | 69.8 | 69.8 | 19.0 | 2.42 | 3,621.1 |

Decode p50 and p10 are per-stream rates: the tokens after the first over the time from a request's first to its last output frame. Decode aggregate sums the rates of the streams decoding together, averaged over the time as many streams as the cell runs decoded at once. Burst is every generated token over the cell's wall time, prefill and queueing included: an end-to-end figure, not a decode rate. TTFT is the time to the first output frame. Early stops are answers that ended before max tokens.

</details>

<!-- sonde-llm:numbers:end -->

- **Long context and prefix reuse (2026-12-07 UTC)** ([Gate report][gate-txt])
  - **Cold prefill:** a `269,334`-token prompt reached its first token in `54.2 s` (`4,968 tok/s`); sent again, it reached it in `1.15 s` with `269,312` tokens from the prefix cache and recalled a code stated at `10%` depth.
  - **Long stream among sixteen:** with that prompt decoding beside 15 short streams of 256 tokens, aggregate decode was `182.3 tok/s` against `884.0 tok/s` for 16 short streams alone; decode graphs above `262,144` tokens cover one to eight sessions.
  - **Prefill beside decode:** while a `32,824`-token cold prompt prefilled in `10.2 s`, the 99th-percentile gap between tokens of 15 decoding streams was `402 ms` (longest `611 ms`); the 64 GiB card kept at least `1,069 MiB` free during the long prefill.
- **Verification gate (2026-12-07 UTC)** ([Gate report][gate-txt])
  - The strict gate passed `88 / 88` on the qualify boot before the bench: tool calls, reasoning history, vision inputs, the 16-agent replay, mid-stream cancellation, prefix-cache reuse, long-context concurrency, and GPU and host health.
- **Host-RAM KV tier (2026-12-05 UTC)** ([Notes][kv-notes] · [Evidence][evidence])
  - **Restores:** `300K` prefix restored from host RAM in `1.51 s` (`299,904` cached tokens, matching GPU control; `60–78 s` cold).
  - **Agent sessions:** twelve `250K` sessions at `c8` hit `100%` prefix cache on turns 2 and 3 (median turn-3 wall `12.6 s` vs `97.6 s` without single-copy offload).
- **Offline quality (2026-12-02 UTC, same weights)** ([Quality receipt][quality])
  - **Scope:** Served model weights on `102,400` jointly finite teacher-forced positions (50 frozen rows of 2,048 tokens) against official DeepSeek-V4.1-Flash logits.
  - **Forward KL:** `0.029885` nats; `93.6748%` top-1 agreement and `63.55%` next-token accuracy (official reference: `63.63%`).
- **Terminal-Bench 4.0 (2026-12-04 UTC, same weights)** ([Notes][tb4-notes] · [Summary][tb4])
  - **Score:** `42.4%` (`28 / 66` across the full suite with 3 GPU tasks skipped; `44.4%` / `28 / 63` on CPU tasks) against DeepSeek’s official FP8 Claude Code reference of `42.3%`.
  - **Setup:** Harbor + Claude Code CLI (`--effort max`, `n=6`) on the served weights and `fp8_ds_mla` KV cache; 0 failed tasks retried.

## Quick start

Prepare the model and set your storage paths in `scripts/host.env`. The launcher pulls the pinned Linux amd64 image from GHCR on first use and serves the base model on loopback. [Host prerequisites, optional adapter and launch settings](docs/REPRODUCING.md). [Public image GPU measurements][notes].

```sh
python3 -m pip install huggingface_hub
scripts/prepare-model.sh /data/deepseek
cp scripts/host.env.example scripts/host.env
scripts/serve.sh --check
scripts/serve.sh --run
```

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server sets `drop_thinking=false` by default to retain prior reasoning turns in multi-turn agent loops.

## How the configuration fits and scales

- **Front-and-tail MXFP4 placement**
  - Early layers (`0–9`) and sensitive late layers (`24–26`, `28–35`, `37–39`) stay in official MXFP4 while 16 middle layers use A4NX INT8-TC (`2.5d3.0` on `10–21`, `23`; `3.0` on `22`, `27`, `36`), preventing early residual-stream drift from amplifying through downstream routers.
  - Cuts KL by `6.1%` versus placing A4NX on layers `0–8` at the same 24-layer MXFP4 budget.
- **Unpadded asymmetric TP4 capmap (`384`/`512`/`640`)**
  - DeepSeek-V4.1-Flash’s `2,304` intermediate columns divide into 18 blocks of 128 (`5+5+5+3` or `5+5+4+4`), giving every rank an exact multiple of 128 on both MXFP4 and A4NX layers.
  - Removes Marlin’s `11.1%` uniform-TP4 padding waste (`576 → 640`), holds the `64 GiB` card at `53.08 GiB` model load against `68.5 GiB` on the `80 GiB` cards, and balances all four ranks within `0.50 ms` per decode step.
- **Full decode plus piecewise mixed CUDA graphs**
  - Full decode graphs cover `1–16` requests up to `48` tokens, and the drafter's own decode graphs up to `80` tokens; piecewise graphs capture the 40-layer non-attention body at `64`, `128`, `256`, `512` and `1024` tokens. A solo prefill between piecewise sizes uses eager execution. Thirty-two additional FULL graphs per rank cover one through eight decode sessions at up to 48 rows when context exceeds 262,144 tokens. The memory profile reserves 17 MiB per such graph plus 256 MiB, so the 64 GiB card keeps over 1 GiB free during long prefills (`1,069 MiB` lowest during a 269K cold prefill on the December 7 qualify boot, with the adapter). [Gate report][gate-txt].
  - Cuts concurrent Spec-Bench verify steps by `8.6%` at c4 and `9.5%` at c8 on the same weights.
- **Adaptive verification with measured step costs**
  - Each decode step picks a draft length of `1`, `2`, `3` or `5` from the measured acceptance and a table of step costs measured on this box at 1 to 16 decode requests ([policy](config/adaptive-verify.json)). No step verifies more than 48 decode rows, so every step stays inside the captured graphs and tuned sparse tables.
  - The fused mHC post and pre kernel covers steps of up to 64 tokens and the bounded indexer top-k steps of up to 48 rows. On the served daily, 48-row steps took `7.3%` less time than with the 32-token and 24-row limits. [December 5 notes][notes-1205].
- **Decode indexer split across the four cards**
  - From 24 decode rows, each rank scores and selects the top-512 KV positions for a quarter of the rows, and an all-gather gives every rank the same lists ([patch 0037](patches/vllm/0037-indexer-decode-row-shard.patch)). Steps below 24 rows, which include every single-session step, run the replicated indexer as before.
- **Host-RAM KV tier with one copy per block**
  - vLLM's native offload keeps blocks evicted from the GPU prefix cache in an 8 GiB `/dev/shm` region inside the 52 GiB container cap, and loads them back on a prefix hit.
  - With `max_tp_shards=1` declared on the three single-head V4.1 KV specs (patch 0032), one `233,472`-byte slot per 128-token block serves all four ranks, so 8 GiB holds `4,709,376` tokens. Without it the tier stored four copies and held about `1.19M` tokens, fewer than the GPU pool.
- **PCIe Gen3 true-ring, NVMe Engram and rank voting**
  - Custom true-ring all-reduce handles cross-die PCIe Gen3 transfers; NVMe streams the `203 GB` Engram tables inside a `52 GiB` container RAM cap.
  - Mode-3 GPU majority voting checks sampling agreement across all four TP ranks (`0` corrections at 20,000 steps on the December 7 qualify boot).

## Progression across served configurations

Qualify receipts of the served releases, newest first, from the sonde-llm runs in `bench/results`. [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Measured (UTC) | Model | Image | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | KV pool | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-07 14:03 | deepseek-v4.1-flash-1017 | thin-4dd8318ce0e3 | 187.2 (183.1) | 369.3 (91.4) | 481.8 (56.2) | 619.3 (39.0) | 0.73 | 1.08 | 2,537,373 | `ba56a8d1` |

Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at that concurrency. Receipt is the first eight hex digits of the receipt file's sha256.

<!-- sonde-llm:progression:end -->

Earlier milestones on the same 4× CMP 170HX box, from sixteen sessions back to initial bring-up, measured with Spec-Bench and the cached 64K + 8K code workload. [Timeline of every boot, run and measurement](https://adrienbrault.github.io/deepseek-v4.1-flash-4x-cmp170hx/)

| Date (UTC) | Milestone / configuration | Hardware and stack change | Spec-Bench c4 / c8 tok/s | Code `64K + 8K` c8 tok/s | Highlight |
| --- | --- | --- | ---: | ---: | --- |
| <code>2026&#8209;12&#8209;05</code> | **Sixteen sessions + 48-row kernels** | 16 decode slots, verification step costs measured on the box, fused mHC and bounded indexer up to 48 rows | **352.8 / 488.4**³ | **772.8**³ | 48-row decode steps **−7.3%** (2.24M KV without the adapter) |
| <code>2026&#8209;12&#8209;05</code> | **Host-RAM KV tier + eight-session long-decode graphs** | 8 GiB native KV offload with one copy per block; wide FULL graphs for one to eight sessions | **327.4 / 429.2**² | **744.6**² | 300K prefix restored in **1.5 s** (2.69M GPU + 4.71M host-RAM KV) |
| <code>2026&#8209;12&#8209;02</code> | **Public GHCR image, base-only default** | Optional LoRA disabled, GPUs in PCI order | **355.1 / 484.7** | **730.8** | 276.7 tok/s at 300K, 2.90M KV |
| <code>2026&#8209;12&#8209;02</code> | **Long-context decode graphs** | Eight FULL graphs for small decode batches above 262K | **339.9 / 441.5** | **708.5**¹ | 300K decode **27 → 273 tok/s** (2.98M KV) |
| <code>2026&#8209;12&#8209;02</code> | **Solo prefill + 512K API budget** | Eager solo prefill between mixed graph sizes, tokenizer child and combined 512K API admission | **339.1 / 438.2** | **752.2** | 5.4k cold prefill, enforced 512K cap |
| <code>2026&#8209;12&#8209;02</code> | **`24× MXFP4 + 16× A4NX` + piecewise** | Front-and-tail official MXFP4 (unpadded Marlin), 16× A4NX INT8-TC, full + piecewise CUDA graphs | **330.8 / 422.8** | **709.7** | KL cut to **0.0299** (2.98M KV) |
| <code>2026&#8209;11&#8209;30</code> | `r18g-vote` (`LibertAI` 3.5 bpw EXL3) | Upgraded routed experts to 3.5 bpw, K4 TC kernels, mode-3 GPU rank voting, `tp0` OC backoff | 286.9 / 356.8 | 650.4 | KL cut 0.0626 → 0.0374 (3.32M KV) |
| <code>2026&#8209;11&#8209;28</code> | `r18f` (4× Gen3 x16 + NUMA) | All four cards at Gen3 x16, strict per-rank NUMA membind, batched ring-gate skip | 289.9 / 354.1 | — | Cold prefill ~4.9k tok/s (8.51M KV) |
| <code>2026&#8209;11&#8209;27</code> | `r18d` + **225 W cap** (`r18e`) | Per-SKU sparse tables (108/126 SM), `moe-capmap` (384/512/640), power cap 175 W → 225 W | 272.3 / 335.9 | — | KV pool jumped to 8.51M (3.4×) |
| <code>2026&#8209;11&#8209;26</code> | **VFI / fuse unlock + Gen3** | Fuse unlock (74 → 108/126 SM, 3× 80 GiB + 1× 64 GiB) and **PCIe Gen3** boot walk | — | — | +48 GiB VRAM, +120 SMs, 2× PCIe speed |
| <code>2026&#8209;11&#8209;24</code> | `r18b` (`EAQ` 2.9 bpw EXL3) | Rebased onto vLLM 0.34.0, fair prefill, half-share prefill, adaptive c8 verify cap (Gen2 x16, 175 W) | 240.0 / 291.8 | 456.3 | +12.9% long-context code (2.48M KV) |
| <code>2026&#8209;11&#8209;16</code> | `r7f` (`EAQ` 2.9 bpw EXL3) | `Fixed640` MoE, bounded indexer, rows-family kernels, eager prefill MoE, 52 GiB container cap | 244.1 / 291.4 | 404.3 | First full headline (2.48M KV) |
| <code>2026&#8209;11&#8209;10</code> | **PCIe x4 → x16** mod (`r6`) | AC-coupling capacitor rework on all four cards (**Gen2 x16**); fused dispatch and row stats | — | — | 4× wider PCIe links across all cards |
| <code>2026&#8209;11&#8209;02</code> | Host CPU and RAM | EPYC 7401P → 7371 and 64 GB DDR4-2667 across all 8 channels | — | — | Faster host loop, 8-channel RAM |
| <code>2026&#8209;10&#8209;28</code> | BAR1 P2P + true-ring | Custom BAR1 P2P driver (`SYS` P2P/IPC across all 6 pairs) and PCIe true-ring all-reduce | — | — | Direct GPU-to-GPU IPC (no host SHM) |
| <code>2026&#8209;10&#8209;19</code> | Initial bring-up | 4× 64 GiB (74 SM), PCIe **Gen2 x4**, 175 W, `170tune` OC, NVMe RAID0 Engram (`EAQ` 2.9 bpw EXL3) | — | — | First 4-card boot (0.0626 KL) |

² Measured with the optional rank-1 LoRA mounted (base model name requests). A same-day boot without the tier ran 335.5 / 428.2 and 749.0. [December 5 notes][kv-notes].

³ Published image `sha256:b3b6d521…` with the public launcher and no adapter. Two runs of the daily with the adapter on the same afternoon ran 351.3–353.3 / 458.1–465.6 and 751.0–759.0. [Notes][notes-1205].

¹ Cached Code 64K + 8K at c8 took 37.27 ms per verify step, down from 37.67 ms. The previous profile delivered 752.2 tok/s on its first control and 722.0 tok/s on the repeat. [December 2 workload and repeated control](bench/results/2026-12-02-long-decode/NOTES.md#repeated-short-workload-control).

- **Earlier front+tail qualification vs `LibertAI` 3.5 bpw EXL3 (`2026-11-30`):**
  - **Gains:** Spec-Bench wall output `+15.3%` at c4 / `+18.5%` at c8, cached `64K + 8K` c8 decode `+16.0%`, forward KL `−20.1%`, top-1 agreement `+0.51 pp`.
  - **Tradeoffs:** KV pool `−10.4%` (`2.98M` vs `3.32M` slots), Spec-Bench c1 median TTFT `204 → 327 ms`, `64K + 8K` c8 p99 append TTFT `17.22 → 21.82 s`.

## Served configuration

The public launcher defaults to the GHCR image `sha256:7588e8bf4185ac4ff733924e604dee61848948423ccfafb01206ffbb2970b965` and the front-and-tail model view with 24 MXFP4 and 16 A4NX layers. [Launcher](scripts/serve.py) · [Model configuration](config/front-tail-model/quantization_config.json)

**Optional rank-1 LoRA.** Set `ADAPTER_ROOT` to enable `--enable-lora` and select the `-abliterated` model per request. The adapter is not distributed with this recipe. The numbers above were measured with the adapter mounted and requests on the base model name. With it, the launcher keeps `gpu_memory_utilization=0.97`, and the qualify boot held 2,537,373 GPU KV slots.

| Item | Setting |
| --- | --- |
| Parallelism | <ul><li>TP4 / PP1</li><li>Strict per-rank NUMA CPU and memory binding (<code>0 1 2 3</code> in PCI order on the measured host)</li></ul> |
| Request and cache | <ul><li>Enforced <code>524,288</code>-token API budget for input plus requested output (<code>1,048,576</code> engine ceiling), <code>16</code> sequence slots</li><li><code>fp8_ds_mla</code> KV cache (128-token blocks), FP8 sparse indexer</li><li><code>gpu_memory_utilization=0.965</code> without the adapter, <code>0.97</code> with it (<code>2,537,373</code> GPU KV slots)</li><li>Native host-RAM KV offload, <code>8 GiB</code> (<code>4,709,376</code> tokens, one copy per block), in a <code>12 GiB</code> <code>/dev/shm</code></li></ul> |
| Scheduling | <ul><li>Async scheduling</li><li>Prefix caching and fair prefill</li><li><code>2,048</code>-token batch budget</li></ul> |
| Speculative decode | <ul><li>DSpark drafting up to <code>5</code> tokens</li><li>Adaptive host verification width from step costs measured on this box, at most <code>48</code> decode rows per step (draft length at most <code>3</code> from 7 requests and <code>2</code> from 13)</li></ul> |
| Routed experts | <ul><li>24 official MXFP4 layers on unpadded stock Marlin</li><li>16 A4NX layers (<code>2.5d3.0</code> on <code>10–21</code>, <code>23</code>; <code>3.0</code> on <code>22</code>, <code>27</code>, <code>36</code>) on INT8 tensor-core kernels (<code>t1c4</code> at <code>384</code>/<code>640</code>, <code>t2c4</code> at <code>512</code>)</li></ul> |
| GPU execution | <ul><li>Full decode CUDA graphs for <code>1–16</code> requests up to <code>48</code> tokens (drafter up to <code>80</code>), 32 wide FULL graphs for one to eight sessions above <code>262,144</code> tokens, and piecewise mixed graphs (<code>64</code>, <code>128</code>, <code>256</code>, <code>512</code>, <code>1024</code>)</li><li>Per-SKU sparse attention tables (<code>108</code> and <code>126</code> SMs), fused mHC post and pre kernel up to <code>64</code> tokens, bounded indexer top-k up to <code>48</code> rows, and decode indexer rows split across the four ranks from <code>24</code> rows</li><li>PCIe Gen3 true-ring all-reduce and mode-3 GPU rank voting</li></ul> |
| Engram and API | <ul><li>NVMe-backed Engram row reads inside a <code>52 GiB</code> container RAM cap (swap disabled)</li><li>OpenAI-compatible API with DeepSeek reasoning and tool parsers, and a tokenizer that preserves literal delimiter spellings in message text</li><li>Serves the untouched base model by default. Mounting the rank-1 LoRA via <code>ADAPTER_ROOT</code> adds the per-request <code>-abliterated</code> model and the <code>-fast</code> aliases (negligible VRAM).</li></ul> |

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Four NVIDIA CMP 170HX (GA100), <code>304 GiB</code> total HBM2e</li><li>Unlocked via <code>cmpunlocker</code> + BAR1 P2P driver + <code>170tune</code> boot profile</li><li>PCIe Gen3 x16 and <code>225 W</code> cap per card (per-card specs and clocks below)</li></ul> |
| Host and storage | <ul><li>AMD EPYC 7371 (16 cores, 4 NUMA dies)</li><li>64 GB DDR4-2667 (8 × 8 GB RDIMM)</li><li>Two Samsung 970 EVO Plus 2 TB NVMe drives in RAID0 for model shards and 203 GB Engram tables</li></ul> |
| Host and OS tuning | <ul><li>SMT (Hyper-Threading) disabled (16 physical cores online), <code>performance</code> CPU governor, C2 idle state disabled</li><li>Kernel cmdline: <code>mitigations=off</code> (dedicated inference host) and <code>iomem=relaxed</code> (for <code>170tune</code> HBM PLL access)</li><li>BIOS: UEFI-only (CSM off), Above 4G Decoding on (64 GiB BAR1 per card), Determinism Slider set to Performance, cTDP <code>170 W</code></li><li>Strict per-rank NUMA CPU and memory binding (one TP worker per EPYC die) and PCIe Gen3 boot walk</li></ul> |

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

- **One run per configuration** ([Notes][notes])
  - Headline numbers come from one 2026-12-07 UTC qualify run of sonde-llm 0.1.0 on image `sha256:7588e8bf…`, started by the serving stack's own launcher with the rank-1 adapter mounted; every request used the base model name. The same receipt fed the box's promotion of the image and this README's numbers, charts, card and progression row. Fresh-prompt cells use a new prefix per request.
  - The public launcher has not started this image on the GPUs.
  - From 8K on, each step of the prefill ramp appends to the cached prefix of the step before; its rate is appended tokens over time to first token.
  - Temperature-zero decode does not repeat run to run on this stack, so acceptance length and the aggregate rates move between runs; a same-boot A/A left c4 and c8 step time unresolved to `±2.1–2.6%` after nine pairs.
- **Repository map**
  - **Config and launch:** [Serving config](config/served.json) · [Launcher](scripts/serve.sh) · [Model config](config/front-tail-model/quantization_config.json)
  - **Image and overlays:** [Image lineage](docker/r18g/chain.json) · [Front-and-tail native overlays](docker/front-tail) · [Build guide](docs/REPRODUCING.md)
  - **Benchmarks and history:** [Qualify receipt][qualify-json] · [Benchmark archive](bench/results) · [History](docs/HISTORY.md) · [Third-party licences](THIRD_PARTY.md)

Original recipe work uses the [MIT licence](LICENSE). Third-party code and model assets carry their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) (including `vllm-exl3` under AGPL-3.0-only and A4NX kernels under Apache-2.0).

[notes]: bench/results/2026-12-07-qualify/NOTES.md
[qualify-json]: bench/results/2026-12-07-qualify/qualify.json
[qualify-txt]: bench/results/2026-12-07-qualify/qualify.txt
[gate-txt]: bench/results/2026-12-07-qualify/gate.txt
[boot-audit]: bench/results/2026-12-07-qualify/boot-audit.txt
[notes-1205]: bench/results/2026-12-05-sixteen-sessions/NOTES.md
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[quality]: bench/results/2026-12-02-front-tail/quality.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
[tb4-notes]: bench/results/2026-12-04-terminal-bench-4/NOTES.md
