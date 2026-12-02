# DeepSeek-V4.1-Flash on four CMP 170HX cards

![DeepSeek serving measurements for December 2, 2026 UTC](docs/img/recipe-card-979695ad.png)

Serving configuration, image sources, launch settings and benchmarks for DeepSeek-V4.1-Flash-1017 on four NVIDIA CMP 170HX cards.

**Goal.** Run up to eight concurrent coding agents from one desktop box with 64 GB of host RAM and asymmetric GPU memory (`3 × 80 GiB` plus `1 × 64 GiB`). Four-way tensor parallelism distributes the model across all four GPUs with unpadded per-card expert shards, prefix caching reuses shared repository context, fair prefill schedules long appends alongside ongoing generation, and NVMe holds the 203 GB Engram lookup tables outside host RAM.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - **24 MXFP4 layers (`0–9`, `24–26`, `28–35`, `37–39`):** Official lossless routed experts from [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
  - **16 A4NX INT8-TC layers:** Matt Belli’s [`Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB`](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB) (`2.5d3.0` on `10–21` and `23`; `3.0` on `22`, `27`, `36`).
  - **Non-routed weights:** Attention, shared experts, output head, DSpark and Engram come from the official checkpoint.
- **Engine** ([Serving plan](config/served.json))
  - **Runtime:** Patched vLLM 0.34.0 with unpadded asymmetric TP4 capmap (`384`/`512`/`640` columns across all 40 layers).
  - **MoE kernels:** Unpadded stock Marlin for MXFP4 layers and INT8 tensor-core kernels for A4NX layers.
  - **CUDA graphs:** Full decode graphs (`1–48` tokens) plus piecewise mixed graphs (`64`, `128`, `256`, `512`, `1024`).
  - **Collectives and safety:** PCIe Gen3 true-ring all-reduce and mode-3 GPU majority-vote rank checking.
- **Window and KV pool** ([Production receipt](bench/results/2026-12-02-front-tail/production.json))
  - **Session cap:** `524,288` prompt-plus-output tokens target (`1,048,576` engine ceiling on the measured boot) across `8` active sequence slots.
  - **Shared KV pool:** `2,983,123` FP8 MLA KV slots on the production boot.
  - **Capacity:** Fits eight `256K` sessions, or three `524K` plus five `256K` sessions with `99,539` slots to spare.
- **Enabled features** ([Served configuration](#served-configuration))
  - **Inference:** DSpark speculative decoding, prefix caching and fair prefill.
  - **Capabilities:** Vision inputs, reasoning (`drop_thinking=false`) and tool calls.
  - **API aliases:** Base model name plus separate names for a rank-one adapter and opt-in sampling aliases.

## Numbers

Measured 2026-12-02 UTC on one qualification boot using the base model name (`deepseek-v4.1-flash-1017`), temperature zero, all four cards at PCIe Gen3 x16 and 225 W. Spec-Bench runs 120 stratified prompts with 256 forced output tokens per request. Cached code runs 400 forced output tokens per stream with seed 15 over a verified shared cached prefix. Verify-step milliseconds are `1,000 × acceptance_length / per_stream_tok_s` for Spec-Bench and engine counter deltas over the common decode window for cached code. [Qualification notes][notes] · [Machine-readable summary][summary]

![Spec-Bench throughput and time to first token](docs/img/headline-agent.svg)

- **Spec-Bench (mixed prefill and decode)** ([Summary][summary])
  - **1 stream:** `152.3` wall output tok/s (`187.3` per stream, `16.17 ms` verify step, `326.7 ms` median TTFT).
  - **4 streams:** `330.8` tok/s (`90.4` per stream, `30.60 ms` verify step, `252.0 ms` median TTFT, `+15.3%` over the previous 3.5 bpw EXL3 daily).
  - **8 streams:** `422.8` tok/s (`57.0` per stream, `41.44 ms` verify step, `262.1 ms` median TTFT, `+18.5%` over the previous daily).

![Cached coding decode and append time to first token](docs/img/headline-code.svg)

- **Cached code at `64K + 8K`** ([Summary][summary])
  - **1 stream:** `323.1` tok/s (`17.08 ms` step, `1.95 s` append TTFT).
  - **4 streams:** `604.1` tok/s (`151.0` per stream, `31.28 ms` step, `6.04 s` p50 append TTFT).
  - **8 streams:** `709.7` tok/s (`88.7` per stream, `38.41 ms` step, `10.62 s` p50 / `21.82 s` p99 append TTFT, `+16.0%` decode over the previous daily; append p99 rose from `17.22 s`).
  - Shorter `1K + 2K` and `32K + 2K` cells are archived in [summary.json][summary].
- **Offline quality** ([Quality receipt][quality])
  - **Scope:** `102,400` jointly finite teacher-forced positions against official DeepSeek-V4.1-Flash logits.
  - **Forward KL:** `0.029885` nats (`−20.1%` vs the previous 3.5 bpw EXL3 daily).
  - **Agreement and accuracy:** `93.6748%` top-1 agreement (`+0.51 pp`) and `63.55%` next-token accuracy (official reference: `63.65%`).

## How the configuration fits and scales

- **Front-and-tail MXFP4 placement**
  - Early layers (`0–9`) and sensitive late layers (`24–26`, `28–35`, `37–39`) stay in official MXFP4 to prevent early residual-stream drift from amplifying through downstream routers.
  - Cuts KL by `6.1%` versus placing A4NX on layers `0–8` at the same 24-layer MXFP4 budget.
- **Unpadded asymmetric TP4 capmap (`384`/`512`/`640`)**
  - DeepSeek-V4.1-Flash’s `2,304` intermediate columns divide into 18 blocks of 128 (`5+5+5+3` or `5+5+4+4`), giving every rank an exact multiple of 128 on both MXFP4 and A4NX layers.
  - Removes Marlin’s `11.1%` uniform-TP4 padding waste (`576 → 640`), holds the `64 GiB` card at `53.08 GiB` model load against `68.5 GiB` on the `80 GiB` cards, and balances all four ranks within `0.50 ms` per decode step.
- **Full decode plus piecewise mixed CUDA graphs**
  - Full decode graphs cover `1–48` tokens; piecewise graphs capture the 40-layer non-attention body at `64`, `128`, `256`, `512` and `1024` tokens.
  - Cuts concurrent Spec-Bench verify steps by `8.6%` at c4 and `9.5%` at c8 on the same weights.
- **PCIe Gen3 true-ring, NVMe Engram and rank voting**
  - Custom true-ring all-reduce handles cross-die PCIe Gen3 transfers; NVMe streams the `203 GB` Engram tables inside a `52 GiB` container RAM cap.
  - Mode-3 GPU majority voting checks sampling agreement across all four TP ranks (`0` corrections through `17,084` qualification steps).

## Full results

### Spec-Bench (2026-12-02 UTC)

120 stratified prompts, 256 forced output tokens, temperature zero, base model name (`deepseek-v4.1-flash-1017`). [Summary][summary]

| Streams | Wall output tok/s | Per-stream tok/s | Verify step, ms | TTFT p50 / p99 | Acceptance length |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 152.3 | 187.3 | 16.17 | 326.7 / 473.8 ms | 3.03 |
| 4 | 330.8 | 90.4 | 30.60 | 252.0 / 964.0 ms | 2.77 |
| 8 | 422.8 | 57.0 | 41.44 | 262.1 / 1,022.3 ms | 2.36 |

### Cached code `64K + 8K` (2026-12-02 UTC)

Verified 64K shared cached prefix plus an 8K fresh append per stream, 400 forced output tokens, temperature zero, seed 15, one batch per cell. Decode rates and step times cover the common decode-only window; append TTFT is reported separately. [Summary][summary]

| Streams | Aggregate decode tok/s | Mean per-stream tok/s | Step, ms | Append TTFT p50 / p99 | Accepted / step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 323.1 | 323.1 | 17.08 | 1.95 / 1.95 s | 5.39 |
| 4 | 604.1 | 151.0 | 31.28 | 6.04 / 8.77 s | 4.69 |
| 8 | 709.7 | 88.7 | 38.41 | 10.62 / 21.82 s | 3.35 |

### Offline quality (2026-12-02 UTC)

Teacher-forced comparison against the official checkpoint on 50 frozen rows of 2,048 tokens (102,400 positions). [Quality receipt][quality]

| Configuration | Finite positions | KL(candidate ∥ official), nats | Top-1 agreement | Next-token accuracy |
| --- | ---: | ---: | ---: | ---: |
| Previous daily (`LibertAI` 3.5 bpw EXL3) | 102,399 | 0.037392 | 93.1630% | 63.54% |
| Current daily (`24× MXFP4 + 16× A4NX` front-and-tail, INT8) | 102,400 | 0.029885 | 93.6748% | 63.55% |

### Progression across served configurations

Earlier measurements come from their dated qualification boots on the same 4× CMP 170HX box. [Serving history](docs/HISTORY.md)

| Configuration (date UTC) | Spec-Bench c4 tok/s (verify ms) | Spec-Bench c8 tok/s (verify ms) | Code `64K + 8K` c8 tok/s | KL, nats | KV pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| `EAQ` 2.9 bpw EXL3 (2026-11-24) | 240.0 | 291.8 | — | 0.0626 | 8,509,990 |
| `LibertAI` 3.5 bpw EXL3 (2026-11-29 / 11-30) | 286.9 (34.40) | 356.8 (49.75) | 650.4 | 0.0374 | 3,321,071 |
| `24× MXFP4 + 16× A4NX` + piecewise (2026-12-02) | 330.8 (30.60) | 422.8 (41.44) | 709.7 | 0.0299 | 2,983,123 |

## Quick start

Inspect the exported launch plan with Python 3.10 or later without starting Docker:

```sh
bash scripts/serve.sh --print
```

The source export requires external model assets (official DeepSeek-V4.1-Flash checkpoint, Matt Belli’s A4NX shards, and NVMe Engram tables) plus the locally built image. [Build inputs and assembly](docs/REPRODUCING.md)

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server sets `drop_thinking=false` by default to retain prior reasoning turns in multi-turn agent loops.

**Allow at least 10 minutes after stopping any prior GPU workload on these cards before starting the server.** Earlier testing observed silent kernel and weight-load errors when boots started within 2.5 minutes of stopping a prior GPU workload; settled boots were clean.

## Served configuration

The [parameterized launch plan](config/served.json) pins image `sha256:29a2de2d093f5d8e35e067e7a64c404a0e39bb800a56e0498676e43b8a3ec7c3` and the front-and-tail model view (`24` MXFP4 layers, `16` A4NX layers). [Model config](config/front-tail-model/quantization_config.json)

| Item | Setting |
| --- | --- |
| Parallelism | TP4 / PP1 with strict per-rank NUMA CPU and memory binding (`2 0 1 3` in worker order). |
| Request and cache | Target 524,288 tokens per session (engine ceiling 1,048,576 on measured boot), 8 sequence slots, `fp8_ds_mla` KV cache (128-token blocks), FP8 sparse indexer, `gpu_memory_utilization=0.97`, 2,983,123 KV slots. |
| Scheduling | Async scheduling, prefix caching, 2,048-token batch budget, fair prefill. |
| Speculative decode | DSpark drafting up to 5 tokens with adaptive host verification width (`c8` capped at 3). |
| Routed experts | 24 official MXFP4 layers on unpadded stock Marlin; 16 A4NX layers (`2.5d3.0` on `10–21`, `23`; `3.0` on `22`, `27`, `36`) on INT8 tensor-core kernels (`t1c4` at `384`/`640`, `t2c4` at `512`). |
| GPU execution | Full decode CUDA graphs (`1–48`), piecewise mixed graphs (`64`, `128`, `256`, `512`, `1024`), LoRA graph specialization off, per-SKU sparse attention tables (`108` and `126` SMs), PCIe Gen3 true-ring all-reduce, mode-3 GPU rank voting. |
| Engram and API | NVMe-backed Engram row reads inside a 52 GiB container RAM cap (swap disabled). OpenAI-compatible API with DeepSeek tokenizer, reasoning and tool parsers, base name plus `-abliterated` and `-fast` aliases. |

## Hardware

| Part | Details |
| --- | --- |
| GPUs | Four NVIDIA CMP 170HX (GA100), unlocked via `cmpunlocker` + BAR1 P2P driver + `170tune` boot profile (`304 GiB` total HBM2e, PCIe Gen3 x16, `225 W` cap per card). Per-card specs and clocks below. |
| Host and storage | AMD EPYC 7371 (16 cores, 4 NUMA dies), 64 GB DDR4-2667 (8 × 8 GB RDIMM), two Samsung 970 EVO Plus 2 TB NVMe drives in RAID0 for model shards and the 203 GB Engram tables. |
| Production VRAM (`304 GiB` total) | Model load `258.6 GiB`, KV pool `21.3 GiB`, CUDA graph pools `3.2 GiB` (`0.80 GiB`/rank), other runtime allocations `12.3 GiB`, `8.6 GiB` free. [Production receipt](bench/results/2026-12-02-front-tail/production.json) |
| Stability checks | Production boot verified HTTP 200, all four links at Gen3 x16, `225 W` cap, 0 boot Xids, 0 volatile ECC errors across all four cards, and 0 rank-vote corrections. |

### Per-GPU specs, clocks and TP4 allocation

CUDA enumerates heterogeneous cards fastest-first, so the `126 SM` card is always `tp0` and each worker is pinned to its local EPYC NUMA node (`[2, 0, 1, 3]`). Stock CMP 170HX clocks are `1728 MHz` HBM2e (`NDIV 64`), `REFRESH 6`, and `0 MHz` SM offset (`250 W` stock cap).

| TP Rank | SMs | VRAM (HBM2e) | HBM2e Clock (`170tune`) | HBM Refresh | SM Offset | Power Cap | PCIe Link | MoE TP4 Width | Model / KV Budget |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- |
| `tp0` | `126` | `80 GiB` | `1836 MHz` (`NDIV 68`, `+108 MHz`) | `REFRESH 6` (stock) | `+105 MHz` | `225 W` | `Gen3 x16` | `640` / `512` cols | `68.48` / `5.41 GiB` |
| `tp1` | `108` | `64 GiB` | `1890 MHz` (`NDIV 70`, `+162 MHz`) | `REFRESH 24` | `+150 MHz` | `225 W` | `Gen3 x16` | `384` cols | `53.08` / `5.39 GiB` |
| `tp2` | `108` | `80 GiB` | `1890 MHz` (`NDIV 70`, `+162 MHz`) | `REFRESH 24` | `+150 MHz` | `225 W` | `Gen3 x16` | `640` / `512` cols | `68.45` / `5.44 GiB` |
| `tp3` | `108` | `80 GiB` | `1890 MHz` (`NDIV 70`, `+162 MHz`) | `REFRESH 24` | `+150 MHz` | `225 W` | `Gen3 x16` | `640` / `512` cols | `68.56` / `5.33 GiB` |

`tp0` runs backed off to `NDIV 68`, stock `REFRESH 6`, and `+105 MHz` SM offset for stability (alongside `DSV41_RANK_CHECK=3`). `tp1` has factory-disabled FBPAs and stays at `64 GiB`, so `moe_capmap` assigns it `384` expert columns on every layer while the three `80 GiB` cards rotate `640 / 640 / 512`, keeping all four ranks within `5.33–5.44 GiB` of KV budget.

## Method, caveats and repository map

- **One qualification boot** ([Notes][notes])
  - Headline numbers come from one 2026-12-02 UTC qualification boot; repeated runs of this harness typically vary `1–3%`.
- **Tradeoffs vs previous 3.5 bpw EXL3 daily**
  - **KV pool:** `10.4%` lower (`2.98M` vs `3.32M` slots).
  - **Spec-Bench c1 median TTFT:** Rose from `204 ms` to `327 ms`.
  - **Cached code `64K + 8K` c8 p99 append TTFT:** Rose from `17.22 s` to `21.82 s`.
- **Repository map**
  - **Config and launch:** [Serving config](config/served.json) · [Launcher](scripts/serve.sh) · [Model config](config/front-tail-model/quantization_config.json)
  - **Image and overlays:** [Image lineage](docker/r18g/chain.json) · [Front-and-tail native overlays](docker/front-tail) · [Build guide](docs/REPRODUCING.md)
  - **Benchmarks and history:** [Benchmark archive](bench/results) · [History](docs/HISTORY.md) · [Third-party licences](THIRD_PARTY.md)

Original recipe work uses the [MIT licence](LICENSE). Third-party code and model assets carry their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) (including `vllm-exl3` under AGPL-3.0-only and A4NX kernels under Apache-2.0).

[notes]: bench/results/2026-12-02-front-tail/NOTES.md
[summary]: bench/results/2026-12-02-front-tail/summary.json
[quality]: bench/results/2026-12-02-front-tail/quality.json
