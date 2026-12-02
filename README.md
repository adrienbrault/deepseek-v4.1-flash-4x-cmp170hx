# DeepSeek-V4.1-Flash on four CMP 170HX cards

![DeepSeek serving measurements for December 2, 2026 UTC](docs/img/recipe-card-979695ad.png)

Serving configuration and measurements for DeepSeek-V4.1-Flash-1017 on four Ampere GPUs.

**Goal.** Run several coding agents on one box. Prefix caching reuses shared code, fair prefill schedules appends alongside ongoing generation, and NVMe holds the Engram tables.

- **Model.** Official MXFP4 routed experts in 24 layers and Matt Belli’s A4NX routed experts in 16 middle layers. The original weights supply attention, shared experts, MTP and Engram. [Sources and licences](THIRD_PARTY.md)
- **Serving.** vLLM 0.34.0, four-way tensor parallelism, unpadded stock Marlin, INT8 A4NX, DSpark and rank voting. The engine captures full decode graphs through 48 tokens and mixed graphs at 64, 128, 256, 512 and 1024. [Serving plan](config/served.json)
- **Capacity.** The workload target is up to 524,288 tokens per session with eight sequence slots sharing 2,983,123 KV slots. Eight 256K sessions fit. The measured engine was configured with a 1,048,576-token request ceiling. Four Gen3 x16 cards have 80/64/80/80 GiB in worker order and a 225 W cap each. [Production receipt](bench/results/2026-12-02-front-tail/production.json)

## Numbers

![Spec-Bench throughput and time to first token](docs/img/headline-agent.svg)

![Cached coding decode and append time to first token](docs/img/headline-code.svg)

The December 2, 2026 UTC qualification used the base model name. Spec-Bench c4 and c8 wall output improved 15.3% and 18.5% over the previous daily. C1 was flat. Median c1 time to first token rose from 204 to 327 ms. The longest c8 append took 21.82 s at p99, up from 17.22 s. [Qualification and comparison](bench/results/2026-12-02-front-tail/NOTES.md)

## Quick start

Run `bash scripts/serve.sh --print` to see the environment, mount digests, tensor-parallel layout and server arguments. The source export requires external model assets and a compatible locally built image. [Build inputs and assembly](docs/REPRODUCING.md)

Agent clients must return each assistant turn’s `reasoning_content` alongside its content and tool calls when sending conversation history. The server sets `drop_thinking=false` to retain prior reasoning turns.

## Full results

Each cell gives tok/s and verify-step milliseconds at the indicated concurrency. Spec-Bench measures wall output for 120 prompts with 256 forced output tokens. Cached coding sums per-stream decode over a common interval, with 400 forced tokens per stream. Both use greedy sampling. [Machine-readable measurements from December 2, 2026 UTC](bench/results/2026-12-02-front-tail/summary.json)

| Workload | c1 | c4 | c8 |
|---|---:|---:|---:|
| Spec-Bench | 152.3 / 16.17 | 330.8 / 30.60 | 422.8 / 41.44 |
| Code 1K + 2K | 326.2 / 16.82 | 614.0 / 28.98 | 742.0 / 36.44 |
| Code 32K + 2K | 331.8 / 16.82 | 545.8 / 30.94 | 709.4 / 36.79 |
| Code 64K + 8K | 323.1 / 17.08 | 604.1 / 31.28 | 709.7 / 38.41 |

Offline quality on 102,400 finite teacher-forced positions was 0.029885 nats KL(candidate ∥ official), 93.6748% top-1 agreement with official logits and 63.55% next-token accuracy. [Quality comparison](bench/results/2026-12-02-front-tail/quality.json)

## Served configuration

The 64 GiB card takes a narrower expert shard, with unpadded local widths of 384, 512 or 640 across the 40 layers. A4NX uses 2.5d3.0 on layers 10–21 and 23 and 3.0 on 22, 27 and 36. All remaining layers retain native MXFP4. Scheduling uses eight slots, 2,048 batched tokens and the existing adaptive draft-width policy. [Model configuration](config/front-tail-model/quantization_config.json) · [Server and mounts](config/served.json)

## What the stack is

Four memory-expanded CMP 170HX cards connect to an EPYC 7371 with 64 GB DDR4 over PCIe. The KV cache uses FP8 MLA. Two NVMe drives hold the model and Engram tables. The server exposes base and rank-one adapter names and their sampling aliases. Measurements above use the base name. [Image lineage](docker/r18g/chain.json) · [Native sources and runtime overlays](docker/front-tail)

## Method and other configurations

The fixed-work headline, source hashes and independent production smoke are available with the results. Earlier workload and quality measurements apply to the historical configuration named in each directory. [Benchmark archive](bench/results) · [History](docs/HISTORY.md) · [Build guide](docs/REPRODUCING.md) · [Third-party notices](THIRD_PARTY.md)
