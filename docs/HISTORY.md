# Serving history

The front+tail 24-layer MXFP4 hybrid with INT8 A4NX and full plus piecewise graphs entered production on December 2, 2026 at 09:25:30 UTC. Its base-model Spec-Bench and cached coding measurements, quality comparison and the independent production check are in the [December 2 results](../bench/results/2026-12-02-front-tail/NOTES.md).

At 10:38:35 UTC on December 2 the base moved to the tokenizer child, with an eager path for solo prefill between piecewise sizes and a 524,288-token API admission limit. The serving check at 10:38:48 UTC verified the advertised limit on all four aliases, the combined-budget boundary, mixed graph replay and rank voting. [Production checks](../bench/results/2026-12-02-512k-api/production.json).

At 13:14:42 UTC on December 2 the service enabled eight additional FULL graphs per rank for one or two decode sessions above 262,144 tokens. The new boot allocated 2,978,676 KV slots. The 300K qualification recorded 273.28 server decode tok/s and 707.79 tok/s between streamed chunks. [Qualification](../bench/results/2026-12-02-long-decode/NOTES.md) · [Cutover](../bench/results/2026-12-02-long-decode/production.json).

At 00:17:47 UTC on December 3 the wide FULL graphs extended from one or two decode sessions to one through eight, 32 per rank, with 17 MiB reserved per added graph when the memory profile sizes the KV pool. The pool fell to 2,685,556 slots, and the 64 GiB card kept over 1 GiB free after a 300K cold prefill. [Patch 0031](../patches/vllm/0031-c8-long-decode-graphs.patch).

At 08:01:25 UTC on December 5 the service added an 8 GiB host-RAM KV tier through vLLM's native offload, with `max_tp_shards=1` on the V4.1 KV specs so that one slot per block serves all four ranks (4,709,376 tokens). The 08:02:36 UTC check verified six read-only overlays at their pins, the one-slot layout on all four ranks, the frozen 300K replay and 1,063 MiB free on the 64 GiB card. [Notes](../bench/results/2026-12-05-dram-l2/NOTES.md) · [Evidence](../bench/results/2026-12-05-dram-l2/evidence.json) · [Patch 0032](../patches/vllm/0032-replicated-mla-kv-specs.patch).

At 11:27:43 UTC on December 5 the service raised the session count from 8 to 16. Decode graphs cover 1 to 16 requests, the drafter's own decode graphs stop at 80 tokens, and a 256 MiB reserve enters the graph memory estimate before KV sizing (patch 0033). The adaptive-verification policy gained rows for 9 to 16 decode requests and a 48-row cap per step (patch 0034). The pool fell to 2,508,650 slots, and the 64 GiB card kept 1,093 MiB free after the frozen 300K replay. [Patch 0033](../patches/vllm/0033-sixteen-session-decode.patch).

At 13:20:47 UTC on December 5 the service began measuring its own verification step costs at boot: 21 forced-width cells at 1 to 16 decode requests in about 52 seconds, stored in a cache keyed by the served stack, hardware and policy shape, and loaded by the scheduler without a restart. Later boots of the same stack load the stored table. The recipe ships the costs measured on this box in [`config/adaptive-verify.json`](../config/adaptive-verify.json) and leaves the cache unset. [Patch 0034](../patches/vllm/0034-adaptive-verify-row-cap-and-cost-cache.patch).

At 15:07:43 UTC on December 5 the service verified two kernel changes for decode steps of 25 to 64 rows: the fused mHC post and pre kernel now runs up to 64 tokens (patch 0035), and the bounded indexer top-k extension accepts up to 48 rows with one shared workspace per kind (patch 0036). Decode steps of up to 24 rows, including every single-session step, stay bit-identical. A first deployment from 14:21 UTC was rolled back at 14:39 UTC when the live tolerance gate counted 4 of 64 identical greedy streams against 5 of 64 between two reference widths. The redeployed release passed every gate measure with 7 of 64 identical streams, recorded 2,538,455 KV slots and kept at least 1,123 MiB free on every card after the frozen 300K replay. [Patch 0035](../patches/vllm/0035-mhc-fused-post-pre-64-tokens.patch) · [Patch 0036](../patches/vllm/0036-bounded-indexer-48-rows.patch).

At 12:15:19 UTC on December 7 the service split pure-decode indexer steps of at least 24 rows across the four ranks (patch 0037). Each rank scores and selects the top-512 KV positions for its quarter of the rows, and an all-gather gives every rank the same lists. In forced-width cells at about 59K tokens of context, steps of 24 to 48 rows took 1.8 to 3.6 ms less (5 to 7 %); steps below 24 rows, which include every single-session step, run as before. End-to-end decode blocks at 59K did not separate the release from the unprofiled service it replaced. Each rank's own rows matched the replicated indexer exactly, and decode-path KL against the previous release stayed within that release's run-to-run spread. The release recorded 2,537,373 KV slots with the adapter and kept at least 1,079 MiB free on every card after the frozen 300K replay. [Patch 0037](../patches/vllm/0037-indexer-decode-row-shard.patch).

At 14:43:52 UTC on December 7 the service moved to image `sha256:7588e8bf4185ac4ff733924e604dee61848948423ccfafb01206ffbb2970b965`, built from recipe commit `4dd8318` by the Dockerfile's profile stage alone on the December 5 published image. The overlay and configuration files the service had mounted from the host are now part of the image, and the cutover checked each one by digest in the running container. One qualify run of the image earlier that day passed the strict gate 88 of 88 and supplied both the promotion's receipt and this repository's numbers. The cutover reproduced the frozen 300K replay's output token IDs, recorded 2,537,373 KV slots with the adapter, kept at least 1,079 MiB free on every card and counted zero rank-vote corrections. [Qualify notes](../bench/results/2026-12-07-qualify/NOTES.md).

At 14:07:21 UTC on December 10 the service moved to image `sha256:036040aa46f6fbb1e69b9ff11244e80ddb629c3854412f0a60e551e42b0ed4eb`, lowering the decode indexer row-shard threshold from 24 to 12 rows (`DSV41_INDEXER_DECODE_SHARD_MIN_ROWS=12`). The qualify run passed the strict gate 90 of 90, allocated 2,537,373 KV slots and kept at least 1,063 MiB free on the 64 GiB card with zero rank-vote corrections.

At 15:51:38 UTC on December 11 the service moved to image `sha256:8558471587ebd29211a245cb224b07e656a44ac726c4c11767cfa806c52c5df8`, adding candidate-only decode and prefill indexer readers, a native WIDE-bucket top-512 selector, a single-stream greedy Markov drafter, an exact 4-way block-split indexer for non-reader decode layers with transient per-call workspaces, and a dark depth-aware verification table behind a live switch. The qualify run passed the strict gate 90 of 90 (lowest free VRAM 1,117 MiB on the 64 GiB card during the 300K deep prefill), allocated 2,519,827 GPU KV tokens, reached 248.2 tok/s on the 16-stream mixed long-context floor (up from 219.3) and 152.4 tok/s single-stream decode at 501K context, with zero rank-vote corrections across 21,161 steps per rank. [Qualify notes](../bench/results/2026-12-11-qualify/NOTES.md).

## Historical record

The table records changes of the daily definition. A selected definition can remain stopped. The numeric history figure uses only the dated summaries available in this repository; earlier entries without November suite summaries are omitted.

![Daily promotion history: c1, c4 and c8 decode aggregates from the r7b, r7c and r7d qualifications, measured 2026-11-14 and 2026-11-15](img/history.svg)

| UTC date | definition | change and evidence |
| --- | --- | --- |
| 2026-10-21 | initial preparation | [Historical measurements](../bench/results/); the original README had no serving definition. Those rates do not describe the November stack. |
| 2026-11-10 | current-r6 | Attention, draft argmax, row statistics, replicated wkv, fused dispatch and extended true-ring rows; hardware links returned to four Gen2 x16 links. No numeric summary exported for this promotion. |
| 2026-11-13 | current-r7 | Expanded true-ring row list; source `stack-r2/out/20261112T192726Z-3009517-r7-equiv-speed`. Fair prefill removed. No numeric summary exported for this promotion. |
| 2026-11-13 | current-r7a | Per-request rank-one abliterated adapter, fused dense update and GPU-local worker CPU affinity. No numeric summary exported for this promotion. |
| 2026-11-14 09:45 | current-r7b | [Fixed640 native series](../patches/native/); [qualification](../bench/results/2026-11-14-current-r7b-qualification/), source `20261114T052150Z-2097332-qualify`; acceptance `20261114T092653Z-4010770-actual-acceptance`. Promotion minute follows the retained current operating record. |
| 2026-11-15 19:45 | current-r7c | Exact bounded indexer top-k on r7b, read-only k1b library; [confirmation and acceptance](../bench/results/2026-11-15-current-r7c-qualification/). Serving absent after acceptance teardown. |
| 2026-11-16 00:00 | current-r7d | Rows-family kernels for 24 row counts plus K2 fixed16, single-bank capture-only MoE plugin; [confirmation and acceptance](../bench/results/2026-11-15-current-r7d-qualification/). Serving remains stopped. |
| 2026-11-16 09:08 | current-r7e | Bitwise eager prefill MoE schedule at 128–2,048 rows, borrowed workspace; acceptance `20261116T083315Z-760421-actual-acceptance` PASS, serving stopped. [Same-hour suite](../bench/results/2026-11-16-current-r7e-suite/). |
| 2026-11-16 18:25 | current-r7f | Container memory and memory-swap 36 -> 52 GiB, same kernels/model; acceptance `20261116T180842Z-1157942-actual-acceptance` PASS at 18:08–18:22 UTC, identity before/after, KV and client contracts PASS; report-only suite SKIPPED. Selected, serving stopped. |
| 2026-11-17 02:48 | current-r7g | Selected the opt-in fast names while retaining base-name and adapter behaviour on the f760 image. |
| 2026-11-19 | r18 port | Rebased from the nightly to vLLM 0.34.0 and rebuilt the ring for FlashInfer 0.7.3. The first GPU boot passed startup on the new engine. [Patch series](PATCHES.md) |
| 2026-11-20 04:48 | current-r18a | First promoted r18 daily. Enabled fair prefill, the rebuilt ring, 0.98 GPU memory utilization, startup warm-up and request timing. The short-request share stayed disabled on this image. |
| 2026-11-20 18:20 | current-r18b | Promoted half-share prefill including adapter requests and capped speculative verification width at three for uniform decode batches of seven or more. [Plan and policy](../config/served.json) |
| 2026-11-23 to 2026-11-24 | current-r18b x16 headline | The 2026-11-21 PCIe rework preceded the return to x16 on all four cards. The headline records an argv match to seal `seal-nORCnYLm`. [x16 results](../bench/results/2026-11-24-current-r18b-headline/) |

The 2026-11-20 UTC r18b acceptance on the same installed image passed base-name token identity in mixed-adapter traffic, prefix isolation, repeated-session cache reuse and tool and metrics checks. The acceptance flagged neighbour-dependent output for the abliterated name and low free VRAM in the headroom probe. The recorded 2,483,207-token pool is from that acceptance boot with one card at x8. The source was the retained r18 results and acceptance policy. The 2026-11-24 benchmark boot measured the base name on four x16 links. [Serving plan](../config/served.json), [headline notes](../bench/results/2026-11-24-current-r18b-headline/NOTES.md)


## Current-r7b qualification, 2026-11-14

The [qualification notes](../bench/results/2026-11-14-current-r7b-qualification/NOTES.md) and [summary](../bench/results/2026-11-14-current-r7b-qualification/summary.json) retain the two ON boots measured on 2026-11-14 05:21–07:02 UTC, results directory `current-r7b-r1/out/20261114T052150Z-2097332-qualify`. The configuration used TP4, four Gen2 x16 links, 175 W per card, DSpark K5 and the fixed640 cooperative kernel. Decode used frozen `decode-prompts-v2` chat prompts, mostly reasoning prose before code, temperature zero, seed 15, EOS suppression and 400 output tokens per request. Each batch summed measured request decode rates, each boot averaged its scored batches, then the published row averaged the two boot means.

| concurrency | decode aggregate mean, tok/s | ON boot rates, tok/s |
| ---: | ---: | --- |
| 1 | 153.8 | 154.35 / 153.20 |
| 4 | 330.3 | 334.66 / 325.98 |
| 8 | 412.0 | 415.56 / 408.43 |

| nominal cold input tokens per request | concurrency | TTFT, s | aggregate input rate, tok/s |
| --- | ---: | ---: | ---: |
| 2,048 | 1 | 0.749 | 2,738 |
| 2,048 | 4 | 2.187 | 3,113 |
| 2,048 | 8 | 3.297 | 3,352 |
| 8,192 | 1 | 2.355 | 3,480 |
| 8,192 | 4 | 6.103 | 3,629 |
| 8,192 | 8 | 10.476 | 3,686 |

Prefill used the same qualification and r7b configuration: temperature zero, thinking off, EOS suppression, one output token, zero prompt-cache hits, warm-steady host page cache, one unscored warm batch and three scored batches per point. Each boot took the median of b0–b2, then the row averaged the two ON boot statistics. Input rate and TTFT were transcribed separately; nominal text lengths precede the chat template. Full qualification records are absent locally. [Conditions](../bench/results/2026-11-14-current-r7b-qualification/NOTES.md).

Actual-launcher acceptance passed on 2026-11-14 09:26–09:37 UTC. It checked both served names and token identity against the four qualification boots. The operating record reports matching logprob bits and shapes for this acceptance; the gate itself checked token identity because raw c8 has an incumbent bimodal case. The [partial per-operation profile](../bench/results/2026-11-14-current-r7b-profile/NOTES.md), measured separately on 2026-11-14 at forced c4 K3 / c8 K2 / c1 K5 shapes, remains diagnostic evidence from another boot.

## Current-r7c confirmation, 2026-11-15

The [confirmation notes](../bench/results/2026-11-15-current-r7c-qualification/NOTES.md) retain the same-chain r7b OFF controls, the single r7c ON boot and the separate acceptance receipt. The [summary](../bench/results/2026-11-15-current-r7c-qualification/summary.json) is the figure source. The r7b OFF rates on 2026-11-15 differ from its earlier qualification; only the same-chain OFF/ON/OFF comparison supports attribution to the bounded indexer. The two-day promotion chart is a record of dated qualifications, not a controlled causal comparison.

The former PCIe Gen2 x4 README statement belongs to older hardware state. The current definition records four x16 links at 5 GT/s and 175 W per card. Correctable PCIe errors and replays remain a hardware caveat. Earlier x8 or x4 results retain their original labels. No r7c memory-category summary is available for a memory chart.

## Current-r7d confirmation, 2026-11-15

The [confirmation notes](../bench/results/2026-11-15-current-r7d-qualification/NOTES.md) and [summary](../bench/results/2026-11-15-current-r7d-qualification/summary.json) record the one-ON run `20261115T214428Z-3587331-moe-stack-confirm` on 2026-11-15 21:44–22:02 UTC, against the stored same-day r7c reference. Loaded suite v2, frozen chat, 400 output tokens per request, temperature zero, seed 15, EOS suppression, TP4 and four Gen2 x16 cards at 175 W each: c1 168.2 and c4 369.9 tok/s ordered, c8 457.5 tok/s burst, with ordered c8 419.7 tok/s. The final plugin keeps STACK inside eligible target capture forwards and restores incumbent eager entrypoints. BITWISE_PASS and actual-launcher acceptance are retained records, not tests repeated by this mirror.

Absolute r7d prefill is omitted because host drift invalidates a clean same-config comparison. The 2026-11-16 same-hour prefill control reported +2 to +6 % against r7c; the linked notes identify the 2K/8K c1/c4/c8 workload, sampler and two diagnostic runs. R7c absolute prefill and its dated [figure](img/prefill.svg) remain historical. The history chart includes all three dated qualification summaries; protocols and cross-boot differences limit causal interpretation.

## Current-r7e and current-r7f, 2026-11-16

R7e folds the measured eager-only 7b schedule into r7d. The workspace-borrowing adapter retains the incumbent decode bank and arithmetic, authenticates native output bytes during profile, and fences graph capture/replay and eager execution. The [same-hour suite notes](../bench/results/2026-11-16-current-r7e-suite/NOTES.md) retain the dated r7d/r7e comparison and report-window failure. The new agent/peak/long-context headline calibration remains pending.

R7f changes the two container creation limits to 55,834,574,848 bytes, with memory-swap equal to memory. It adds no kernel or model change. The acceptance skipped its report-only suite because the remaining window was too short; no new speed number is attributed to that acceptance. Selection was recorded at 19:25 Paris (18:25 UTC), without restoring serving. Host RAM is not inferred from the container cap.
