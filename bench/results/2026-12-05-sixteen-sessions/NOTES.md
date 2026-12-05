# Sixteen sessions, 48-row kernels and calibrated verification costs

The served configuration of December 5, 2026 UTC adds three changes to the morning's host-RAM KV tier configuration. Patch 0033 raises the session count from 8 to 16: decode graphs for 1 to 16 requests, an 80-token cap on the drafter's own decode graphs and a 256 MiB reserve in the graph memory estimate before KV sizing. Patch 0034 limits every adaptive-verification step to 48 decode rows and lets the scheduler take its step costs from a calibration measured on the serving box. Patches 0035 and 0036 let decode steps of 25 to 64 rows use the fused mHC post and pre kernel and the bounded indexer top-k extension. Decode steps of up to 24 rows, which include every single-session step, run the same kernels as before.

## Calibrated verification costs

The adaptive-verification policy picks a draft length per step from the expected accepted tokens and a table of step costs by decode requests (b) and draft length (k). The previous policy priced b = 1 to 8 from forced-width probes of October 28 and an estimate for one request. At 15:05 UTC on December 5 the served stack measured 21 forced-width cells in 52.7 s: short Spec-Bench prompts at b = 1, 2, 4, 8, 12 and 16 and k = 1, 2, 3 and 5 wherever b × (k + 1) ≤ 48, 1.5 s per cell. Costs between measured batch sizes are linear in b. Widths beyond 48 rows, and k = 5 from b = 7 as in the previous policy, cost ten times their trend and are never chosen. The recipe's [policy](../../../config/adaptive-verify.json) carries this table. The served box loads the same table from a cache keyed by the stack, hardware and policy shape; the public launch leaves that cache unset.

| b | k = 1, ms | k = 2, ms | k = 3, ms | k = 5, ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 14.12 | 13.99 | 14.21 | 15.18 |
| 2 | 13.76 | 14.73 | 15.92 | 18.39 |
| 4 | 16.87 | 19.63 | 22.09 | 27.04 |
| 8 | 24.74 | 29.46 | 34.35 | 42.07 |
| 12 | 30.82 | 38.29 | 43.55 | — |
| 16 | 37.35 | 44.95 | — | — |

## Decode step time with the 48-row kernels

A forced-width grid on the live service compared the release before the kernel changes with the served release on December 5 (13:50 and 15:10 UTC). Each cell forced one draft length for every request of one batch, on short prompts and after a primed prefix of about 12K tokens.

| Decode rows | Batch and draft length | Short context, ms | ~12K context, ms |
| ---: | --- | --- | --- |
| ≤ 24 | 36 cells | mean +0.4 % (−0.6 to +2.8 %) | mean +0.7 % (−0.3 to +1.7 %) |
| 32 | b = 8, k = 3 | 36.92 → 33.90 (−8.2 %) | 37.46 → 35.67 (−4.8 %) |
| 32 | b = 16, k = 1 | 39.20 → 37.20 (−5.1 %) | 39.72 → 38.87 (−2.1 %) |
| 36 | b = 6, k = 5 | 38.44 → 35.43 (−7.8 %) | 38.65 → 36.67 (−5.1 %) |
| 36 | b = 12, k = 2 | 41.09 → 38.22 (−7.0 %) | 41.91 → 39.79 (−5.1 %) |
| 48 | b = 8, k = 5 | 45.94 → 41.89 (−8.8 %) | 47.67 → 43.90 (−7.9 %) |
| 48 | b = 12, k = 3 | 47.53 → 43.80 (−7.8 %) | 48.88 → 45.17 (−7.6 %) |
| 48 | b = 16, k = 2 | 48.94 → 45.84 (−6.3 %) | 50.04 → 47.27 (−5.5 %) |

Steps of 48 rows took 7.3 % less time on average (3.5 ms) and steps of 32 to 36 rows 5.6 % less. The cells of up to 24 rows, where neither kernel change acts, moved by the boot-to-boot offset.

## Output tolerance

The kernel changes keep steps of up to 24 rows bit-identical and change floating-point summation order above that. The release gate ran two cohorts of eight greedy requests, short Spec-Bench prompts and the same prompts behind a 12K-token code prefix, for 192 tokens with the draft length forced to 2 (24 rows) or 5 (48 rows), two repeats each, and compared each stream's first differing token and the log-probability differences before it. The previous release compared with itself at the two draft lengths set the tolerance: 5 of 64 streams identical, mean first divergence at token 48.4 and a 99th-percentile log-probability difference of 0.305. The served release against the previous one at draft length 5 gave 7 of 64, 49.7 and 0.263. A first deployment at 14:21 UTC had counted 4 of 64 identical streams and was rolled back at 14:39 UTC; in the same run, the pair at draft length 2, where neither change acts, counted 1 of 64. The gate now checks the mean first divergence and the log-probability difference and reports the identical share.

## Served release on the daily (15:19 to 15:33 UTC)

Two fast headline runs on the idle served release, with the optional rank-1 LoRA mounted and requests on the base model name. Spec-Bench used 36 stratified prompts at c1 and 120 at c4 and c8, 256 forced output tokens and temperature zero. Cached code used a 64K shared prefix plus an 8K append per stream, 400 forced output tokens, temperature zero and seed 15. The previous column is the morning's served configuration from the [host-RAM KV tier measurement](../2026-12-05-dram-l2/NOTES.md).

| Cell | Previous configuration | Run 1 | Run 2 |
| --- | --- | --- | --- |
| Spec-Bench c1: wall / per-stream tok/s, verify step, acceptance length | 154.2 / 204.5, 15.43 ms, 3.154 | 166.2 / 203.3, 15.08 ms, 3.066 | 171.7 / 201.1, 15.56 ms, 3.130 |
| Spec-Bench c4 | 327.4 / 93.0, 29.79 ms, 2.772 | 351.3 / 97.5, 28.60 ms, 2.790 | 353.3 / 98.2, 28.61 ms, 2.809 |
| Spec-Bench c8 | 429.2 / 58.4, 40.31 ms, 2.354 | 458.1 / 62.6, 42.69 ms, 2.671 | 465.6 / 64.0, 42.17 ms, 2.700 |
| Code 64K + 8K c1: aggregate decode tok/s, step, accepted per step | 293.5, 16.11 ms, 5.062 | 301.1, 16.14 ms, 5.031 | 340.4, 16.24 ms, 5.431 |
| Code 64K + 8K c4 | 661.5, 29.96 ms, 5.036 | 599.0, 30.17 ms, 4.430 | 599.3, 30.42 ms, 4.442 |
| Code 64K + 8K c8 | 744.6, 38.78 ms, 3.546 | 751.0, 36.77 ms, 3.445 | 759.0, 36.27 ms, 3.441 |

At Spec-Bench c8 the calibrated costs choose longer drafts: the verify step grew 5 % and acceptance length 14 %, for 7 % to 9 % more wall output. Code c4 fell 9 % with acceptance (4.43 against 5.04 tokens per step) at about 1 % longer steps. Temperature-zero decode does not repeat run to run on this stack, so acceptance and the aggregate rates vary between runs. Rank voting recorded zero corrections over 33,208 steps.

## Base-only memory fraction

Without the adapter, `--gpu-memory-utilization 0.97` sized a larger KV pool and left 667 MiB free on the 64 GiB card after a cold 300K request. One qualification boot per fraction of the base-only configuration on December 5 (15:56 to 16:33 UTC):

| Fraction | GPU KV tokens | Free on the 64 GiB card after boot / after 300K | Spec-Bench c4 / c8 tok/s | 300K first token |
| ---: | ---: | ---: | --- | ---: |
| 0.970 | 2,457,453 | 1,783 / 667 MiB | 357.3 / 474.0 | 59.13 s |
| 0.965 | 2,235,359 | 2,189 / 1,081 MiB | 363.6 / 477.5 | 57.90 s |
| 0.962 | 2,102,199 | 2,449 / 1,477 MiB | 366.9 / 471.3 | 60.07 s |

The launcher sets 0.965 when `ADAPTER_ROOT` is empty. It keeps more than 1,024 MiB free after the 300K request, close to the 1,123 MiB of the adapter configuration at 0.97.

## Published image (19:07 UTC)

The image `sha256:b3b6d52126f0801d6a526dab8450d8f86025dba1a846c4bd96a1d49cb50a8b76` was built from recipe commit `476a609` with `scripts/publish-image.sh --build-only`. Its CPU checks verified 34 installed profile files and eight base and nine adapter plugin registrations. The public launcher started it on three 80 GiB cards and one 64 GiB card without the adapter, with empty runtime caches, the default 52 GiB container cap and automatic PCI and NUMA ordering. The API served after about eight minutes. Inside the container, `indexer_common.py` and `indexer_runtime.py` matched the daily's files by SHA-256, and the native seal recorded the image's previous seal as its parent. All four short greedy controls matched the daily.

| Cell | Wall or aggregate tok/s | Per-stream tok/s | Step, ms | Acceptance | TTFT p50 / p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spec-Bench c1 | 160.2 | 210.4 | 14.87 | 3.130 | 342.5 / 842.7 ms |
| Spec-Bench c4 | 352.8 | 97.9 | 28.38 | 2.780 | 233.5 / 1,693.7 ms |
| Spec-Bench c8 | 488.4 | 67.1 | 40.44 | 2.713 | 205.8 / 917.3 ms |
| Code 64K + 8K c1 | 288.3 | 288.3 | 16.13 | 5.000 | 1.96 / 1.96 s |
| Code 64K + 8K c4 | 622.7 | 155.7 | 30.24 | 4.567 | 5.74 / 8.19 s |
| Code 64K + 8K c8 | 772.8 | 96.6 | 35.78 | 3.435 | 10.09 / 20.88 s |

The cold 64K warmup took 11.864 s (5,523.9 input tok/s). The 300,000-token request took 59.817 s to its first token and returned the 64 output token IDs of the frozen reference; server counters recorded 0.2297 s for the 63 tokens after the first (274.25 tok/s). The pool held 2,235,359 GPU KV tokens with 4.13 GiB of KV budget per rank. Rank voting recorded zero corrections through 8,078 steps per rank, with zero Xids and volatile ECC errors and all links at Gen3 x16 and 225 W.

Against the December 2 public image, the same protocol moved Spec-Bench c4 from 355.1 to 352.8 tok/s (verify step 27.94 to 28.38 ms) and c8 from 484.7 to 488.4 (36.18 to 40.44 ms, acceptance 2.368 to 2.713), and cached code c8 from 730.8 to 772.8 (37.16 to 35.78 ms).

## Sixteen streams (22:20 UTC)

The headline protocol stops at eight streams. A second boot of the published image with the same public launcher, without the adapter and with empty runtime caches, ran its two cells at c16. The client reuses the headline instrument unchanged: Spec-Bench sends the same 120-prompt subset with 256 forced tokens, and cached code shares the same 64K prefix with an 8K append per stream. The code cell uses the first sixteen tasks of the frozen task order, which contain the tasks of c1, c4 and c8, and 1,600 forced output tokens per stream. At 400 tokens the first streams finished before the last 8K append was prefilled (a trial on the served daily at 21:40 UTC), so the instrument found no interval where all sixteen streams decode together. The boot held 2,235,359 GPU KV tokens and recorded zero Xids, volatile ECC errors and rank-vote corrections through 1,604 steps per rank, with all links at Gen3 x16 and 225 W.

| Cell | Wall or aggregate tok/s | Per-stream tok/s | Step, ms | Acceptance | TTFT p50 / p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spec-Bench c16 | 549.6 | 38.6 | 61.16 | 2.360 | 338.6 / 3,834.0 ms |
| Code 64K + 8K c16 (1,600 tokens) | 973.1 | 60.8 | 47.68 | 2.903 | 23.68 / 39.67 s |

Against c8 of the first boot, sixteen streams raised Spec-Bench wall output from 488.4 to 549.6 tok/s (+12.5 %) and the cached-code aggregate from 772.8 to 973.1 tok/s (+25.9 %). The Spec-Bench step at c16 is derived from acceptance and median per-stream time per token, so it includes the prefill of requests that start while others decode; the cached-code step covers decode only. The 16 appends of 8K tokens took up to 39.67 s to their first token.

The served daily with the adapter ran the same client at 21:44 UTC with base-name requests: Spec-Bench c16 574.8 wall tok/s, 39.5 per stream, verify step 59.63 ms, acceptance 2.356, TTFT p50 / p99 361.1 / 1,509.8 ms; cached code c16 948.8 aggregate tok/s, 59.3 per stream, step 48.61 ms, 2.888 accepted per step, append TTFT 18.16 / 33.58 s. A first daily run at 21:40 UTC measured Spec-Bench c16 at 537.1 wall tok/s (64.05 ms).

## Summary provenance

`summary.json` comes from `bench/export_headline_v3.py` on the run's raw headline report, whose SHA-256 is recorded as `source_sha256`; the raw report is not published. The exporter requires the report's image to equal `config/served.json`'s `image`, the local ID of the serving child image, so it ran with a copy of the plan whose `image` was the published image's ID (the same digest as on GHCR). The 300K server timing comes from the run's metric snapshots before and after that request (`--server-300k`). The two c16 cells come from the second boot's raw receipt (`--c16`), whose SHA-256 is recorded under `c16.source_sha256`. `profile_label` was added after export.
