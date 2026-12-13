| Measured (UTC) | Mode | Model | Image | Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | KV pool | Build | Workload | Gate | Publishable | Description | File |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- |
| 2026-12-13 09:27 | qualify | deepseek-v4.1-flash-1017 | thin-4dd8318ce0e3 | thin-37554ad-4d | 207.4 (219.8) | 416.5 (101.9) | 554.0 (69.6) | 689.2 (43.4) | 0.71 | 1.03 | 3,474,422 | 4d88b67-dirty (changed) | 8d3dfb6a | PASS | yes | 4:drafter ring-DMA pacing unlocked by prep-graph decode capture, register-direct MXFP4 r3, repetition detection | 2026-12-13-wave10b/qualify.json |
| 2026-12-13 04:12 | qualify | deepseek-v4.1-flash-1017 | thin-4dd8318ce0e3 | — | 204.0 (199.5) | 388.8 (104.1) | 528.8 (67.8) | 680.1 (42.6) | 0.71 | 0.84 | 3,474,422 | c9fbee6 (changed) | 8d3dfb6a | PASS | yes | — | 2026-12-13-wave10/qualify.json |
| 2026-12-12 16:59 | qualify | deepseek-v4.1-flash-1017 | thin-4dd8318ce0e3 | — | 198.4 (196.3) | 405.8 (96.3) | 530.2 (64.9) | 662.8 (42.7) | 0.77 | 1.27 | 3,475,503 | c5d72c0-dirty (changed) | 8d3dfb6a | PASS | yes | — | 2026-12-12-fitq-wave9/qualify.json |
| 2026-12-12 09:54 | qualify | deepseek-v4.1-flash-1017 | thin-4dd8318ce0e3 | — | 197.9 (205.6) | 401.9 (107.9) | 514.8 (63.4) | 639.9 (40.7) | 0.64 | 0.88 | 3,441,372 | 9a92313 (changed) | 8d3dfb6a | FAIL | the gate report is FAIL | — | 2026-12-12-fitq-qualify/qualify.json |
| 2026-12-12 00:46 | qualify | deepseek-v4.1-flash-1017 | thin-6473df9ea00a | — | 165.1 (167.4) | 394.1 (97.0) | 487.7 (60.3) | 626.2 (38.3) | 0.69 | 1.07 | 2,529,682 | 1732618 (changed) | 8d3dfb6a | PASS | yes | — | 2026-12-12-qualify/qualify.json |
| 2026-12-11 15:24 | qualify | deepseek-v4.1-flash-1017 | thin-dba125623d34 | — | 170.2 (160.8) | 366.9 (90.2) | 462.6 (58.7) | 601.0 (36.3) | 0.76 | 1.20 | 2,535,090 | 291dd1f (changed) | 8d3dfb6a | PASS | yes | Candidate-only decode/prefill readers, WIDE top-k, 4-way block-split indexer, c1 Markov drafter | 2026-12-11-qualify/qualify.json |
| 2026-12-10 13:27 | qualify | deepseek-v4.1-flash-1017 | thin-15950dea268a | — | 181.3 (183.8) | 381.5 (91.6) | 481.4 (61.1) | 590.8 (36.8) | 0.67 | 0.88 | 2,537,373 | 0263dea | 8d3dfb6a | PASS | yes | Decode indexer sharded from 12 rows, down from 24 | 2026-12-10-indexer-12/qualify.json |
| 2026-12-07 14:03 | qualify | deepseek-v4.1-flash-1017 | thin-4dd8318ce0e3 | — | 187.2 (183.1) | 369.3 (91.4) | 481.8 (56.2) | 619.3 (39.0) | 0.73 | 1.08 | 2,537,373 | — | unknown | PASS | yes | Serving profile as one image layer, decode indexer split across ranks | 2026-12-07-qualify/qualify.json |

Earlier measurements, before qualification receipts:

| Measured (UTC) | Model | Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT p50 c1 (s) | TTFT p50 c16 (s) | Prefill | KV pool | Description | Source | File |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 2026-12-05 19:07 | deepseek-v4.1-flash-1017 | 16-sessions | 288.3 | 622.7 | 772.8 | 973.1 | 1.96 | 23.7 | 5.52k | 2.24M | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,523.9 tok/s) | bench/results/2026-12-05-sixteen-sessions/summary.json | 2026-12-05-sixteen-sessions/cached-code.legacy.json |
| 2026-12-05 06:56 | deepseek-v4.1-flash-1017 | RAM-tier | 293.5 | 661.5 | 744.6 | — | 1.96 | — | 5.38k | 2.69M | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,380.2 tok/s) | bench/results/2026-12-05-dram-l2/summary.json | 2026-12-05-dram-l2/cached-code.legacy.json |
| 2026-12-02 17:43 | deepseek-v4.1-flash-1017 | Public-image | 341.1 | 663.0 | 730.8 | — | 1.92 | — | 5.60k | 2.90M | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,600.4 tok/s) | bench/results/2026-12-02-public-image/summary.json | 2026-12-02-public-image/cached-code.legacy.json |
| 2026-12-02 12:47 | deepseek-v4.1-flash-1017 | Long-graphs | 336.8 | 693.6 | 708.5 | — | 1.98 | — | 5.56k | 2.98M | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,564.0 tok/s) | bench/results/2026-12-02-long-decode/summary.json | 2026-12-02-long-decode/cached-code.legacy.json |
| 2026-12-02 10:52 | deepseek-v4.1-flash-1017 | 512K-API | 289.7 | 571.5 | 752.2 | — | 2.00 | — | 5.42k | 2.98M | Cached code 64K+8K (mean per-stream); cold 64K prefill measured (5,417.5 tok/s) | bench/results/2026-12-02-512k-api/summary.json | 2026-12-02-512k-api/cached-code.legacy.json |
| 2026-12-02 08:38 | deepseek-v4.1-flash-1017 | Front-tail | 323.1 | 604.1 | 709.7 | — | 1.95 | — | 5.49k | 2.98M | Cached code 64K+8K (mean per-stream); cold 64K prefill (~5,490 tok/s) estimated from same-day 512K-API (5,417.5) and Long-graphs (5,564.0) on identical weights/kernels | bench/results/2026-12-02-front-tail/summary.json | 2026-12-02-front-tail/cached-code.legacy.json |
| 2026-11-24 00:33 | deepseek-v4.1-flash-1017 | r18b | 260.6 | 398.7 | 456.3 | — | 2.59 | — | 3.74k | 2.48M | Cached code 64K+8K (mean per-stream); cold 60K prefill from 2026-11-23 r18b curve (3,738.2 tok/s); c8 TTFT p99 (~24.3 s) estimated from r7f Gen2 p99/p50 ratio (1.735x) | bench/results/2026-11-24-current-r18b-headline/summary.json | 2026-11-24-current-r18b-headline/cached-code.legacy.json |
| 2026-11-16 22:16 | deepseek-v4.1-flash-1017 | r7f | 265.6 | 387.6 | 404.3 | — | 2.71 | — | 3.68k | 1.59M | Cached code 64K+8K (mean per-stream); cold 8K prefill (3,680 tok/s) and KV pool (1,586,372) carried from identical r7e kernels | bench/results/2026-11-16-current-r7f-headline/summary.json | 2026-11-16-current-r7f-headline/cached-code.legacy.json |

Legacy summaries are hand-written presentation, not receipts: no build or workload, never publishable evidence, and never read by `diff` or the README progression.

8 legacy summaries listed separately: hand-written, not receipts.


Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); on a sweep row, the level's throughput. TTFT is the p50 at that concurrency (a sweep's at its level). Gate is the attached full gate report's status, followed by each row a human waived for this receipt, with its own FAIL and why; Publishable is yes, with waiver when the waived rows were all that stood in the way, or the first reason the receipt is not.

Build is the sonde-llm build that wrote the receipt, marked (changed) when it differs from the previous receipt of the same progression; a new build alone is no workload change. Workload is the first eight hex digits of the receipt's workload sha256, or unknown when it records none; changed names the components that differ from the previous receipt of the same mode, model and variant, whose numbers it does not compare with.

Release and Description are the receipt's release label and one-line description (bench --release and --description), or those of the release note beside it, which win.

8 receipt(s) listed; skipped 112 other JSON file(s) and 0 measure block(s), which `sonde-llm verdict` reads.
