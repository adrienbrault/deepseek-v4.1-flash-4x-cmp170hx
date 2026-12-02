# Solo prefill and graph padding

The December 2, 2026 UTC experiment kept the front+tail hybrid weights, unpadded stock Marlin, INT8 A4NX and the five mixed graph buckets. A single-request prefill that would have padded up to a larger mixed bucket used eager execution. The comparator was the earlier front+tail qualification boot on the same four Gen3 x16 cards at 225 W each. [Promoted qualification](../2026-12-02-front-tail/summary.json), [all twelve comparisons](comparison.json).

| Workload | c1 tok/s · verify ms | c4 tok/s · verify ms | c8 tok/s · verify ms |
|---|---:|---:|---:|
| Spec-Bench | 159.8 · 15.02 | 339.1 · 29.12 | 441.8 · 39.53 |
| Cached code 1K + 2K | 347.4 · 15.77 | 671.3 · 27.51 | 756.5 · 35.82 |
| Cached code 32K + 2K | 341.4 · 16.04 | 585.4 · 28.96 | 728.0 · 36.13 |
| Cached code 64K + 8K | 297.8 · 16.04 | 609.0 · 28.59 | 766.5 · 37.19 |

The base name completed 120 Spec-Bench prompts at 256 forced output tokens per request and temperature zero. Its wall output at c4/c8 rose 2.5% and 4.5% across boots. The daily comparator measured 152.3, 330.8 and 422.8 tok/s at 16.17, 30.60 and 41.44 ms per verify step. Coding measured the sum of stream rates over the common decode interval, with the frozen tasks, 400 output tokens per stream, seed 15 and temperature zero. The 64K c1 coding rate declined 7.8%. [Paired per-cell rates and timing percentiles](comparison.json).

Median c1 time to first token increased from 326.7 to 337.4 ms. Median c4/c8 time to first token increased from 252/262 to 279/275 ms. At 64K + 8K and c8, p99 append time was 21.86 s against 21.82 s. All twelve verify-step measurements improved. The owner selected the solo-prefill runner as the base for the next daily with a 524,288-token API cap. Its benchmark used the 1,048,576-token engine configuration. Comparisons are between boots.

Four prompt lengths yielded the same greedy completion IDs as the daily. All four ranks reported the eager path on a 111-row prompt. The boot held 2,983,123 KV tokens. All ranks reported zero corrections through 16,400 steps. The kernel Xid count and both volatile ECC counts on all cards were zero. The restored daily returned HTTP 200. [Verification counters](comparison.json).

## Compilation scope

A separate CPU-only call into the serving image’s vLLM 0.34.0 compilation resolver returned `NONE` for `VLLM_COMPILE` with the active breakable-graph setting. The installed NVIDIA text, vision-wrapper and DSpark sources had zero classes marked for vLLM whole-model compilation. The flag-only path produced no compiled c4/c8 trace. The throughput table measures the solo-prefill selector.
