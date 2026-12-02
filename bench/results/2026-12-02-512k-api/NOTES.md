# Serving a 512K per-request API budget

The base and three other model aliases advertised 524,288 tokens after activation at 10:38:35 UTC on December 2, 2026. Generation checks rendered input plus requested output after any explicit truncation. The boundary check passed one input token with a 524,287-token output budget and stopped after one output token. Combined-budget overflow, oversized streaming chat and 524,289 input IDs returned HTTP 400. The engine retained its internal 1,048,576-token limit. [Production receipt](production.json).

The boot allocated 2,983,123 KV tokens. All four ranks captured the five piecewise sizes, replayed mixed batches at 128, 256, 512 and 1,024 rows, and recorded the solo eager path at 129 rows. The four greedy identity prompts matched the previous runner. Every rank reported zero corrections over 232 checked steps at cutover. The four PCIe links ran at Gen3 x16 and the four power limits were 225 W. Health returned HTTP 200, with zero kernel Xids and zero volatile ECC errors. [Production receipt](production.json).

## Production headline

The December 2 production measurement began at 10:52 UTC. At c1/c4/c8, Spec-Bench delivered 161.9 / 339.1 / 438.2 wall output tok/s with 14.92 / 29.05 / 40.23 ms per verify step. The 36-prompt c1 cell took 56.93 s. Median TTFT was 325.9 / 248.6 / 269.8 ms. The two concurrent cells each used the same 120 frozen prompts as the previous qualification. Each request used a fresh cache salt. [Protocol, percentiles and counters](summary.json).

Cached 64K + 8K coding throughput was 289.7 / 571.5 / 752.2 aggregate decode tok/s. Versus the previous December 2 qualification this fell 10.3% at c1 and 5.4% at c4, and rose 6.0% at c8. Code c8 append p99 measured 21.49 s versus 21.82 s. A cold 65,536-token prefix took 12.097 s to the first token (5,417.5 input tok/s). A separate 300,000-token input generated 64 tokens at 29.03 decode tok/s with 60.105 s to first token. The code and the 300K test use different prompts, output budgets and decode-rate windows. Both are base-name measurements at temperature zero. [Current results](summary.json) · [Earlier qualification](../2026-12-02-front-tail/summary.json).

The post-run observer confirmed HTTP 200, zero kernel Xids, zero volatile ECC errors and zero corrections through 8,434 checked steps on each of four ranks. The earlier cutover and the later headline used the same selected configuration. The December 2 offline KL/accuracy evaluation used the same weights and activation settings. [Headline health](summary.json) · [Dated quality reference](../2026-12-02-front-tail/quality.json).

## Historical c1 comparison

The streamlined protocol preserves the relative launch order of 36 selected prompts from the earlier 120-request c1 runs, six per category. Reducing the archived per-request arrays produces a median first-token latency of 322.0 ms for the previous production selector. The six strata account for 60.153 s of summed request latency (153.21 output tokens per summed request-second) on that boot, against 56.026 s (164.50) on the solo-prefill experiment. These projections omit inter-request gaps. Acceptance and verify-step timing were recorded only at the whole-run level, so the 36-request historical rows leave them unavailable. [Historical projection and original 120-request measurements](historical-36.json).

## Dated kernel measurements

The single-card W4A8 expert-prefill experiment reached 0.715× geometric-mean stock Marlin throughput at TP shard widths 384, 512 and 640. Production continues to use unpadded stock Marlin. [Measurements and numerical controls](../2026-12-02-w4a8-prefill/NOTES.md).

The four-rank microbatch probe showed no lossless speedup at decode shapes. A separate CPU replay modeled 32- and 64-token context-copy proposals on public coding turns. [Split execution timings and replay scope](../2026-12-02-overlap-and-copy/NOTES.md).

A one-card comparison of newer A4NX decode kernels measured 1.121× throughput on the isolated 16- and 24-row shapes. [A4NX timings and bitwise controls](../2026-12-02-a4nx-decode/NOTES.md).
