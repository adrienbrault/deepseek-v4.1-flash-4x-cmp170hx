# Published image on four CMP 170HX GPUs

On December 2, 2026 the public base-only launcher served the pinned GHCR image on three 80 GiB cards and one 64 GiB card. It started with empty runtime caches, the existing assembled weights, automatic PCI/NUMA ordering and the default 52 GiB container RAM cap. The API became ready in about eight minutes and advertised a 524,288-token session maximum. Anonymous manifest retrieval returned the same digest. [Release and measurements](screen.json).

Both runs measured the base model. The daily had the optional adapter loaded and used a different rank order. The client, dataset, 36/120/120 Spec-Bench sample selection, tokenizer and coding prompts matched. Each configuration contributed one boot to this comparison. [Daily measurements](../2026-12-02-long-decode/).

| Workload | Daily tok/s | Public tok/s | Public per stream | Verify ms, daily → public | Public TTFT p50 / p99 ms | Public acceptance |
|---|---:|---:|---:|---:|---:|---:|
| Spec-Bench c1 | 160.9 | 160.0 | 205.8 | 14.77 → 15.16 | 336 / 834 | 3.120 |
| Spec-Bench c4 | 339.9 | 355.1 | 98.0 | 28.87 → 27.94 | 228 / 1,732 | 2.740 |
| Spec-Bench c8 | 441.5 | 484.7 | 65.5 | 39.59 → 36.18 | 236 / 654 | 2.368 |
| Code 64K + 8K c1 | 336.8 | 341.1 | 341.1 | 16.05 → 16.24 | 1,924 / 1,924 | 5.354 |
| Code 64K + 8K c4 | 693.6 | 663.0 | 165.7 | 29.59 → 29.34 | 5,649 / 7,959 | 4.710 |
| Code 64K + 8K c8 | 708.5 | 730.8 | 91.4 | 37.27 → 37.16 | 9,742 / 20,262 | 3.357 |

Spec-Bench reports wall output tok/s. Code reports aggregate decode tok/s and time to first token after the 8K append. Spec-Bench c4 p99 TTFT increased from 796 to 1,732 ms. The three slowest public c4 requests were in the first batch. At Code c4, verify time decreased 0.8% and acceptance fell from 4.994 to 4.710 tokens per step.

| Cold prompt | Daily prefill tok/s | Public prefill tok/s | Public TTFT p50 / p99 | Daily / public decode tok/s |
|---|---:|---:|---:|---:|
| 65,536 tokens | 5,564.0 | 5,600.4 | 11.702 / 11.702 s | — |
| 300,000 tokens | 5,140.9 | 5,177.5 | 57.943 / 57.943 s | 273.28 / 276.71 |

Each cold prompt ran once. At 300K, all four ranks replayed the six-row FULL graph. The 64 output IDs matched the daily. Server counters recorded 0.22767 seconds for the 63 tokens following the first. All four short greedy controls also matched the daily.

| Boot | KV slots | PCIe links | Xid | Volatile ECC | Rank-vote corrections |
|---|---:|---|---:|---:|---:|
| Daily | 2,978,676 | 4 × Gen3 x16 | 0 | 0 | 0 |
| Public base-only | 2,898,876 | 4 × Gen3 x16 | 0 | 0 | 0 |

The public run completed 8,283 vote steps per rank and allocated 79,800 fewer KV slots (2.68%). The four-equal-card configuration and the optional adapter on the published image retain CPU validation only.

## Summary provenance

The numeric fields of `summary.json` come from the run's raw headline report, whose SHA-256 is recorded as `source_sha256`; the raw report is not published. The `image` (registry digest), `configuration` and `profile_label` fields record the base-only public run and were written outside the committed exporter. `bench/export_headline_v3.py` checks a report against `config/served.json`, which records the adapter-enabled production profile (local image ID `sha256:4f22494bbff3a020fb4246e1f58e5c5acc44369826d9c636b530e13047bd05db`, 2,978,676 KV slots), so it does not regenerate this summary. `screen.json` records the recipe revision `f6ea638`, rewritten as `f9c0668` on 2026-12-04. [Revision mapping](../../../docs/PROVENANCE.md#published-image-revision).

## GPU memory and chart sources

The four workers loaded 258.57 GiB of model weights and buffers and allocated 3.24 GiB of CUDA graphs. The rounded worker KV budgets ranged from 5.18 to 5.29 GiB. Using the smallest budget on all four ranks gives about 20.72 GiB for shared KV. The remaining 21.47 GiB of nominal capacity includes other allocations, device reservations and free memory. [Per-rank counters](memory.json).

Rebuild the rounded throughput, latency and VRAM charts from the repository root.

```sh
run=bench/results/2026-12-02-public-image
uv run bench/plot.py --headline "$run/summary.json" --vram "$run/memory.json"
```
