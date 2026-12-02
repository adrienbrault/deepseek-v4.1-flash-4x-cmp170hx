# Long-context FULL decode graphs

The December 2, 2026 UTC qualification used the base model name at temperature zero. Existing 262,144-token graphs served short decode batches. Eight more graphs per rank covered one or two decode requests up to 12 rows with a 524,288-token indexer bound. Four ranks replayed a six-row graph at 300,000 tokens, with a scheduled bound of 300,006. The prompt hash and 64-token output hash matched the previous configuration. Four short greedy controls also matched after the long request. [Replay checks](replay.json).

At 300,000 cold input tokens the client recorded a 58.355 s time to first token. The server measured 0.231 s from its first token to completion, or 273.28 tok/s for the remaining 63 tokens. The previous profile measured 2.317 s over the same token count, or 27.19 tok/s. The benchmark client measured 707.79 tok/s between streamed chunks on the new profile and 29.03 on the previous one. Buffered delivery makes the two rate windows differ substantially on a short output. [Server counters](server-300k.json) · [Qualification](summary.json) · [Previous qualification](../2026-12-02-512k-api/summary.json).

The frozen 36/120/120-request Spec-Bench cells forced 256 output tokens each. The 64K cached coding cells added 8K fresh tokens per stream and forced 400 output tokens, with seed 15. Cached-code c8 fell from 752.2 to 708.5 aggregate decode tok/s on these two boots. A separate one-token cold 64K request reached 5,564.0 input tok/s. The service allocated 2,978,676 KV slots, 4,447 fewer than the earlier profile. Graph memory grew from 822 to 924 MiB per rank. All four PCIe links ran at Gen3 ×16, with zero kernel Xids, volatile ECC and vote corrections through 8,442 checked steps per rank. [Measured cells and percentiles](summary.json) · [Previous configuration](../2026-12-02-512k-api/summary.json).

The 102,400-token offline KL, agreement and next-token accuracy results were measured earlier on December 2 with the same model weights. [Dated quality reference](../2026-12-02-front-tail/quality.json).

The profile entered production at 13:14:42 UTC. The 13:15:47 UTC check verified four 524,288-token aliases, four matching greedy replies, the four source hashes, all rank captures and replay of the six-row 300K step. The production request returned the same 64 output IDs with a 59.051 s cold TTFT. Health returned HTTP 200, with four Gen3 ×16 links at 225 W, zero kernel Xids and volatile ECC, zero corrections in 237 votes per rank and both service observers active. [Production check](production.json).

## Repeated short-workload control

A second boot of the previous profile repeated the six short cells at 13:02 UTC using the same model alias, prompt hashes, temperature and output lengths. It had 2,983,123 KV slots and recorded zero rank corrections, kernel Xids and volatile ECC errors. It omitted the 300K test. The changes from the first to the second run of the previous profile illustrate the spread of single-boot throughput measurements.

| Cell | Previous profile repeat, tok/s | Long-decode profile, tok/s | Previous verify or coding step, ms | Long-decode verify or coding step, ms |
| --- | ---: | ---: | ---: | ---: |
| Spec-Bench c1 | 172.4 | 160.9 | 15.14 | 14.77 |
| Code 64K + 8K c1 | 342.8 | 336.8 | 16.43 | 16.05 |
| Spec-Bench c4 | 351.2 | 339.9 | 28.54 | 28.87 |
| Code 64K + 8K c4 | 609.3 | 693.6 | 29.57 | 29.59 |
| Spec-Bench c8 | 449.7 | 441.5 | 38.82 | 39.59 |
| Code 64K + 8K c8 | 722.0 | 708.5 | 38.52 | 37.27 |
