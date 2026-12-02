# Front+tail hybrid qualification and production

The December 2, 2026 UTC base-model benchmark ran on one boot before profiling. All Spec-Bench cells used 120 stratified prompts with 256 forced output tokens at temperature zero. Output tok/s includes prefill. Verify milliseconds are 1,000 times acceptance length divided by per-stream output tok/s. Coding cells used shared cached prefixes, 400 forced output tokens per stream, seed 15 and one batch per cell. Aggregate coding decode sums the measured rates over the common decode interval. [All 12 cells, latency distributions and input hashes](summary.json).

Against the November 30 two-boot reference with rank voting, the respective wall rates at c1/c4/c8 were 152.2/286.9/356.8 tok/s and 152.3/330.8/422.8 tok/s on December 2. Verify steps changed from 17.25/34.40/49.75 to 16.17/30.60/41.44 ms. Median c1 TTFT increased from 204 to 327 ms. At 64K + 8K and concurrency eight, p99 append TTFT increased from 17.22 to 21.82 s.

The same-weights teacher-forced INT8 screen measured 0.02988499 nats KL against official logits, 93.6748% top-1 agreement and 63.55% next-token accuracy, on 102,400 jointly finite positions. The previous checkpoint scored 0.03739242, 93.1630% and 63.54% on 102,399 positions. [Metric direction and sample counts](quality.json).

The qualification run allocated 2,976,513 KV tokens. All ranks captured and replayed all five mixed buckets. Vote corrections were zero through 17,084 steps. At 09:25:30 UTC the production boot became active with 2,983,123 slots. Its mixed smoke exercised 256, 512 and 1024 on each rank and recorded zero corrections through 222 steps per rank. Each of four cards ran at Gen3 x16 and a 225 W limit with zero volatile ECC counters and zero kernel Xids. [Production receipt](production.json).

## Production VRAM

Across 304 GiB of physical VRAM, the model load took 258.6 GiB including persistent model buffers. The shared KV pool used approximately 21.3 GiB, the CUDA graph pools took 3.2 GiB and other device allocations accounted for approximately 12.3 GiB. The production snapshot had 8.6 GiB free. The model load values by TP rank were 68.48, 53.08, 68.45 and 68.56 GiB. CUDA graph capture reported 0.80 GiB on each rank. [Allocation and device snapshot](production.json)

The TP4 planner uses the smallest rank’s block count on all four ranks. Per-rank KV budgets ranged from 5.33 to 5.44 GiB. The card estimates resident KV from four times the limiting budget, rounded to one decimal place. Other device allocations are the remainder of NVIDIA-reported usage after model, KV and graph pools. That remainder includes CUDA context, workspaces and allocator reservations. Adding the activation peak separately would double count some of that memory.

## Session sizing

The published operating target is up to 524,288 tokens per session. Eight sessions of 262,144 tokens need 2,097,152 slots. Three 524,288-token sessions plus five 262,144-token sessions use 2,883,584 slots and leave 99,539 slots in the production pool. The benchmark boot and the promoted service used an engine request ceiling of 1,048,576. The largest timed coding cell used a cached 65,536 tokens plus an 8,192-token append and 400 output tokens per stream. The session sizing figures describe shared capacity.
