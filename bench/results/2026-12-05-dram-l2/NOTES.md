# Host-RAM KV tier and eight-session long-decode graphs

The served configuration of December 5, 2026 UTC adds two changes to the December 2 configuration. Patch 0031 extends the 524,288-token FULL decode graphs from one or two decode sessions to one through eight, 32 per rank, and reserves 17 MiB per added graph when the memory profile sizes the KV pool, so the 64 GiB card keeps at least 1,024 MiB free after a 300K cold prefill. The GPU KV pool is 2,685,556 tokens (4.88 GiB per rank). Patch 0032, `--kv-offloading-size 8 --kv-offloading-backend native` and a 12 GiB `/dev/shm` add vLLM's native KV offload: evicted prefix blocks stay in an 8 GiB shared host-RAM region and load back on a prefix hit. [Evidence](evidence.json) · [Headline summary](summary.json) · [Patches](../../../docs/PATCHES.md).

## Why patch 0032 is needed

The offload connector stores one slot for all tensor-parallel ranks only when every KV group declares how many ranks share it. The DeepSeek V4 model in the same vLLM revision sets `max_tp_shards=1` on its single-head KV specs; the V4.1 model files do not. Without the field, the connector wrote a separate copy for each of the four ranks: 921,600 bytes per 128-token block, about 1.19M tokens in 8 GiB, fewer than the GPU pool holds. A prefix evicted from the GPUs was then also gone from host RAM, and a December 5 boot without the patch restored no prefix. With the field on the two `MLAAttentionSpec` and one `CircularBufferSpec` constructors, all four ranks registered one 233,472-byte slot per block, and 8 GiB holds 4,709,376 tokens, 1.75 times the GPU pool.

## Restores (boot from 05:49 UTC)

One request at a time, temperature zero, synthetic number lists. Each prompt ran cold, then with a question about its first number while it was still in GPU KV (control). After the offload stores settled, only the GPU prefix cache was reset, and the prompt with the question ran again, so every cached token came from host RAM. Then five 300K prompts ran cold, the GPU prefix cache was reset, and the oldest one ran again with the question.

| Request | Prompt tokens | Cached tokens | Time to first token | Answer matches the control |
| --- | ---: | ---: | ---: | --- |
| 32K, in GPU KV (control) | 31,993 | 31,872 | 0.707 s | yes |
| 32K, restored from host RAM | 31,993 | 31,872 | 0.347 s | yes |
| 300K, in GPU KV (control) | 299,964 | 299,904 | 1.314 s | yes |
| 300K, restored from host RAM | 299,964 | 299,904 | 1.510 s | yes |
| Oldest of five 300K prompts, restored | 299,972 | 299,904 | 1.558 s | yes |

The cold 300K prefill took 78.5 s on this boot. Each 300K restore loaded 2.16 GB: the one stored slot copied into each of the four ranks. Only the first rank registered the shared region with CUDA; the other three received `cudaHostRegister` error 1 and access it as pageable memory.

## Sessions

Twelve synthetic sessions of about 250K tokens ran at concurrency 8 for three turns, each turn appending 1,000 tokens. Wall time includes waiting for one of the eight slots. The comparison boot ran the same load at 02:37 UTC without patch 0032.

| Turn | Median wall, with patch 0032 | Requests with zero cached tokens, with patch 0032 | Median wall, without | Requests with zero cached tokens, without |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 43.8 s | 0 of 12 | 126.4 s | 1 of 12 |
| 3 | 12.6 s | 0 of 12 | 97.6 s | 3 of 12 |

With the patch, every second and third turn found at least 249,856 tokens cached. Neither run had errors or preemptions.

## Headline (06:36 and 06:56 UTC)

Two loopback boots on December 5 measured the same frozen cells: the configuration with patch 0031 and without the tier, then the served configuration. Both used the serving child image with the optional rank-1 LoRA mounted and requests on the base model name (`deepseek-v4.1-flash-1017`), and enabled vLLM's development endpoint for the client's prefix-cache resets. Spec-Bench used 36 stratified prompts at c1 and 120 at c4 and c8, 256 forced output tokens and temperature zero. Cached code used a 64K shared prefix plus an 8K append per stream, 400 forced output tokens, temperature zero and seed 15. Each column is one run.

| Cell | Without the tier | Served configuration |
| --- | --- | --- |
| Spec-Bench c1: wall / per-stream tok/s, verify step, acceptance length | 160.5 / 208.2, 15.15 ms, 3.154 | 154.2 / 204.5, 15.43 ms, 3.154 |
| Spec-Bench c4 | 335.5 / 93.2, 29.25 ms, 2.726 | 327.4 / 93.0, 29.79 ms, 2.772 |
| Spec-Bench c8 | 428.2 / 57.9, 41.01 ms, 2.377 | 429.2 / 58.4, 40.31 ms, 2.354 |
| Code 64K + 8K c1: aggregate decode tok/s, step, accepted per step | 341.4, 16.03 ms, 5.431 | 293.5, 16.11 ms, 5.062 |
| Code 64K + 8K c4 | 629.7, 30.08 ms, 4.591 | 661.5, 29.96 ms, 5.036 |
| Code 64K + 8K c8 | 749.0, 37.25 ms, 3.504 | 744.6, 38.78 ms, 3.546 |
| Cold 64K prefill, input tok/s | 5,392.1 | 5,380.2 |

Step times differ by −1.7 % to +4.1 % with mixed signs. Temperature-zero decode does not repeat run to run on this stack, so acceptance length varies between runs, and a same-boot A/A on December 5 left step time unresolved to ±2.1–2.6 % at c4 and c8 after nine pairs. The c1 Spec-Bench cells reached the same acceptance length (3.154), and the verify step there was 0.28 ms longer with the tier. The aggregate rates also follow acceptance: the c1 coding cell fell 14 % at 0.5 % longer steps because acceptance fell from 5.43 to 5.06. Both boots recorded zero Xids, volatile ECC errors and rank-vote corrections (8,066 steps per rank on the served configuration).

## Production check (08:02 UTC)

The service started the served configuration at 08:01:25 UTC and verified it at 08:02:36 UTC. All four ranks registered the one-slot layout in one 8.59 GB region, and the GPU pool was 2,685,556 tokens. A 300,000-token frozen request returned the same prompt hash and the same 64 output token IDs as the December 2 reference, with a 59.96 s first token, and every rank captured 32 wide graphs and replayed a 300,006-token decode step. That request stored 539.8 MB into the tier. Afterwards the 64 GiB card had 1,063 MiB free and the 80 GiB cards 1,661, 1,513 and 1,503 MiB. Rank voting recorded zero corrections in 235 steps per rank, with zero Xids and volatile ECC errors.

## Host memory

The region lives in the container's `/dev/shm` and counts against its 52 GiB memory cap. At 08:03 UTC the fresh container held 15.0 GB of anonymous memory and 9.3 GB of shared memory, with the rest of its usage in reclaimable page cache, mostly the Engram tables. The previous configuration's anonymous memory grew from 15.7 to 35.5 GB over two days of agent traffic; that growth is not yet attributed. At that level, anonymous memory plus the tier would total about 44.8 GB of the 55.8 GB cap.

## Not tested

The public GHCR image was not booted with this configuration. Its two V4.1 model files are byte-identical to the serving child's, and the launcher mounts the patched copies over both images.
