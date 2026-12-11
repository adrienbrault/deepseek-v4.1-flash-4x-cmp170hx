# Qualify run of the deep-context thin-layer image, December 11, 2026 UTC

This directory holds the single qualify run of image `sha256:8558471587ebd29211a245cb224b07e656a44ac726c4c11767cfa806c52c5df8`. The same receipt promoted the image on the 4x CMP 170HX box and fills the README's numbers, charts, card and progression row.

## Image

The image is built with `PROFILE_BASE` set to the December 5 published image `sha256:b3b6d52126f0801d6a526dab8450d8f86025dba1a846c4bd96a1d49cb50a8b76`. Only the Dockerfile's last stage ran: `docker/install_profile.py` installed the 44 pinned overlay and configuration files from `config/served.json` on the CPU. The profile carries the December 10 decode indexer split from 12 rows (`DSV41_INDEXER_DECODE_SHARD_MIN_ROWS=12`), the candidate-only decode and prefill indexer readers (`DSV41_INDEXER_SPARSE_READER=1`, `DSV41_PREFILL_CANDIDATE_READER=1`), the WIDE-bucket native top-512 selector (`DSV41_WIDE_TOPK=1`), the single-stream greedy Markov drafter (`DSV41_C1_MARKOV=greedy`), the exact 4-way block-split indexer for non-reader decode layers (`DSV41_BLOCK_SPLIT_INDEXER=1`, transient per-call workspace), and the depth-aware verification table shipped dark behind a live switch (`VLLM_DSV41_AV_DEPTH_SWITCH`).

## Boot

The serving stack's own launcher started the image on December 11 with the optional rank-1 adapter mounted and `gpu_memory_utilization=0.97`. Every request used the base model name. All four cards ran at PCIe Gen3 x16 and 225 W. The boot allocated 2,519,827 GPU KV tokens (2.40x of the 1,048,576-token engine window). Over the whole run the rank-vote counter read zero corrections at 21,161 steps per rank, and the box recorded zero Xids and zero volatile ECC errors. [Boot audit](boot-audit.txt) · [Boot audit, JSON](boot-audit.json)

## Strict gate

`sonde-llm gate --replay --strict` passed 90 of 90 checks (0 fail, 0 warn, 0 skip) in 228.6 s, with the launcher's argument list for preflight. The lowest free VRAM across 88 samples during the 300K deep prefill was 1,117 MiB on the 64 GiB card and 1,545 to 1,717 MiB on the three 80 GiB cards. [Gate report](gate.txt)

## Qualify cells

`sonde-llm bench --mode qualify` ran for 1,011.9 s with the gate report and boot audit attached (temperature 0, thinking off, forced output lengths). Fresh-prompt (floor) cells use sonde-llm's writing and reasoning prompts of about 2,114 tokens with 1,024 output tokens; cached-code (ceiling) cells use about 66K tokens of cached code with 2,048 output tokens. [Full table](qualify.txt) · [Receipt](qualify.json)

| Cell | Streams | Requests | Aggregate decode (tok/s) | Per-stream p50 (tok/s) | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 170.2 | 160.8 | 0.8 / 0.9 |
| Fresh prompts | 4 | 40 | 366.9 | 90.2 | 0.8 / 2.3 |
| Fresh prompts | 8 | 40 | 462.6 | 58.7 | 0.8 / 4.0 |
| Fresh prompts | 16 | 40 | 601.0 | 36.3 | 1.2 / 7.9 |
| Fresh prompts + 1 long stream | 16 | 44 | 248.2 | 16.4 | 1.1 / 7.1 |
| Cached code (66K) | 1 | 1 | 293.9 | 293.9 | 0.6 / 0.6 |
| Cached code (66K) | 16 | 16 | 988.5 | 61.5 | 2.0 / 3.2 |

Prefill ramp on a single stream from 4K to 501K tokens: 256K reached 4,333.4 tok/s prefill (30.2 s TTFT) with 153.9 tok/s decode; 501K reached 3,525.8 tok/s prefill (70.9 s TTFT) with 152.4 tok/s decode.
