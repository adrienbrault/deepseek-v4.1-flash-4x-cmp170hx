# Qualify run of the SM80 custom-kernel thin-layer image, December 12, 2026 UTC

This directory holds the single qualify run of image `sha256:9ae4ed61b13ce126c8eb834a3a60bc21a3186c035b90e591224ae716cb79b496`. The same receipt promoted the image on the 4x CMP 170HX box and fills the README's numbers, charts, card and progression row.

## Image

The image is built with `PROFILE_BASE` set to the December 5 published image `sha256:b3b6d52126f0801d6a526dab8450d8f86025dba1a846c4bd96a1d49cb50a8b76`. Only the Dockerfile's last stage ran: `docker/install_profile.py` installed the pinned overlay and configuration files from `config/served.json` on the CPU. On top of the December 11 deep-context indexer stack, this profile adds:

- SM80 AOT-compiled `mxfp4_decode_v2` routed-MoE decode kernel (`VLLM_DSV41_MXFP4_V2=1`) across all 24 capmapped MXFP4 layers, replacing stock Marlin for decode batches (`1–48` rows)
- SM80 AOT-compiled `dense-mxfp8` fused FP8 MLP kernel (`VLLM_DSV41_DENSE_MXFP8_R3=1`, `VLLM_DSV41_DENSE_MXFP8_DRAFTER=1`) for the dense shared-expert and drafter paths, eliminating split-K reduction launches
- SM80 AOT-compiled `topk-u64` exact packed-uint64 bitonic/merge4 top-512 selector (`DSV41_TOPK_U64=1`) inside the block-split and compact-topk indexers
- Compact top-K decode indexer (`DSV41_COMPACT_TOPK=1` from 12 rows), fused layer-20 `AllGather`, and an active recalibrated depth-aware verification table (`VLLM_DSV41_AV_DEPTH_SWITCH=1`)

## Boot

The serving stack's own launcher started the image on December 12 with the optional rank-1 adapter mounted and `gpu_memory_utilization=0.97`. Every request used the base model name. All four cards ran at PCIe Gen3 x16 and 225 W. The boot allocated 2,529,682 GPU KV tokens (4.83x of the 524,288-token request window). Over the whole run the rank-vote counter read zero corrections at 21,872 steps per rank, and the box recorded zero Xids and zero volatile ECC errors. [Boot audit](boot-audit.txt) · [Boot audit, JSON](boot-audit.json)

## Strict gate

`sonde-llm gate --replay --strict` passed 90 of 90 checks (0 fail, 0 warn, 0 skip) in 221.3 s, with the launcher's argument list for preflight. The lowest free VRAM across 86 samples during the 300K deep prefill was 1,281 MiB on the 64 GiB card and 1,709 to 1,883 MiB on the three 80 GiB cards. [Gate report](gate.txt)

## Qualify cells

`sonde-llm bench --mode qualify` ran for 945.0 s with the gate report and boot audit attached (temperature 0, thinking off, forced output lengths). Fresh-prompt (floor) cells use sonde-llm's writing and reasoning prompts of about 2,096 tokens with 1,024 output tokens; cached-code (ceiling) cells use about 67K tokens of cached code with 2,048 output tokens. [Full table](qualify.txt) · [Receipt](qualify.json)

| Cell | Streams | Requests | Aggregate decode (tok/s) | Per-stream p50 (tok/s) | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 165.1 | 167.4 | 0.7 / 0.9 |
| Fresh prompts | 4 | 40 | 394.1 | 97.0 | 0.8 / 2.5 |
| Fresh prompts | 8 | 40 | 487.7 | 60.3 | 0.8 / 4.1 |
| Fresh prompts | 16 | 40 | 626.2 | 38.3 | 1.1 / 7.8 |
| Fresh prompts + 1 long stream | 16 | 42 | 242.0 | 15.0 | 1.1 / 6.8 |
| Cached code (67K) | 1 | 1 | 304.3 | 304.3 | 0.5 / 0.5 |
| Cached code (67K) | 16 | 16 | 1,063.8 | 66.5 | 1.9 / 3.2 |

Prefill ramp on a single stream from 4K to 501K tokens: 256K reached 4,565.5 tok/s prefill (28.7 s TTFT) with 174.5 tok/s decode; 501K reached 3,716.6 tok/s prefill (67.3 s TTFT) with 168.8 tok/s decode.
