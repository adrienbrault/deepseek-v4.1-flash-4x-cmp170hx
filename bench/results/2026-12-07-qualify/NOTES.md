# Qualify run of the thin-layer image, December 7, 2026 UTC

This directory holds the single qualify run of image `sha256:7588e8bf4185ac4ff733924e604dee61848948423ccfafb01206ffbb2970b965`. The same receipt promoted the image on the 4x CMP 170HX box and fills the README's numbers, charts, card and progression row.

## Image

The image is recipe commit `4dd8318` built with `PROFILE_BASE` set to the December 5 published image `sha256:b3b6d52126f0801d6a526dab8450d8f86025dba1a846c4bd96a1d49cb50a8b76`. Only the Dockerfile's last stage ran: `docker/install_profile.py` copied the 35 overlay and configuration files that `config/served.json` mounts into the image, in 39 seconds on the CPU. The base image's native builds, including its 48-row indexer extension, are unchanged. The profile adds the December 7 decode indexer split (patch 0037) and the step-cost table calibrated on the serving stack that morning.

## Boot

The serving stack's own launcher started the image on December 7 with the optional rank-1 adapter mounted and `gpu_memory_utilization=0.97`. Every request used the base model name. All four cards ran at PCIe Gen3 x16 and 225 W. The per-boot TP4 ring gate passed in 57.6 s and the ring's loaded-workspace check passed on all four ranks. The engine was ready 528.7 s after launch, at 13:58 UTC. Weights took 191.8 s to load: 53.08 GiB on the 64 GiB card and 68.45 to 68.56 GiB on the 80 GiB cards. The boot held 2,537,373 GPU KV tokens with a 4.63 GiB KV budget per rank. [Boot audit](boot-audit.txt) · [Boot audit, JSON](boot-audit.json)

The verification-cost table for this image was measured on the same boot before the gate, 21 forced-width cells on short prompts. Over the whole run the rank-vote counter read zero corrections at 20,000 steps, and the box recorded zero Xids and zero volatile ECC errors.

## Strict gate

`sonde-llm gate --replay --strict` passed 88 of 88 checks from 13:59 to 14:03 UTC, with the launcher's argument list for preflight. Selected results, all at temperature zero:

- A cold 269,334-token prompt reached its first token in 54.2 s (4,968 tok/s). Sent again, it reached its first token in 1.15 s with 269,312 tokens from the prefix cache and answered a code stated at 10 % depth.
- Sixteen streams with that prompt among 15 short streams of 1,088 prompt and 256 output tokens: aggregate decode 182.3 tok/s while all decoded, against 884.0 tok/s for 16 short streams alone, ratio 0.21 against a floor of 0.14. Above 262,144 tokens of context the captured decode graphs cover one to eight sessions, so this batch of 16 decodes eagerly.
- A 32,824-token cold prompt prefilled in 10.2 s beside 15 decoding streams; the 99th-percentile gap between tokens was 402 ms and the longest 611 ms.
- One decode stream beside a 61,493-token cold prefill (17.2 s) ran 4.3 steps per second against 64.4 before it, ratio 0.067 against a floor of 0.045.
- The lowest free VRAM during the long prefill was 1,069 MiB on the 64 GiB card and 1,493 to 1,667 MiB on the others.

[Gate report](gate.txt)

## Qualify cells

`sonde-llm bench --mode qualify` ran from 14:03 to 14:19 UTC with the gate report and boot audit attached. Requests are greedy (temperature 0) with thinking off; output length is forced with `min_tokens`. Fresh-prompt (floor) cells use sonde-llm's built-in writing and reasoning prompts of about 2,114 tokens with 1,024 output tokens and a new prefix per request. Cached-code (ceiling) cells use about 66K tokens of code already in the prefix cache with 2,048 output tokens. Step is the engine's median decode step; tokens per step is the mean output tokens per step.

| Cell | Streams | Requests | Aggregate decode (tok/s) | Per-stream p50 (tok/s) | Step p50 (ms) | Tokens per step | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 4 | 40 | 369.3 | 91.4 | 23.24 | 2.61 | 0.75 / 2.21 |
| Fresh prompts | 8 | 40 | 481.8 | 56.2 | 30.50 | 2.38 | 0.73 / 3.88 |
| Fresh prompts | 16 | 40 | 619.3 | 39.0 | 45.60 | 2.24 | 1.08 / 7.16 |
| Fresh prompts | 1 | 12 | 187.2 | 183.1 | 15.61 | 2.93 | 0.73 / 0.77 |
| Fresh prompts + 1 long stream | 16 | 44 | 219.3 | 14.2 | 147.12 | 2.35 | 1.01 / 6.71 |
| Cached code (66K) | 16 | 16 | 985.7 | 61.7 | 42.84 | 2.71 | 1.89 / 3.23 |
| Cached code (66K) | 1 | 1 | 275.8 | 275.8 | 16.27 | 4.46 | 0.56 / 0.56 |

The prefill ramp grows one prompt from 4,179 to 516,673 tokens. From 8K on, each step appends to the cached prefix of the step before, and its rate is appended tokens over time to first token. Each step then decodes 256 tokens at one stream.

| Prompt tokens | Cached | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Step p50 (ms) | Tokens per step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,179 | 0 | 1.07 | 3,919 | 132.5 | 15.58 | 2.06 |
| 8,322 | 4,096 | 1.13 | 3,725 | 135.5 | 15.77 | 2.13 |
| 16,535 | 8,320 | 1.82 | 4,504 | 137.6 | 15.67 | 2.15 |
| 33,044 | 16,512 | 3.43 | 4,819 | 150.2 | 15.91 | 2.39 |
| 66,056 | 33,024 | 6.56 | 5,037 | 134.9 | 16.01 | 2.15 |
| 132,006 | 66,048 | 13.08 | 5,044 | 154.9 | 16.27 | 2.46 |
| 264,016 | 131,968 | 28.42 | 4,646 | 116.6 | 17.54 | 2.03 |
| 516,673 | 263,936 | 69.80 | 3,621 | 128.8 | 19.02 | 2.42 |

The bench's one warning is advisory: two identical greedy requests produced different token IDs. Greedy decode on this stack does not repeat even for one request alone on an idle server; the source is not located. [Qualify receipt](qualify.json) · [Full table](qualify.txt)

## Published files

The receipt, the bench table and the gate report are the run's own files with private text replaced:

- `qualify.json`: the determinism advisory, a free-text field copied from the measurement profile, carries the profile's current wording, which names no host or private path. No measured field changed.
- `qualify.txt`: the same advisory text, and the receipt path printed relative to this directory.
- `gate.txt`: the launcher path printed relative to this directory, the runtime cache mount source as `<runtime cache>`, and the all-reduce explanation from the profile in its current wording.

The boot log is not published.
