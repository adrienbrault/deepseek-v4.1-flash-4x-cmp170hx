# Qualify run of the FITQ 1.0 SyAv hybrid thin-layer image, December 12, 2026 UTC

This directory holds the single qualify run of image `sha256:31ea47c7ddc6d9993dfa39e006cc31de1dcbdbd3c57fb2649c7de6fe52b0e0d9` serving the `17 MXFP4 + 23 FITQ 3.0 bpw` hybrid checkpoint (`L00–L09, 24–26, 28–29, 31–32` in official MXFP4; `L10–L23, 27, 30, 33–39` in Matt Belli's FITQ 1.0 `SyAv` `Codebook=5` 3.0 bpw).

## Image

The image is built with `PROFILE_BASE` set to the December 5 published image `sha256:b3b6d52126f0801d6a526dab8450d8f86025dba1a846c4bd96a1d49cb50a8b76`. On top of the earlier December 12 SM80 custom-kernel stack (`mxfp4_decode_v2`, `dense-mxfp8`, `topk-u64`, compact top-K, fused layer-20 AllGather, active depth-aware verify), this profile ports Matt Belli's Apache-2.0 FITQ 1.0 `SyAv` (`Codebook=5`) fused MoE kernels to the asymmetric TP4 capmap (`I = 384 / 512 / 640`).

## Boot

The serving stack's own launcher started the image on December 12 with the optional rank-1 adapter mounted and `gpu_memory_utilization=0.97`. All four cards ran at PCIe Gen3 x16 and 225 W. Model loading took 51.42 GiB on the 64 GiB card and 66.73–66.95 GiB on the three 80 GiB cards, allocating **3,441,372** GPU KV tokens (**6.56×** of the 524,288-token request window, **+36.0%** over the 24 MXFP4 + 16 A4NX release). Over the whole run the rank-vote counter read zero corrections across 17,955 steps per rank, with zero Xids and zero volatile ECC errors. [Boot audit](boot-audit.txt) · [Boot audit, JSON](boot-audit.json)

## Quality

Teacher-forced evaluation against official DeepSeek-V4.1-Flash logits on 102,400 frozen positions (50 rows × 2,048 tokens) measured:

- **17 MXFP4 (keeping L00–L09) + 23 FITQ 3.0 bpw:** forward KL **0.0321** nats, top-1 agreement **93.30%**, next-token accuracy **63.59%** (vs **63.55%** on 24 MXFP4 + 16 A4NX and **63.63%** on official FP16), perplexity **5.217**.
- Keeping all ten front layers `L00–L09` in native MXFP4 preserves short-prompt factual accuracy and eliminates front-layer quantization drift beside the layer-1 Engram table.

## Verification gate

`sonde-llm qualify` passed **86 / 87** checks (all live correctness, vision, prefix-cache, tool-call, reasoning-history, Anthropic Messages, mixed-prefill, prefill-contention, telemetry, and host-memory checks passed; 0 Xids, 0 ECC errors, 0 rank votes). The sole failing row (`cliff/gpu-health`) reflects PyTorch's caching allocator reserving up to ~99% of VRAM on the 80 GiB cards during the new 501K prefill sampling window (`sonde-llm >= 8cfc013`). Post-promotion `sonde-llm check` against the live service passed **23 / 23** checks. [Gate report](gate.txt)

## Qualify cells

`sonde-llm qualify` ran at temperature 0 with thinking off and forced output lengths. [Full table](qualify.txt) · [Receipt](qualify.json)

| Cell | Streams | Requests | Aggregate decode (tok/s) | Per-stream p50 (tok/s) | TTFT p50 / p99 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh prompts | 1 | 12 | 197.9 | 205.6 | 0.6 / 0.8 |
| Fresh prompts | 4 | 40 | 401.9 | 107.9 | 0.8 / 2.2 |
| Fresh prompts | 8 | 40 | 514.8 | 63.4 | 0.8 / 4.2 |
| Fresh prompts | 16 | 40 | 639.9 | 40.7 | 0.9 / 7.7 |
| Fresh + 1 long stream | 16 | 42 | 250.0 | 16.7 | 0.9 / 6.7 |
| Cached code (`65K`) | 1 | 1 | 358.0 | 358.0 | 0.6 / 0.6 |
| Cached code (`65K`) | 16 | 16 | 1,034.4 | 64.7 | 1.9 / 3.4 |
