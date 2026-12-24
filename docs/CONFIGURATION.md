# Served configuration

Full launch settings of the served Wave 16 release (`2026-12-24`). [config/served.json](../config/served.json) records the exported serving plan (`222` environment variables, command flags, and hardware pins). The [README](../README.md) summarizes the headlines.

## Image and model view

The served release runs the pinned GHCR image `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:1104601a5f3567c095e85064085c285afe1c887fcdea4623528553b0a36ad9ec` (`:2026-12-24-wave16` / `:latest`), layered on `vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484` with our SM80 Wave 1–16 patch and kernel stack.

The model view is the **`10-split`** hybrid of `deepseek-ai/DeepSeek-V4.1-Flash-1214`:
- **10 official MXFP4 routed expert layers:** front cascade `L00–L03` plus core sensitivity peaks `L09`, `L24–L26`, `L28–L29`
- **30 FITQ 1.0 SyAv 3.0 bpw routed expert layers (`t3`, `rot_in=1024`):** `L04–L08`, `L10–L23`, `L27`, `L30–L39` from [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)
- **Official precision retained** for attention, shared experts, lm_head, DSpark drafter, and the 203 GB NVMe Engram tables (`238.4 GiB` total model + buffers across 4 GPUs)

## Optional rank-1 LoRA (`-ablit`)

The image includes `dsv41_ablit_r7` + `dsv41_fly_names` for serving the public MIT-licensed [NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1) rank-1 `wo_b` adapter (`0.83 MB`, `L2–L32`) side-by-side with the unmodified base model (`DSV41_ABLIT_R7=1`, `DSV41_DENSE_LORA=1`, `DECODER_REPLAY_LORA_SAFE=0`). The README's Wave 16 numbers were measured with this adapter mounted alongside base (`4,824,651` GPU KV tokens at `gpu_memory_utilization=0.97`): requests on `deepseek-v4.1-flash-1214` (and `-fast`) run the untouched base model, while `-ablit` and `-ablit-fast` opt into the adapter per request.

## Settings

| Item | Setting |
| --- | --- |
| Parallelism | <ul><li>TP4 / PP1</li><li>Strict per-rank NUMA CPU and memory binding (one TP worker per EPYC die)</li></ul> |
| Request and cache | <ul><li>Enforced <code>786,432</code>-token API budget (<code>DSV41_API_MAX_TOKENS=786432</code>, <code>1,048,576</code> engine ceiling), <code>16</code> sequence slots</li><li><code>fp8_ds_mla</code> KV cache (128-token blocks), FP8 sparse indexer (<code>VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512</code>)</li><li><code>gpu_memory_utilization=0.97</code> (<strong>4,824,651</strong> GPU KV tokens on <code>3 × 80 + 1 × 64 GiB</code>)</li><li>Three-tier KV cache: <code>4.82M</code> GPU HBM2e + <code>4,709,376</code> tokens in an <code>8 GiB</code> host-RAM L2 tier (<code>max_tp_shards=1</code>, single copy across TP4) + <code>~43.5M</code> tokens in a <code>74 GiB</code> persistent NVMe L3 tier</li></ul> |
| Scheduling | <ul><li>Async scheduling, prefix caching, fair prefill (<code>VLLM_DSV41_PREFILL_SHARE=half</code>)</li><li><code>2,048</code>-token batch budget (<code>--max-num-batched-tokens 2048</code>)</li></ul> |
| Speculative decode | <ul><li>DSpark drafting up to <code>5</code> tokens, 4×-sharded TC Markov (<code>VLLM_DSV41_MARKOV_SHARD_FUSED=1</code>, <code>DSV41_C1_MARKOV=greedy</code>)</li><li>Adaptive verification width from measured step costs, max <code>48</code> decode rows per step (draft length capped at <code>3</code> from 7 requests and <code>2</code> from 13)</li></ul> |
| Routed experts | <ul><li>10 official MXFP4 layers: register-direct decode (<code>VLLM_DSV41_MXFP4_V2=1</code>, <code>VLLM_DSV41_MXFP4_V2_W16=1</code> <code>PAIRED_GU KS=4</code> for <code>I=640/384</code>, zero spills) + SM-aware split-list Marlin prefill on unpadded capmap widths (<code>384</code>/<code>512</code>/<code>640</code>)</li><li>30 FITQ 1.0 SyAv 3.0 bpw layers: zero-spill <code>PairedGU Split-K=2</code> (<code>VLLM_EXL3_FITQ_PGU_SPLITK=2</code>, <code>VLLM_EXL3_FITQ_FUSE_ROUTE=1</code>, 4-warp <code>combine_route</code>, <code>K=128</code> prefill) on a straggler-aware capmap</li></ul> |
| Attention & dense compute | <ul><li>SM80 CuTe DSL sparse MLA decode (<code>VLLM_DSV41_CUTE_SPARSE_MLA=1</code>, <code>v4_records</code>, <code>L2::128B</code> + <code>prefetch.global.L2</code>, fused <code>inv_rope</code>), 1-launch SM80 CUDA <code>wo_a</code> BF16 grouped GEMM (<code>VLLM_DSV41_WO_A_CUDA=1</code>), SM80 sparse prefill v2, hoisted MQA K-reuse, CUDA one-pass K-gather, and retained compressed KV (<code>VLLM_DSV41_RETAIN_COMPRESSED_KV=1</code>, <code>38 -> 4</code> gathers)</li><li>Overlapped CuTe DSL mHC (<code>VLLM_DSV41_CUTE_MHC=1</code>, <code>mhc_stream</code> inside FULL graphs <code>M<=48</code>) and Split-K Ozaki-3 <code>hc_prenorm_gemm</code></li><li>Fused dense MXFP8 SwiGLU (<code>VLLM_DSV41_DENSE_MXFP8_SWIGLU=1</code>, <code>VLLM_DSV41_DENSE_MXFP8_MSPLIT=1</code> <code>bar5</code> M-split at <code>M=48</code>), <code>wo_b</code>/<code>qkv_a</code> <code>M=48</code>, and exact-FP32 MXFP8 prefill dequant (<code>VLLM_DSV41_MXFP8_PREFILL_DEQUANT=1</code>)</li></ul> |
| Collectives & indexer | <ul><li>PCIe Gen3 true-ring all-reduce (<code>DSV41_TRUE_RING=1</code>, <code>DSV41_RING_DMA_FIX=4:drafter</code>, cut-through Block-16 INT8 V5a across <code>M=16..256</code> via <code>VLLM_DSV41_TRUE_RING_INT8=1</code>) and INT8 prefill Copy-Engine DMA (<code>VLLM_DSV41_INT8_PREFILL_AR=1</code>)</li><li>Bit-exact BAR1 P2P IPC AllGather V2 (<code>VLLM_DSV41_P2P_ALLGATHER=1</code>, <code><=256 KiB</code>, 128B coalesced PCIe TLPs + multi-CTA cut-through ring, <code>2.03 MiB</code> IPC)</li><li>4-way block-split indexer (<code>DSV41_BLOCK_SPLIT_INDEXER=1</code>), SM-weighted L20 <code>candidate_write</code> (<code>227,199,199,194</code>), packed L20 AllGather (<code>VLLM_DSV41_INDEXER_PACKED_AG=1</code>), bounded top-k up to <code>48</code> rows, and SM80 radix prefill top-k v2</li><li>Mode-3 GPU rank voting (<code>DSV41_RANK_CHECK=3</code>, every <code>500</code> steps) and KV NaN scrub</li></ul> |
| CUDA graphs & sampling | <ul><li><code>c1–c16</code> wide FULL decode graphs covering the full <code>786,432</code>-token window (<code>DSV41_CTX_BUCKET_WIDE_MAX_REQS=16</code>, <code>DSV41_CTX_BUCKET_WIDE_LEN=786432</code>), uniform-decode prep graphs, and piecewise mixed graphs</li><li>Zero-sync Triton greedy direct and 2-stage BF16-radix sampled top-p; repetition detection (<code>2,32,16</code>)</li></ul> |
| Engram, vision & API | <ul><li>NVMe-backed Engram <code>row_store_v2</code> parallel <code>pread_all</code> with cross-chunk lookahead (<code>VLLM_DSV41_ENGRAM_LOOKAHEAD=2</code>), decode L14 deferral (<code>VLLM_DSV41_ENGRAM_STAGGER_DECODE=1</code>), and 1-AllGather FP8 WKV (<code>VLLM_DSV41_ENGRAM_FP8_AG=1</code>) inside a <code>52 GiB</code> container RAM cap</li><li>On-demand CPU vision offload (<code>VLLM_DSV41_OFFLOAD_VISION_EMBED=1</code>, up to 999 images)</li><li>OpenAI-compatible API with DeepSeek reasoning (<code>drop_thinking=false</code>) and tool parsers</li></ul> |

## Key scaling mechanisms

- **10-split MXFP4 + FITQ 1.0 SyAv placement**
  - Retaining official MXFP4 on the 10 most sensitive layers (`L00–L03`, `L09`, `L24–L26`, `L28–L29`) and running FITQ 1.0 SyAv 3.0 bpw on the other 30 keeps live-vLLM KL at `0.0244` (`0.0097` weight-only, `0 / 31,237` high-confidence flips) while cutting model footprint to `238.4 GiB` and expanding the GPU KV pool to `4,824,651` tokens (`6.13×` the `768K` window).
- **Unpadded straggler-aware TP4 capmap (`384`/`512`/`640`)**
  - DeepSeek-V4.1-Flash's `2,304` intermediate columns split into 18 blocks of 128 (`5+5+5+3` or `5+5+4+4`), giving every rank an exact multiple of 128 with zero padding waste and balancing the `64 GiB` (108 SM) card against the three `80 GiB` cards (`108`/`126`/`108` SMs).
- **BAR1 P2P IPC collectives over PCIe Gen3**
  - Custom PCIe Gen3 true-ring all-reduce (with cut-through INT8 Block-16 V5a across `M=16..256` and `4:drafter` ring-DMA pacing) plus bit-exact BAR1 P2P IPC AllGather V2 (`<=256 KiB`) eliminate PyNCCL ring latency across the four non-NVLink cards.
- **Full `768K` `c1–c16` wide CUDA graphs & CuTe DSL overlap**
  - Wide FULL decode graphs cover all 16 concurrent slots up to `786,432` tokens; CuTe DSL sparse MLA decode (`v4_records`, `L2::128B`) and overlapped CuTe DSL mHC (`mhc_stream`) cut decode step latency without extra VRAM or KV loss (`1,269 MiB` minimum free VRAM on the `64 GiB` card during `752K` deep prefill; [Gate report][gate-txt]).
- **Three-tier prefix KV cache**
  - Single-copy host-RAM L2 (`8 GiB` `/dev/shm` → `4.71M` tokens via `max_tp_shards=1`) plus persistent NVMe L3 (`74 GiB` → `~43.5M` tokens) restore evicted prefixes without recomputing cold prefill.

## Host and OS tuning

- **CPU and kernel:** SMT (Hyper-Threading) disabled (16 physical cores online), `performance` CPU governor, C2 idle state disabled. Kernel cmdline: `mitigations=off` (dedicated inference host) and `iomem=relaxed` (for `170tune` HBM PLL access).
- **BIOS:** UEFI-only (CSM off), Above 4G Decoding on (64 GiB BAR1 per card), Determinism Slider set to Performance, cTDP `170 W`.
- **Placement:** strict per-rank NUMA CPU and memory binding (one TP worker per EPYC die) and PCIe Gen3 boot walk.

[gate-txt]: ../bench/results/2026-12-24-dsv41-1214-wave16/gate.json
