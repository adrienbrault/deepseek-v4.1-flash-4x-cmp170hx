# Served configuration

Full launch settings of the served release. [scripts/serve.sh](../scripts/serve.sh) and [scripts/serve.py](../scripts/serve.py) apply them, and [config/served.json](../config/served.json) records the serving plan. The [README](../README.md) summarizes them.

## Image and model view

The public launcher defaults to the GHCR image `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:036040aa46f6fbb1e69b9ff11244e80ddb629c3854412f0a60e551e42b0ed4eb` and the front-and-tail model view with 24 MXFP4 and 16 A4NX layers. The image installs the serving profile as one layer on the December 5 published image, which builds on `vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484`. [Launcher](../scripts/serve.py) · [Model configuration](../config/front-tail-model/quantization_config.json) · [Dockerfile](../Dockerfile)

## Optional rank-1 LoRA

Set `ADAPTER_ROOT` to enable `--enable-lora` and select the `-abliterated` model per request. The adapter is not distributed with this recipe. The README's numbers were measured with the adapter mounted and requests on the base model name. With it, the launcher keeps `gpu_memory_utilization=0.97`, and the qualify boot held 2,537,373 GPU KV slots.

## Settings

| Item | Setting |
| --- | --- |
| Parallelism | <ul><li>TP4 / PP1</li><li>Strict per-rank NUMA CPU and memory binding (<code>0 1 2 3</code> in PCI order on the measured host)</li></ul> |
| Request and cache | <ul><li>Enforced <code>524,288</code>-token API budget for input plus requested output (<code>1,048,576</code> engine ceiling), <code>16</code> sequence slots</li><li><code>fp8_ds_mla</code> KV cache (128-token blocks), FP8 sparse indexer</li><li><code>gpu_memory_utilization=0.965</code> without the adapter, <code>0.97</code> with it (<code>2,537,373</code> GPU KV slots)</li><li>Native host-RAM KV offload, <code>8 GiB</code> (<code>4,709,376</code> tokens, one copy per block), in a <code>12 GiB</code> <code>/dev/shm</code></li></ul> |
| Scheduling | <ul><li>Async scheduling</li><li>Prefix caching and fair prefill</li><li><code>2,048</code>-token batch budget</li></ul> |
| Speculative decode | <ul><li>DSpark drafting up to <code>5</code> tokens</li><li>Adaptive host verification width from step costs measured on this box, at most <code>48</code> decode rows per step (draft length at most <code>3</code> from 7 requests and <code>2</code> from 13)</li></ul> |
| Routed experts | <ul><li>24 official MXFP4 layers on unpadded stock Marlin</li><li>16 A4NX layers (<code>2.5d3.0</code> on <code>10–21</code>, <code>23</code>; <code>3.0</code> on <code>22</code>, <code>27</code>, <code>36</code>) on INT8 tensor-core kernels (<code>t1c4</code> at <code>384</code>/<code>640</code>, <code>t2c4</code> at <code>512</code>)</li></ul> |
| GPU execution | <ul><li>Full decode CUDA graphs for <code>1–16</code> requests up to <code>48</code> tokens (drafter up to <code>80</code>), 32 wide FULL graphs for one to eight sessions above <code>262,144</code> tokens, and piecewise mixed graphs (<code>64</code>, <code>128</code>, <code>256</code>, <code>512</code>, <code>1024</code>)</li><li>Per-SKU sparse attention tables (<code>108</code> and <code>126</code> SMs), fused mHC post and pre kernel up to <code>64</code> tokens, bounded indexer top-k up to <code>48</code> rows, and decode indexer rows split across the four ranks from <code>24</code> rows</li><li>PCIe Gen3 true-ring all-reduce and mode-3 GPU rank voting</li></ul> |
| Engram and API | <ul><li>NVMe-backed Engram row reads inside a <code>52 GiB</code> container RAM cap (swap disabled)</li><li>OpenAI-compatible API with DeepSeek reasoning and tool parsers, and a tokenizer that preserves literal delimiter spellings in message text</li><li>Serves the untouched base model by default. Mounting the rank-1 LoRA via <code>ADAPTER_ROOT</code> adds the per-request <code>-abliterated</code> model and the <code>-fast</code> aliases (negligible VRAM).</li></ul> |

## How the configuration fits and scales

- **Front-and-tail MXFP4 placement**
  - Early layers (`0–9`) and sensitive late layers (`24–26`, `28–35`, `37–39`) stay in official MXFP4 while 16 middle layers use A4NX INT8-TC (`2.5d3.0` on `10–21`, `23`; `3.0` on `22`, `27`, `36`), preventing early residual-stream drift from amplifying through downstream routers.
  - Cuts KL by `6.1%` versus placing A4NX on layers `0–8` at the same 24-layer MXFP4 budget.
- **Unpadded asymmetric TP4 capmap (`384`/`512`/`640`)**
  - DeepSeek-V4.1-Flash’s `2,304` intermediate columns divide into 18 blocks of 128 (`5+5+5+3` or `5+5+4+4`), giving every rank an exact multiple of 128 on both MXFP4 and A4NX layers.
  - Removes Marlin’s `11.1%` uniform-TP4 padding waste (`576 → 640`), holds the `64 GiB` card at `53.08 GiB` model load against `68.5 GiB` on the `80 GiB` cards, and balances all four ranks within `0.50 ms` per decode step.
- **Full decode plus piecewise mixed CUDA graphs**
  - Full decode graphs cover `1–16` requests up to `48` tokens, and the drafter's own decode graphs up to `80` tokens; piecewise graphs capture the 40-layer non-attention body at `64`, `128`, `256`, `512` and `1024` tokens. A solo prefill between piecewise sizes uses eager execution.
  - Thirty-two additional FULL graphs per rank cover one through eight decode sessions at up to 48 rows when context exceeds 262,144 tokens. The memory profile reserves 17 MiB per such graph plus 256 MiB, so the 64 GiB card keeps over 1 GiB free during long prefills (`1,053 MiB` lowest during a 267K cold prefill on the December 10 qualify boot, with the adapter). [Gate report][gate-txt]
  - Cuts concurrent Spec-Bench verify steps by `8.6%` at c4 and `9.5%` at c8 on the same weights.
- **Adaptive verification with measured step costs**
  - Each decode step picks a draft length of `1`, `2`, `3` or `5` from the measured acceptance and a table of step costs measured on this box at 1 to 16 decode requests ([policy](../config/adaptive-verify.json)). No step verifies more than 48 decode rows, so every step stays inside the captured graphs and tuned sparse tables.
  - The fused mHC post and pre kernel covers steps of up to 64 tokens and the bounded indexer top-k steps of up to 48 rows. On the served daily, 48-row steps took `7.3%` less time than with the 32-token and 24-row limits. [December 5 notes][notes-1205]
- **Decode indexer split across the four cards**
  - From 12 decode rows, each rank scores and selects the top-512 KV positions for a quarter of the rows, and an all-gather gives every rank the same lists ([patch 0037](../patches/vllm/0037-indexer-decode-row-shard.patch)). Steps below 12 rows, which include every single-session step, run the replicated indexer as before.
- **Host-RAM KV tier with one copy per block**
  - vLLM's native offload keeps blocks evicted from the GPU prefix cache in an 8 GiB `/dev/shm` region inside the 52 GiB container cap, and loads them back on a prefix hit.
  - With `max_tp_shards=1` declared on the three single-head V4.1 KV specs (patch 0032), one `233,472`-byte slot per 128-token block serves all four ranks, so 8 GiB holds `4,709,376` tokens. Without it the tier stored four copies and held about `1.19M` tokens, fewer than the GPU pool.
- **PCIe Gen3 true-ring, NVMe Engram and rank voting**
  - Custom true-ring all-reduce handles cross-die PCIe Gen3 transfers; NVMe streams the `203 GB` Engram tables inside a `52 GiB` container RAM cap.
  - Mode-3 GPU majority voting checks sampling agreement across all four TP ranks (`0` corrections at 20,731 steps on the December 10 qualify boot).

## Host and OS tuning

- **CPU and kernel:** SMT (Hyper-Threading) disabled (16 physical cores online), `performance` CPU governor, C2 idle state disabled. Kernel cmdline: `mitigations=off` (dedicated inference host) and `iomem=relaxed` (for `170tune` HBM PLL access).
- **BIOS:** UEFI-only (CSM off), Above 4G Decoding on (64 GiB BAR1 per card), Determinism Slider set to Performance, cTDP `170 W`.
- **Placement:** strict per-rank NUMA CPU and memory binding (one TP worker per EPYC die) and PCIe Gen3 boot walk.

[gate-txt]: ../bench/results/2026-12-10-indexer-12/gate.txt
[notes-1205]: ../bench/results/2026-12-05-sixteen-sessions/NOTES.md
