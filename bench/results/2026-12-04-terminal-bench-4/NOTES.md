# Terminal-Bench 4.0 evaluation (2026-12-04 UTC)

End-to-end agentic coding evaluation of the served hybrid weights (`24 × MXFP4` plus `16 × A4NX INT8-TC`, `fp8_ds_mla` KV cache) on the 4x CMP 170HX box using Harbor and Claude Code CLI (`--effort max`) over the server's native `/v1/messages` endpoint.

## Scope and configuration

The suite contains 66 tasks. Three tasks requiring an H100-class GPU inside the task container (`fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, `math-eval-grader`) were excluded on the CPU evaluation client, leaving 63 evaluated CPU tasks.

The server ran the same `24 × MXFP4 + 16 × A4NX` weights, `fp8_ds_mla` KV cache, DSpark speculative decoding, and `524,288`-token API budget as the December 2 public GHCR image, with wide FULL decode graphs extended from `c1–c2` to `c1–c8` (greedy-identical output; keeps concurrent >262K batches on CUDA graphs instead of eager fallback). Concurrent agent sessions ran at `n=6` after an initial check showed `n=10` exceeded the KV cache pool and caused prefix-cache thrashing.

Claude Code environment settings matched DeepSeek's documented Anthropic-API configuration (`CLAUDE_CODE_EFFORT_LEVEL=max`, `CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384`) with auto-compaction aligned to the `524,288`-token API budget (`CLAUDE_CODE_AUTO_COMPACT_WINDOW=420000`, `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=40`).

## Results

On the initial single pass across the 63 CPU tasks, 26 passed (`41.3%`), 30 failed (`0.0`), and 7 errored before verification (4 host Docker subnet exhaustion errors, 2 `OutputTokenExceededError` from an initial CLI thinking-token cap misconfiguration, and 1 context-window API error before auto-compaction was aligned to 512K).

All 56 completed trials (26 passed, 30 failed) were kept untouched with zero failed tasks retried. Re-running only the 7 errored trials (including fixing a root-owned host Docker buildx file permission error on `batched-eval-parity` and `lake-temp-glm`) produced 2 additional passes (`retro-console-soc`, `lake-temp-glm`), 3 verified failures (`freecad-impeller`, `production-planning`, `batched-eval-parity`), and 2 remaining errors (`photonic-waveguide-routing` exceeded the 16,384-token per-turn output limit inside a single thinking block; `live-database-cutover` raised `UnknownApiError` after ~2.5 hours and 131M cached input tokens).

| Metric | Value | Denominator |
| --- | ---: | --- |
| Conservative full-suite lower bound | **42.4%** (`28 / 66`) | All 66 tasks (3 GPU tasks skipped) |
| CPU tasks passed (counting 2 errors as 0) | **44.4%** (`28 / 63`) | 63 CPU tasks |
| Non-errored tasks passed | **45.9%** (`28 / 61`) | 61 completed trials |
| Initial single pass (before error-only retry) | **41.3%** (`26 / 63`) | 63 CPU tasks (7 errored) |
| Official DeepSeek-V4.1-Flash FP8 reference (Claude Code) | **42.3%** | Full suite (model card) |

## Server soak telemetry

Across 28.84 active hours (`2026-12-03T06:37:45Z` to `2026-12-04T14:10:31Z`), the 4x CMP 170HX box processed `3,480,624,782` prompt tokens (`98.98%` prefix cache hit rate) and `34,991,749` generated tokens at `337.0 tok/s` sustained active aggregate decode (`538.2 tok/s` peak), with `0` preemptions, `0` Xids, and `0` volatile ECC errors across all four GPUs.
