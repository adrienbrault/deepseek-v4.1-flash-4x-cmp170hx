# Prep-graph decode capture + register-direct MXFP4 r3 + repetition detection (2026-12-13)

- **Image:** `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx:2026-12-13-37554ad` (`sha256:eee9a99e0f7441d20585435d99edef8a38b239bc2b84c276cc0e9d6ace710f07`)
- **Quality:** Bit-exact on top of the 17 MXFP4 + 23 FITQ 3.0 bpw hybrid checkpoint (102,400-pos forward KL `0.0321`, top-1 agreement `93.30%`, next-token accuracy `63.59%`).
- **Changes over FITQ r2 (2026-12-12):**
  - `prep-graph-r1` (`DSV41_PREP_GRAPH=1`): VRAM-lean uniform-decode CUDA-graph capture of `build_attn_metadata()` (24-entry LRU cap, `thread_local` capture, reusable stream), cutting the eager metadata prep GPU idle bubble exposed by `8:drafter` ring-DMA pacing.
  - Hybrid `mxfp4-v2-r3`: register-direct SM80 MXFP4 MoE (`SMEM=0`, zero spills across 76/76 kernels, bit-exact across 28/28 shapes), dispatched on all W2 calls and on W13 for `rows >= 16` or `width != 640`.
  - `repetition-detect-r1` (`VLLM_DSV41_REPETITION_DETECTION=2,32,16`): scheduler-side loop breaker with Anthropic Messages `stop_reason="end_turn"` parity.
- **Gate:** `87/87` PASS (`0` fail, `0` warn, publishable), `23/23` live `sonde-llm check` probes PASS, `0` Xid, `0` ECC, `0` rank votes across `20,281` steps per rank.
