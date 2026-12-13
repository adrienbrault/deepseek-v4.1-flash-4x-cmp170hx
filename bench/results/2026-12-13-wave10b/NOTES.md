# Asymmetric 4:drafter ring-DMA pacing + prep-graph decode capture (2026-12-13)

- **Image:** `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx:2026-12-13-37554ad` (`sha256:eee9a99e0f7441d20585435d99edef8a38b239bc2b84c276cc0e9d6ace710f07`)
- **Quality:** 100% bit-exact (identical image digest to the earlier 2026-12-13 release; 102,400-pos forward KL `0.0321`, top-1 agreement `93.30%`, next-token accuracy `63.59%`).
- **Change over `8:drafter` (2026-12-13):**
  - Lowered `DSV41_RING_DMA_FIX` from `8:drafter` to `4:drafter`, unlocked by `DSV41_PREP_GRAPH=1` eliminating the eager `build_attn_metadata()` CPU bubble that previously stalled `b = 4..7` when ring-DMA pacing drained the GPU queue.
  - Improves fresh 2K floor throughput at c4 (`388.8 -> 416.5 tok/s`, +7.1%, step −3.9%), c8 (`528.8 -> 554.0 tok/s`, +4.8%, step −6.5%), c16 (`680.1 -> 689.3 tok/s`, +1.3%), mixed long-context c16 (`260.3 -> 262.8 tok/s`, +1.0%), and all eight prefill lengths (peak `4,858 tok/s` at 128K, +2.6%).
- **Gate:** `87/87` PASS (`0` fail, `0` warn, publishable), `23/23` live `sonde-llm check` probes PASS, `0` Xid, `0` ECC, `0` rank votes across `20,402` steps per rank.
