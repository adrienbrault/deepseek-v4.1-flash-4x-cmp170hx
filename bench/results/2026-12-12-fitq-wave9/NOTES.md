# FITQ 1.0 SyAv r2 + 3-tier NVMe L3 KV + runtime waves (2026-12-12)

- **Image:** `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx:2026-12-12-6a16dfe` (`sha256:1a0b1baa3a08605f2ac8434044662ca2b5fac8e1e28047f91e928463db2b8159`)
- **Quality:** 100% lossless on top of the 17 MXFP4 + 23 FITQ 3.0 bpw hybrid checkpoint (102,400-pos forward KL `0.0321`, top-1 agreement `93.30%`, next-token accuracy `63.59%`).
- **Changes over FITQ r1:**
  - `fitq-tp4-r2`: zero-spill FITQ decode kernels (~45% fewer registers) + per-`(I,M)` dispatch table.
  - 3-tier KV cache (`TieringOffloadingSpec`): `3,475,503` GPU KV + `8 GiB` host-RAM L2 (`4.71M` tokens) + `74 GiB` persistent NVMe L3 (`~43.5M` tokens, single-copy MLA KV; 65-screenshot history warm-hit `0.92 s` vs `5.78 s` cold across reboot).
  - `drafter-opt-r1`: hooked `dense-mxfp8` onto DSpark (`drafter_hooked=15`) + `VLLM_DSV41_DRAFT_CAP_TO_POLICY=1` (eliminates c16 drafter NCCL fallback, +34K GPU KV).
  - `indexer-packed-ag-r1`: removes 4 redundant AllGathers on sparse-reader layers (`12 → 8` calls/step) + 5.9–7.5× smaller row-sharded int32 L20 AllGather.
  - `ring-dma-fix-r1` (`DSV41_RING_DMA_FIX=8:drafter`): asymmetric pinned-host sentinel holding `drafter.replay()` behind `target` at `b >= 8` (cuts PCIe rx 27–39%).
- **Gate:** `87/87` PASS (`0` fail, `0` warn, publishable), `23/23` live checks PASS, `0` Xid, `0` ECC, `0` rank votes.
