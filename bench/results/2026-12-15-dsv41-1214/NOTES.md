# 2026-12-15 DeepSeek-V4.1-Flash-1214 (17-MXFP4 + 23-FITQ-t3)

Measurement date: 2026-12-15 UTC on the 4x CMP 170HX box (`3x80 + 1x64 GiB`, 225 W cap per card, PCIe Gen3 x16, NVMe Engram, 52 GiB container cap).

## Configuration

- Base checkpoint: `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f4`).
- Hybrid routed experts: 17 native MXFP4 layers (`L00-L09`, `L24-L26`, `L28-L29`, `L31-L32`) plus 23 FITQ 1.0 `t3` (`3.0 bpw`) layers exported from [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) (`Morrowmake/fitq` v1.0.5, two-sided Hessians, `rot_in=1024` on `gate_up`, `rot_in=128` on `down`).
- Engine image: `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx:2026-12-15-rot1024` (`sha256:8302d53c02f991efc5c23ddc05f4dc20348110a23b8e4b36995a053b2429e69b`), adding a 1-layer exact `H_1024 = H_128 o H_8` pre-rotate in `a4nx_tp4_hook.py` reading `rot1024-suh.st` on top of Wave 10b (`DSV41_PREP_GRAPH=1`, `DSV41_RING_DMA_FIX=4:drafter`, `VLLM_DSV41_REPETITION_DETECTION=2,32,16`).

## Results

- Strict gate: `87/87 PASS` (`0` fail, `0` warn).
- Standalone FITQ 1.0 `t3` held-out `fitq eval` vs official `1214` (`48 x 2048`, `52,259` scored tokens, A8 rotated activations): Forward KL `0.013428` nats/tok (`0.010685` doc macro), Top-1 `96.57%`, Top-5 `99.95%`, HC flips (`p >= 0.90`) `0.0096%` (`3 / 31,235`), perplexity `2.554` vs `2.549` (`+0.16%`).
- Decode floor: `floor@c1` `226.2` p50 / `206.7` agg (`3.02` tok/step), `floor@c4` `102.9` / `402.0`, `floor@c8` `67.2` / `527.2`, `floor@c16` `40.6` / `634.0`, `floor-long@c16` `17.1` / `266.1`.
- Prefill depth: `4,861.3 tok/s` peak at 128K, `3,628.9 tok/s` at 501K (`68.98 s` TTFT).
