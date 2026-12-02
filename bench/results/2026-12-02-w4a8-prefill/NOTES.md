# Single-GPU W4A8 expert-prefill comparison

On December 2, 2026 UTC, one 108-SM CMP 170HX compared a custom W4A8 prefill implementation with the installed unpadded MXFP4 Marlin path. The probe used all 384 experts of layer 24, six routed experts per token, reproducible synthetic inputs and the text router. It measured median time for the complete routed feed-forward network at four row counts (65, 128, 512, 2,048) and all three tensor-parallel shard widths (384, 512, 640). Graph replay was used through 512 rows and eager execution at 2,048. [Per-shape timings and control status](summary.json).

Relative throughput (Marlin time divided by W4A8 time) had a geometric mean of 0.715× and reached 0.830× at width 512 and 128 rows. The required 1.30× threshold was missed at all twelve shapes. The serving implementation remains unpadded Marlin. A four-GPU W4A8 serving benchmark and model-level KL comparison were outside this single-card run.

W4A8 output was identical across all 36 repeat and replay comparisons. The stock control varied by at most 0.00390625 at three shapes, making their timings diagnostic. W4A8 relative RMS error against stock was 2.146–2.290% across the full batches. These are single-layer output comparisons. [Numerical gate and timings](summary.json).
