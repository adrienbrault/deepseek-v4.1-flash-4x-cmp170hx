# Builds dsv41:a4nx-hybrid-r1 on top of dsv41:k4-tc-r2 (CPU-only, ~30s, zero nvcc recompile).
# Run via build_image.sh, which stages the prebuilt _a4nx_tp4_i{640,512,384}_C.so libraries
# from a4nx-rung1-r1 (with SHA-256 verification against BUILD-RECEIPT.json).
ARG BASE=dsv41:k4-tc-r2
FROM ${BASE}

LABEL dsv41.round="a4nx-hybrid-r1"

COPY lib/_a4nx_tp4_i640_C.so /opt/a4nx-tp4/lib/_a4nx_tp4_i640_C.so
COPY lib/_a4nx_tp4_i512_C.so /opt/a4nx-tp4/lib/_a4nx_tp4_i512_C.so
COPY lib/_a4nx_tp4_i384_C.so /opt/a4nx-tp4/lib/_a4nx_tp4_i384_C.so
COPY a4nx_tp4_hook.py /opt/a4nx-tp4/a4nx_tp4_hook.py
COPY patch_vllm_a4nx.py /tmp/a4nx-hybrid-r1/patch_vllm_a4nx.py

RUN CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1 \
    python3 -B /tmp/a4nx-hybrid-r1/patch_vllm_a4nx.py \
 && CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1 \
    python3 -B /tmp/a4nx-hybrid-r1/patch_vllm_a4nx.py --check \
 && CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1 \
    python3 -B -c "import importlib.util, pathlib; \
      spec = importlib.util.spec_from_file_location('a4nx_tp4_hook', '/opt/a4nx-tp4/a4nx_tp4_hook.py'); \
      mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); \
      assert mod.resolve_mode(640) == ('i8', 't1c4'); \
      assert mod.resolve_mode(512) == ('i8', 't2c4'); \
      assert mod.resolve_mode(384) == ('i8', 't1c4'); \
      assert all((mod.lib_dir() / f'_a4nx_tp4_i{w}_C.so').is_file() for w in (640, 512, 384)); \
      print('A4NX_HYBRID_R1_SMOKE_OK')" \
 && rm -rf /tmp/a4nx-hybrid-r1
