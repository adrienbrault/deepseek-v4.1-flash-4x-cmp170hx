ARG BASE=sha256:5571dd2d58fcf3fda668215fc18a54f00a76a8233f9df7a861600afc813f2ae6
FROM ${BASE}
WORKDIR /opt/dsv41/mxfp4-capmap
COPY mxfp4_decode_v2.cu install.py ./
RUN CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 \
    bash /opt/dsv41/tools/with_cuda_link_stub.sh python3 -Bc \
    'from pathlib import Path; import install; install.build_extension(Path("/usr/local/lib/python3.12/dist-packages") / (install.EXTENSION + ".so"))'
COPY patch_mxfp4_capmap.py install_decode.py mxfp4_v2_runtime.py native_contract.py LICENSE NOTICE ./
RUN python3 -B patch_mxfp4_capmap.py --vllm-dir /usr/local/lib/python3.12/dist-packages/vllm \
 && python3 -B install_decode.py
WORKDIR /
