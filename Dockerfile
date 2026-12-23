# Base vLLM 0.34.0 + SM80 recipe Dockerfile (December 2–11 base stack; Waves 1–10A are published as thin
# release layers on GHCR, see docs/REPRODUCING.md and docs/PATCHES.md).
# PROFILE_BASE selects the image the serving profile is installed on: the full build below (default), or a
# published image of this recipe by digest, which rebuilds only the profile stage (a thin layer, CPU only).
ARG PROFILE_BASE=full
FROM vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484 AS full
USER root
WORKDIR /opt/dsv41
ARG MAX_JOBS=2
ENV TORCH_CUDA_ARCH_LIST=8.0 FLASHINFER_CUDA_ARCH_LIST=8.0 MAX_JOBS=${MAX_JOBS} PIP_DISABLE_PIP_VERSION_CHECK=1
# Install the two public projects at the measured revisions. Neither build needs a GPU.
COPY docker/r18/tools/ tools/
ADD https://codeload.github.com/vcruz305/exllamav3/tar.gz/d968d96dbe56072317329d573bd06e1403eb949b /tmp/exllamav3.tar.gz
RUN echo "805cd20bca01b785146f0ded1198af75b2b51b3cc04ee6f937886277af6d95d2  /tmp/exllamav3.tar.gz" | sha256sum -c - \
 && mkdir -p vendor/exllamav3 && tar -xzf /tmp/exllamav3.tar.gz --strip-components=1 -C vendor/exllamav3 && rm /tmp/exllamav3.tar.gz
ADD https://codeload.github.com/vcruz305/vllm-exl3/tar.gz/3c60e6b45b5ec9e845b07aa70b4f974819010ffe /tmp/vllm-exl3.tar.gz
RUN echo "9e8f8048852767d5b42408db48362e4928c90fdb877d9e74805926a3f8456378  /tmp/vllm-exl3.tar.gz" | sha256sum -c - \
 && mkdir -p vendor/vllm-exl3 && tar -xzf /tmp/vllm-exl3.tar.gz --strip-components=1 -C vendor/vllm-exl3 && rm /tmp/vllm-exl3.tar.gz
ADD https://files.pythonhosted.org/packages/0b/2c/87f3254fd8ffd29e4c02732eee68a83a1d3c346ae39bc6822dcbcb697f2b/wheel-0.45.1-py3-none-any.whl offline/wheel-0.45.1-py3-none-any.whl
RUN echo '708e7481cc80179af0e556bbf0cc00b8444c7321e2700b8d8580231d13017248  offline/wheel-0.45.1-py3-none-any.whl' | sha256sum -c - \
 && python3 tools/build_inputs.py vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484
ENV EXL3_EXT_INCLUDE=/opt/dsv41/vendor/exllamav3/exllamav3/exllamav3_ext
RUN python3 -m pip install --no-index --no-deps --no-build-isolation ./vendor/exllamav3 \
 && bash tools/with_cuda_link_stub.sh python3 tools/install_headers.py \
 && bash tools/with_cuda_link_stub.sh python3 tools/check_exllama.py && rm -rf vendor/exllamav3/build
COPY docker/r18/vendor/plugin-source.json vendor/
COPY patches/vllm-exl3/ patches/vllm-exl3/
COPY docker/r18/patches/vllm-exl3/ patches/vllm-exl3/
COPY docker/r18/plugin-patched-files.json ./
RUN python3 tools/verify_plugin.py && python3 tools/apply_patches.py vllm-exl3 \
 && bash tools/with_cuda_link_stub.sh python3 -m pip install --no-index --no-deps --no-build-isolation ./vendor/vllm-exl3 \
 && rm -rf vendor/vllm-exl3/build
COPY docker/r18/base-files.json docker/r18/patched-files.json ./
COPY docker/r18/patches/vllm/ patches/vllm/
COPY docker/r18/patches/overlays/ patches/overlays/
RUN python3 tools/apply_patches.py vllm && python3 tools/apply_overlays.py
COPY docker/native/rowstore/ native/rowstore/
COPY docker/r18/native/ring/ opera-true-ring/
COPY docker/native/ring/ opera-true-ring/
RUN python3 tools/build_native.py rowstore && python3 tools/build_row_store.py \
 && FLASHINFER_WORKSPACE_BASE=/tmp/ring-build bash tools/with_cuda_link_stub.sh python3 tools/build_native.py ring \
 && rm -rf /tmp/ring-build
COPY docker/r18/runtime/ runtime/
COPY docker/r18/overlays/ overlays/
COPY docker/native/runtime/ native/runtime/
RUN python3 tools/install_overlays.py && python3 tools/repin_overlays.py \
 && bash tools/with_cuda_link_stub.sh env PYTHONPATH=/opt/dsv41/tools python3 -c \
 'import torch, build_runtime_native as b; b.build_rowstore(); b.build_indexer(torch, b.torch_hashes(torch))'
COPY docker/r18g/01-ctx-combined/patches/ patches/
COPY docker/r18g/01-ctx-combined/tools/ tools/
COPY docker/r18g/02-hetero/tools/apply_hetero.py tools/
RUN python3 tools/build_ctx_combined.py apply && python3 tools/apply_hetero.py
# Apply only the Python expert routing used by this profile. Legacy MoE binaries are disabled.
COPY docker/r18g/02-hetero/patches/moe-capmap/0012-capacity-aware-moe-rotation.patch /tmp/capacity.patch
COPY docker/r18g/03-moe-capmap-1b/plugin.patch /tmp/chunks.patch
COPY docker/r18g/03-moe-capmap-1b/src/moe_capmap.py /tmp/moe_capmap.py
COPY docker/front-tail/a4nx-hybrid-r1/patch_vllm_a4nx.py tools/
COPY docker/front-tail/mxfp4-capmap-r1/patch_mxfp4_capmap.py tools/
RUN cd /usr/local/lib/python3.12/dist-packages && patch --batch --fuzz=0 -p2 < /tmp/capacity.patch \
 && mkdir -p opt/prefill-bitwise && cp /opt/prefill-bitwise/layers.py opt/prefill-bitwise/ \
 && patch --batch --fuzz=0 -p1 < /tmp/chunks.patch && mv opt/prefill-bitwise/layers.py /opt/prefill-bitwise/ && rmdir opt/prefill-bitwise opt \
 && cp /tmp/moe_capmap.py vllm_exl3/moe_capmap.py && python3 /opt/dsv41/tools/patch_vllm_a4nx.py \
 && python3 /opt/dsv41/tools/patch_mxfp4_capmap.py --vllm-dir vllm
COPY docker/front-tail/a4nx-rung1-r1/ /opt/a4nx-src/
COPY docker/front-tail/a4nx-hybrid-r1/a4nx_tp4_hook.py /opt/a4nx-tp4/
RUN bash tools/with_cuda_link_stub.sh python3 /opt/a4nx-src/build_libs.py --jobs 1 --out /tmp/a4nx-out --build-root /tmp/a4nx-build \
 && mkdir -p /opt/a4nx-tp4/lib && cp /tmp/a4nx-out/_a4nx_tp4_i[356]*_C.so /opt/a4nx-tp4/lib/ \
 && rm -rf /tmp/a4nx-out /tmp/a4nx-build
COPY docker/tokenizer-special/apply.py docker/tokenizer-special/pins.json tokenizer-special/
COPY patches/vllm/0027-tokenize-client-content-as-text.patch tokenizer-special/0001-tokenize-client-content-as-text.patch
RUN python3 tokenizer-special/apply.py && python3 tokenizer-special/apply.py --verify
# Rebuild the bounded indexer extension for decode steps of up to 48 rows (patch 0036). No GPU is needed.
COPY docker/front-tail/indexer48/build.py patches/vllm/0036-bounded-indexer-48-rows.patch /tmp/indexer48/
RUN python3 -B /tmp/indexer48/build.py /tmp/indexer48/0036-bounded-indexer-48-rows.patch && rm -rf /tmp/indexer48
FROM ${PROFILE_BASE} AS profile
COPY docker/install_profile.py /tmp/serving-profile/
COPY config/served.json config/adaptive-verify.json config/calibrated-depth.json config/p2-sm108.json config/p2-sm126.json /tmp/serving-profile/config/
COPY docker/front-tail/piecewise/ /tmp/serving-profile/docker/front-tail/piecewise/
COPY docker/front-tail/long-decode/ /tmp/serving-profile/docker/front-tail/long-decode/
COPY docker/front-tail/kv-offload/ /tmp/serving-profile/docker/front-tail/kv-offload/
COPY docker/front-tail/admission/ /tmp/serving-profile/docker/front-tail/admission/
COPY docker/front-tail/c16/ /tmp/serving-profile/docker/front-tail/c16/
COPY docker/front-tail/adaptive-verify/ /tmp/serving-profile/docker/front-tail/adaptive-verify/
COPY docker/front-tail/mhc64/ /tmp/serving-profile/docker/front-tail/mhc64/
COPY docker/front-tail/idxshard/ /tmp/serving-profile/docker/front-tail/idxshard/
COPY docker/depth-levers-r1/ /tmp/serving-profile/docker/depth-levers-r1/
RUN python3 /tmp/serving-profile/install_profile.py /tmp/serving-profile && rm -rf /tmp/serving-profile
COPY LICENSE NOTICE THIRD_PARTY.md /opt/dsv41/notices/
COPY licenses/ /opt/dsv41/notices/licenses/
WORKDIR /
ENTRYPOINT ["vllm", "serve"]
ARG IMAGE_REVISION=unknown
LABEL org.opencontainers.image.source="https://github.com/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0 AND AGPL-3.0-only" \
      org.opencontainers.image.revision="${IMAGE_REVISION}"
