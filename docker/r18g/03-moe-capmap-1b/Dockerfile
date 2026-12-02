# Use build.sh to resolve the local image ID with Docker's legacy builder.
FROM sha256:7667cdf462de740fe3f38e1a785738362890bef19ea9edaf812adddc5002a62f

COPY src/ /tmp/moe-capmap-1b/src/
COPY install.py plugin.patch /tmp/moe-capmap-1b/
RUN CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 \
      bash /opt/dsv41/tools/with_cuda_link_stub.sh python3 -B /tmp/moe-capmap-1b/install.py \
 && rm -rf /tmp/moe-capmap-1b
