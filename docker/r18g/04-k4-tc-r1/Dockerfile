# Use build.sh to resolve the local image ID with Docker's legacy builder.
# Parent: dsv41:moe-capmap-1b-r1, the r18e/r18f served image.
FROM sha256:4cc57ea801a6cb619859d84b27a68cb5d1a2e5523490b2ea23850f12127df278

COPY src/ /tmp/k4-tc-r1/src/
COPY install.py gates.py ptxas_report.py tile.py /tmp/k4-tc-r1/
RUN CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 \
      bash /opt/dsv41/tools/with_cuda_link_stub.sh python3 -B /tmp/k4-tc-r1/install.py \
 && rm -rf /tmp/k4-tc-r1
