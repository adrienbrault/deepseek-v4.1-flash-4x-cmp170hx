# This directory is the build context that build.sh staged (PR 2's modules + pr3/).
# Parent: dsv41:k4-tc-r1 (PR 2, K4 TC prefill + 7b), itself built FROM dsv41:moe-capmap-1b-r1.
FROM sha256:c7505bf4b9cb85b0c10d1831e13ec450fc42c8ab98a56a252861582c0e77a65f

COPY install.py gates.py ptxas_report.py tile.py /tmp/k4-tc-r2/
COPY pr3/ /tmp/k4-tc-r2/pr3/
RUN CUDA_VISIBLE_DEVICES= NVIDIA_VISIBLE_DEVICES=void TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 \
      bash /opt/dsv41/tools/with_cuda_link_stub.sh python3 -B /tmp/k4-tc-r2/pr3/install.py \
 && rm -rf /tmp/k4-tc-r2
