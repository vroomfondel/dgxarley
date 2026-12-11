#!/bin/bash
# dgxarley: drop build leftovers from the pytorch base; keeps nvcc, CUDA headers/shared libs, gcc and ninja for JIT.
set -euo pipefail
cd /

du_root() { du -sxB1M / 2>/dev/null | cut -f1; }
before=$(du_root)

# PyTorch/vision/audio source and build trees; the wheels are already installed into dist-packages.
rm -rf /build

# libcudart_static/libcudadevrt/libculibos stay because nvcc links them by default.
find /usr/local/cuda-*/ /usr/local/lib -name '*_static.a' \
    ! -name 'libcudart_static.a' ! -name 'libcudadevrt.a' ! -name 'libculibos.a' -delete

# Forward-compat libcuda is not in the ld cache (the host driver is used); compat_orin is Jetson-only.
rm -rf /usr/local/cuda-*/compat /usr/local/cuda-*/compat_orin

rm -rf /opt/nvidia/nsight-compute /usr/local/cuda-*/nsight-compute-* /usr/local/cuda-*/compute-sanitizer
rm -f /usr/local/cuda-*/bin/cuda-gdb /usr/local/cuda-*/bin/cuda-gdbserver
rm -rf /usr/share/doc/* /usr/share/man/* /usr/share/info/*

echo "base_slim_prune: ${before} MiB -> $(du_root) MiB"

nvcc --version | tail -1
command -v gcc g++ ninja >/dev/null
python3 -c "import torch, torchvision; print('base slim OK', torch.__version__, torch.cuda.get_arch_list() if torch.cuda.is_available() else 'no-gpu')"
