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

# nvidia/cuda >= 13.4 ships a held apt libnccl2 next to the source-built NCCL in /usr/local/lib.
mapfile -t nccl_real < <(find /usr/local/lib -maxdepth 1 -type f -name 'libnccl.so.*.*.*')
if [ "${#nccl_real[@]}" -ne 1 ]; then
    echo "base_slim_prune: expected one source-built libnccl, found: ${nccl_real[*]:-none}" >&2
    exit 1
fi
mapfile -t apt_nccl < <(dpkg-query -W -f='${db:Status-Status} ${Package}\n' 'libnccl*' 2>/dev/null | awk '$1 == "installed" {print $2}')
if [ "${#apt_nccl[@]}" -gt 0 ]; then
    apt-get purge -y --allow-change-held-packages "${apt_nccl[@]}"
fi
# COPY --from dereferences the libnccl symlinks into full copies.
ln -sfn "$(basename "${nccl_real[0]}")" /usr/local/lib/libnccl.so.2
ln -sfn libnccl.so.2 /usr/local/lib/libnccl.so
ldconfig

echo "base_slim_prune: ${before} MiB -> $(du_root) MiB"

nvcc --version | tail -1
command -v gcc g++ ninja >/dev/null
torch_lib=$(python3 -c "import importlib.util as u; print(u.find_spec('torch').submodule_search_locations[0])")/lib/libtorch_cuda.so
env -u LD_LIBRARY_PATH ldd "${torch_lib}" | grep 'libnccl.so.2 => /usr/local/lib/'
python3 -c "import torch, torchvision; print('base slim OK', torch.__version__, torch.cuda.get_arch_list() if torch.cuda.is_available() else 'no-gpu')"
