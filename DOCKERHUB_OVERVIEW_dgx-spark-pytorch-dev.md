<!-- short: PyTorch 2.15 + CUDA 13.4.1 + NCCL 2.32 base image for DGX Spark / GB10 (SM121), arm64, from source. -->

# dgx-spark-pytorch-dev

Custom **PyTorch + CUDA + NCCL base image** for the
**NVIDIA DGX Spark / ASUS Ascent GX10 (GB10, SM121, arm64)**.

This is the base layer used by
[`xomoxcc/dgx-spark-sglang`](https://hub.docker.com/r/xomoxcc/dgx-spark-sglang).
It exists because the upstream
[`scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131`](https://hub.docker.com/r/scitrera/dgx-spark-pytorch-dev)
fallback (PyTorch 2.10 / CUDA 13.1) is **~45 % slower end-to-end on GB10**
than a 2.12+ / CUDA 13.2+ build, due to nvcc codegen + cuBLAS/cuDNN
regressions across that toolchain delta.

- **Source / build script**: [github.com/vroomfondel/dgxarley](https://github.com/vroomfondel/dgxarley)
  (see [`scripts/build_pytorch_base_image.sh`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/build_pytorch_base_image.sh) and
  [`scripts/patches/pytorch-2.15.0-dev-v1.recipe`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/patches/pytorch-2.15.0-dev-v1.recipe))
- **Hardware target**: NVIDIA GB10 / SM121 (DGX Spark, ASUS Ascent GX10) — arm64 only
- **License**: same upstream licenses as PyTorch / NCCL / CUDA components

## What's inside

- **PyTorch 2.15.0** (`2.15.0-v1-cu134`): built from source for `sm_120` + `sm_121`.
  This is the version SGLang v1.0.1 pins upstream (`2.14.1` for v0.5.23 and v1.0.0,
  `2.13.0` for v0.5.18 through v0.5.21). torch 2.15 requires `triton~=3.9.0`, but the
  source-built wheel declares no triton dependency, so install a matching triton yourself.
  The lineage also carries the 2.12 bump's cuBLAS Blackwell 32-MiB workspaces
  ([PyTorch PR #175344](https://github.com/pytorch/pytorch/pull/175344)), a
  direct GB10 win. torch 2.14 and later build via scikit-build-core and reject
  `setup.py bdist_wheel` ([pytorch#152276](https://github.com/pytorch/pytorch/issues/152276)),
  so the wheel is built with `python -m build --wheel --no-isolation` (Dockerfile
  build ARG `TORCH_PEP517_BUILD`)
- **torchvision 0.29.2**: lockstep with torch 2.15.0 (`0.29.1` with 2.14.1). From
  `2.14.1-v4-cu132` on it is built with
  `FORCE_CUDA=1` (build ARG `TORCHVISION_FORCE_CUDA`), so the CUDA ops and nvJPEG
  decode are compiled in; up to `2.14.1-v3-cu132` it was CPU-only, because the image build has
  no GPU and torchvision's `setup.py` then skips CUDA silently
- **torchaudio 2.11.1** (`2.11.0` up to the 2.14.1 tags): SGLang v1.0.1's own pin. It
  has no release in lockstep with torch 2.12 and later; the ABI lag is harmless for
  SGLang text-only inference, where the audio module is never imported
- **NCCL 2.32.7** (from `2.14.1-v3-cu132` on; `2.30.7` before) — built from upstream
  [`NVIDIA/nccl`](https://github.com/NVIDIA/nccl) at `v2.32.7-1` against the CUDA version of the tag.
  2.31/2.32 fix an aarch64 NET/Socket task-slot race (NULL data sends), a missing
  load ordering on the NET/IB CTS FIFO, a NET/IB hang when the request counter
  wraps, and refresh RoCE GIDs after a GID change. The apt `libnccl2` /
  `libnccl-dev` 2.31.2 that the CUDA 13.4.1 image brings along are removed, so the
  source-built 2.32.7 in `/usr/local/lib` is the only NCCL in the image. (Earlier builds
  pinned the `zyang-dev/nccl` `dgxspark-3node-ring` fork at `2.29.7-1`; reviewing
  that fork's diff showed its sole patch is a **default-off** subnet-aware-routing
  feature — a verified no-op on our single-`/24` switched QSFP fabric — so we
  track upstream now and lose nothing.) **Note:** the NCCL 2.30.x NVLS path has a
  regression that can hang high-expert-count MoE weight loads on GB10/RoCE
  ([NVIDIA/nccl#2167](https://github.com/NVIDIA/nccl/issues/2167)); set
  `NCCL_NVLS_ENABLE=0` at runtime (free on these non-NVLink systems). The issue is
  still open and a fix in 2.32.7 is not verified, so keep the setting on these tags too
- **CUDA 13.4.1** runtime + headers (`13.2.1` on the `cu132` tags from 2.12.0 on).
  Needs a host driver that can run CUDA 13.4 containers (R580 or newer by CUDA
  minor-version compatibility; tested on 620.73.04 only)
- **nccl-tests** pinned to `v2.21.1` and built with `-DOMPI_SKIP_MPICXX` (its
  device_api/gin tests otherwise fail to link against the OpenMPI C++ bindings;
  build ARG `NCCL_TESTS_SKIP_MPICXX`)
- **Slim variant (`2.15.0-v1-cu134`, `2.14.1-v4-cu132`, `2.14.1-v3-cu132`, `2.14.1-v2-cu132`)**: stage `pytorch_slim` is the
  `pytorch_builder` minus the torch/vision/audio source + build tree (`/build`,
  ~8.7 GB), the CUDA `*_static.a` files except `libcudart_static` /
  `libcudadevrt` / `libculibos`, cuda `compat` / `compat_orin` (the forward-compat
  libcuda 595 is not in the ld cache, the host driver is used), nsight-compute,
  compute-sanitizer, cuda-gdb and `/usr/share/{doc,man,info}`. nvcc, the CUDA
  headers and shared libs, gcc/g++, ninja and cmake stay for JIT. It is squashed
  once into **one layer of 6.2 GB** (6.3 GB for the 2.14.1 tags, vs 23.4 GB for `2.14.1-v1-cu132`), keeps all ENV of
  `pytorch_builder` and uses `WORKDIR /data`
- Built from our vendored `pytorch_builder` stage (`scripts/container-build/Dockerfile.base`,
  derived from `scitrera/cuda-containers`) with our recipe pinned in the build script
  (recipe knobs in `build_pytorch_base_image.sh`, e.g. `NCCL_TESTS_REF`, `SQUASH_ALL`)

## Tags

| Tag               | Notes                                                                                                                                                                                                                                          |
|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `2.15.0-v1-cu134` | **PyTorch 2.15.0 + CUDA 13.4.1** + torchvision 0.29.2 with CUDA ops + nvJPEG + torchaudio 2.11.1 + NCCL 2.32.7, arm64, **slim** (single 6.2 GB layer; base of `dgx-spark-sglang:1.0.1-sm121`) (current)                                        |
| `2.14.1-v4-cu132` | PyTorch 2.14.1 + CUDA 13.2.1 + torchvision 0.29.1 **with CUDA ops + nvJPEG** + torchaudio 2.11.0 + NCCL 2.32.7, arm64, **slim** (single 6.3 GB layer; v3 with only the torchvision rebuild; base of `dgx-spark-sglang:1.0.0-sm121`) (previous) |
| `2.14.1-v3-cu132` | PyTorch 2.14.1 + CUDA 13.2.1 + torchvision 0.29.1 + torchaudio 2.11.0 + **NCCL 2.32.7**, arm64, **slim** (single 6.3 GB layer; v2 with only the NCCL bump)                                                                                     |
| `2.14.1-v2-cu132` | PyTorch 2.14.1 + CUDA 13.2.1 + torchvision 0.29.1 + torchaudio 2.11.0 + NCCL 2.30.7, arm64, **slim** (single 6.3 GB layer vs 23.4 GB for v1; base of `dgx-spark-sglang:0.5.23-sm121`)                                                          |
| `2.14.1-v1-cu132` | PyTorch 2.14.1 + CUDA 13.2.1 + torchvision 0.29.1 + torchaudio 2.11.0 + NCCL 2.30.7, arm64, full `pytorch_builder` incl. `/build` (23.4 GB)                                                                                                    |
| `2.13.0-v1-cu132` | PyTorch 2.13.0 + CUDA 13.2.1 + torchvision 0.28.0 + NCCL 2.30.7, arm64 (older)                                                                                                                                                                 |
| `2.12.0-v1-cu132` | PyTorch 2.12.0 + CUDA 13.2.1 + torchvision 0.27.0 + NCCL 2.30.7, arm64 (older)                                                                                                                                                                 |
| `2.11.0-v1-cu132` | PyTorch 2.11.0 + CUDA 13.2.0 + NCCL 2.30.4, arm64 (older, rollback)                                                                                                                                                                            |

`linux/arm64` only — there is no x86_64 variant and the kernels are not useful
on non-GB10 hardware.

## Why a separate image

`dgx-spark-sglang` builds sgl-kernel from source and that compile picks up
PyTorch + CUDA headers from `BASE_IMAGE`. Pinning the base image avoids:

- re-compiling PyTorch on every sglang rebuild (a 2-3 h step on GB10)
- accidental ABI drift between sgl-kernel and the runtime PyTorch
- the upstream 2.10 / cu131 fallback's codegen regression

If you don't need to rebuild sgl-kernel yourself, you probably want the
ready-to-run [`xomoxcc/dgx-spark-sglang`](https://hub.docker.com/r/xomoxcc/dgx-spark-sglang)
images directly.

## Status / support

Built and exercised on a private 4-node DGX Spark cluster. Published in case
someone else has the same hardware and wants to skip the 3-5 h cold rebuild.
No commercial support; tags may be retagged or removed without notice. Open
an issue on the GitHub repo if something is broken.
