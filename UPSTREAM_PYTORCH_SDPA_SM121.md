# scitrera `dgx-spark-pytorch-dev:2.10.0-v2-cu131`: SDPA `EFFICIENT_ATTENTION` Silently Returns Wrong Output on sm121 (Blackwell GB10)

**Filing target:** [scitrera/cuda-containers](https://github.com/scitrera/cuda-containers) — build-tooling for `scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131`.
**Suggested issue title:** *PyTorch SDPA `EFFICIENT_ATTENTION` backend silently returns numerically incorrect output on sm121 in `dgx-spark-pytorch-dev:2.10.0-v2-cu131` (works correctly in NGC PyTorch 25.12 with same major version)*
**Severity:** silent correctness — no NaN, no Inf, no exception, no warning. Output magnitude is 12–27× off from a CPU reference.
**Status (re-verified 2026-05-31):** observed and isolated to the scitrera build
pipeline — same defect reproduced byte-identically in both
`scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131` and our own scitrera-recipe-faithful
rebuild `xomoxcc/dgx-spark-pytorch-dev:2.11.0-v1-cu132`. **The root cause is
scitrera's `sm_121`-only `NVCC_GENCODE` (missing `sm_120`); it is NOT a PyTorch
upstream bug — PyTorch 2.12.0 (2026-05-13) accordingly contains no "fix".**

> **Update 2026-05-31 — production has moved off the broken gencode.** Both local
> pytorch recipes (`pytorch-2.11.0-dev-v1.recipe`, `pytorch-2.12.0-dev-v1.recipe`)
> now build with the **corrected** `TORCH_CUDA_ARCH_LIST="12.0;12.1"` /
> `NVCC_GENCODE="…sm_120 …sm_121"` (the "Proposed fix" from this doc). The current
> production SGLang image `xomoxcc/dgx-spark-sglang:0.5.12.post1-sm121` is built on
> `xomoxcc/dgx-spark-pytorch-dev:2.12.0-v1-cu132` with that fixed gencode, so
> **production SGLang inference on this cluster is no longer affected**. ComfyUI
> remains on NGC PyTorch `nvcr.io/nvidia/pytorch:26.03-py3` (always correct). The
> bug + workaround now apply **only** to anyone using the bare `scitrera/*` images
> directly (not the `xomoxcc/*` images built from this repo's recipes).

scitrera issue not yet filed — this document is the source draft;
scitrera/cuda-containers has no SDPA/sm121 issue filed and no
NVCC_GENCODE/sm121 fix committed as of 2026-05-31. The workaround in
`comfyui_launch.sh.j2` §4c remains relevant for the bare-scitrera path.

> **Update 2026-06-12 — scitrera/cuda-containers opt-in `b12x` variant added, but broken default persists.** Commit `44a9e8b5` (2026-06-09, "feat: add CUDA_VARIANT argument to Dockerfiles and update installation scripts for optional b12x support") introduced an opt-in `b12x` build variant. However, the default `NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"` in `container-build/Dockerfile.base` (lines ~6 and ~80) is **unchanged** — the broken sm_121-only gencode persists in the default path. Users who don't explicitly pass `CUDA_VARIANT=b12x` will still get the broken default. No public issue has been filed against scitrera/cuda-containers as of 2026-06-12; the issue-filing prompt below remains valid.

> **Update 2026-06-24 — broken default still present; TORCH_VERSION bumped to 2.9.1.** Verified against scitrera/cuda-containers HEAD: `container-build/Dockerfile.base` still ships `NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"` (sm_121-only) as the default. The opt-in `b12x` `CUDA_VARIANT` from commit `44a9e8b5` remains the only way to get a correct gencode; the default path is unchanged. New fact: the scitrera recipe has bumped `TORCH_VERSION` to **2.9.1** — the broken-default finding holds for any new scitrera image built from the default path, regardless of the PyTorch version. **Production cluster (`xomoxcc/*`) is unaffected** — our recipes continue to use the corrected `TORCH_CUDA_ARCH_LIST="12.0;12.1"` gencode (see 2026-05-31 note above).

> **Update 2026-07-28 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default gencode. The last commit touching that file is still `44a9e8b5` from 2026-06-09, no newer commit has touched it. No SDPA/gencode/EFFICIENT_ATTENTION issue has been filed in that repo. No content update needed here beyond this re-verify line.
>
> **Update 2026-08-15 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). All repo activity since then is automated llama.cpp version bumps, none touch `Dockerfile.base`. No SDPA/gencode/sm121 issue has been filed in that repo, both the issue list and a search confirm zero. Upstream PyTorch has since released **v2.12.1** (2026-06-18) and **v2.13.0** (2026-07-08), but this is irrelevant to the bug tracked here, the defect lives in scitrera's build pipeline, not PyTorch source (the v2.12.0 baseline mentioned above stays as historical context).
>
> **Update 2026-08-21 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80, still last touched by `44a9e8b5` (2026-06-09). All repo activity since (through `50a95ce8`, 2026-08-21T07:01:18Z) is automated llama.cpp version bumps, none touch `Dockerfile.base`. No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). PyTorch remains at v2.13.0 latest (2026-07-08), no new release since; irrelevant regardless since the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-08-28 (re-verify, nothing changed; scitrera repo has gone quiet).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80, still last touched by `44a9e8b5` (2026-06-09). The repo's automated llama.cpp bump commits, previously landing multiple times daily, stopped after `2a3b1b7` (2026-08-21T13:01:18Z); the repo's `pushed_at`/`updated_at` confirm no activity since, not just a `Dockerfile.base`-specific quiet period. No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). PyTorch remains at v2.13.0 latest (2026-07-08), no new release; irrelevant regardless since the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-09-03 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). The repo remains quiet: `pushed_at`/`updated_at` are still `2026-08-21T13:01:20Z`/`13:02:12Z`, no commits since `2a3b1b7` (2026-08-21T13:01:18Z, the last automated llama.cpp bump noted in the 2026-08-28 entry), now eleven days idle. No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). PyTorch remains at v2.13.0 latest (2026-07-08), no new release since v2.12.1 (2026-06-18); irrelevant regardless since the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-09-04 (re-verify, nothing changed on scitrera; new PyTorch release).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). The repo remains quiet: `pushed_at`/`updated_at` are still `2026-08-21T13:01:20Z`/`13:02:12Z`, no commits since `2a3b1b7` (2026-08-21T13:01:18Z), now fourteen days idle. No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). Upstream PyTorch released **v2.14.0** (2026-09-02), superseding v2.13.0 (2026-07-08) as latest; irrelevant regardless, the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-09-10 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). The repo remains quiet: `pushed_at` is still `2026-08-21T13:01:20Z`, no commits since `2a3b1b7` (2026-08-21T13:01:18Z), now twenty days idle (`updated_at` moved to `2026-09-04T23:28:41Z`, but that reflects non-commit repo metadata, not a push). No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). PyTorch remains at v2.14.0 latest (2026-09-02), no new release since; irrelevant regardless, the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-09-16 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). The repo remains quiet: `pushed_at` is still `2026-08-21T13:01:20Z`, no commits since `2a3b1b7` (2026-08-21T13:01:18Z), now twenty-six days idle. No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). PyTorch remains at v2.14.0 latest (2026-09-02), no new release since; irrelevant regardless, the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-09-22 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). The repo remains quiet: `pushed_at` is still `2026-08-21T13:01:20Z`, no commits since `2a3b1b7` (2026-08-21T13:01:18Z), now thirty-two days idle. No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). PyTorch remains at v2.14.0 latest (2026-09-02), no new release since; irrelevant regardless, the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-09-28 (re-verify, nothing changed).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). The repo remains quiet: `pushed_at` is still `2026-08-21T13:01:20Z`, no commits since `2a3b1b7` (2026-08-21T13:01:18Z), now thirty-eight days idle. No SDPA/gencode/sm121/EFFICIENT_ATTENTION issue has been filed in that repo (repo-scoped search, zero hits). PyTorch remains at v2.14.0 latest (2026-09-02), no new release since; irrelevant regardless, the defect lives in scitrera's build pipeline, not PyTorch source.
>
> **Update 2026-10-03 (re-verify, nothing changed upstream of the defect).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a). The repo remains quiet: `pushed_at` is still `2026-08-21T13:01:20Z`, no commits since `2a3b1b7` (2026-08-21T13:01:18Z), now forty-three days idle; the only issue ever filed is #1 (llama-cpp bump), with nothing on SDPA/gencode/sm121/EFFICIENT_ATTENTION. PyTorch released v2.14.1 (2026-09-30, now "Latest"; v2.14.0 was 2026-09-02); its release notes mention no SDPA/sm121 change, and it is irrelevant regardless, since the defect lives in scitrera's build pipeline, not in PyTorch. Production workaround (sitecustomize shim wrapping `SDClipModel.forward` with `sdpa_kernel([MATH])`, `comfyui_launch.sh.j2` section 4c) remains required.
>
> **Update 2026-10-11 (re-verify, nothing changed upstream of the defect).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a). The repo remains quiet: `pushed_at` is still `2026-08-21T13:01:20Z`, no commits since 2026-08-21, now fifty-one days idle; the only issue ever filed is #1 (llama-cpp bump, closed), with nothing on SDPA/gencode/sm121/EFFICIENT_ATTENTION. PyTorch's latest release is still v2.14.1 (2026-09-30); only v2.15.0-rc1/rc2/rc3 pre-release tags are new and irrelevant, since the defect lives in scitrera's build pipeline, not in PyTorch. Production workaround (sitecustomize shim wrapping `SDClipModel.forward` with `sdpa_kernel([MATH])`, `comfyui_launch.sh.j2` section 4c) remains required.

> **Update 2026-11-10 (re-verify, nothing changed upstream of the defect).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD still ships the broken sm_121-only default `NVCC_GENCODE` at lines 6 and 80 (`TORCH_VERSION` 2.9.1, `TORCH_CUDA_ARCH_LIST` 12.1a), still last touched by `44a9e8b5` (2026-06-09). The repo remains quiet: `pushed_at` is still `2026-08-21T13:01:20Z`, HEAD `2a3b1b7`, now eighty-one days idle; the only issue ever filed is #1 (llama-cpp bump, closed), with nothing on SDPA/gencode/sm121/EFFICIENT_ATTENTION. PyTorch released v2.15.0 (2026-10-28, now "Latest", after rc1 to rc10); its release notes contain no SDPA/EFFICIENT_ATTENTION fix for sm121 (the only sm121 item is #197621, Inductor reusing the CUTLASS sm120 kernel generators). Commits to `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp` since 2026-10-12 (`670708aa4` alignment check for flash/cuDNN, `91bce62f1` cuDNN < 9.25 bail-out, `4858fc72f` ROCm AOTriton, `aff55dd4f` cleanup) do not touch the mem-efficient backend or gencode; `attention.cu` has no commits. Irrelevant regardless, since the defect lives in scitrera's build pipeline, not in PyTorch. Production workaround (sitecustomize shim wrapping `SDClipModel.forward` with `sdpa_kernel([MATH])`, `comfyui_launch.sh.j2` section 4c) remains required.

> **Update 2026-11-30 (re-verify, nothing changed upstream of the defect).** `container-build/Dockerfile.base` on scitrera/cuda-containers HEAD is unchanged (`2a3b1b7`, 2026-08-21T13:01:18Z, `pushed_at` `2026-08-21T13:01:20Z`, now 101 days idle; the only issue ever filed is #1, closed). PyTorch's latest release is still v2.15.0 (2026-10-28) with no 2.15.x. Commits to `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp` since 2026-11-09 are ROCm or cleanup only (`8493fedaa` AOTriton 0.15b, `81a87468b` string_view, `6c05c27af` and `533f0c0a6` ROCm CK mem-efficient); `attention.cu` has no commits. Local state: the production SGLang image `xomoxcc/dgx-spark-sglang:0.5.23-sm121` is built on our own `xomoxcc/dgx-spark-pytorch-dev:2.14.1-v2-cu132` (torch 2.14.1, recipe `scripts/patches/pytorch-2.14.1-dev-v2.recipe`, `TORCH_CUDA_ARCH_LIST="12.0;12.1"`, `NVCC_GENCODE` with sm_120 and sm_121), so it carries the corrected gencode; inferred, not verified: that `EFFICIENT_ATTENTION` is therefore correct on that image. A run of the SDPA reproducer on the 0.5.23-sm121 image was attempted on the standalone test node on 2026-11-30 but the host was unreachable, so it stays not re-verified on this image. The scitrera defect therefore affects only the bare `scitrera/*` images and the ComfyUI lineage; the draft filing remains optional. The production workaround for ComfyUI (sitecustomize shim wrapping `SDClipModel.forward` with `sdpa_kernel([MATH])`, `comfyui_launch.sh.j2` section 4c) remains required where the base is scitrera-derived.

> **Update 2026-11-30, later the same day (verified on the standalone GB10 test node).** The host came back and the reproducer ran on `xomoxcc/dgx-spark-sglang:0.5.23-sm121` (digest `sha256:325d606810da`, torch 2.14.1, CUDA 13.2, arch list `['sm_120', 'sm_121']`, capability (12, 1)): MATH and EFFICIENT_ATTENTION match the CPU fp32 reference (max|d| 0.0000 fp32, 0.0033 bf16, 0.0005 fp16 at N=77; 0.0005 bf16 at N=4096), FLASH_ATTENTION matches for bf16 and fp16 and reports "No available kernel" for fp32 as expected, no NaN anywhere, and the `fmha_cutlassF ... built for sm121` FATAL lines do not appear. This turns the inference above into a measurement: the 12.0;12.1 gencode is correct on the current production image, and the defect stays specific to the sm_121-only scitrera build.

---

## Verified scope

Same Blackwell GB10 hardware (NVIDIA DGX Spark, sm121, ARM64,
driver 580.95.05), same reproducer (below), four different PyTorch
builds:

| PyTorch build                                                                         | torch version    | CUDA | sm121 EFFICIENT correct?                          |
|---------------------------------------------------------------------------------------|------------------|------|---------------------------------------------------|
| `xomoxcc/comfyui:sm121` (our overlay over scitrera-2.10 base)                         | 2.10.0           | 13.1 | **NO — broken**                                   |
| `scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131` (bare)                               | 2.10.0           | 13.1 | **NO — broken (byte-identical to overlay)**       |
| `xomoxcc/dgx-spark-pytorch-dev:2.11.0-v1-cu132` (our build of scitrera's 2.11 recipe) | 2.11.0           | 13.2 | **NO — broken (byte-identical to scitrera 2.10)** |
| `nvcr.io/nvidia/pytorch:25.12-py3`                                                    | 2.10.0a0+nv25.12 | 13.1 | **YES — correct**                                 |
| `nvcr.io/nvidia/pytorch:26.02-py3`                                                    | 2.11.0a0+nv26.02 | 13.1 | **YES — correct**                                 |

The load-bearing comparison is the trio **scitrera-2.10/cu131** vs
**xomoxcc-2.11/cu132 (built from scitrera's recipe)** vs
**NGC-25.12/26.02**: scitrera-pipeline outputs are byte-identical
broken across a major-version PyTorch bump (2.10 → 2.11) **and** a
CUDA major bump (13.1 → 13.2); NVIDIA's own builds at the same major
versions are correct on the same hardware.

That bit-identical persistence across torch/CUDA major bumps rules
out:

- **PyTorch 2.10 source** as the culprit (the bug is also present on
  2.11, so the source line itself isn't where the regression lives).
- **CUDA 13.1** as the culprit (same numbers under CUDA 13.2).
- **Our xformers/sage/ComfyUI overlays** as the culprit (Run-A and
  Run-B byte-identical, with overlay vs without).

What stays constant across both broken images is the scitrera build
pipeline itself: same `Dockerfile.base`, same `pytorch_builder` target,
same `TORCH_CUDA_ARCH_LIST=12.1a`, same `NVCC_GENCODE` for sm_121,
same build host. The defect is therefore in the
`scitrera/cuda-containers` build pipeline (most likely a third-party
submodule pin, a local patch applied during the recipe, a compiler
flag, or a stale binary cache that survives image bumps).

## TL;DR

`torch.nn.functional.scaled_dot_product_attention(q, k, v)` running
on `scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131` against an sm121
GPU dispatches to the `EFFICIENT_ATTENTION` backend (CUTLASS-family
memory-efficient FMHA), which executes successfully but returns
output that is unrelated to the inputs:

- **Norm** of the output tensor is 12×–27× off from a CPU `MATH`
  reference for the same `q,k,v`.
- **Component-wise drift** (`max|Δ|`) is 5×–250× the natural standard
  deviation of the output, far above any plausible fp16/bf16
  rounding-noise threshold.
- **No NaN, no Inf, no exception, no warning.** Every downstream
  numerical guard sees plausible finite tensors and continues running.

The same code path on `MATH` and (where dispatchable) `FLASH_ATTENTION`
backends produces bit-near-correct output on the same hardware in the
same PyTorch process — only `EFFICIENT_ATTENTION` is broken.

This was discovered in the wild via ComfyUI text-to-image workflows
(SDXL + Flux): every transformer text encoder
(`comfy.sd1_clip.SDClipModel`-derived) calls SDPA with `small_input=True`
and lands on `attention_pytorch` →
`torch.nn.functional.scaled_dot_product_attention` → `EFFICIENT`.
Resulting embeddings are random noise that still passes NaN-checks,
so SDXL and Flux render visually-plausible but prompt-unrelated
images. See [`COMFYUI_PROMPT_FAIL.md`](COMFYUI_PROMPT_FAIL.md) for
the discovery trail.

While the EFFICIENT path is exercised, PyTorch's CUTLASS dispatcher
emits the diagnostic line

```
FATAL: kernel `fmha_cutlassF_*_sm80` is for sm80-sm100, but was built for sm121
```

dozens of times per call (the kernel-table-probe loop in
`aten::_efficient_attention_forward`). The kernel that ultimately
runs after the probe loop is the one returning garbage.

## Reproducer (pure PyTorch, no third-party deps)

Saves to `/tmp/sdpa_sm121_repro.py`. Compares MATH /
EFFICIENT_ATTENTION / FLASH_ATTENTION against a CPU fp32 reference
for shapes that mirror common transformer use (CLIP-L 77×12×64,
SDXL self-attention bottleneck 4096×8×64).

```python
"""sdpa_sm121_repro.py — minimal SDPA correctness check on sm121."""
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.manual_seed(0)
print(f"torch={torch.__version__}  cuda={torch.version.cuda}")
print(f"device={torch.cuda.get_device_name(0)}  cap={torch.cuda.get_device_capability(0)}")
print()

shapes = [
    (1, 12,   77, 64, torch.float32),   # CLIP-L-ish, fp32
    (1, 12,   77, 64, torch.bfloat16),  # CLIP-L-ish, bf16
    (1, 12,   77, 64, torch.float16),   # CLIP-L-ish, fp16
    (1,  8, 4096, 64, torch.bfloat16),  # SDXL self-attention bottleneck
]

for B, H, N, D, dt in shapes:
    print(f"=== B={B} H={H} N={N} D={D} dtype={str(dt).split('.')[-1]} ===")
    q = torch.randn(B, H, N, D, device="cuda", dtype=dt)
    k = torch.randn(B, H, N, D, device="cuda", dtype=dt)
    v = torch.randn(B, H, N, D, device="cuda", dtype=dt)

    ref = torch.nn.functional.scaled_dot_product_attention(
        q.cpu().float(), k.cpu().float(), v.cpu().float()
    )

    print(f"  reference (CPU fp32): norm={ref.norm():.3f}  std={ref.std():.4f}")
    print(f"  {'backend':<22} {'norm':>10} {'max|Δ|':>10} {'mean|Δ|':>10} {'has_nan':>8}")
    for backend in [SDPBackend.MATH,
                    SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.FLASH_ATTENTION]:
        try:
            with sdpa_kernel([backend]):
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            of = out.cpu().float()
            d = (of - ref).abs()
            has_nan = bool(torch.isnan(out).any().item())
            print(f"  {backend.name:<22} {of.norm().item():>10.3f}"
                  f" {d.max().item():>10.4f} {d.mean().item():>10.4f}"
                  f" {str(has_nan):>8}")
        except Exception as e:
            print(f"  {backend.name:<22} ERROR: {type(e).__name__}: {str(e)[:80]}")
    print()
```

Run inside a one-off pod against scitrera's image:

```bash
kubectl run sdpa-test --restart=Never \
    --image=scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131 \
    --overrides='{"spec":{"nodeSelector":{"<sm121-node-selector>":"true"},
                  "containers":[{"name":"sdpa-test",
                  "image":"scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131",
                  "command":["tail","-f","/dev/null"],
                  "resources":{"limits":{"nvidia.com/gpu":"1"}}}]}}'
kubectl cp /tmp/sdpa_sm121_repro.py sdpa-test:/tmp/
kubectl exec sdpa-test -- python3 -u /tmp/sdpa_sm121_repro.py
kubectl delete pod sdpa-test
```

## Observed output on `scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131`

```
torch=2.10.0  cuda=13.1
device=NVIDIA GB10  cap=(12, 1)

=== B=1 H=12 N=77 D=64 dtype=float32 ===
  reference (CPU fp32): norm=43.900  std=0.1805
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       43.900     0.0000     0.0000    False
  EFFICIENT_ATTENTION        85.923     1.8189     0.3161    False
  FLASH_ATTENTION    ERROR: RuntimeError: No available kernel. Aborting execution.

=== B=1 H=12 N=77 D=64 dtype=bfloat16 ===
  reference (CPU fp32): norm=43.584  std=0.1792
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       43.584     0.0033     0.0002    False
  EFFICIENT_ATTENTION         3.506     1.1487     0.1418    False
  FLASH_ATTENTION            43.584     0.0033     0.0003    False

=== B=1 H=12 N=77 D=64 dtype=float16 ===
  reference (CPU fp32): norm=43.676  std=0.1796
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       43.676     0.0005     0.0000    False
  EFFICIENT_ATTENTION       250.800     2.5419     0.7931    False
  FLASH_ATTENTION            43.676     0.0005     0.0000    False

=== B=1 H=8 N=4096 D=64 dtype=bfloat16 ===
  reference (CPU fp32): norm=37.586  std=0.0260
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       37.592     0.0005     0.0000    False
  EFFICIENT_ATTENTION      1023.564     4.8858     0.4092    False
  FLASH_ATTENTION            37.591     0.0005     0.0000    False
```

Magnitude of the breakage:

| Shape × dtype | Reference norm | EFFICIENT norm | Ratio                      |
|---------------|----------------|----------------|----------------------------|
| 77 × fp32     | 43.900         | 85.923         | **1.96×**                  |
| 77 × bf16     | 43.584         | 3.506          | **0.080×** (12× too small) |
| 77 × fp16     | 43.676         | 250.800        | **5.74×**                  |
| 4096 × bf16   | 37.586         | 1023.564       | **27.2×**                  |

`max|Δ|` of 1.1–4.9 against an output `std` of 0.02–0.18 is 5×–250×
the natural variation — well above anything attributable to fp16/bf16
rounding. `has_nan=False` everywhere is the worrying part: the
output is finite, so every downstream check passes, while the values
are unrelated to the inputs.

## Expected output (from NGC PyTorch 25.12 on the same hardware)

```
torch=2.10.0a0+b4e4ee81d3.nv25.12  cuda=13.1
device=NVIDIA GB10  cap=(12, 1)

=== B=1 H=12 N=77 D=64 dtype=float32 ===
  reference (CPU fp32): norm=43.900  std=0.1805
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       43.900     0.0000     0.0000    False
  EFFICIENT_ATTENTION        43.900     0.0000     0.0000    False
  FLASH_ATTENTION    ERROR: RuntimeError: No available kernel. Aborting execution.

=== B=1 H=12 N=77 D=64 dtype=bfloat16 ===
  reference (CPU fp32): norm=43.584  std=0.1792
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       43.584     0.0033     0.0002    False
  EFFICIENT_ATTENTION        43.584     0.0033     0.0003    False
  FLASH_ATTENTION            43.584     0.0033     0.0003    False

=== B=1 H=12 N=77 D=64 dtype=float16 ===
  reference (CPU fp32): norm=43.676  std=0.1796
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       43.676     0.0005     0.0000    False
  EFFICIENT_ATTENTION        43.676     0.0005     0.0000    False
  FLASH_ATTENTION            43.676     0.0005     0.0000    False

=== B=1 H=8 N=4096 D=64 dtype=bfloat16 ===
  reference (CPU fp32): norm=37.586  std=0.0260
  backend                      norm     max|Δ|    mean|Δ|  has_nan
  MATH                       37.591     0.0005     0.0000    False
  EFFICIENT_ATTENTION        37.592     0.0005     0.0000    False
  FLASH_ATTENTION            37.591     0.0005     0.0000    False
```

EFFICIENT, MATH, and FLASH all agree with each other and with the CPU
reference within fp16/bf16 rounding tolerance — i.e. the SDPA kernels
on sm121 *can* run correctly when built by NVIDIA's pipeline, on the
same major PyTorch version.

## Cross-validation summary table

| Shape × dtype | CPU ref | scitrera 2.10/cu131 | xomoxcc 2.11/cu132 (scitrera-pipeline) | NGC 25.12 (torch 2.10a) | NGC 26.02 (torch 2.11a) |
|---------------|---------|---------------------|----------------------------------------|-------------------------|-------------------------|
| 77 × fp32     | 43.900  | **85.923 ✗**        | **85.923 ✗**                           | 43.900 ✓                | 43.900 ✓                |
| 77 × bf16     | 43.584  | **3.506 ✗**         | **3.506 ✗**                            | 43.584 ✓                | 43.584 ✓                |
| 77 × fp16     | 43.676  | **250.800 ✗**       | **250.800 ✗**                          | 43.676 ✓                | 43.676 ✓                |
| 4096 × bf16   | 37.586  | **1023.564 ✗**      | **1023.564 ✗**                         | 37.592 ✓                | 37.592 ✓                |

(EFFICIENT_ATTENTION norms only; full per-backend matrices in the
output blocks above.) The two scitrera-pipeline columns are byte-
identical despite a PyTorch major bump (2.10 → 2.11) and a CUDA major
bump (13.1 → 13.2) — confirming the defect persists across the
version axis and lives in the build pipeline rather than in
PyTorch/CUDA source.

## Environment

```
hardware:        NVIDIA GB10 (Blackwell, sm121, GB10 SoC on ASUS Ascent GX10 / DGX Spark)
host kernel:     Linux 6.19.x ARM64
host distro:     Ubuntu 24.04 ARM64
nvidia driver:   580.95.05
container CUDA:  13.1 (matches NGC 25.12 / 26.02 — both correct)
torch:           2.10.0  (scitrera/dgx-spark-pytorch-dev:2.10.0-v2-cu131)
torch.git_version: 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0
                   (note: identical between scitrera bare base and our
                   xomoxcc/comfyui:sm121 overlay, confirming the wheel
                   inside our overlay is unmodified scitrera output)
```

## Likely root cause: NVCC_GENCODE is sm_121-only

Empirical investigation of the compiled `libtorch_cuda.so` from
scitrera-pipeline images vs NGC PyTorch images on the same hardware
(both torch 2.11.0 / cu13.x, same Blackwell GB10) reveals a
consistent build-flag difference that is the most plausible root
cause.

### Evidence from `strings libtorch_cuda.so`

Counts of `sm_NN` symbol references inside the compiled CUDA library:

| sm-arch | scitrera-pipeline (broken) | NGC (correct) | observation                                                       |
|---------|----------------------------|---------------|-------------------------------------------------------------------|
| sm121   | 58                         | 3             | scitrera embeds sm121-tagged kernels everywhere; NGC almost never |
| sm120   | 121                        | 212           | NGC has ~2× more sm120 family kernels                             |
| sm110   | 0                          | 99            | NGC includes a full sm110 family that scitrera lacks entirely     |
| sm100   | 149                        | 243           | NGC ~60% more sm100                                               |
| sm86    | 3                          | 102           | NGC includes the sm86 family; scitrera barely                     |

Library size: scitrera **212 MB** vs NGC **588 MB** — NGC carries
substantially more arch variants.

### Evidence from FATAL format strings

The dispatcher source-code format string differs between the two
builds. scitrera's `libtorch_cuda.so` contains hardcoded family
ranges:

```
FATAL: kernel `…` is for sm80-sm100, but was built for sm%d
FATAL: kernel `…` is for sm70-sm75, but was built for sm%d
FATAL: kernel `…` is for sm75-sm80, but was built for sm%d
…
```

NGC's contains a different (parameterised) pattern with empty
lower-bounds (`-sm80`, etc.), suggesting NVIDIA reworks the
dispatcher's family-range table — most likely to recognise sm_12x
as in-range.

### Evidence from scitrera's build recipe

`scitrera/cuda-containers/container-build/Dockerfile.base` line 6:

```
NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
```

This compiles every CUTLASS template **only for sm_121** — no family
fallback. CUTLASS's FMHA kernel-name templates encode their
applicable arch family in the symbol (e.g. `fmha_cutlassF_*_sm80`),
and PyTorch's runtime CUTLASS dispatcher uses that name to derive a
`[family_min, family_max]` interval. When scitrera's build
instantiates the templates with `code=sm_121`, the resulting binary
has SASS for sm_121 but inherits the family-tag from the template
name (`_sm80`, etc.). The dispatcher then rejects the kernel
("FATAL: kernel `…_sm80` is for sm80-sm100, but was built for sm121"),
and the survivor that runs after the rejection is the source of the
garbage output.

### Proposed fix

Change scitrera's `NVCC_GENCODE` to use the **sm_120 family**, which
provides forward-compatible SASS that runs on sm_120, sm_121, and
any future sm_12x — and which the existing CUTLASS family-range
metadata recognises:

```diff
-NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
+NVCC_GENCODE="-gencode=arch=compute_120,code=sm_120"
```

Or, to retain explicit sm_121 SASS as well (slightly larger image,
but covers both fast paths):

```diff
-NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
+NVCC_GENCODE="-gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_121,code=sm_121"
```

This single one-line change at the recipe level is the most
plausible fix. It is consistent with everything we observe in NGC's
build (sm_120 family kernels dominate, sm_121-specific tags are
rare) and with the CUTLASS dispatcher's family-range expectations.

### Suggested verification path for scitrera maintainers

1. Apply the gencode change above in `Dockerfile.base`.
2. Rebuild `dgx-spark-pytorch-dev:2.11.0-v1-cu132` from scratch (no
   cache reuse).
3. Run the reproducer in this document on the resulting image. If
   `EFFICIENT_ATTENTION` norms now match the CPU reference within
   bf16/fp16 tolerance, the fix is correct. Bonus: re-run the
   ComfyUI text-to-image A/B test on top of that base image — if
   prompts are honoured without any user-side `sdpa_kernel([MATH])`
   workaround, end-to-end correctness is confirmed.
4. If still broken after the gencode change, the next likely
   suspects are:
   - PyTorch source revision / cherry-picks NGC carries (compare
     `torch.version.git_version` of broken vs `Unknown` in NGC, plus
     the `+nvNN.MM` suffix that signals NVIDIA-internal patches).
   - third_party/cutlass commit pin in the PyTorch tag scitrera
     builds from.

The user-side `sdpa_kernel([MATH])` workaround documented below is
a chirurgical patch around the symptom; the recipe fix above
addresses the root cause and removes the need for the workaround
in any future image build.

## User-side workaround

For users who cannot wait for a fixed scitrera image, scope the SDPA
backend to MATH for the affected forward(s):

```python
from torch.nn.attention import sdpa_kernel, SDPBackend

with sdpa_kernel([SDPBackend.MATH]):
    out = model(...)
```

For text encoders (77-token-class sequences) MATH's O(n²) cost is
single-digit milliseconds and effectively free. For longer
diffusion-style attention prefer `[SDPBackend.FLASH_ATTENTION,
SDPBackend.MATH]`, since FLASH is correct on this build for
fp16/bf16; the dispatcher will pick FLASH where dtype/shape allows
and fall back to MATH otherwise.

We use this pattern in ComfyUI by wrapping
`comfy.sd1_clip.SDClipModel.forward` (the base class for every
ComfyUI text encoder) via a `sitecustomize.py` shim — see
[`roles/k8s_dgx/templates/comfyui_launch.sh.j2`](roles/k8s_dgx/templates/comfyui_launch.sh.j2)
§4c. Verified to fully restore SDXL and Flux text-to-image
correctness on this image with no measurable performance penalty.

## Discovery context

We discovered the bug while debugging ComfyUI text-to-image: outputs
on our sm121 cluster differed reproducibly per prompt but bore no
semantic relation to the prompt text (a "red apple" prompt rendered
an interior loft scene; "blue cube" rendered a tiki statue; Flux
rendered hand-written-card-with-pseudo-English images). Bisection
ruled out, in order:

- SageAttention as the cause (removing `--use-sage-attention` only
  changed *which* garbage came back).
- A bad RealVisXL checkpoint (sha256 matched a known-good local
  copy).
- An SDXL- or CLIP-specific bug (Flux-schnell with T5-XXL +
  SentencePiece tokeniser fails identically — different model
  family, different encoder, same failure mode).
- A NaN-or-Inf-eats-everything bug (no NaN at any layer).
- An xformers / sage / ComfyUI-overlay artefact (Run-A vs Run-B
  byte-identical numbers).
- An "all of PyTorch on sm121" bug (NGC 25.12 with the same major
  version is correct).

What's left is the scitrera-specific build artefact reported here.

## Cross-references inside this repository

| Path                                               | Role                                                                                                    |
|----------------------------------------------------|---------------------------------------------------------------------------------------------------------|
| `COMFYUI_PROMPT_FAIL.md`                           | End-to-end discovery, per-phase diagnosis, fix verification                                             |
| `COMFYUI_SM121_PATCHES.md`                         | Earlier xformers-side sm121 fixes (cutlass self-reject + FA3 disable) — separate concern, complementary |
| `roles/k8s_dgx/templates/comfyui_launch.sh.j2` §4c | Production workaround: sitecustomize shim wrapping `SDClipModel.forward` with `sdpa_kernel([MATH])`     |

## Once filed

Add the scitrera/cuda-containers issue URL here, and link from
`COMFYUI_PROMPT_FAIL.md` § Future Maintenance. Once scitrera ships a
fixed image, re-run the reproducer above; if EFFICIENT now matches
the reference, the §4c workaround in `comfyui_launch.sh.j2` can be
removed.
