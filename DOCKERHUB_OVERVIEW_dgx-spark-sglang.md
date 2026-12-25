<!-- short: SGLang for NVIDIA DGX Spark / GB10 (SM121): sm_121-pruned kernels, NVFP4, DSv4/GLM MTP, arm64 -->

# dgx-spark-sglang

Custom [SGLang](https://github.com/sgl-project/sglang) container images for the
**NVIDIA DGX Spark / ASUS Ascent GX10 (GB10, SM121, arm64)**.

Upstream SGLang / sgl-kernel binaries do not target `sm_121` and silently fall
back to JIT or to kernels that never run on a GB10. These images carry a stack
of patches against `sgl-kernel` that arch-prune the build to `sm_121` and strip
the Hopper-only kernels (FA3, sm90 targets, FlashMLA) it otherwise tries to
compile, plus per-release source patches for whatever the current SGLang tag
still gets wrong on this arch.

The original headline fix, the CUTLASS NVFP4 blockwise-MoE patch for the GB10's
101 KB shared-memory budget (device-side assert at
`nvfp4_blockwise_moe.cuh:78`), is **history as of `0.5.16-sm121`**: SGLang
[PR #30448](https://github.com/sgl-project/sglang/pull/30448) deleted that
kernel together with `cutlass_moe_fp4()` and now dispatches NVFP4 MoE to
FlashInfer-CUTLASS on SM100 and SM120/121 alike, which is the backend the model
profiles pin anyway. So the patch was not merged, it became unreachable, and it
is gated off (`APPLY_SGL_KERNEL_SM121=0`) on `0.5.16-sm121` and later. It is
still applied on `0.5.15.post1-sm121` and below.

For the DeepSeek-V4-Flash path the older tags also carry the then-unmerged
DeepSeek-V4 NVFP4 MoE support (upstream
[PR #25820](https://github.com/sgl-project/sglang/pull/25820), rebased onto
v0.5.13) so the `nvidia/DeepSeek-V4-Flash-NVFP4` checkpoint can be served on
SM121 at all; that one landed upstream and is native from v0.5.14 on. `sm_121`
remains a compute-capability tier the DeepGEMM / FlashMLA / cutlass kernel
ecosystem is only slowly shipping kernels for.

- **Source**: [github.com/vroomfondel/dgxarley](https://github.com/vroomfondel/dgxarley)
- **Hardware target**: NVIDIA GB10 / SM121 (DGX Spark, ASUS Ascent GX10) — arm64 only
- **License**: Apache-2.0 (same as SGLang)

## What's inside

- **SGLang** built from upstream tags (currently `v1.0.1`; `0.5.23-sm121` covers v0.5.22 too)
- **sgl-kernel** with SM121 build patches: arch-prune to `sm_121` only, FA3 /
  sm90 targets / FlashMLA stripped (the bundled FlashMLA is Hopper-only). From
  `0.5.17-sm121` on all four are repathed, because SGLang RFC #29630 relocated
  the whole top-level `sgl-kernel/` tree to `python/sglang/kernels/aot/`, and
  `0.5.18-sm121` carries its own patch variant again: upstream reshaped the
  Blackwell gencode block in `aot/CMakeLists.txt` (the explicit `sm_103a`
  gencode is gone, replaced by `sm_100f` on CUDA 12.9+ with `sm_100a` as the
  pre-12.9 fallback), so the v0.5.17 arch-prune hunk no longer applies.
  `0.5.19-sm121` needs yet another variant, for a change that reads cosmetic and
  is not: upstream made the C++ standard a cached CMake variable, so every
  literal `-std=c++17` became `-std=c++${SGL_KERNEL_CXX_STANDARD}`, and that
  line is the trailing context of the arch-prune hunk, which therefore fails on
  v0.5.19. Through all of it the pruned result is unchanged: `sm_121a` on
  aarch64 plus `--compress-mode=size`.
  The CUTLASS NVFP4 blockwise-MoE patch (`StageCount<1>` +
  `KernelPtrArrayTmaWarpSpecialized`) is present only on `0.5.15.post1-sm121`
  and below, see above.
- **DeepSeek-V4 EAGLE-MTP marlin + TileLang indexer compat**: up to `1.0.0-sm121`
  both are patched. v1.0.1 has the marlin branch for the MTP/nextn draft-MoE layers
  natively, so `1.0.1-sm121` only carries the TileLang patch (its uint8 arg check
  still bites on the DSA indexer kernel).
- **DeepSeek-V4-Flash NVFP4 MoE (sm_121, experimental)** — the `0.5.13-sm121`
  tag carries upstream [PR #25820](https://github.com/sgl-project/sglang/pull/25820)
  ("DeepSeek-V4 NVFP4 MoE", unmerged at build time) rebased onto v0.5.13, so the
  `nvidia/DeepSeek-V4-Flash-NVFP4` checkpoint can be served on GB10. PR #25820
  is upstream-validated only on B200 (SM100) and default-routes to
  `flashinfer_trtllm_routed`, which is not runnable on SM121
  ([#26324](https://github.com/sgl-project/sglang/issues/26324)) — the model
  profile pins `flashinfer_cutlass` explicitly. **First-contact / unvalidated.**
  V4's sparse-decode path itself no longer needs a vendored kernel as of
  v0.5.13: upstream [PR #24692](https://github.com/sgl-project/sglang/pull/24692)
  ships a native SM120/121 Triton path (`major==12`, covers GB10), so the
  sm_121a-retargeted [`0xSero/deepseek-v4-flash-sm120`](https://github.com/0xSero/deepseek-v4-flash-sm120)
  kernel bake that earlier tags (`0.5.12.post1-sm121` and below) used is
  **dropped** here. Full wall-by-wall breakdown — DeepGEMM `hc_prenorm` +
  `paged_mqa_logits` torch fallbacks, `wo_a` fp8→bf16
  (`SGLANG_OPT_FP8_WO_A_GEMM=0`), `mem_fraction_static`, node swap for the load
  peak — in
  [`UPSTREAM_DSV4_BUGS.md`](https://github.com/vroomfondel/dgxarley/blob/main/UPSTREAM_DSV4_BUGS.md).
- **Bienenelfe 1.1 / Kolibri 1.1** (`1.0.1-sm121`): port of `Kolibri1_1ForCausalLM`
  baked into the `sglang` package (model, reasoning parser `bienenelfe`, sparse
  attention kernels), because neither v1.0.0 nor v1.0.1 has the model upstream. Inert
  for other models; the kernels need `SGLANG_BIENENELFE_SPARSE_KERNELS=1` at run time.
  Source and third-party licenses:
  [`scripts/container-build/bienenelfe/`](https://github.com/vroomfondel/dgxarley/tree/main/scripts/container-build/bienenelfe).
- **`flash-linear-attention` / `fla-core` `0.6.2`** baked in by the `1.0.1-sm121` recipe (module `fla`, for ModelOpt PTQ of Gated-DeltaNet models).
- **flashinfer `0.7.7`** on `1.0.1-sm121`, `0.7.4` on `1.0.0-sm121` (upstream's own
  pins), installed **with the `flashinfer-jit-cache-sm121a` provider**: since 0.7.3
  `flashinfer-jit-cache` is a meta package and the prebuilt modules live in per-arch
  wheels, which the upstream Dockerfile's `--no-deps` install drops. Without the
  provider every module is JIT-compiled at first use (tens of minutes per cold pod);
  `0.5.23-sm121` has that gap. Gemma-4 attention still runs on `triton`: SGLang's
  attention-backend allowlist rejects `flashinfer` for that architecture.
- **flashinfer pinned to `0.7.3`** on `0.5.23-sm121`, deliberately past upstream's
  own `0.7.2` pin and paired with **nvidia-cutlass-dsl `4.8.0`** (upstream main
  already pins that same 0.7.3 / 4.8.0 pair). `0.5.19-sm121` through
  `0.5.21-sm121` carry **`0.6.18.post1`** (`0.6.17` up to `0.5.18-sm121`), paired
  with nvidia-cutlass-dsl `4.6.2`. The detailed 0.6.x notes for those tags (why
  0.6.18 is required on `0.5.19-sm121`, the SM12x fix list, the missing native
  `sm_121a` cubins in the 0.6.18 aarch64 wheels, rollback options) are in the
  [file history](https://github.com/vroomfondel/dgxarley/commits/main/DOCKERHUB_OVERVIEW_dgx-spark-sglang.md).
- **transformers pinned to `5.19.0`** from `0.5.23-sm121` on (needs newer
  tokenizers, see below). Up to `0.5.21-sm121` it is pinned to `5.12.1` (exactly SGLang's own pyproject pin,
  unchanged from v0.5.15 through v0.5.19; was `5.8.1` on v0.5.13/v0.5.14), required for
  the Gemma-4 `*-assistant` drafter checkpoints used by NEXTN/MTP speculative
  decoding (`google/gemma-4-{26B-A4B,31B}-it-assistant`).
  Earlier transformers releases don't know the drafter's config subclass
  and the SGLang head exits with `Unrecognized configuration class` during
  drafter weight-loading. **Exception:** the `0.5.14-gemmadiffusion-sm121`
  image pins `5.11.0` instead — `diffusion_gemma` is an unregistered
  `model_type` before then (AutoConfig `KeyError`), and 5.11.0 is the
  version DiffusionGemma's upstream PR #28054 pins.
- **tokenizers** `0.23.3` on `1.0.1-sm121` and `1.0.0-sm121` (upstream pins `0.23.2`,
  which caps huggingface-hub below 2.0; the images ship hub 2.x), `0.23.2` on
  `0.5.23-sm121`, `0.22.2` on `0.5.19-sm121` through `0.5.21-sm121`. Applied as an
  explicit pin at the end of the builder stage, because the dependency completion step
  compares presence and not version.
- **Gemma-4 MTP (Frozen-KV) speculative-decoding patch** — the
  `0.5.11-gemma4-sm121` tag carries a cherry-pick of upstream
  [PR #24436](https://github.com/sgl-project/sglang/pull/24436)
  ("Gemma 4 — Adding MTP support", merged 2026-05-07, after the v0.5.11
  release tag). **Native in v0.5.12+** — the `0.5.12*` tags ship it from
  upstream and the cherry-pick is no longer applied. Adds the dedicated `Gemma4AssistantForCausalLM` model and a
  new `FROZEN_KV_MTP` speculative algorithm (recurrent hidden-state draft
  loop with frozen target KV cache). At runtime SGLang auto-promotes
  `--speculative-algorithm NEXTN → FROZEN_KV_MTP` once the drafter is
  detected. Without this patch the stock NEXTN/EAGLE worker crashes with
  `ValueError: No module or parameter named 'model.language_model' in
  TransformersMultiModalForCausalLM` during drafter weight-load.
  Verified working on the 4-node DGX Spark cluster — see the 31B-it
  TESTLOG, [Test 07 (`num_steps=2`, `num_draft_tokens=3`)](https://github.com/vroomfondel/dgxarley/blob/main/TESTLOGS/sglang_nn4_tp4_ep1/gemma-4-31b-it/TESTLOG_nv580.142_sglang-0.5.11_gemma-4-31b-it_4n.md#mtp-sweep-tests-711--partial-15-cases-done):
  **+98 % at n=1** (10.49 → 20.83 tok/s), **+76 % at n=4** (44.06 → 77.67
  tok/s), drafter acceptance rate median ~0.68, 5/5 requests stopped on
  natural EOS. The 26B-A4B MoE sibling's MTP sweep is still in progress
  ([TESTLOG](https://github.com/vroomfondel/dgxarley/blob/main/TESTLOGS/sglang_nn4_tp4_ep1/gemma-4-26b-a4b-it/TESTLOG_nv580.142_sglang-0.5.11_gemma-4-26b-a4b-it_4n.md)).
- **Experimental one-off tags**: `0.5.13-dev-nemotronh-mtp-sm121` (NemotronH MTP with
  radix cache, [PR #27998](https://github.com/sgl-project/sglang/pull/27998)) and
  `0.5.14-gemmadiffusion-sm121` (SGLang `main @ 3a1417a` plus DiffusionGemma,
  [PR #28054](https://github.com/sgl-project/sglang/pull/28054)). First-contact /
  unvalidated, details in the [file history](https://github.com/vroomfondel/dgxarley/commits/main/DOCKERHUB_OVERVIEW_dgx-spark-sglang.md).
- **Qwen4-Exp / Qwen3.8-Flash-Next**: native from `0.5.20-sm121` on
  ([#37500](https://github.com/sgl-project/sglang/pull/37500)), source patch
  ([PR #36497](https://github.com/sgl-project/sglang/pull/36497)) on `0.5.18-sm121`,
  absent from `0.5.19-sm121`, which refuses the model at load. The GB10 QSA decode
  fixes are **runtime** patches in the Ansible role, see below.
- **Nemotron-3.5-Lightning speculative decoding (`0.5.18-sm121`)**: upstream
  [PR #36186](https://github.com/sgl-project/sglang/pull/36186) (merged
  2026-08-25, three days after the v0.5.18 tag) backported together with its
  two DFlash2 prerequisites,
  [#35371](https://github.com/sgl-project/sglang/pull/35371) and
  [#35496](https://github.com/sgl-project/sglang/pull/35496). Enables all three
  published drafters for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`
  (in-checkpoint MTP plus the external `-DFlash` / `-DSpark` drafts, the latter
  being NVIDIA's own DGX Spark recommendation). Stock v0.5.18 aborts DSPARK /
  DFLASH at backend setup with *"implements neither
  set_dspark_layers_to_capture nor set_dflash_layers_to_capture"*. Serving the
  target **unspeculated** does not need this patch. That expiry has **arrived**:
  v0.5.19 contains the merged commit, so `0.5.19-sm121` serves all three
  drafters natively and applies no backport.
- **Base image**: `1.0.1-sm121` is built on
  [`xomoxcc/dgx-spark-pytorch-dev:2.15.0-v1-cu134`](https://hub.docker.com/r/xomoxcc/dgx-spark-pytorch-dev)
  (**PyTorch 2.15.0, CUDA 13.4.1**, triton 3.9.0). It needs a host driver that can run
  CUDA 13.4 containers (R580 or newer by CUDA minor-version compatibility; tested on
  620.73.04 only). NCCL is **2.32.7** built from source, as on `1.0.0-sm121`; the
  apt `libnccl2` 2.31.2 of the CUDA 13.4.1 image is removed.
  `1.0.0-sm121` uses `2.14.1-v4-cu132` (PyTorch 2.14.1, CUDA 13.2.1). NCCL 2.31/2.32 fix
  an aarch64 NET/Socket task-slot race, a missing load ordering on the NET/IB CTS FIFO,
  a NET/IB hang at request-counter wrap and refresh RoCE GIDs after a GID change.
  Earlier tags: NCCL 2.30.7; PyTorch 2.14.1 on `0.5.23-sm121`, PyTorch 2.13 on
  `0.5.19-sm121` through `0.5.21-sm121` (CUDA 13.1 / PyTorch 2.10 fallback is ~45 %
  slower end-to-end). `0.5.23-sm121` introduced the **slim** base
  [`xomoxcc/dgx-spark-pytorch-dev:2.14.1-v2-cu132`](https://hub.docker.com/r/xomoxcc/dgx-spark-pytorch-dev)
  and removes the flashinfer trtllm-gen cubins (fmha / batched_gemm, ~7 GB, built
  for sm100/sm103/sm107 only and unloadable on sm121) in the builder stage. The
  image is 13.5 GB uncompressed in 9 layers; the previous build of the same tag
  on the fat base was 38.2 GB in 37 layers. **Known
  issue:** the NCCL 2.30.x NVLS path has a regression that can silently hang
  high-expert-count MoE weight loads (≥256 experts) on GB10/RoCE
  ([NVIDIA/nccl#2167](https://github.com/NVIDIA/nccl/issues/2167)) — set
  `NCCL_NVLS_ENABLE=0` when running these (free on non-NVLink hardware; the
  Ansible role does this for you). The issue is still open; that 2.32.7 fixes it
  is not verified, so keep the setting on `1.0.0-sm121` and `1.0.1-sm121` too
- **SGLang v1.0.x notes** (`1.0.0-sm121` and later): settings SGLang cannot honor now fail at
  startup instead of being adjusted with a warning, and the flags deprecated in 0.5.x
  are removed (e.g. `--disable-cuda-graph`, tool parser `qwen25` -> `qwen`); the
  dgxarley launch scripts and profiles are adapted. Admin routes need
  `--admin-api-key`. The images report `sglang 1.0.0` / `1.0.1` (v1.0 derives the version from
  git via setuptools_scm, which a tarball build cannot see; pinned statically).
- **orjson replaced by meteorjson** (`1.0.0-sm121` builds from 2026-12-11 on): orjson
  up to 3.13.0 has five unpatched memory-safety flaws, among them code execution and
  key-substitution cache poisoning in `loads()`
  ([Trail of Bits](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/),
  CERT/CC VU#691395, CVE-2026-111182 / -111186 / -111189 / -120505 / -120506), and
  SGLang parses request bodies with it. The image installs Trail of Bits' drop-in fork
  [`meteorjson`](https://github.com/trailofbits/meteorjson) (orjson 3.13.0 API) plus
  `meteorjson-orjson`, whose `.pth` import hook makes every `import orjson` resolve to
  meteorjson, and uninstalls orjson. Check with
  `python3 -c "import orjson; print(orjson.__name__)"` (prints `meteorjson`). SGLang
  v1.0.1 requires meteorjson itself; on `1.0.0-sm121` `pip check` reports the missing
  `orjson`, which is expected. Earlier tags still ship
  the vulnerable orjson. Trail of Bits maintains meteorjson only until **2027-05-31**,
  so this is a stopgap.
- **SGLang v0.5.22 / v0.5.23 items relevant to GB10** (`0.5.23-sm121`):
  [#32779](https://github.com/sgl-project/sglang/pull/32779) SM120 Triton
  sparse-MLA prefill backend for DSA,
  [#32947](https://github.com/sgl-project/sglang/pull/32947) GLM5.2 DSA indexer
  fallback (opt-in env, no MTP), the DSA top-k overflow fixes
  [#37625](https://github.com/sgl-project/sglang/pull/37625) /
  [#37941](https://github.com/sgl-project/sglang/pull/37941), and the
  modelopt-nvfp4 gate/up global-scale order fixes
  [#45289](https://github.com/sgl-project/sglang/pull/45289) /
  [#44858](https://github.com/sgl-project/sglang/pull/44858) /
  [#45386](https://github.com/sgl-project/sglang/pull/45386)

## Runtime patches are part of the deal

The image is half the stack. A second set of patches is applied to the
installed `sglang` tree **at container start** by the Ansible role
([`roles/k8s_dgx/files/sglang_patches/`](https://github.com/vroomfondel/dgxarley/tree/main/roles/k8s_dgx/files/sglang_patches)),
because several GB10 fixes have to survive image bumps and because one
ConfigMap feeds instances pinned to *different* tags. Each patch gates itself,
never raises, and is idempotent; a drifted anchor logs `ANCHOR-DRIFT` and
degrades to unpatched SGLang rather than crash-looping the pod.

For `0.5.19-sm121` that set was replayed offline against the ref before the
build and five patches needed work, which is worth knowing if you run this tag
with your own patch set: v0.5.19 moved the arch predicates onto a
`srt/runtime_context` platform object (`is_sm100_supported()` →
`get_platform().is_sm100`), moved server-arg reads to the resolved exec context
(`server_args.<arg>` → `get_exec().<ns>.<arg>`), inlined the `*_CHOICES`
constants into their `Arg()` declarations, gave `DSATopKBackend` a `resolve()`
constructor, rebuilt the trtllm-MHA KV read around `use_fmha_v2`, moved the
fixed-q-len verify call into a helper, and split the one big
`arg_groups/overrides.py` into `arg_groups/model_overrides/<model>.py`. Two
older patches turned out to be absorbed upstream (the Qwen3.5 MTP KV-scale
mapper, and the HY3 NEXTN `final_layernorm` remap, that one already in v0.5.18)
and now self-gate off instead of reporting drift.

One deliberate refusal lives there too: v0.5.19's new **ragged verify layout**
calls the decode kernel without block scales or an XQA draft mask, and whether
that is correct with an NVFP4 KV cache is unverified. Since the failure mode of
guessing is silently corrupted output, that combination now raises an
actionable error instead.

## Tags

| Tag            | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
|----------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `1.0.1-sm121`  | SGLang v1.0.1 + SM121 patches; base `xomoxcc/dgx-spark-pytorch-dev:2.15.0-v1-cu134` (**PyTorch 2.15.0, CUDA 13.4.1**, NCCL 2.32.7 from source, torchvision 0.29.2 with CUDA ops + nvJPEG); flashinfer **0.7.7** + `flashinfer-jit-cache-sm121a` + nvidia-cutlass-dsl 4.8.0; triton 3.9.0; transformers 5.19.0; xgrammar 0.2.9; **Bienenelfe 1.1 port baked in**; image 14.2 GB uncompressed in 9 layers. GPU-validated on a single DGX Spark: Bienenelfe-1.1-NVFP4 (TP1) GSM8K 156/160, engine max 57 tok/s single stream, 326 tok/s at 8 concurrent; Bienenelfe-1.1 FP8 (TP2/EP2, both ranks on one GPU) GSM8K 158/160. **Not yet validated multi-node (TP4 / RoCE); other models only smoke-tested. (current)**                                                                                                                                                                                                                                                                                                                                                                  |
| `1.0.0-sm121`  | SGLang v1.0.0 + SM121 patches; base `xomoxcc/dgx-spark-pytorch-dev:2.14.1-v4-cu132` (PyTorch 2.14.1, CUDA 13.2.1, **NCCL 2.32.7** from source, torchvision with CUDA ops + nvJPEG; no apt `libnccl2`); flashinfer **0.7.4** + `flashinfer-jit-cache-sm121a` provider (no JIT compile at boot) + nvidia-cutlass-dsl 4.8.0; transformers 5.19.0; reports `sglang 1.0.0`; image 14.0 GB uncompressed in 9 layers. Patch-set acceptance gate clean. GPU-validated on the previous build (v3 base), single DGX Spark (TP1): Qwen4-35B-A3B-NVFP4 GSM8K 98.4 % (MTP) / 98.6 % (no MTP), engine max 723 tok/s at 32 concurrent with MTP (accept len ~3.4). The first 1.0.0 build (v2 base, NCCL 2.30.7) also ran Qwen3.8-27B-NVFP4 + DSpark (GSM8K 97.5 %, engine max +9 % at 32 concurrent vs `0.5.21-sm121`) and Gemma-4-26B-A4B-NVFP4 + MTP (GSM8K 96.8 % thinking off / 98.0 % on). Validated on 4 nodes (TP4/EP4 over RoCE): Qwen4-35B-A3B-NVFP4 GSM8K 252/256, engine max 1286 tok/s at 32 concurrent; Qwen3.8-Flash-Next-NVFP4 252/256; MiMo-V2.6-Flash-RL-NVFP4 250/256 (previous) |
| `0.5.23-sm121` | SGLang v0.5.23 (covers v0.5.22 too) + SM121 patches; **new slim PyTorch 2.14.1 base** (`xomoxcc/dgx-spark-pytorch-dev:2.14.1-v2-cu132`); flashinfer **0.7.3** (deliberately past upstream's 0.7.2 pin) + nvidia-cutlass-dsl 4.8.0; transformers 5.19.0 + tokenizers 0.23.2; flashinfer trtllm-gen cubins (sm100/sm103/sm107 only, ~7 GB, unloadable on sm121) removed in the builder stage, image 13.5 GB uncompressed in 9 layers (38.2 GB in 37 layers on the fat base). Patch-set acceptance gate clean; GPU smoke on a single DGX Spark only (Nemotron-3.5-Lightning-30B-A3B-NVFP4 + DSPARK draft, TP1, GSM8K 10/10, decode with CUDA graphs, no cubin download attempts). Not validated multi-node (TP4 / RoCE) or with GLM-DSA / Qwen3.8 profiles.                                                                                                                                                                                                                                                                                                                           |
| `0.5.21-sm121` | SGLang v0.5.21 + SM121 patches; quiet build side (only the cosmetic sgl-kernel patch suffix moves); xgrammar 0.2.7 + sentencepiece 0.2.1 pinned; speculative kernels moved from AOT to JIT upstream (#40033); PyTorch 2.13 base, flashinfer 0.6.18.post1 + cutlass-dsl 4.6.2                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `0.5.20-sm121` | SGLang v0.5.20 + SM121 patches; Qwen3.8-Flash-Next is **native** (#37500), no 20k-line source patch needed; SM121 QSA pieces upstreamed (our p65 self-gates off, p66 only widens the TP contract); PyTorch 2.13 base, flashinfer 0.6.18.post1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `0.5.19-sm121` | SGLang v0.5.19 + SM121 patches; PyTorch 2.13 base, flashinfer 0.6.18.post1; no Qwen4-Exp                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| older tags     | `0.5.18-sm121` and older, incl. `-gemma4`/`-gemmadiffusion`/`-dev` variants: still pullable, notes in the [file history](https://github.com/vroomfondel/dgxarley/commits/main/DOCKERHUB_OVERVIEW_dgx-spark-sglang.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |

All tags are **`linux/arm64` only** — these images are useless on x86_64 and on
non-GB10 NVIDIA hardware (the kernels are arch-pruned to `sm_121`).

## Build & deploy context

Everything that produces these images — Dockerfiles, sgl-kernel patches, recipe
files, the cross-arch podman build driver, and the Ansible roles that deploy
SGLang on a 4-node DGX Spark K3s cluster — lives in
[github.com/vroomfondel/dgxarley](https://github.com/vroomfondel/dgxarley).

Relevant entry points:

- [`scripts/build_sm121_image.sh`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/build_sm121_image.sh)
  — remote-podman build driver (x86 control host → arm64 build runner)
- [`scripts/container-build/Dockerfile.sglang-nightly`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/container-build/Dockerfile.sglang-nightly)
  — the Dockerfile itself (derived from `scitrera/cuda-containers`, maintained
  here); optional steps are build ARGs set from the recipe
- [`scripts/patches/sglang-1.0.1-sm121.recipe`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/patches/sglang-1.0.1-sm121.recipe)
  — recipe pinned by the build (SGLang + flashinfer + cutlass-dsl + transformers
  pins, plus the per-release patch gates). One recipe per tag, they are kept
  rather than edited in place
- [`scripts/patches/sgl-kernel-sm121.patch`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/patches/sgl-kernel-sm121.patch)
  — the core CUTLASS NVFP4 SM121 fix, applied up to `0.5.15.post1-sm121` and
  gated off since (`APPLY_SGL_KERNEL_SM121=0`)
- [`scripts/verify_sglang_image.sh`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/verify_sglang_image.sh)
  — patch-set acceptance gate; the build driver runs it against the built image
  automatically (opt out with `--no-verify`), and no tag is pushed without it
- [`scripts/patches/sglang-dsv4-nvfp4-pr25820.patch`](https://github.com/vroomfondel/dgxarley/blob/main/scripts/patches/sglang-dsv4-nvfp4-pr25820.patch)
  — DeepSeek-V4 NVFP4 MoE support (upstream PR #25820, rebased onto v0.5.13)
- `CUTLASS_NVFP4_SM121_PRD.md` — NVFP4 root cause + fix rationale (in repo)
- `UPSTREAM_DSV4_BUGS.md` — DeepSeek-V4-Flash sm_121 boot chain, wall by wall (in repo)
- [`roles/k8s_dgx/`](https://github.com/vroomfondel/dgxarley/tree/main/roles/k8s_dgx)
  — Ansible role that deploys SGLang head + workers (Multus + RoCE-over-SR-IOV
  NCCL, HAProxy sidecar for the head's EADDRINUSE workaround, model profiles)

## Status / support

These images are built and exercised on a private 4-node DGX Spark cluster
(`spark1`–`spark4`). They are published in case someone else has the same
hardware and runs into the same SM121 crashes — there is no commercial support
and tags may be retagged or removed without notice. Open an issue on the
GitHub repo if something is broken.
