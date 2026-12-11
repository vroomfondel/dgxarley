#!/usr/bin/env bash
#
# build_sm121_image.sh — Build xomoxcc/dgx-spark-sglang:*-sm121 images.
#
# Produces a custom SGLang image where cutlass_moe_fp4 (the triton/cutlass
# MoE runner codepath for NVFP4) is patched to fit SM121's 101 KB shared
# memory budget. The upstream scitrera/dgx-spark-sglang:0.5.10 image crashes
# any NVFP4 MoE config that uses moe_runner_backend=triton/cutlass with a
# device-side assert at nvfp4_blockwise_moe.cuh:78. This image fixes that
# by patching run_fp4_blockwise_scaled_group_mm_sm120() to use StageCount<1>
# + KernelPtrArrayTmaWarpSpecialized (non-pingpong).
#
# Full root cause + fix rationale: CUTLASS_NVFP4_SM121_PRD.md
# Reference implementation: TensorRT-LLM PR #12141
# CUTLASS root cause: NVIDIA/cutlass#3144
#
# Workflow (all steps run on the x86 control host)
# -------------------------------------------------
# 1. Preflight: verify patch files + podman + git + patch are available.
# 2. Ensure a registered podman connection to the arm64 build host (spark5)
#    that uses a dedicated unencrypted SSH key (Podman's Go SSH client cannot
#    use ssh-agent or encrypted keys). Create it on demand if missing.
# 3. Clone or update scitrera/cuda-containers locally on x86. Switch to a
#    local 'sm121' branch, hard-reset to origin/main (idempotent), drop in
#    the sgl-kernel patch + Dockerfile patch + recipe file.
# 4. Invoke `podman --connection <name> build` — the build context is
#    streamed from x86 to spark5 over the podman socket, the actual build
#    runs natively on arm64 (no QEMU), and the resulting image is stored
#    in spark5's local podman image store. The x86 host never writes
#    credentials to spark5.
# 5. Streamed `podman image save | load` to pull the built image from spark5 back to x86.
# 6. `podman push` from x86 using the x86 host's pre-existing registry
#    credentials. spark5 never has Docker Hub credentials.
#
# Prerequisites on the x86 control host
# --------------------------------------
# - podman (`apt install podman`)
# - An unencrypted SSH key for podman: generate with
#     ssh-keygen -t ed25519 -f ~/.ssh/id_podman -N ""
#     ssh-copy-id -i ~/.ssh/id_podman root@spark5
#   The key MUST be unencrypted — podman's Go SSH client does not support
#   ssh-agent or encrypted keys. Override via BUILD_SM121_SSH_IDENTITY.
# - `podman login docker.io -u xomoxcc` already done on the x86 host.
# - ~10 GB free disk for the image after the local copy.
# - git, patch (cuda-containers clone + patch apply happens on x86).
#
# Prerequisites on spark5 (the build host)
# ----------------------------------------
# - podman (`apt install podman`)
# - podman.socket enabled as root:
#     systemctl enable --now podman.socket
#   This exposes /run/podman/podman.sock which the x86 client connects to.
# - ~50 GB free disk (sgl-kernel layers + final image in local image store).
# - NO credentials, NO clone, NO patches, NO local scripts. spark5 is a
#   dumb remote build runner.
#

set -euo pipefail

# ============================================================================
# Configuration
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCHES_DIR="${SCRIPT_DIR}/patches"

CUDA_CONTAINERS_REPO="https://github.com/scitrera/cuda-containers.git"
# The clone lives on the x86 control host. Overridable via env.
CUDA_CONTAINERS_DIR="${BUILD_SM121_CC_DIR:-${HOME}/pythondev_workspace/cuda-containers}"

# Local-only scratch branch in the cuda-containers clone; never exists
# upstream and is never pushed. Created from origin/main on first run,
# hard-reset to origin/main on every subsequent run (see prepare_cuda_containers)
# so that re-applying the patch stack is idempotent and drift in the working
# tree from previous runs is discarded.
BRANCH_NAME="sm121"
# Recipe variants live in scripts/patches/. They differ only in (a) which
# SGLang source ref they pin and (b) whether the two unmerged Gemma-4-NVFP4
# source patches (PRs #22929/#22928) are also applied — the underlying
# build steps and SM121 sgl-kernel patches are identical.
#
# Current line (v1.0.0 - SELECTED 2026-12-07, NOT YET BUILT):
#   sglang-1.0.0-sm121.recipe          - SGLang v1.0.0 (released 2026-12-04).
#                                        Same torch 2.14.1 as v0.5.23; base
#                                        2.14.1-v4-cu132 (v2 + NCCL 2.32.7 +
#                                        CUDA/nvJPEG torchvision).
#                                        Pins: flashinfer 0.7.3 -> 0.7.4 (the
#                                        upstream pin), cutlass-dsl 4.8.0,
#                                        transformers 5.19.0, tokenizers 0.23.3.
#                                        SGL_KERNEL_PATCH_VARIANT "-v1.0.0":
#                                        FA3 and FlashMLA left the sgl-kernel
#                                        CMakeLists (own wheels sgl-fa3 /
#                                        sgl-flash-mla), so -disable-fa3 and
#                                        -skip-flashmla are marker-only no-ops,
#                                        -skip-sm90-target was regenerated,
#                                        -arch-prune only shifts hunks.
#                                        Source patches dsv4-mtp-marlin and
#                                        tilelang apply unchanged.
#                                        Tag: xomoxcc/dgx-spark-sglang:1.0.0-sm121
#
# Previous line (v0.5.23 - SELECTED 2026-11-10):
#   sglang-0.5.23-sm121.recipe         - SGLang v0.5.23 (released 2026-11-02;
#                                        spans v0.5.22 too, no 0.5.22 recipe).
#                                        First NEW BASE since 0.5.18: v0.5.23
#                                        hard-pins torch 2.14.1, so BASE_IMAGE
#                                        and BASE_XOMOXCC_IMAGE move to
#                                        2.14.1-v2-cu132 (slim, squashed), built from
#                                        pytorch-2.14.1-dev-v2.recipe via
#                                        build_pytorch_base_image.sh FIRST.
#                                        Pins: flashinfer 0.6.18.post1 -> 0.7.3
#                                        (deliberately past upstream's 0.7.2)
#                                        paired with cutlass-dsl 4.6.2 -> 4.8.0
#                                        (0.7.3 requires >=4.8.0), transformers
#                                        5.12.1 -> 5.19.0, tokenizers 0.22.2 ->
#                                        0.23.2, HF_HUB_MIN_VERSION -> 1.31.0.
#                                        SGL_KERNEL_PATCH_VARIANT "-v0.5.23",
#                                        COSMETIC again (hunks shift +1; the
#                                        -v0.5.21 set still applies at offset 1).
#                                        Source patches dsv4-mtp-marlin and
#                                        tilelang still apply and stay on; all
#                                        other APPLY_* stay off. Runtime patch
#                                        replay (spark5 /root/patchreplay-0523)
#                                        clean after re-anchoring p20 / p29 /
#                                        p30 / p34 / p37 / p69.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.23-sm121
#
# Previous line (v0.5.21 - SELECTED 2026-10-03, BUILT + PUSHED 2026-10-03):
#   sglang-0.5.21-sm121.recipe         - SGLang v0.5.21 (released 2026-10-02).
#                                        Build side is quiet once more: the
#                                        sgl-kernel tree stays at
#                                        python/sglang/kernels/aot (package
#                                        0.4.7), torch stays 2.13.0 (BASE_IMAGE
#                                        unchanged, no new base build), and
#                                        flashinfer 0.6.18.post1 / transformers
#                                        5.12.1 / kernels 0.14.1 / cutlass-dsl
#                                        4.6.2 / tokenizers 0.22.2 are ALL
#                                        unchanged. What moves:
#                                        (a) SGL_KERNEL_PATCH_VARIANT
#                                        "-v0.5.20" -> "-v0.5.21", COSMETIC:
#                                        the four patch bodies are byte-
#                                        identical, only hunk line numbers move
#                                        (-4) because #40033 moved the
#                                        speculative kernels to JIT and removed
#                                        four csrc/speculative/*.cu SOURCES
#                                        entries. The -v0.5.20 set still applies
#                                        silently at offset -4, so the suffix is
#                                        discipline, not a tripwire.
#                                        (b) upstream pyproject pins xgrammar
#                                        ==0.2.7 and sentencepiece==0.2.1, but
#                                        scitrera's Dockerfile installs xgrammar
#                                        unpinned and missing_deps.py only
#                                        checks presence; new recipe knobs
#                                        XGRAMMAR_VERSION / SENTENCEPIECE_VERSION
#                                        + dockerfile-xgrammar-sentencepiece-
#                                        pin.patch enforce them (OPEN RISK H).
#                                        All APPLY_* flags keep their v0.5.20
#                                        values, re-verified against raw
#                                        v0.5.21. The runtime patch replay and
#                                        the release-notes review are tracked as
#                                        TODO markers in the recipe header.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.21-sm121
#
# Previous line (v0.5.20 - SELECTED 2026-09-22, BUILT + PUSHED 2026-09-22):
#   sglang-0.5.20-sm121.recipe         - SGLang v0.5.20 (released 2026-09-18,
#                                        713 PRs). Build side is again quiet:
#                                        sgl-kernel tree stays at
#                                        python/sglang/kernels/aot (package
#                                        0.4.6.post1 -> 0.4.7, path unchanged),
#                                        torch stays 2.13.0 (BASE_IMAGE
#                                        unchanged, no new base build), and
#                                        flashinfer 0.6.18.post1 / transformers
#                                        5.12.1 / kernels 0.14.1 / cutlass-dsl
#                                        4.6.2 / tokenizers 0.22.2 are ALL
#                                        unchanged. What moves:
#                                        (a) SGL_KERNEL_PATCH_VARIANT
#                                        "-v0.5.19" -> "-v0.5.20", COSMETIC:
#                                        the four patch bodies are byte-
#                                        identical, only hunk line numbers move
#                                        because #32114 deleted ten SOURCES
#                                        entries (cutlass_mla,
#                                        vertical_slash_index, awq, gptq, the
#                                        five sparse-FA sources). NOTE the
#                                        -v0.5.19 set does NOT fail loudly on
#                                        this ref, unlike every previous suffix
#                                        bump: forgetting the suffix builds a
#                                        correct tree instead of aborting.
#                                        (b) APPLY_QWEN4EXP_PR36497 stays 0, but
#                                        for the opposite reason: #37500 MERGED
#                                        qwen4_exp, so
#                                        RadixArk/Qwen3.8-Flash-Next-NVFP4 comes
#                                        back WITHOUT the 20k-line source patch.
#                                        The v0.5.19 capability loss is repaired.
#                                        THE THING TO CHECK BEFORE BUILDING is
#                                        the runtime side, not the build side:
#                                        this ref ships the SM121 QSA work p65
#                                        and p66 backport by hand (native
#                                        is_sm121() routing to
#                                        qwen38_qsa_sm121_varlen, a native
#                                        kernels/kda_kernels/qwen38_qsa_sm121/
#                                        package with a NEWER kernel.py, and a
#                                        trtllm decode gate that already
#                                        excludes SM121), while upstream still
#                                        accepts only TP1/TP2 shapes and raises
#                                        on TP4 - which is how this cluster runs
#                                        that model. Plus #38375/#38753/#38958
#                                        retired get_global_server_args() and
#                                        turned the config tier into
#                                        msgspec.Struct. The runtime patch set
#                                        was replayed + re-anchored on spark5
#                                        2026-09-22: 11 edits over 7 patches
#                                        (p30/p32/p34/p42/p43/p59/p65/p66), all
#                                        additive, so older pinned images are
#                                        unaffected. p65 retires here and p66
#                                        stopped overwriting upstream's shipped
#                                        SM121 QSA kernel. Replay is 0 drift on
#                                        v0.5.20 AND on the v0.5.19 control, in
#                                        four gate scenarios, idempotent on
#                                        both. See OPEN RISK A in the recipe.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.20-sm121
#
# Previous line (v0.5.19 - SELECTED 2026-09-10, NOT YET BUILT):
#   sglang-0.5.19-sm121.recipe         - SGLang v0.5.19 (released 2026-09-03,
#                                        786 PRs). The quietest bump of the line
#                                        on the build side: the sgl-kernel tree
#                                        stays at python/sglang/kernels/aot
#                                        (package still 0.4.6.post1), torch
#                                        stays 2.13.0 (BASE_IMAGE unchanged, no
#                                        new base build), transformers 5.12.1 /
#                                        kernels 0.14.1 / cutlass-dsl 4.6.2 all
#                                        unchanged. What moves:
#                                        (a) SGL_KERNEL_PATCH_VARIANT
#                                        "-v0.5.18" -> "-v0.5.19". Upstream made
#                                        the C++ standard a cached CMake
#                                        variable, so every literal
#                                        "-std=c++17" became
#                                        "-std=c++${SGL_KERNEL_CXX_STANDARD}",
#                                        which is the trailing context of
#                                        arch-prune hunk 1. Four regenerated,
#                                        zero-fuzz CMakeLists patches; only
#                                        arch-prune changed content, and each
#                                        suffix set now fails loudly on the
#                                        other ref.
#                                        (b) flashinfer 0.6.17 -> 0.6.18.post1,
#                                        MANDATORY this time: v0.5.19 lists
#                                        0.6.18 as REQUIRED (#36954 / #33237 /
#                                        #35120 dropped the pre-0.6.18
#                                        fallbacks), so flashinfer is no longer
#                                        an independent rollback knob.
#                                        (c) APPLY_NEMOTRON35_SPEC_PR36186 -> 0:
#                                        its documented expiry arrived, v0.5.19
#                                        CONTAINS 41e7612dee, so the Nemotron
#                                        3.5 MTP / DFlash / DSpark drafts are
#                                        NATIVE here.
#                                        (d) APPLY_QWEN4EXP_PR36497 -> 0: PR
#                                        #36497 is still unmerged, but the
#                                        v0.5.18-based branch diff no longer
#                                        applies (15 files with rejects), so
#                                        this image does NOT serve
#                                        RadixArk/Qwen3.8-Flash-Next-NVFP4. That
#                                        profile pins the 0.5.18 tag, which is
#                                        why nothing regresses by promoting
#                                        this one.
#                                        The RUNTIME patch set was replayed
#                                        offline on spark5 2026-09-11 and then
#                                        RE-ANCHORED: p30 / p34 / p37 / p59 got
#                                        new replace_any spellings (v0.5.19 moved
#                                        arch predicates to runtime_context
#                                        get_platform() and server-arg reads to
#                                        get_exec().<ns>, and split overrides.py
#                                        into model_overrides/<model>.py), while
#                                        p44 and the pre-existing p41 got a
#                                        self-gate because upstream absorbed
#                                        them. Replay is now 0 ANCHOR-DRIFT on
#                                        v0.5.19 AND on the v0.5.18 control, so
#                                        pinned older images are unaffected.
#                                        Details per patch in OPEN RISK A of the
#                                        recipe. What is still unproven is what
#                                        only the in-driver acceptance gate can
#                                        prove on a built image.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.19-sm121
#
# Previous line (v0.5.18 - BUILT + PUSHED 2026-08-28, acceptance gate PASSED;
#                          rollback target, and the ONLY image carrying the
#                          qwen4exp backport):
#   sglang-0.5.18-sm121.recipe         - SGLang v0.5.18 (released 2026-08-22,
#                                        710 PRs). Nothing relocated this time
#                                        (the sgl-kernel tree stays at
#                                        python/sglang/kernels/aot, so
#                                        SGL_KERNEL_DIR is unchanged), but the
#                                        Blackwell gencode block in that
#                                        CMakeLists was reshaped: sm_103a is
#                                        gone, replaced by sm_100f on CUDA 12.9+
#                                        with sm_100a below. That breaks
#                                        arch-prune hunk 2, hence the new
#                                        SGL_KERNEL_PATCH_VARIANT="-v0.5.18"
#                                        (four regenerated, zero-fuzz CMakeLists
#                                        patches; only arch-prune changed
#                                        content).
#                                        SECOND driver: cutlass-dsl 4.6.1 ->
#                                        4.6.2, upstream's new pin, credited
#                                        with fixing an FA4 startup regression
#                                        on Blackwell. flashinfer STAYS at
#                                        0.6.17 (still the newest stable, and
#                                        now exactly upstream's own pin);
#                                        transformers 5.12.1 / kernels 0.14.1
#                                        unchanged.
#                                        Upstream's torch pin jumps 2.11 -> 2.13.
#                                        Followed 2026-08-28 with our own
#                                        2.13.0-v1-cu132 base recipe (scitrera
#                                        published nothing past 2.12.0-v1-cu132);
#                                        that base was built and pushed
#                                        2026-08-28, ahead of this image.
#                                        marlin + tilelang-v0.5.16 patches and
#                                        the whole Dockerfile chain re-verified
#                                        against v0.5.18 (2026-08-28).
#                                        RUNTIME patches re-anchored for this
#                                        ref (p37 kernel-call kwarg, p43 MTP
#                                        quant helper, p57 gguf sidecar); offline
#                                        replay over all 44 patches x 3 gate
#                                        scenarios is 0 drift on v0.5.18 AND
#                                        v0.5.17. p30/p34/p35 needed nothing.
#                                        Acceptance gate PASSED on the built
#                                        image (it runs inside this driver
#                                        before the push, and is the only thing
#                                        that proves the generated modules
#                                        IMPORT). default_sglang_image was moved
#                                        to this tag 2026-08-28. What is still
#                                        OPEN is the GPU/serving validation on
#                                        the cluster.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.18-sm121
#
# Older line (v0.5.17 - it was default_sglang_image until 0.5.18-sm121 replaced
#                       it on 2026-08-28):
#   sglang-0.5.17-sm121.recipe         - SGLang v0.5.17 (released 2026-08-08,
#                                        582 PRs). THE structural change: RFC
#                                        #29630 finished and MOVED the whole
#                                        sgl-kernel/ tree to python/sglang/
#                                        kernels/aot/ (same "sglang-kernel"
#                                        package, same CMakeLists). First recipe
#                                        to set SGL_KERNEL_DIR (Dockerfile side:
#                                        version sed, patch verification, wheel
#                                        build cd) and SGL_KERNEL_PATCH_VARIANT=
#                                        "-v0.5.17" (four repathed, zero-fuzz
#                                        CMakeLists patches). Without both the
#                                        build dies at `cd sgl-kernel`.
#                                        SECOND driver: flashinfer 0.6.16 ->
#                                        0.6.16.post3, later bumped to 0.6.17.
#                                        The image that default_sglang_image
#                                        points at was gate-cleared on
#                                        0.6.16.post3; the recipe on disk now
#                                        says 0.6.17, so a REBUILD of that tag
#                                        would not be the running artefact.
#                                        Deps otherwise identical to v0.5.16
#                                        (transformers 5.12.1 / kernels 0.14.1 /
#                                        cutlass-dsl 4.6.1 / torch 2.11 upstream
#                                        -> no base-image rebuild). marlin +
#                                        tilelang-v0.5.16 patches re-verified
#                                        against v0.5.17 (2026-08-09).
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.17-sm121
#
# Previous line (v0.5.16):
#   sglang-0.5.16-sm121.recipe         — SGLang v0.5.16 (released 2026-07-25).
#                                        Renamed 2026-08-02 from
#                                        sglang-0.5.16-dev-sm121; the `-dev` tag
#                                        on Docker Hub stays frozen as the
#                                        flashinfer-0.6.16rc3 artefact that
#                                        p36/p37 + the qwen3.6 profile cite.
#                                        Rationale in the recipe header.
#                                        FIRST ref where the CORE sm121 patch is
#                                        OFF: PR #30448 deleted its target
#                                        (jit_kernel/csrc/moe/nvfp4_blockwise_moe
#                                        .cuh) plus cutlass_moe_fp4(), and NVFP4
#                                        MoE now dispatches to FlashInfer-CUTLASS
#                                        on SM120/121 (APPLY_SGL_KERNEL_SM121=0).
#                                        Also picks the "-v0.5.16" tilelang-compat
#                                        variant (RFC #29630 moved the file and
#                                        upstream absorbed one of its two hunks).
#                                        SECOND driver: flashinfer 0.6.15.post1 →
#                                        0.6.16 (final since 2026-07-31; pin moved
#                                        off 0.6.16rc3 on 2026-08-02), for
#                                        #3897 (NVFP4 ATTENTION now enabled on
#                                        SM121/GB10, 2.3-2.4x vs FA2-BF16 @ head_dim
#                                        128) + #3838 (SM120 NVFP4 qk_correction/lse
#                                        correctness) + #3960 (GDN CuteDSL as
#                                        sm_121a on DGX Spark) + #3922 (cutlass-dsl
#                                        4.6 API migration, so our 4.6.1 pin is now
#                                        explicitly supported). cutlass-dsl 4.6.1 /
#                                        transformers 5.12.1 / kernels 0.14.1
#                                        unchanged. All other build patches dry-run
#                                        clean vs v0.5.16 (2026-07-28). Read the
#                                        recipe's OPEN RISKS block before serving:
#                                        moe_runner_backend cutlass/triton is gone,
#                                        runtime patches p30/p35 lost their paths,
#                                        two server-arg flags were renamed, and
#                                        flashinfer 0.6.16 needs cudnn-frontend
#                                        >=1.25 (moot: not installed in the image).
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.16-sm121
#
# Current set (v0.5.15 line — DEFAULT):
#   sglang-0.5.15-sm121.recipe         — THE production image. SGLang v0.5.15 +
#                                        SM121 sgl-kernel patches (mainahead) +
#                                        flashinfer 0.6.14 + cutlass-dsl 4.6.0 +
#                                        transformers 5.12.1 + kernels 0.14.1. BOTH
#                                        DSV4 NVFP4 MoE (PR #25820) AND Qwen3.6
#                                        mixed NVFP4 (PR #27906) are NATIVE now
#                                        → both patches OFF (APPLY_DSV4_NVFP4_PR25820
#                                        =0, APPLY_QWEN36_MIXED_NVFP4_PR27906=0). The
#                                        GB10-only DSV4 EAGLE-MTP marlin + TileLang
#                                        0.1.8 remainder stays ON (APPLY_DSV4_MTP_
#                                        MARLIN_TILELANG=1; nextn draft MoE still has
#                                        no marlin branch upstream). All patches
#                                        verified clean vs v0.5.15 (non-GPU container,
#                                        2026-07-12). Serves nvidia/DeepSeek-V4-Flash/
#                                        Pro-NVFP4 + nvidia/Qwen3.6-35B-A3B-NVFP4.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.15-sm121
#   sglang-0.5.14-sm121.recipe         — prior production image (rollback). SGLang
#                                        v0.5.14; Qwen3.6 NVFP4 was still PATCHED
#                                        (PR #27906, then OPEN). Tag: …:0.5.14-sm121
#   sglang-0.5.14-gemma4-diffusion-sm121.recipe — THE unified Gemma-4 image, now
#                                        pinned to the v0.5.14 TAG (was main-ahead
#                                        3a1417a): FROZEN_KV_MTP #28081 native +
#                                        DiffusionGemma #28054 (still OPEN, patched)
#                                        + gemma4-NVFP4 patch. Serves ALL five
#                                        Gemma-4 profiles (BF16 MTP, NVFP4, diffusion).
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.14-gemmadiffusion-sm121
#   sglang-0.5.14-gemma4-sm121.recipe  — gemma4-NVFP4 standalone. DO NOT BUILD
#                                        PROACTIVELY (superseded by the unified
#                                        image; NVFP4 Gemma-4 PRs blocked upstream).
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.14-gemma4-sm121
#
# Previous set (v0.5.13 line — kept for rollback):
#   sglang-0.5.13-sm121.recipe         — prior production image. SGLang v0.5.13 +
#                                        DSV4 NVFP4 (PR #25820, patched — unmerged
#                                        at the time) + Qwen3.6 #27906 + flashinfer
#                                        0.6.13 + kernels 0.12.3.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.13-sm121
#   sglang-0.5.13-gemma4-sm121.recipe  — v0.5.13 gemma4-NVFP4 standalone (same
#                                        upstream-blocked caveat).
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.13-gemma4-sm121
#   sglang-0.5.13-dev-nemotronh-mtp-sm121.recipe — v0.5.13 + PR #27998 (MTP +
#                                        radix cache) experiment. NOT bumped to
#                                        v0.5.14 (MTP enablement #24955 is native
#                                        in v0.5.14; test that first).
#                                        Tag: …:0.5.13-dev-nemotronh-mtp-sm121
#
# Previous set (v0.5.12 line):
#   sglang-0.5.12-sm121.recipe         — SGLang v0.5.12 + six SM121 sgl-kernel
#                                        patches + flashinfer 0.6.11.post1.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.12-sm121
#   sglang-0.5.12-gemma4-sm121.recipe  — same + Gemma-4 NVFP4 source patches.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.12-gemma4-sm121
#                                        DO NOT BUILD PROACTIVELY (blocked upstream).
#
# Previous set (v0.5.11 line — kept for rollback / A/B comparison, and as the
# only working build for Gemma-4 BF16 vs the still-blocked NVFP4 variant):
#   sglang-0.5.11-sm121.recipe         — SGLang v0.5.11 + same six SM121
#                                        sgl-kernel patches + flashinfer 0.6.11.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.11-sm121
#   sglang-0.5.11-gemma4-sm121.recipe  — same + Gemma-4 NVFP4 source patches.
#                                        Tag: xomoxcc/dgx-spark-sglang:0.5.11-gemma4-sm121
#                                        Production target for Gemma-4 NVFP4
#                                        models until upstream PRs land.
#
# Legacy set (0.5.10-dev1 line) REMOVED 2026-06-19 — both sglang-sm121-dev1.recipe
# and sglang-gemma4-sm121-dev1.recipe deleted (superseded by the 0.5.11+ native
# Gemma-4 path; flashinfer 0.6.8.post1 era). The 0.5.10-20260429-*-sm121-dev1
# images remain on Docker Hub for rollback; recover the recipes from git history.
#
# apply_patches() gates the Gemma-4 source patches and the gemma4 Dockerfile
# patch by `RECIPE_NAME == *gemma4*`. The Gemma-4 MTP cherry-pick (PR #24436)
# is additionally version-gated and SKIPPED on SGLang >= v0.5.12, where
# PR #24436 is merged into the release. The DSV4 NVFP4 patch (PR #25820) is
# gated by the recipe variable APPLY_DSV4_NVFP4_PR25820=1 instead of a name
# pattern — see apply_patches().
#
# RESOLVED (2026-06-29): the DSV4 NVFP4 gate is now OFF in the v0.5.14 base recipe
# — PR #25820 shipped in the v0.5.14 release (2026-06-26), so the new
# sglang-0.5.14-sm121.recipe sets APPLY_DSV4_NVFP4_PR25820=0 (re-applying a merged
# patch fails the in-container dry-run). The rebased sglang-dsv4-nvfp4-pr25820
# .patch stays on disk for the 0.5.13 recipe + git history. Ref: UPSTREAM_DSV4_BUGS.md.
#
# ACTIVE (2026-07-23): bumped to the v0.5.15.post1 TAG (released 2026-07-14).
# Delta vs 0.5.15: the DRIVER is flashinfer 0.6.14→0.6.15.post1 (native Gemma-4 +
# MiniMax-M3 NVFP4-MoE on SM12x via new gelu_tanh/swiglu_oai activations, SM120 CP
# GDN, TRTLLM-GEN DeepSeek-V4 hash_topk); cutlass-dsl 4.6.0→4.6.1 (in-order
# release-mate — MUST GPU-verify the rmsnorm smoke test before deploy). SGLang
# post1 is source-only (deps byte-identical to v0.5.15: transformers 5.12.1 /
# kernels 0.14.1 UNCHANGED); mostly GLM-5.2 fixes + #31001 flashinfer-trtllm-FP4-
# MoE-NaN-on-long-input. Both active source patches (DSV4-MTP-marlin, TileLang-018)
# re-VERIFIED clean against post1 via non-GPU dry-run 2026-07-23 (identical offsets
# -61/-16 → target files byte-identical v0.5.15); sgl-kernel + Dockerfile patch
# targets unchanged v0.5.15...post1. Ref: sglang-0.5.15.post1-sm121.recipe.
#RECIPE_NAME="sglang-0.5.15.post1-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.15.post1-sm121"

# v0.5.23 (2026-11-10): SGLang v0.5.23
# (released 2026-11-02), recipe covers the v0.5.22 delta as well.
#   * NEW BASE: torch 2.13.0 -> 2.14.1 (upstream hard pin). Build
#     xomoxcc/dgx-spark-pytorch-dev:2.14.1-v2-cu132 (slim) first with
#     build_pytorch_base_image.sh (pytorch-2.14.1-dev-v2.recipe); the base check
#     below aborts with that hint while it is missing.
#   * flashinfer 0.7.3 + cutlass-dsl 4.8.0 move TOGETHER (matched pair);
#     fallback pair 0.7.2 + 4.8.0 (OPEN RISK G). transformers 5.19.0, tokenizers
#     0.23.2, HF hub >= 1.31.0.
#   * SGL_KERNEL_PATCH_VARIANT="-v0.5.23": bodies identical, hunks +1.
#   * Runtime patches re-anchored for v0.5.23 (p20 self-gates off, upstream
#     fixed qzeros EP); only a built image proves p29 on cutlass-dsl 4.8.0.
# STILL OPEN before promoting: acceptance gate on the built image, GLM DSA
# prefill via #32779, p34 retirement check.
#RECIPE_NAME="sglang-0.5.23-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.23-sm121"

# v1.0.0 (2026-12-07): ACTIVE SELECTION, NOT YET BUILT. See the header entry above.
RECIPE_NAME="sglang-1.0.0-sm121"
IMAGE_TAG="xomoxcc/dgx-spark-sglang:1.0.0-sm121"

# BUILD_SM121_RECIPE=<name> builds another recipe from scripts/patches/ without editing this file; its IMAGE_TAG wins.
if [[ -n "${BUILD_SM121_RECIPE:-}" ]]; then
    RECIPE_NAME="${BUILD_SM121_RECIPE}"
    IMAGE_TAG="$(grep -E '^IMAGE_TAG=' "$(dirname "${BASH_SOURCE[0]}")/patches/${RECIPE_NAME}.recipe" | head -1 | cut -d= -f2- | tr -d '"')"
    [[ -n "${IMAGE_TAG}" ]] || { echo "ERROR: recipe ${RECIPE_NAME} has no IMAGE_TAG" >&2; exit 2; }
fi

# Rollback: v0.5.21 (selected 2026-10-03, built + pushed 2026-10-03 as
# xomoxcc/dgx-spark-sglang:0.5.21-sm121, default_sglang_image since). Sits on
# the 2.13.0 base: rebuild with `--base recipe`. SGLang v0.5.21
# (released 2026-10-02). Build-side nothing that feeds a knob moved except one
# cosmetic suffix: SGL_KERNEL_DIR, BASE_IMAGE (torch stays 2.13.0),
# FLASHINFER_VERSION (v0.5.21 still pins 0.6.18), transformers, kernels,
# cutlass-dsl 4.6.2 and tokenizers are all UNCHANGED.
#   * SGL_KERNEL_PATCH_VARIANT="-v0.5.21": the four CMakeLists patch BODIES are
#     byte-identical to the -v0.5.20 ones, re-anchored because #40033 removed
#     four csrc/speculative/*.cu SOURCES entries. Regenerated at zero fuzz /
#     zero offset; the -v0.5.20 set still applies at offset -4, so a forgotten
#     suffix builds a correct tree instead of aborting.
#   * Source patches re-verified against raw v0.5.21: dsv4-mtp-marlin applies
#     (offset 282) and is still needed, tilelang applies (offset 46); qwen4exp,
#     nemotron35, qwen36 and dsv4-nvfp4 stay gated off (native/merged).
#   * Dockerfile chain clean against scitrera origin/main (unchanged at 2a3b1b7).
#   * Upstream tightened xgrammar==0.2.7 / sentencepiece==0.2.1; enforced by
#     the new XGRAMMAR_VERSION / SENTENCEPIECE_VERSION knobs and
#     dockerfile-xgrammar-sentencepiece-pin.patch (OPEN RISK H). The speculative
#     kernels are now JIT-compiled at first use (OPEN RISK I).
#   * Runtime patch replay (spark5, original harness) is clean after
#     re-anchoring p10 / p37 / p67 (OPEN RISK A); release review in C / F.
# STILL OPEN before promoting: acceptance gate on the built image (p37 GSM8K
# A/B, MoE tok/s after #40105, boot log for Rust radix core + DeepGEMM probe).
#RECIPE_NAME="sglang-0.5.21-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.21-sm121"

# Rollback: v0.5.20 (selected 2026-09-22, built + pushed 2026-09-22 as
# xomoxcc/dgx-spark-sglang:0.5.20-sm121; no acceptance-gate run). SGLang v0.5.20
# (released 2026-09-18, 713 PRs). Build-side nothing that feeds a knob moved:
# SGL_KERNEL_DIR, BASE_IMAGE (torch stays 2.13.0), FLASHINFER_VERSION (v0.5.20
# still pins 0.6.18), transformers, kernels, cutlass-dsl 4.6.2 and tokenizers
# are all UNCHANGED. Only one knob moves, and it is cosmetic:
#   * SGL_KERNEL_PATCH_VARIANT="-v0.5.20": the four CMakeLists patch BODIES are
#     byte-identical to the -v0.5.19 ones, re-anchored because #32114 deleted
#     ten entries from the SOURCES list above two of the hunks. Regenerated at
#     zero fuzz / zero offset. READ THIS DIFFERENTLY from the last two bumps:
#     the -v0.5.19 set does NOT fail on v0.5.20 (it applies at offset -10), so
#     a forgotten suffix builds a correct tree instead of aborting loudly.
# The interesting part of this ref is upstream absorbing work we carry by hand:
#   * qwen4_exp is NATIVE (#37500), so RadixArk/Qwen3.8-Flash-Next-NVFP4 is
#     back WITHOUT the 20k-line source patch and APPLY_QWEN4EXP_PR36497 stays 0
#     for the opposite reason than on v0.5.19.
#   * the SM121 QSA routing, kernel package and trtllm veto that p65/p66
#     backport are all in the ref, but upstream's shape contract accepts only
#     TP1/TP2 and raises on TP4, which is how we run that model. Resolved
#     2026-09-22: p65 is self-gated off here and p66 no longer writes over the
#     shipped package (it did, silently downgrading upstream's kernel), it only
#     widens the contract to TP4.
#   * #38375 / #38753 / #38958 retired get_global_server_args() and turned the
#     config tier into msgspec.Struct, and #38006 moved SM120 FP8 per-channel
#     linear layers onto the per-tensor route.
# The RUNTIME patch set was replayed offline on spark5 2026-09-22 and then
# RE-ANCHORED: 11 edits over 7 patches (p30 / p32 / p34 / p42 / p43 / p59 / p65 /
# p66), all additive - new replace_any spellings, one alt_target reorder, two
# self-gates - so instances pinned to older images are unaffected. Replay is now
# 0 ANCHOR-DRIFT on v0.5.20 AND on the v0.5.19 control, in four gate scenarios,
# idempotent on both. Details per patch in OPEN RISK A of the recipe. What is
# still unproven is what only the in-driver acceptance gate can prove on a built
# image.
#RECIPE_NAME="sglang-0.5.20-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.20-sm121"

# Rollback: v0.5.19 (selected 2026-09-10, never built). SGLang v0.5.19
# (released 2026-09-03/05, 786 PRs). Build-side this is the quietest bump of the
# line: SGL_KERNEL_DIR, BASE_IMAGE (torch stays 2.13.0), transformers, kernels
# and cutlass-dsl 4.6.2 are all UNCHANGED. Two things do move:
#   * SGL_KERNEL_PATCH_VARIANT="-v0.5.19": upstream made the C++ standard a
#     cached CMake variable, so every literal "-std=c++17" became
#     "-std=c++${SGL_KERNEL_CXX_STANDARD}" and that line is the trailing context
#     of arch-prune hunk 1. All four CMakeLists patches regenerated at zero
#     fuzz / zero offset; the -v0.5.18 set fails loudly on this ref and vice
#     versa.
#   * flashinfer 0.6.17 -> 0.6.18.post1, and this one is MANDATORY: v0.5.19's
#     Breaking Changes list 0.6.18 as REQUIRED (#36954 / #33237 / #35120 removed
#     the pre-0.6.18 fallbacks), so rolling flashinfer back is not an escape
#     hatch; roll the whole recipe back to 0.5.18-sm121 instead.
# Two source-patch gates flip OFF: the Nemotron-3.5 spec backport is MERGED into
# this ref (#36186 + #35371 + #35496, so the drafts are native now), and the
# qwen4exp branch diff no longer applies (15 files with rejects), meaning this
# image does NOT serve RadixArk/Qwen3.8-Flash-Next-NVFP4; that profile pins the
# 0.5.18 tag and keeps working there. Full delta and open risks in the recipe
# header. STILL OPEN before promoting: the runtime patch set has NOT been
# replayed against this ref, and v0.5.19 rewrote server_args.py (-6.5k lines)
# and arg_groups/overrides.py (-1.9k), so expect ANCHOR-DRIFT (OPEN RISK A).
#RECIPE_NAME="sglang-0.5.19-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.19-sm121"

# Rollback: previous production line (v0.5.18, built + pushed 2026-08-28,
# acceptance gate PASSED, and what default_sglang_image points at). Drivers were
# SGLang v0.5.18 (2026-08-22), cutlass-dsl 4.6.1 -> 4.6.2, a reshaped Blackwell
# gencode block (SGL_KERNEL_PATCH_VARIANT="-v0.5.18") and the torch 2.11 -> 2.13
# base bump. It is the ONLY image that carries the qwen4exp backport, i.e. the
# only one that can serve RadixArk/Qwen3.8-Flash-Next-NVFP4.
#RECIPE_NAME="sglang-0.5.18-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.18-sm121"

# Rollback: v0.5.17 (default_sglang_image until
# 2026-08-28). The artefact that ran until then was gate-cleared on flashinfer
# 0.6.16.post3; the recipe on disk now says 0.6.17, so re-selecting this pin
# REBUILDS the tag with different content than the image that was deployed.
# Scale the pods down or use a distinct tag.
#RECIPE_NAME="sglang-0.5.17-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.17-sm121"

# Rollback: v0.5.16 (2026-07-28, renamed off `-dev` 2026-08-02). The ref
# removes the NVFP4 cutlass/triton MoE runners and moves three runtime-patch
# targets. Full delta + open risks in the recipe
# header. The `-dev` Docker Hub tag is the older flashinfer-0.6.16rc3 artefact
# and must NOT be overwritten; this pin builds :0.5.16-sm121 with 0.6.16 final.
#RECIPE_NAME="sglang-0.5.16-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.16-sm121"

# Rollback: previous production line (v0.5.15). flashinfer 0.6.14 + cutlass-dsl
# 4.6.0; SGLang deps identical to post1. The 0.5.15.post1 recipe only bumps
# flashinfer/cutlass/SGLang-ref on top of this.
#RECIPE_NAME="sglang-0.5.15-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.15-sm121"

# Rollback: production line before that (v0.5.14). Qwen3.6 mixed-NVFP4 (#27906) was
# still patched there (APPLY_QWEN36_MIXED_NVFP4_PR27906=1); it is native in v0.5.15
# and the patch is OFF in the 0.5.15 recipe.
#RECIPE_NAME="sglang-0.5.14-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.14-sm121"

# Rollback: production line before that (v0.5.13). DSV4 NVFP4 (#25820) was still
# patched there; native since v0.5.14.
#RECIPE_NAME="sglang-0.5.13-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.13-sm121"

# gemma4-NVFP4 standalone — DO NOT BUILD PROACTIVELY (superseded by the unified
# gemma-diffusion image below; SM120/121 Gemma-4 NVFP4 PRs still blocked upstream).
#RECIPE_NAME="sglang-0.5.14-gemma4-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.14-gemma4-sm121"
#RECIPE_NAME="sglang-0.5.13-gemma4-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.13-gemma4-sm121"

# THE UNIFIED GEMMA-4 IMAGE: now pinned to the v0.5.14 TAG (was main-ahead commit
# 3a1417a until 2026-06-29) → FROZEN_KV_MTP fix (#28081) native + DiffusionGemma
# dLLM bake (#28054, still OPEN) + gemma4-NVFP4 patch. Serves ALL five Gemma-4
# profiles (BF16 MTP, NVFP4, diffusion) off one build. See the recipe header for
# the sgl-kernel-patch re-validation caveat. SCOPE: DIFFUSIONGEMMA_SGLANG_SCOPE.md.
#RECIPE_NAME="sglang-0.5.14-gemma4-diffusion-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.14-gemmadiffusion-sm121"

# NemotronH MTP experiment: NOT bumped to v0.5.14 (deferred 2026-06-29). The MTP
# enablement (#24955) is now native in v0.5.14, so test native MTP + radix cache
# on the production 0.5.14-sm121 image FIRST; only re-cut this dev recipe against
# v0.5.14 if the spec-v2 crash (PR #27998, still OPEN) actually reappears.
#RECIPE_NAME="sglang-0.5.13-dev-nemotronh-mtp-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.13-dev-nemotronh-mtp-sm121"

# NB: Qwen3.6 mixed-NVFP4 support (PR #27906, still OPEN) is NOT a separate
# recipe — it is baked into the production sglang-0.5.14-sm121 recipe above
# (APPLY_QWEN36_MIXED_NVFP4_PR27906=1). On v0.5.14 the DSV4 patch is OFF (#25820
# merged), so qwen36 is the only stacked model patch. Target:
# nvidia/Qwen3.6-35B-A3B-NVFP4.

#RECIPE_NAME="sglang-0.5.12-sm121"
## IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.12-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.12.post1-sm121"
#RECIPE_NAME="sglang-0.5.12-gemma4-sm121"
#IMAGE_TAG="xomoxcc/dgx-spark-sglang:0.5.12.post1-gemma4-sm121"

# Remote build host (spark5, arm64). Uses a registered podman connection
# with a dedicated unencrypted SSH key. The connection name is derived from
# this value by stripping the user@ prefix so that `podman system connection
# list` shows a clean "spark5" entry.
#
# Both can also be set by flags (--remote-host / --podman-connection); the
# derivation of the connection name from the host happens after argparse
# so that a late --remote-host override propagates.
REMOTE_HOST="${BUILD_SM121_REMOTE_HOST:-root@spark5.local}"
PODMAN_CONNECTION="${BUILD_SM121_PODMAN_CONNECTION:-}"
PODMAN_SSH_IDENTITY="${BUILD_SM121_SSH_IDENTITY:-${HOME}/.ssh/id_podman}"

# Build-time parallelism. scitrera's Dockerfile.sglang-nightly defaults to
# ARG BUILD_JOBS=2 which uses only 2 of the DGX Spark GB10's 20 ARM cores
# (10%). MAX_JOBS is set from this ARG and propagates to sgl-kernel,
# flashinfer, and any Python extension build that honors it.
#
# GB10 topology: 10 Cortex-X925 + 10 Cortex-A725, 128 GB unified memory
# (of which ~113 GiB is typically free on an otherwise-idle spark host).
#
# EMPIRICAL RESULT (2026-04-10): BUILD_JOBS=16 → OOM-killed during the
# CUTLASS template instantiation phase of sgl-kernel. CUTLASS TU peaks are
# heavier than the "~5 GB per TU" rule of thumb suggests — closer to
# 7-10 GB when multiple heavy TUs hit template expansion simultaneously.
# 16 × ~7 GB = ~112 GB → no margin for buffers/caches → OOM.
#
# 8 is the verified safe default on this hardware. If you want to push:
#   - 10 should still fit (10 × 7 = 70 GB worst case, ~40 GB headroom)
#   - 12 is the theoretical ceiling (12 × 7 = 84 GB, ~30 GB headroom)
#   - 16+ has been confirmed to OOM-kill, don't try again without first
#     reducing per-TU memory pressure (e.g. SGL_KERNEL_COMPILE_THREADS=1
#     in the CMake args — which the Dockerfile already sets for nvcc).
BUILD_JOBS="${BUILD_SM121_BUILD_JOBS:-8}"

PUSH_IMAGE=1

# Patch-set acceptance gate (scripts/verify_sglang_image.sh), ON by default.
# Runs on the BUILD HOST right after the build and BEFORE the ~15 min local
# transfer and the Docker Hub push, so a broken image never leaves spark5.
# That ordering is the whole point: the gate costs ~1 minute of CPU-only podman
# (no GPU, no k3s) and catches exactly the failure mode that looks like success
# — a runtime patch whose anchor drifted, or a generated module that silently
# takes model classes out of SGLang's registry (v0.5.16/p30 incident, see the
# verify script's header). Disable with --no-verify for an ad-hoc build you do
# not intend to promote.
VERIFY_IMAGE=1
VERIFY_SCRIPT="${SCRIPT_DIR}/verify_sglang_image.sh"
# The runtime patch set the gate replays. Same dir sglang_launch.sh ships as the
# <prefix>-patch-scripts ConfigMap; the gate mounts it into the image at /patches.
SGLANG_PATCHES_DIR="${SCRIPT_DIR}/../roles/k8s_dgx/files/sglang_patches"

# When set to 1 (via --no-local-copy), skip the ~15 min save|load transfer
# of the built image from the remote build host back to this control host.
# Implies PUSH_IMAGE=0 because `run_push` reads from the local podman store
# which would be empty. Intended use: immediately follow the build with a
# `distrsm121image.sh --source <host>` call that distributes from the
# build host's podman store directly via a throwaway registry:2.
NO_LOCAL_COPY=0

# Base image selection. The SCRIPT DEFAULT is the xomoxcc alias below, i.e. a
# build without --base uses our current 2.13/cu132 base NO MATTER WHICH RECIPE is
# selected. That is deliberate (changed 2026-08-28): the base moves forward for
# the whole fleet at once, while the older recipes keep their historical
# BASE_IMAGE line as the record of what they were built on, instead of being
# rewritten every time we cut a new base. Use `--base recipe` to build an old
# line on exactly the base its recipe names. Supported aliases:
#
#   xomoxcc   xomoxcc/dgx-spark-pytorch-dev:2.14.1-v4-cu132
#             Our locally-built SLIM 2.14/cu132 base (pytorch-2.14.1-dev-v4.recipe: pytorch_slim, squashed,
#             v2 + NCCL 2.30.7 -> 2.32.7 built from source; v3 set default 2026-12-07; v4 = v3 + torchvision
#             built with FORCE_CUDA=1 (CUDA ops + nvJPEG), set default 2026-12-11).
#             Bumped 2026-11-10 from 2.13.0-v1-cu132 to match upstream SGLang
#             v0.5.23's torch 2.14.1 pin (2.13.0 before that, since v0.5.18).
#             Only present on spark5's podman store — never published.
#             THIS IS THE DEFAULT (no --base needed) and what you want for
#             performance.
#
#   recipe    Whatever BASE_IMAGE the selected recipe names. Use this to
#             reproduce an older line on its original base (0.5.16 / 0.5.17 are
#             recorded at 2.12.0-v1-cu132, 0.5.18 - 0.5.21 at 2.13.0-v1-cu132).
#
#   scitrera  scitrera/dgx-spark-pytorch-dev:2.12.0-v1-cu132
#             scitrera's published upstream base. Pulled from Docker Hub.
#             Bumped 2026-06-19 from 2.10.0-v2-cu131 → 2.12.0-v1-cu132
#             (scitrera shipped 2.12/cu132 on 2026-06-09) and NOT bumped since —
#             they have published nothing past it, so as of the 2.13 xomoxcc
#             base this alias is one torch minor BEHIND the default.
#             The old ~45% codegen regression (torch 2.10/cu131 vs 2.12/cu132,
#             reference_sm121_build_base_regression memory) still does not apply.
#             Any residual delta vs xomoxcc would come from our custom build
#             tuning (cuBLAS-Blackwell workspaces, SVE/CMake), NOT measured —
#             xomoxcc stays the tested default; use scitrera for A/B only.
#
# Any other --base VALUE is passed through verbatim as the BASE_IMAGE.
# BUILD_SM121_BASE_IMAGE env var overrides --base for scripting.
BASE_XOMOXCC_IMAGE="xomoxcc/dgx-spark-pytorch-dev:2.14.1-v4-cu132"
BASE_SCITRERA_IMAGE="scitrera/dgx-spark-pytorch-dev:2.12.0-v1-cu132"
BASE_IMAGE_ALIAS=""
BASE_IMAGE_OVERRIDE="${BUILD_SM121_BASE_IMAGE:-}"
EFFECTIVE_BASE_IMAGE=""
BASE_IMAGE_SOURCE=""

# sgl-kernel source patch toggles. These map to build-args consumed by the
# patched Dockerfile (APPLY_SGL_KERNEL_ARCH_PRUNE / APPLY_SGL_KERNEL_DISABLE_FA3
# / APPLY_SGL_KERNEL_SKIP_SM90_TARGET) and are applied conditionally inside
# the builder stage BEFORE the sgl-kernel wheel build. The patch FILES
# themselves are always copied into the build context by apply_patches() —
# only the in-container `patch` invocation is gated, which keeps the build
# deterministic regardless of toggle state.
#
# All three default to ON. Disable switches:
#   --no-arch-prune         Keep the upstream arch list. Needed only if
#                           you plan to deploy the wheel on non-GB10
#                           Blackwell / Hopper hardware.
#   --keep-fa3              Keep FlashAttention-3 (Hopper-only) in the
#                           build. Default skips it since is_fa3_supported()
#                           returns False on GB10 anyway and __init__.py
#                           never imports flash_attn unconditionally. See
#                           patch header for the evidence chain.
#   --keep-sm90-target      Keep the common_ops_sm90_build target. Default
#                           skips it since load_utils._load_architecture_
#                           specific_ops() on GB10 always loads from
#                           sgl_kernel/sm100/, never sm90/.
APPLY_ARCH_PRUNE=1
APPLY_DISABLE_FA3=1
APPLY_SKIP_SM90_TARGET=1
APPLY_SKIP_FLASHMLA=1

# sm121-debug: opt-in diagnostic that adds a cudaStreamSynchronize +
# cudaGetLastError check immediately after gemm_op.run() in
# run_fp4_blockwise_scaled_group_mm_sm120(). Gated at runtime by the
# SGL_SM121_DEBUG_CUTLASS env var so it can be toggled without a rebuild,
# but the patch itself needs to be compiled into the image first (via
# --sm121-debug below). Default OFF.
APPLY_SM121_DEBUG=0

# CORE sm121 JIT-header patch (sgl-kernel-sm121.patch). Empty means "take the
# recipe's APPLY_SGL_KERNEL_SM121, defaulting to 1"; --no-sm121-core forces 0.
# Resolved in run_build() into APPLY_SM121_CORE.
#
# Why this became a toggle: SGLang PR #30448 (2026-07-14, in v0.5.16) deleted
# python/sglang/jit_kernel/csrc/moe/nvfp4_blockwise_moe.cuh together with
# cutlass_moe_fp4(). On such a ref the in-container dry-run would abort the
# build, and there is nothing to fix anyway: NVFP4 MoE dispatches to
# FlashInfer-CUTLASS on SM100/SM120/SM121, the backend our model profiles
# already pin (moe_runner_backend: flashinfer_cutlass). Every pre-v0.5.16
# recipe leaves the knob unset and keeps the historical behaviour.
APPLY_SM121_CORE_OVERRIDE=""
APPLY_SM121_CORE=1

# ============================================================================
# Helpers
# ============================================================================

log()  { printf '\n\033[1;34m=== %s ===\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWARN: %s\033[0m\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# Reads a scalar assignment out of the active recipe without sourcing it.
# Prints the value (quotes stripped) or nothing when the key is absent.
# The `|| true` is load-bearing: the script runs under `set -euo pipefail`,
# so an absent key would otherwise make grep fail the pipeline and abort
# every caller (an unset knob is the normal case for older recipes).
recipe_value() {
    local key="$1" recipe_file="${PATCHES_DIR}/${RECIPE_NAME}.recipe"
    [[ -f "${recipe_file}" ]] || return 0
    grep -E "^${key}=" "${recipe_file}" | head -1 | cut -d= -f2- | tr -d '"' || true
}

# Suffix of the tilelang-compat source patch this recipe wants, e.g. "-v0.5.16".
# Empty (the default for every pre-v0.5.16 recipe) selects the canonical file.
#
# The patch had to be forked per SGLang line: RFC #29630 moved
# dsa/tilelang_kernel.py to sglang/kernels/ops/attention/dsa/ in v0.5.16, and
# upstream adopted the 2D-shared-buffer half of the fix there, leaving only the
# uint8-view hunk to carry. apply_patches() installs whichever variant is
# selected under the CANONICAL name, so the Dockerfile step never changes.
recipe_tilelang_variant() {
    recipe_value TILELANG_PATCH_VARIANT
}

# Suffix of the sgl-kernel CMakeLists source patches this recipe wants, e.g.
# "-v0.5.17". Empty selects the blanket "-mainahead" mechanism (SGL_KERNEL_MAINAHEAD=1)
# or, failing that, the canonical files. Same install-under-canonical-name
# indirection as the -mainahead siblings, so the Dockerfile step never changes.
#
# Why a second suffix knob next to SGL_KERNEL_MAINAHEAD: on v0.5.17 the four
# CMakeLists patches are content-identical to the -mainahead generation but had
# to move to a NEW PATH (RFC #29630 relocated sgl-kernel/ to
# python/sglang/kernels/aot/), which the patch header carries. An explicit
# per-recipe suffix keeps that fork visible in the recipe instead of hiding it
# behind a boolean. Pair it with SGL_KERNEL_DIR (below), which re-points the
# Dockerfile side.
recipe_sgl_kernel_variant() {
    recipe_value SGL_KERNEL_PATCH_VARIANT
}

# Directory of the sgl-kernel source tree inside the sglang checkout, passed
# through to the Dockerfile as ARG SGL_KERNEL_DIR. Defaults to the historical
# "sgl-kernel"; v0.5.17+ recipes set python/sglang/kernels/aot.
recipe_sgl_kernel_dir() {
    local d
    d="$(recipe_value SGL_KERNEL_DIR)"
    printf '%s' "${d:-sgl-kernel}"
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [--base xomoxcc|scitrera|recipe|<image>]
                        [--remote-host user@host] [--podman-connection NAME]
                        [--no-arch-prune] [--keep-fa3] [--keep-sm90-target]
                        [--keep-flashmla] [--sm121-debug] [--no-sm121-core]
                        [--no-local-copy] [--no-push] [--no-verify] [--help]

Builds ${IMAGE_TAG}
on the remote build host via podman socket, runs the patch-set acceptance
gate there (unless --no-verify), copies the result back to this host
(unless --no-local-copy), and pushes it from here (unless --no-push or
--no-local-copy). The gate runs BEFORE transfer and push, so a broken
image never leaves the build host.

Options:
  --base VALUE Select the PyTorch dev base image this build sits on:
                 xomoxcc   ${BASE_XOMOXCC_IMAGE}
                           (THE DEFAULT; locally-built slim 2.14/cu132; fast path)
                 scitrera  ${BASE_SCITRERA_IMAGE}
                           (upstream published; one torch minor behind)
                 recipe    whatever BASE_IMAGE the selected recipe names
                           (use this to rebuild an older line on its own base)
                 <image>   arbitrary image reference, passed verbatim.
               Omitted → xomoxcc, regardless of what the recipe says.
  --remote-host user@host
               Remote arm64 build host reachable via SSH + podman socket.
               Default: ${REMOTE_HOST}
  --podman-connection NAME
               Registered podman connection name to use (or create). If
               omitted, derived from --remote-host (strip user@ and domain).
  --no-arch-prune
               Skip sgl-kernel-arch-prune.patch. Default is to apply it.
               Disable only if you need a build that runs on non-GB10
               Blackwell / Hopper hardware.
  --keep-fa3   Skip sgl-kernel-disable-fa3.patch. Default IS to apply
               (i.e. FA3 is disabled by default since it is Hopper-only
               and cannot run on GB10). Use this to keep FA3 symbols in
               the build for testing on Hopper GPUs elsewhere.
  --keep-sm90-target
               Skip sgl-kernel-skip-sm90-target.patch. Default IS to apply
               (i.e. common_ops_sm90_build target is dead-coded since
               GB10 always loads sgl_kernel/sm100/common_ops.*). Use this
               if you plan to run the wheel on an actual Hopper GPU.
  --keep-flashmla
               Skip sgl-kernel-skip-flashmla.patch. Default IS to apply
               (i.e. the entire flashmla_ops target is dead-coded — its
               ~25 TUs target sm_90a / sm_100a and none run on GB10).
               Use this if you plan to run the wheel on Hopper/B200
               silicon for MLA-based inference (DeepSeek-V3, Kimi K2,
               etc.) — those models need the sm90 FlashMLA kernels.
  --sm121-debug
               Apply sgl-kernel-sm121-debug.patch on top of the primary
               sm121 patch. Default is NOT to apply. When applied, the
               JIT-compiled sm120 GEMM path gets a post-launch
               cudaStreamSynchronize + cudaGetLastError diagnostic block,
               gated at runtime by the SGL_SM121_DEBUG_CUTLASS env var.
               Set that env var on the sglang pod to turn the diagnostic
               on at runtime without any additional rebuild.
  --no-sm121-core
               Skip the CORE sgl-kernel-sm121.patch (the JIT-header
               shared-memory fix for cutlass_moe_fp4). Overrides the
               recipe's APPLY_SGL_KERNEL_SM121, which itself defaults
               to 1. Required on SGLang >= v0.5.16, where PR #30448
               deleted the target file (nvfp4_blockwise_moe.cuh) and
               NVFP4 MoE routes through FlashInfer-CUTLASS instead;
               the 0.5.16 recipe sets APPLY_SGL_KERNEL_SM121=0 itself,
               so this flag is only for ad-hoc builds. Implies no
               sm121-debug patch (it stacks on the core patch).
  --no-local-copy
               Skip the 'podman save | podman load' transfer of the built
               image from the remote build host back to this control host.
               Use when you will distribute the image directly via
               scripts/distrsm121image.sh, which runs a temporary registry
               on the build host and lets all K3s nodes pull from there —
               the local copy would be a pure ~15-minute time sink.
               Implies --no-push (you cannot push without a local copy;
               the build host has no Docker Hub credentials by design).
  --no-push    Skip 'podman push' after build + local copy.
  --no-verify  Skip the patch-set acceptance gate
               (scripts/verify_sglang_image.sh) that normally runs on the
               build host straight after the build and BEFORE the local
               transfer and the push. The gate applies the dgxarley runtime
               patches the way sglang_launch.sh does and then checks two
               things the patch run cannot check itself: did any patch report
               ANCHOR-DRIFT, and does SGLang's model registry still import
               without a regression vs the unpatched image. ~1 min, CPU-only
               podman, no GPU and no k3s. A failure ABORTS the run before
               anything leaves the build host. Only skip for throwaway builds.
  --help       Show this help.

Environment overrides:
  BUILD_SM121_REMOTE_HOST        user@host for spark5 SSH.
                                 Default: ${REMOTE_HOST}
  BUILD_SM121_PODMAN_CONNECTION  Registered podman connection name.
                                 Default: derived from --remote-host
                                 (strip user@ and domain suffix).
  BUILD_SM121_SSH_IDENTITY       Unencrypted SSH private key for podman.
                                 Default: ${PODMAN_SSH_IDENTITY}
  BUILD_SM121_CC_DIR             Local cuda-containers clone path (on x86).
                                 Default: ${CUDA_CONTAINERS_DIR}
  BUILD_SM121_BUILD_JOBS         Parallel compile jobs on the build host
                                 (--build-arg BUILD_JOBS, sets MAX_JOBS env).
                                 Upstream Dockerfile default is 2 — useless
                                 on GB10's 20-core CPU. Push higher if more
                                 memory headroom is available.
                                 Default: ${BUILD_JOBS}
  BUILD_SM121_BASE_IMAGE         Direct BASE_IMAGE override. Wins over --base
                                 and over the script default. Use for
                                 scripting when --base aliases are too coarse.

The entire script runs on the x86 control host. spark5 is used purely as
a remote podman build runner — it holds no credentials, no clone, and no
state between runs (except the local podman image store and layer cache,
which persist and accelerate rebuilds).
EOF
}

# ============================================================================
# Argument parsing
# ============================================================================

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-push) PUSH_IMAGE=0; shift ;;
        --no-local-copy) NO_LOCAL_COPY=1; PUSH_IMAGE=0; shift ;;
        --no-verify) VERIFY_IMAGE=0; shift ;;
        --base)
            shift
            [[ $# -gt 0 ]] || die "--base requires an argument (xomoxcc|scitrera|<image>)"
            BASE_IMAGE_ALIAS="$1"
            shift
            ;;
        --base=*)
            BASE_IMAGE_ALIAS="${1#--base=}"
            shift
            ;;
        --remote-host)
            shift
            [[ $# -gt 0 ]] || die "--remote-host requires an argument (user@host)"
            REMOTE_HOST="$1"
            shift
            ;;
        --remote-host=*)
            REMOTE_HOST="${1#--remote-host=}"
            shift
            ;;
        --podman-connection)
            shift
            [[ $# -gt 0 ]] || die "--podman-connection requires an argument"
            PODMAN_CONNECTION="$1"
            shift
            ;;
        --podman-connection=*)
            PODMAN_CONNECTION="${1#--podman-connection=}"
            shift
            ;;
        --no-arch-prune)
            APPLY_ARCH_PRUNE=0
            shift
            ;;
        --keep-fa3)
            APPLY_DISABLE_FA3=0
            shift
            ;;
        --keep-sm90-target)
            APPLY_SKIP_SM90_TARGET=0
            shift
            ;;
        --keep-flashmla)
            APPLY_SKIP_FLASHMLA=0
            shift
            ;;
        --sm121-debug)
            APPLY_SM121_DEBUG=1
            shift
            ;;
        --no-sm121-core)
            APPLY_SM121_CORE_OVERRIDE=0
            shift
            ;;
        --help|-h) usage; exit 0 ;;
        *)         die "Unknown argument: $1 (use --help)" ;;
    esac
done

# Derive the podman connection name from REMOTE_HOST if the user didn't
# set it explicitly. "root@spark5.local" -> "spark5".
if [[ -z "${PODMAN_CONNECTION}" ]]; then
    PODMAN_CONNECTION="${REMOTE_HOST##*@}"
    # Shorten a DNS name to its first label (spark5.local -> spark5), but keep an
    # IPv4 address whole ("192.168.0.5" must NOT collapse to "192").
    if [[ ! "${PODMAN_CONNECTION}" =~ ^[0-9]+(\.[0-9]+){3}$ ]]; then
        PODMAN_CONNECTION="${PODMAN_CONNECTION%%.*}"
    fi
fi

# ============================================================================
# Preflight
# ============================================================================

preflight() {
    log "Preflight"

    local required_files=(
        sgl-kernel-sm121.patch
        sgl-kernel-sm121-debug.patch
        sgl-kernel-arch-prune.patch
        sgl-kernel-disable-fa3.patch
        sgl-kernel-skip-sm90-target.patch
        sgl-kernel-skip-flashmla.patch
        dockerfile-sm121.patch
        dockerfile-dsv4-flashmla.patch
        build-image-sh-podman.patch
        "${RECIPE_NAME}.recipe"
    )
    # Gemma-4 MTP cherry-pick is only required when the recipe pins SGLang
    # < v0.5.12 (where PR #24436 is not yet upstream). The full SGLANG_VERSION
    # comparison happens in apply_patches(); preflight is content with the
    # coarser RECIPE_NAME pattern (any *0.5.12*, *0.5.13*, ... is post-PR).
    local _recipe_sver=""
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]]; then
        _recipe_sver="$(grep -E '^SGLANG_VERSION=' "${PATCHES_DIR}/${RECIPE_NAME}.recipe" \
            | head -1 | cut -d= -f2- | tr -d '"' || true)"
    fi
    if [[ -z "${_recipe_sver}" ]] \
        || ! printf '0.5.12\n%s\n' "${_recipe_sver}" | sort -V -C 2>/dev/null; then
        required_files+=(
            dockerfile-gemma4-mtp.patch
            sglang-gemma4-mtp-pr24436.patch
        )
    fi
    # Gemma-4 NVFP4 patches are only required when building the gemma4 recipe variant.
    # See apply_patches() for the matching gating logic.
    if [[ "${RECIPE_NAME}" == *gemma4* ]]; then
        required_files+=(
            dockerfile-gemma4-nvfp4.patch
            sglang-gemma4-geglu-nan-clamp.patch
        )
    fi
    # DSV4 NVFP4 patches (PR #25820) + TileLang 0.1.8 compat are only required
    # when the recipe opts in via APPLY_DSV4_NVFP4_PR25820=1. See apply_patches()
    # for the matching gate. The TileLang patch is folded into this gate because
    # dockerfile-dsv4-nvfp4.patch now adds both COPY+RUN steps.
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_DSV4_NVFP4_PR25820=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        required_files+=(
            dockerfile-dsv4-nvfp4.patch
            sglang-dsv4-nvfp4-pr25820.patch
            sglang-tilelang-018-indexer-compat.patch
        )
    fi
    # DSV4 EAGLE-MTP marlin branch + TileLang 0.1.8 compat — the v0.5.14+
    # remainder of the above once PR #25820's base NVFP4-MoE support went
    # native (APPLY_DSV4_NVFP4_PR25820=0). Gated by its own recipe variable
    # so the two states (pre-merge cherry-pick vs. post-merge remainder) never
    # collide. See apply_patches() for the matching gate.
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_DSV4_MTP_MARLIN_TILELANG=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        required_files+=(
            dockerfile-dsv4-mtp-marlin-tilelang.patch
            sglang-dsv4-mtp-marlin-v0.5.14.patch
            "sglang-tilelang-018-indexer-compat$(recipe_tilelang_variant).patch"
        )
    fi
    # DiffusionGemma patches (PR #28054) — only when the recipe opts in via
    # APPLY_DIFFUSIONGEMMA_PR28054=1. See apply_patches() for the matching gate.
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_DIFFUSIONGEMMA_PR28054=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        required_files+=(
            dockerfile-diffusiongemma.patch
            sglang-diffusiongemma-pr28054.patch
        )
    fi
    # NemotronH MTP patches (PR #27998) are only required when the recipe opts
    # in via APPLY_NEMOTRONH_MTP_PR27998=1. See apply_patches() for the gate.
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_NEMOTRONH_MTP_PR27998=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        required_files+=(
            dockerfile-nemotronh-mtp.patch
            sglang-nemotronh-mtp-pr27998.patch
        )
    fi
    # Qwen3.6 mixed NVFP4 patches (PR #27906) are only required when the recipe
    # opts in via APPLY_QWEN36_MIXED_NVFP4_PR27906=1. See apply_patches() for the gate.
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_QWEN36_MIXED_NVFP4_PR27906=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        required_files+=(
            dockerfile-qwen36-mixed-nvfp4.patch
            sglang-qwen36-mixed-nvfp4-pr27906.patch
        )
    fi
    # Qwen4-Exp / Qwen3.8-Flash-Next patches (PR #36497) are only required when
    # the recipe opts in via APPLY_QWEN4EXP_PR36497=1. See apply_patches().
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_QWEN4EXP_PR36497=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        required_files+=(
            dockerfile-qwen4exp.patch
            sglang-qwen4exp-pr36497.patch
        )
    fi
    # Nemotron 3.5 Lightning speculative-decoding patches (PR #36186 + the two
    # DFlash2 prerequisites) are only required when the recipe opts in via
    # APPLY_NEMOTRON35_SPEC_PR36186=1. See apply_patches().
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_NEMOTRON35_SPEC_PR36186=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        required_files+=(
            dockerfile-nemotron35-spec.patch
            sglang-nemotron35-spec-pr36186.patch
        )
    fi

    local missing=0
    for f in "${required_files[@]}"; do
        if [[ ! -f "${PATCHES_DIR}/${f}" ]]; then
            warn "Missing patch file: ${PATCHES_DIR}/${f}"
            missing=1
        fi
    done
    (( missing == 0 )) || die "Required patch files missing (see warnings above)"

    for tool in git patch podman; do
        command -v "${tool}" >/dev/null || die "Required tool not found: ${tool}"
    done

    # Fail fast on a missing/non-executable acceptance gate. Discovering this
    # only after the build would mean either a 40+ min rerun or an untested
    # promotion — exactly what running the gate early is supposed to prevent.
    if (( VERIFY_IMAGE == 1 )); then
        [[ -x "${VERIFY_SCRIPT}" ]] \
            || die "Acceptance gate not executable: ${VERIFY_SCRIPT} (or use --no-verify)"
        [[ -d "${SGLANG_PATCHES_DIR}" ]] \
            || die "Runtime patch dir not found: ${SGLANG_PATCHES_DIR} (or use --no-verify)"
        command -v ssh >/dev/null \
            || die "Required tool not found: ssh (the gate ships the patch set to the build host)"
    fi

    if [[ ! -f "${PODMAN_SSH_IDENTITY}" ]]; then
        cat >&2 <<EOF

ERROR: SSH identity '${PODMAN_SSH_IDENTITY}' not found.

Podman's Go SSH client cannot use the ssh-agent or encrypted keys, so a
dedicated unencrypted key is required. Create it with:

  ssh-keygen -t ed25519 -f ${PODMAN_SSH_IDENTITY} -N ""
  ssh-copy-id -i ${PODMAN_SSH_IDENTITY} ${REMOTE_HOST}

Then re-run this script.
EOF
        exit 1
    fi

    echo "Patch files present, tools available, SSH identity found"
}

# ============================================================================
# Podman connection to the remote build host
# ============================================================================

ensure_podman_connection() {
    log "Ensuring podman connection '${PODMAN_CONNECTION}' → ${REMOTE_HOST}"

    if podman system connection list --format '{{.Name}}' | grep -qxF "${PODMAN_CONNECTION}"; then
        echo "Connection '${PODMAN_CONNECTION}' already registered"
    else
        echo "Registering new podman connection..."

        # Resolve the remote podman socket path. For root on spark5 this is
        # /run/podman/podman.sock; for rootless it would be
        # /run/user/<uid>/podman/podman.sock. We always SSH as root to the
        # cluster (per project convention), so root-socket is the default.
        local remote_uid
        remote_uid="$(ssh -i "${PODMAN_SSH_IDENTITY}" -o BatchMode=yes -o ConnectTimeout=5 \
            "${REMOTE_HOST}" id -u 2>/dev/null)" \
            || die "SSH to ${REMOTE_HOST} failed — verify the key is authorized"

        local sock_path
        if [[ "${remote_uid}" == "0" ]]; then
            sock_path="/run/podman/podman.sock"
        else
            sock_path="/run/user/${remote_uid}/podman/podman.sock"
        fi

        podman system connection add "${PODMAN_CONNECTION}" \
            "ssh://${REMOTE_HOST}${sock_path}" \
            --identity "${PODMAN_SSH_IDENTITY}" \
            || die "Failed to register podman connection '${PODMAN_CONNECTION}'"
    fi

    echo "Validating connection..."
    if ! podman --connection "${PODMAN_CONNECTION}" info >/dev/null 2>&1; then
        cat >&2 <<EOF

ERROR: Podman connection '${PODMAN_CONNECTION}' is not responding.

Check on ${REMOTE_HOST}:
  systemctl status podman.socket
  systemctl enable --now podman.socket

And that the socket path matches what this script registered:
  podman system connection list
EOF
        exit 1
    fi

    local remote_arch
    remote_arch="$(podman --connection "${PODMAN_CONNECTION}" info --format '{{.Host.Arch}}')"
    if [[ "${remote_arch}" != "arm64" && "${remote_arch}" != "aarch64" ]]; then
        die "Remote host is ${remote_arch}, expected arm64/aarch64 (scitrera base image is arm64)"
    fi
    echo "Remote podman is reachable (arch=${remote_arch})"
}

# ============================================================================
# Verify the pytorch dev base image is present in the remote podman store
# ============================================================================
#
# The default base is a locally-built xomoxcc image,
#   ${BASE_XOMOXCC_IMAGE} = xomoxcc/dgx-spark-pytorch-dev:2.14.1-v4-cu132
# which is NOT on Docker Hub — it's built locally via
# scripts/build_pytorch_base_image.sh and kept in the build host's podman store.
# If the sglang build runs before the base image exists, podman will try
# to pull from docker.io and fail with a 404 after a long retry cycle.
# Fail fast here instead with a clear diagnostic pointing at the fix.

resolve_base_image() {
    # Resolves the effective BASE_IMAGE. Order of precedence:
    #   1. BUILD_SM121_BASE_IMAGE env var (highest — scripting override)
    #   2. --base <value> CLI flag (xomoxcc/scitrera/recipe alias or verbatim)
    #   3. Script default: BASE_XOMOXCC_IMAGE (lowest)
    # The recipe's own BASE_IMAGE is NOT the fall-through any more (changed
    # 2026-08-28); it is reachable via `--base recipe` and stays in the recipe as
    # the record of the base that line was built on.
    # Fills the globals EFFECTIVE_BASE_IMAGE and BASE_IMAGE_SOURCE.
    if [[ -n "${EFFECTIVE_BASE_IMAGE}" ]]; then
        return 0   # already resolved
    fi

    if [[ -n "${BASE_IMAGE_OVERRIDE}" ]]; then
        EFFECTIVE_BASE_IMAGE="${BASE_IMAGE_OVERRIDE}"
        BASE_IMAGE_SOURCE="BUILD_SM121_BASE_IMAGE env"
        return 0
    fi

    case "${BASE_IMAGE_ALIAS}" in
        xomoxcc)
            EFFECTIVE_BASE_IMAGE="${BASE_XOMOXCC_IMAGE}"
            BASE_IMAGE_SOURCE="--base xomoxcc"
            return 0
            ;;
        scitrera)
            EFFECTIVE_BASE_IMAGE="${BASE_SCITRERA_IMAGE}"
            BASE_IMAGE_SOURCE="--base scitrera"
            return 0
            ;;
        recipe)
            _base_from_recipe "--base recipe"
            [[ -n "${EFFECTIVE_BASE_IMAGE}" ]] \
                || die "--base recipe: recipe '${RECIPE_NAME}' declares no BASE_IMAGE"
            return 0
            ;;
        "")
            ;;   # fall through to the script default below
        *)
            EFFECTIVE_BASE_IMAGE="${BASE_IMAGE_ALIAS}"
            BASE_IMAGE_SOURCE="--base (verbatim)"
            return 0
            ;;
    esac

    # Fall-through: no override given -> the script default, NOT the recipe.
    EFFECTIVE_BASE_IMAGE="${BASE_XOMOXCC_IMAGE}"
    BASE_IMAGE_SOURCE="script default (xomoxcc)"
}

_base_from_recipe() {
    # Reads BASE_IMAGE out of the selected recipe. Only used by `--base recipe`;
    # leaves the globals empty when the recipe has no such line, so the caller
    # can fail loudly rather than build on an empty FROM.
    local recipe_file="${PATCHES_DIR}/${RECIPE_NAME}.recipe"
    [[ -f "${recipe_file}" ]] || return 0
    EFFECTIVE_BASE_IMAGE="$(grep -E '^BASE_IMAGE=' "${recipe_file}" | head -1 | cut -d= -f2-)"
    [[ -n "${EFFECTIVE_BASE_IMAGE}" ]] && BASE_IMAGE_SOURCE="${1:-recipe}"
    return 0
}

ensure_base_image_present() {
    resolve_base_image
    local base_image="${EFFECTIVE_BASE_IMAGE}"
    [[ -n "${base_image}" ]] || return 0   # no base image declared, nothing to check

    log "Verifying base image '${base_image}' is present on '${PODMAN_CONNECTION}' (from ${BASE_IMAGE_SOURCE})"

    # Check both short-name and docker.io/ FQN forms. build_pytorch_base_image.sh
    # tags with both, but a hand-built image or earlier script version might
    # only have one. Either is acceptable for the downstream Dockerfile's
    # FROM resolution.
    if podman --connection "${PODMAN_CONNECTION}" image exists "docker.io/${base_image}" 2>/dev/null; then
        echo "Base image found on ${PODMAN_CONNECTION} as docker.io/${base_image}"
        return 0
    fi
    if podman --connection "${PODMAN_CONNECTION}" image exists "${base_image}" 2>/dev/null; then
        warn "Base image exists as short name only ('${base_image}'), not as docker.io/${base_image}."
        warn "The Dockerfile FROM step may normalize to docker.io/... and fail to find it."
        warn "Recommend retagging: podman --connection ${PODMAN_CONNECTION} tag ${base_image} docker.io/${base_image}"
        return 0
    fi

    # Not found locally — try pulling from Docker Hub before giving up.
    echo "Base image not found locally on ${PODMAN_CONNECTION}. Attempting pull from Docker Hub..."
    if podman --connection "${PODMAN_CONNECTION}" pull "docker.io/${base_image}" 2>&1; then
        echo "Base image pulled successfully from Docker Hub."
        return 0
    fi

    # Pull failed. Give a specific diagnostic for xomoxcc images (which may
    # not be published), generic hint for everything else.
    case "${base_image}" in
        xomoxcc/dgx-spark-pytorch-dev:*)
            cat >&2 <<EOF

ERROR: Base image '${base_image}' is not present on ${PODMAN_CONNECTION}
and could not be pulled from Docker Hub.

If the image has not been pushed to Docker Hub, build it first:
  bash ${SCRIPT_DIR}/build_pytorch_base_image.sh

That build takes approximately 3-5 hours (cold) or 30-60 min (with warm
ccache from a prior run). Its RECIPE_NAME must name the recipe for this tag
(e.g. pytorch-2.14.1-dev-v2 for :2.14.1-v2-cu132).
EOF
            exit 1
            ;;
        *)
            die "Base image '${base_image}' not found locally and pull from Docker Hub failed."
            ;;
    esac
}

# ============================================================================
# cuda-containers clone + branch management (runs on x86)
# ============================================================================

prepare_cuda_containers() {
    log "Preparing cuda-containers at ${CUDA_CONTAINERS_DIR}"

    if [[ ! -d "${CUDA_CONTAINERS_DIR}/.git" ]]; then
        echo "Cloning scitrera/cuda-containers..."
        mkdir -p "$(dirname "${CUDA_CONTAINERS_DIR}")"
        git clone "${CUDA_CONTAINERS_REPO}" "${CUDA_CONTAINERS_DIR}"
    fi

    cd "${CUDA_CONTAINERS_DIR}"
    echo "Fetching upstream..."
    git fetch origin

    # Create or reset local sm121 branch from origin/main so re-runs are idempotent.
    if git show-ref --verify --quiet "refs/heads/${BRANCH_NAME}"; then
        git checkout "${BRANCH_NAME}"
        git reset --hard origin/main
        git clean -fd
    else
        git checkout -b "${BRANCH_NAME}" origin/main
    fi

    echo "Branch: $(git rev-parse --abbrev-ref HEAD)"
    echo "HEAD:   $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
}

# ============================================================================
# Apply patches into the cuda-containers clone (runs on x86)
# ============================================================================

apply_patches() {
    log "Applying SM121 patches"

    cd "${CUDA_CONTAINERS_DIR}"

    # Determine recipe variant once. The "*gemma4*" pattern matches our
    # sglang-0.5.{11,12}-gemma4-sm121.recipe filename and any future gemma4 spinoff.
    local apply_gemma4_patches=0
    if [[ "${RECIPE_NAME}" == *gemma4* ]]; then
        apply_gemma4_patches=1
    fi

    # Determine whether the Gemma-4 MTP cherry-pick (PR #24436) is needed.
    # The PR is merged into upstream as of v0.5.12; applying it on top of
    # v0.5.12+ would fail with "already applied" (or silently corrupt the
    # tree, depending on patch detection). Source the recipe to read
    # SGLANG_VERSION and gate accordingly. Falls back to "apply" on
    # recipes without a parseable SGLANG_VERSION (e.g. legacy main-branch
    # recipes pinned to a commit SHA before #24436, so the patch still
    # applies cleanly there).
    local recipe_sglang_version=""
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]]; then
        recipe_sglang_version="$(grep -E '^SGLANG_VERSION=' "${PATCHES_DIR}/${RECIPE_NAME}.recipe" \
            | head -1 | cut -d= -f2- | tr -d '"' || true)"
    fi
    local apply_gemma4_mtp_patch=1
    if [[ -n "${recipe_sglang_version}" ]] \
        && printf '0.5.12\n%s\n' "${recipe_sglang_version}" \
        | sort -V -C 2>/dev/null; then
        # recipe_sglang_version >= 0.5.12 → MTP cherry-pick is already in
        # the source tree, do not re-apply.
        apply_gemma4_mtp_patch=0
    fi

    # DSV4 NVFP4 (PR #25820) — gated by an explicit recipe variable rather
    # than a name pattern or version gate: the patch must be dropped the
    # moment the PR lands in the pinned SGLANG_REF (re-applying a merged
    # patch fails the in-container dry-run and aborts the build), and an
    # explicit APPLY_DSV4_NVFP4_PR25820=0/absent keeps that state visible
    # in the recipe itself instead of in script heuristics.
    local apply_dsv4_nvfp4_patch=0
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_DSV4_NVFP4_PR25820=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        apply_dsv4_nvfp4_patch=1
    fi

    # DSV4 EAGLE-MTP marlin branch + TileLang 0.1.8 compat — gated separately
    # from apply_dsv4_nvfp4_patch (mutually exclusive: this fires once the base
    # NVFP4-MoE class is native and only the GB10-specific MTP/indexer
    # remainder still needs patching). Drop APPLY_DSV4_MTP_MARLIN_TILELANG once
    # the marlin branch and the TileLang 0.1.8 fix both land upstream.
    local apply_dsv4_mtp_marlin_patch=0
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_DSV4_MTP_MARLIN_TILELANG=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        apply_dsv4_mtp_marlin_patch=1
    fi

    # DiffusionGemma (PR #28054) — gated like DSV4 by an explicit recipe
    # variable. Adds the dLLM Gemma4Renoise model/sampler. The matching
    # dockerfile-diffusiongemma.patch ANCHORS AFTER the gemma4-nvfp4 block, so
    # this REQUIRES a *gemma4* recipe variant (apply_gemma4_patches=1). Drop
    # APPLY_DIFFUSIONGEMMA_PR28054 once PR #28054 lands in the pinned SGLANG_REF
    # (re-applying a merged patch aborts the build).
    local apply_diffusiongemma_patch=0
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_DIFFUSIONGEMMA_PR28054=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        apply_diffusiongemma_patch=1
    fi

    # NemotronH MTP (PR #27998) — gated like DSV4 by an explicit recipe
    # variable. Drop APPLY_NEMOTRONH_MTP_PR27998 the moment the PR lands in the
    # pinned SGLANG_REF (re-applying a merged patch fails the in-container
    # dry-run and aborts the build). Anchors on the same Dockerfile region as
    # the DSV4/gemma4 patches, so the two are mutually exclusive per recipe.
    local apply_nemotronh_mtp_patch=0
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_NEMOTRONH_MTP_PR27998=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        apply_nemotronh_mtp_patch=1
    fi

    # Qwen3.6 ModelOpt mixed NVFP4 (PR #27906) — gated like DSV4 by an explicit
    # recipe variable. Drop APPLY_QWEN36_MIXED_NVFP4_PR27906 the moment the PR
    # lands in the pinned SGLANG_REF (re-applying a merged patch fails the
    # in-container dry-run and aborts the build). UNLIKE the DSV4/NemotronH/gemma4
    # patches, dockerfile-qwen36-mixed-nvfp4.patch uses trailing-context-only and
    # therefore STACKS after them — the production recipe runs it together with
    # DSV4 (qwen36 dockerfile step 2f applies after dsv4 step 2c).
    local apply_qwen36_mixed_nvfp4_patch=0
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_QWEN36_MIXED_NVFP4_PR27906=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        apply_qwen36_mixed_nvfp4_patch=1
    fi

    # Qwen4-Exp / Qwen3.8-Flash-Next (PR #36497) — gated by an explicit recipe
    # variable, same as the others. This one is NOT an optimization: it is the
    # only implementation of the qwen4_exp architecture in existence, so
    # without it the built image refuses RadixArk/Qwen3.8-Flash-Next-NVFP4 at
    # load ("has no SGLang implementation"). Drop APPLY_QWEN4EXP_PR36497 the
    # moment the PR lands in the pinned SGLANG_REF (re-applying a merged patch
    # fails the in-container dry-run and aborts the build). Like the qwen36
    # dockerfile patch this one is trailing-context-only and therefore STACKS
    # after the dsv4 (2c) and qwen36 (2f) steps.
    # NOTE: the patch on disk is the branch squashed against a v0.5.18-era base
    # and does NOT apply to v0.5.19 (15 files with rejects), so the 0.5.19
    # recipe has this OFF. Re-enabling it needs a re-capture of the upstream
    # branch rebased onto the new ref, not just a flag flip.
    local apply_qwen4exp_patch=0
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_QWEN4EXP_PR36497=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        apply_qwen4exp_patch=1
    fi

    # Nemotron 3.5 Lightning speculative decoding (PR #36186, MERGED 2026-08-25)
    # bundled with its two DFlash2 prerequisites (#35371, #35496), gated by an
    # explicit recipe variable, same as the others. Like qwen4exp this is not an
    # optimization: v0.5.18 was tagged three days before #36186 merged, so
    # without it the DSPARK/DFLASH drafts for
    # nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 abort at backend setup
    # ("implements neither set_dspark_layers_to_capture nor
    # set_dflash_layers_to_capture"). Serving that target WITHOUT speculation
    # needs none of it. EXPIRED as of v0.5.19, which contains 41e7612dee: that
    # recipe sets the flag to 0 and the drafts are native there. The flag stays
    # for the 0.5.18 recipe only; re-applying merged code fails the in-container
    # dry-run and aborts.
    # Trailing-context-only dockerfile hunk, so it STACKS after 2c/2f/2h.
    local apply_nemotron35_spec_patch=0
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^APPLY_NEMOTRON35_SPEC_PR36186=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        apply_nemotron35_spec_patch=1
    fi

    # 1. Drop sgl-kernel source patches into the build context.
    # The Dockerfile COPY steps read from container-build/patches/ and the
    # in-container `patch` invocations are conditionally gated by the
    # APPLY_SGL_KERNEL_* build-args — we always copy the sgl-kernel files
    # so the build context is deterministic regardless of toggle state.
    # Gemma-4 source patches are copied only for the gemma4 recipe variant
    # because the matching dockerfile-gemma4-nvfp4.patch (which adds the
    # `RUN patch -p1 < /tmp/sglang-gemma4-*.patch` steps to the Dockerfile)
    # is itself gated by ${apply_gemma4_patches} below — copying the source
    # patch files in the non-gemma4 variant would have no effect but would
    # bloat the build context unnecessarily.
    mkdir -p container-build/patches
    # Source patches always copied (applied unconditionally in every build).
    # Includes sgl-kernel patches (CMakeLists / JIT header edits, gated at
    # build time by APPLY_SGL_KERNEL_* build-args) and the Gemma-4 MTP
    # cherry-pick of upstream PR #24436 (inert until --speculative-algorithm
    # FROZEN_KV_MTP or a gemma4_assistant drafter is loaded).
    # Patches always copied (Dockerfile patch step is itself gated by
    # build-args / version gates below — copying the file in regardless
    # keeps the build context deterministic).
    local always_source_patches=(
        sgl-kernel-sm121.patch
        sgl-kernel-sm121-debug.patch
        sgl-kernel-arch-prune.patch
        sgl-kernel-disable-fa3.patch
        sgl-kernel-skip-sm90-target.patch
        sgl-kernel-skip-flashmla.patch
    )
    # Gemma-4 MTP cherry-pick — version-gated. Copy only when we will
    # actually apply it, to avoid bloating the build context on 0.5.12+.
    local mtp_source_patches=(
        sglang-gemma4-mtp-pr24436.patch
    )
    local gemma4_source_patches=(
        sglang-gemma4-geglu-nan-clamp.patch
    )
    # DSV4 NVFP4 source patch (PR #25820 rebased onto v0.5.13) + TileLang 0.1.8
    # compat fix — both copied only when the recipe opts in via
    # APPLY_DSV4_NVFP4_PR25820=1, same rationale as the gemma4 patches.
    # The TileLang patch is folded into the same gate because it is only
    # needed for DSV4-Flash (tilelang_kernel.py is the DSA indexer path), and
    # dockerfile-dsv4-nvfp4.patch now adds both COPY+RUN steps.
    local dsv4_nvfp4_source_patches=(
        sglang-dsv4-nvfp4-pr25820.patch
        sglang-tilelang-018-indexer-compat.patch
    )
    # DSV4 EAGLE-MTP marlin branch (v0.5.14+ remainder, rebased standalone
    # against the now-native HybridFp8NvFp4Config) + the same TileLang 0.1.8
    # compat fix (unchanged file, listed again here since it must be copied
    # under THIS gate too — APPLY_DSV4_NVFP4_PR25820=0 on v0.5.14 means the
    # entry above is not copied). Copied only when the recipe opts in via
    # APPLY_DSV4_MTP_MARLIN_TILELANG=1.
    local dsv4_mtp_marlin_source_patches=(
        sglang-dsv4-mtp-marlin-v0.5.14.patch
        sglang-tilelang-018-indexer-compat.patch
    )
    # DiffusionGemma source patch (PR #28054) — copied only when the recipe
    # opts in, same rationale as the dsv4/gemma4 patches.
    local diffusiongemma_source_patches=(
        sglang-diffusiongemma-pr28054.patch
    )
    # NemotronH MTP source patch (PR #27998) — copied only when the recipe
    # opts in, same rationale as the dsv4/gemma4 patches.
    local nemotronh_mtp_source_patches=(
        sglang-nemotronh-mtp-pr27998.patch
    )
    # Qwen3.6 mixed NVFP4 source patch (PR #27906) — copied only when the recipe
    # opts in, same rationale as the dsv4/nemotronh patches.
    local qwen36_mixed_nvfp4_source_patches=(
        sglang-qwen36-mixed-nvfp4-pr27906.patch
    )
    # Qwen4-Exp source patch (PR #36497) — copied only when the recipe opts in,
    # same rationale as the dsv4/nemotronh/qwen36 patches. ~20k lines, by far
    # the largest source patch here; it is a whole model implementation.
    local qwen4exp_source_patches=(
        sglang-qwen4exp-pr36497.patch
    )
    # Nemotron 3.5 spec source patch (PR #36186 + #35371 + #35496 squashed into
    # one rebased-onto-v0.5.18 diff) — copied only when the recipe opts in.
    local nemotron35_spec_source_patches=(
        sglang-nemotron35-spec-pr36186.patch
    )
    local patches_to_copy=( "${always_source_patches[@]}" )
    if (( apply_gemma4_mtp_patch )); then
        patches_to_copy+=( "${mtp_source_patches[@]}" )
    fi
    if (( apply_gemma4_patches )); then
        patches_to_copy+=( "${gemma4_source_patches[@]}" )
    fi
    if (( apply_dsv4_nvfp4_patch )); then
        patches_to_copy+=( "${dsv4_nvfp4_source_patches[@]}" )
    fi
    if (( apply_dsv4_mtp_marlin_patch )); then
        patches_to_copy+=( "${dsv4_mtp_marlin_source_patches[@]}" )
    fi
    if (( apply_diffusiongemma_patch )); then
        patches_to_copy+=( "${diffusiongemma_source_patches[@]}" )
    fi
    if (( apply_nemotronh_mtp_patch )); then
        patches_to_copy+=( "${nemotronh_mtp_source_patches[@]}" )
    fi
    if (( apply_qwen36_mixed_nvfp4_patch )); then
        patches_to_copy+=( "${qwen36_mixed_nvfp4_source_patches[@]}" )
    fi
    if (( apply_qwen4exp_patch )); then
        patches_to_copy+=( "${qwen4exp_source_patches[@]}" )
    fi
    if (( apply_nemotron35_spec_patch )); then
        patches_to_copy+=( "${nemotron35_spec_source_patches[@]}" )
    fi
    # sgl-kernel patch variant: a main-ahead SGLANG_REF (post-v0.5.13) can drift
    # the sgl-kernel CMakeLists out from under the SM121 sgl-kernel patches (e.g.
    # the mscclpp link refactor that broke sgl-kernel-skip-sm90-target.patch on
    # commit 3a1417a). A recipe pinned forward sets SGL_KERNEL_MAINAHEAD=1; for
    # any patch that has a "<base>-mainahead.patch" sibling we then install THAT
    # under the canonical name, so the Dockerfile applies it transparently while
    # the v0.5.13 recipes keep using the originals.
    local sgl_kernel_variant=""
    if [[ -f "${PATCHES_DIR}/${RECIPE_NAME}.recipe" ]] \
        && grep -qE '^SGL_KERNEL_MAINAHEAD=1' "${PATCHES_DIR}/${RECIPE_NAME}.recipe"; then
        sgl_kernel_variant="-mainahead"
    fi
    # An explicit SGL_KERNEL_PATCH_VARIANT WINS over the -mainahead boolean: the
    # v0.5.17 variants already carry the mainahead content, so a recipe that sets
    # both (0.5.17 keeps SGL_KERNEL_MAINAHEAD=1 as documentation of provenance)
    # must not fall back to the older, wrong-path siblings. Validate up front —
    # a typo'd suffix would otherwise silently install the canonical patches and
    # only surface as a dry-run abort deep inside the container build.
    local sgl_kernel_variant_explicit
    sgl_kernel_variant_explicit="$(recipe_sgl_kernel_variant)"
    if [[ -n "${sgl_kernel_variant_explicit}" ]]; then
        sgl_kernel_variant="${sgl_kernel_variant_explicit}"
        local _v
        for _v in sgl-kernel-arch-prune sgl-kernel-disable-fa3 \
                  sgl-kernel-skip-sm90-target sgl-kernel-skip-flashmla; do
            [[ -f "${PATCHES_DIR}/${_v}${sgl_kernel_variant}.patch" ]] \
                || die "Recipe sets SGL_KERNEL_PATCH_VARIANT='${sgl_kernel_variant}' but ${_v}${sgl_kernel_variant}.patch does not exist"
        done
    fi
    # tilelang-compat variant: same install-under-canonical-name indirection as
    # the sgl-kernel -mainahead siblings above, but keyed on the recipe's
    # TILELANG_PATCH_VARIANT and scoped to that ONE patch (the -mainahead
    # mechanism is a blanket suffix and would wrongly claim other files).
    local tilelang_variant
    tilelang_variant="$(recipe_tilelang_variant)"
    if [[ -n "${tilelang_variant}" ]]; then
        [[ -f "${PATCHES_DIR}/sglang-tilelang-018-indexer-compat${tilelang_variant}.patch" ]] \
            || die "Recipe sets TILELANG_PATCH_VARIANT='${tilelang_variant}' but sglang-tilelang-018-indexer-compat${tilelang_variant}.patch does not exist"
    fi

    for p in "${patches_to_copy[@]}"; do
        local src="${PATCHES_DIR}/${p}"
        if [[ -n "${sgl_kernel_variant}" \
            && -f "${PATCHES_DIR}/${p%.patch}${sgl_kernel_variant}.patch" ]]; then
            src="${PATCHES_DIR}/${p%.patch}${sgl_kernel_variant}.patch"
        fi
        if [[ -n "${tilelang_variant}" \
            && "${p}" == "sglang-tilelang-018-indexer-compat.patch" ]]; then
            src="${PATCHES_DIR}/sglang-tilelang-018-indexer-compat${tilelang_variant}.patch"
        fi
        if [[ -f "${src}" ]]; then
            install -m 0644 "${src}" "container-build/patches/${p}"
            echo "Installed container-build/patches/${p} (from $(basename "${src}"))"
        fi
    done

    # 2. Patch the Dockerfile (adds `patch` apt-get dependency + COPY/RUN step).
    #    Dry-run first so any upstream drift fails early with a clear diagnostic
    #    rather than half-applying.
    echo "Applying dockerfile-sm121.patch..."
    patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-sm121.patch" \
        || die "Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-sm121.patch"
    patch -p1 < "${PATCHES_DIR}/dockerfile-sm121.patch"
    grep -q 'patches/sgl-kernel-sm121.patch' container-build/Dockerfile.sglang-nightly \
        || die "Dockerfile patch verification failed"
    echo "Dockerfile patched"

    # 2-kernels. Pin huggingface `kernels` to a transformers-5.x-compatible
    #     version (default 0.12.3). Workaround for transformers/integrations/
    #     hub_kernels.py:89 calling LayerRepository(...) without the revision/
    #     version arg that kernels>=0.13 now requires — SGLang startup fails
    #     with ValueError at first transformers.activations import.
    #     The patch adds an `ARG KERNELS_VERSION` + force-reinstall RUN step
    #     after the transformers install; recipe sets KERNELS_VERSION.
    #     Always applied — no-op when KERNELS_VERSION is empty in the recipe.
    if [[ -f "${PATCHES_DIR}/dockerfile-kernels-pin.patch" ]]; then
        echo "Applying dockerfile-kernels-pin.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-kernels-pin.patch" \
            || die "kernels-pin Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-kernels-pin.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-kernels-pin.patch"
        grep -q 'ARG KERNELS_VERSION' container-build/Dockerfile.sglang-nightly \
            || die "kernels-pin Dockerfile patch verification failed"
        echo "kernels-pin Dockerfile patched"
    fi

    # 2-jitcache. flashinfer >= 0.7.3 ships jit-cache as a meta package plus per-arch
    #     provider wheels; upstream's --no-deps install drops the providers, so
    #     every module JIT-compiles on first use. Adds the sm121a provider.
    #     Always applied; falls through when the recipe's flashinfer predates the
    #     split. See patches/dockerfile-flashinfer-jit-cache-sm121a.patch.
    if [[ -f "${PATCHES_DIR}/dockerfile-flashinfer-jit-cache-sm121a.patch" ]]; then
        echo "Applying dockerfile-flashinfer-jit-cache-sm121a.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-flashinfer-jit-cache-sm121a.patch" \
            || die "jit-cache-sm121a Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-flashinfer-jit-cache-sm121a.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-flashinfer-jit-cache-sm121a.patch"
        grep -q 'flashinfer-jit-cache-sm121a' container-build/Dockerfile.sglang-nightly \
            || die "jit-cache-sm121a Dockerfile patch verification failed"
        echo "jit-cache-sm121a Dockerfile patched"
    fi

    # 2-audio. Add an `ARG AUDIO_DEPS` + gated install RUN step (librosa etc.)
    #     for omni models that decode audio at runtime. Anchors on the kernels-pin
    #     block above, so it MUST run after it. Always applied — no-op when the
    #     recipe leaves AUDIO_DEPS empty. See patches/dockerfile-audio-deps.patch.
    if [[ -f "${PATCHES_DIR}/dockerfile-audio-deps.patch" ]]; then
        echo "Applying dockerfile-audio-deps.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-audio-deps.patch" \
            || die "audio-deps Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-audio-deps.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-audio-deps.patch"
        grep -q 'ARG AUDIO_DEPS' container-build/Dockerfile.sglang-nightly \
            || die "audio-deps Dockerfile patch verification failed"
        echo "audio-deps Dockerfile patched"
    fi

    # 2-cutlass. Add an `ARG CUTLASS_DSL_VERSION` + gated force-reinstall RUN
    #     step pinning nvidia-cutlass-dsl (+ its libs-base/libs-cu13 wheels) to
    #     an exact version. Root cause 2026-07-09: NVIDIA shipped different
    #     wheel content under the SAME 4.5.2 version — the newer variant's
    #     tvm_ffi_provider passes data=[] to an llvm.mlir_global_dtors() binding
    #     without that param → "ICE ... unexpected keyword argument 'data'" on
    #     every fresh CuTe-DSL JIT compile (flashinfer rmsnorm_cute in CUDA-graph
    #     warmup crashes ANY model). flashinfer pins only >=4.5.0, so rebuilds
    #     re-resolve this transitively. Anchors on the audio-deps block above,
    #     so it MUST run after it. Always applied — no-op when the recipe leaves
    #     CUTLASS_DSL_VERSION empty. See patches/dockerfile-cutlass-dsl-pin.patch.
    if [[ -f "${PATCHES_DIR}/dockerfile-cutlass-dsl-pin.patch" ]]; then
        echo "Applying dockerfile-cutlass-dsl-pin.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-cutlass-dsl-pin.patch" \
            || die "cutlass-dsl-pin Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-cutlass-dsl-pin.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-cutlass-dsl-pin.patch"
        grep -q 'ARG CUTLASS_DSL_VERSION' container-build/Dockerfile.sglang-nightly \
            || die "cutlass-dsl-pin Dockerfile patch verification failed"
        echo "cutlass-dsl-pin Dockerfile patched"
    fi

    # 2-accelerate. Add an `ARG ACCELERATE_DEPS` (default "accelerate") + gated
    #     install RUN step. SGLang's ModelOptModelLoader imports accelerate, which
    #     the upstream base image omits (GLM-5-NVFP4 + EAGLE/speculative-decode
    #     against a modelopt-quantized target need it). Baking it turns the
    #     sglang_launch.sh runtime `pip install accelerate` guard into a no-op.
    #     Anchors on the `# SM121 shared memory fix` block, so it MUST run AFTER
    #     the cutlass-dsl-pin block above (which inserts just above the same
    #     anchor). Always applied — recipe sets ACCELERATE_DEPS="" to opt out.
    #     See patches/dockerfile-accelerate.patch.
    if [[ -f "${PATCHES_DIR}/dockerfile-accelerate.patch" ]]; then
        echo "Applying dockerfile-accelerate.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-accelerate.patch" \
            || die "accelerate Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-accelerate.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-accelerate.patch"
        grep -q 'ARG ACCELERATE_DEPS' container-build/Dockerfile.sglang-nightly \
            || die "accelerate Dockerfile patch verification failed"
        echo "accelerate Dockerfile patched"
    fi

    # 2-dsv4. DeepSeek-V4-Flash FlashMLA sparse-decode kernel (sm_121a).
    #     Adds an ARG + RUN step in the builder (before the dist-packages split)
    #     that installs stock flash_mla and builds 0xSero/deepseek-v4-flash-sm120
    #     retargeted to DSV4_KERNEL_ARCH. The Dockerfile patch is applied
    #     unconditionally; the RUN itself is gated on DSV4_KERNEL_REPO (recipe
    #     sets it) and is FATAL (a build failure aborts the image — clear
    #     DSV4_KERNEL_REPO in the recipe to opt out).
    #     No source-patch copy needed — the kernel is git-cloned at build time.
    if [[ -f "${PATCHES_DIR}/dockerfile-dsv4-flashmla.patch" ]]; then
        echo "Applying dockerfile-dsv4-flashmla.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-dsv4-flashmla.patch" \
            || die "dsv4-flashmla Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-dsv4-flashmla.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-dsv4-flashmla.patch"
        grep -q 'DSV4_KERNEL_REPO' container-build/Dockerfile.sglang-nightly \
            || die "dsv4-flashmla Dockerfile patch verification failed"
        echo "dsv4-flashmla Dockerfile patched"
    fi

    # 2a. Gemma-4 MTP (PR #24436) Dockerfile patch — version-gated.
    #     Adds a COPY + RUN step that cherry-picks upstream PR #24436 into
    #     the SGLang source before `uv pip install ./python`. Inert for
    #     non-Gemma-4 workloads (the new files only activate when
    #     --speculative-algorithm FROZEN_KV_MTP or a Gemma-4 drafter is loaded).
    #     PR #24436 is merged into v0.5.12 — on that and later releases we
    #     skip the cherry-pick entirely (re-applying would fail).
    if (( apply_gemma4_mtp_patch )); then
        echo "Applying dockerfile-gemma4-mtp.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-gemma4-mtp.patch" \
            || die "Gemma-4 MTP Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-gemma4-mtp.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-gemma4-mtp.patch"
        grep -q 'sglang-gemma4-mtp-pr24436.patch' container-build/Dockerfile.sglang-nightly \
            || die "Gemma-4 MTP Dockerfile patch verification failed"
        echo "Gemma-4 MTP Dockerfile patched"
    else
        echo "Skipping dockerfile-gemma4-mtp.patch (recipe SGLANG_VERSION='${recipe_sglang_version}' >= 0.5.12 — PR #24436 already upstream)"
    fi

    # 2b. Gemma-4 NVFP4 Dockerfile patch — only for the gemma4 recipe variant.
    #     Adds COPY + apply step for PR #22928 (GEGLU activation + NaN clamp).
    #     PR #22929 (per-expert weight loading) was dropped 2026-06-19 — landed
    #     upstream. Stacks on top of the sm121 patch.
    if (( apply_gemma4_patches )); then
        echo "Applying dockerfile-gemma4-nvfp4.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-gemma4-nvfp4.patch" \
            || die "Gemma4 Dockerfile patch dry-run failed — regenerate dockerfile-gemma4-nvfp4.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-gemma4-nvfp4.patch"
        grep -q 'sglang-gemma4-geglu-nan-clamp.patch' container-build/Dockerfile.sglang-nightly \
            || die "Gemma4 Dockerfile patch verification failed"
        echo "Gemma4 Dockerfile patched"
    else
        echo "Skipping dockerfile-gemma4-nvfp4.patch (RECIPE_NAME='${RECIPE_NAME}' is not a gemma4 variant)"
    fi

    # 2c. DSV4 NVFP4 (PR #25820) Dockerfile patch — recipe-gated (see the
    #     apply_dsv4_nvfp4_patch determination above). Adds the COPY + RUN
    #     step that applies sglang-dsv4-nvfp4-pr25820.patch to the sglang
    #     source before `uv pip install ./python`. NOTE: anchors on the same
    #     Dockerfile region as the gemma4-nvfp4 patch — not combinable with
    #     a gemma4 recipe without regenerating the context (no such recipe
    #     exists; the dry-run below catches it if that ever changes).
    if (( apply_dsv4_nvfp4_patch )); then
        echo "Applying dockerfile-dsv4-nvfp4.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-dsv4-nvfp4.patch" \
            || die "DSV4 NVFP4 Dockerfile patch dry-run failed — regenerate dockerfile-dsv4-nvfp4.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-dsv4-nvfp4.patch"
        grep -q 'sglang-dsv4-nvfp4-pr25820.patch' container-build/Dockerfile.sglang-nightly \
            || die "DSV4 NVFP4 Dockerfile patch verification failed"
        echo "DSV4 NVFP4 Dockerfile patched"
    else
        echo "Skipping dockerfile-dsv4-nvfp4.patch (recipe does not set APPLY_DSV4_NVFP4_PR25820=1)"
    fi

    # 2c-bis. DSV4 EAGLE-MTP marlin + TileLang 0.1.8 compat Dockerfile patch —
    #     recipe-gated (see the apply_dsv4_mtp_marlin_patch determination
    #     above). v0.5.14+ remainder of 2c above: applies the small marlin
    #     draft-MoE branch on top of the now-native HybridFp8NvFp4Config, plus
    #     the still-needed TileLang 0.1.8 indexer compat fix. Same anchor as
    #     2c/2b — not combinable with a gemma4 or the pre-merge DSV4 recipe
    #     without regenerating context (the dry-run below catches it).
    if (( apply_dsv4_mtp_marlin_patch )); then
        echo "Applying dockerfile-dsv4-mtp-marlin-tilelang.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-dsv4-mtp-marlin-tilelang.patch" \
            || die "DSV4 MTP marlin/tilelang Dockerfile patch dry-run failed — regenerate dockerfile-dsv4-mtp-marlin-tilelang.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-dsv4-mtp-marlin-tilelang.patch"
        grep -q 'sglang-dsv4-mtp-marlin-v0.5.14.patch' container-build/Dockerfile.sglang-nightly \
            || die "DSV4 MTP marlin/tilelang Dockerfile patch verification failed"
        echo "DSV4 MTP marlin/tilelang Dockerfile patched"
    else
        echo "Skipping dockerfile-dsv4-mtp-marlin-tilelang.patch (recipe does not set APPLY_DSV4_MTP_MARLIN_TILELANG=1)"
    fi

    # 2d. NemotronH MTP (PR #27998) Dockerfile patch — recipe-gated (see the
    #     apply_nemotronh_mtp_patch determination above). Adds the COPY + RUN
    #     step that applies sglang-nemotronh-mtp-pr27998.patch to the sglang
    #     source before `uv pip install ./python`. NOTE: anchors on the same
    #     Dockerfile region as the dsv4/gemma4 patches — mutually exclusive per
    #     recipe; the dry-run below catches it if that ever changes.
    if (( apply_nemotronh_mtp_patch )); then
        echo "Applying dockerfile-nemotronh-mtp.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-nemotronh-mtp.patch" \
            || die "NemotronH MTP Dockerfile patch dry-run failed — regenerate dockerfile-nemotronh-mtp.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-nemotronh-mtp.patch"
        grep -q 'sglang-nemotronh-mtp-pr27998.patch' container-build/Dockerfile.sglang-nightly \
            || die "NemotronH MTP Dockerfile patch verification failed"
        echo "NemotronH MTP Dockerfile patched"
    else
        echo "Skipping dockerfile-nemotronh-mtp.patch (recipe does not set APPLY_NEMOTRONH_MTP_PR27998=1)"
    fi

    # 2e. DiffusionGemma (PR #28054) Dockerfile patch — recipe-gated (see the
    #     apply_diffusiongemma_patch determination above). Adds the COPY + RUN
    #     step that applies sglang-diffusiongemma-pr28054.patch. NOTE: this patch
    #     ANCHORS AFTER the gemma4-nvfp4 block, so it requires a *gemma4* recipe
    #     variant (the gemma4 patch must run first); the dry-run below catches a
    #     missing anchor.
    if (( apply_diffusiongemma_patch )); then
        echo "Applying dockerfile-diffusiongemma.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-diffusiongemma.patch" \
            || die "DiffusionGemma Dockerfile patch dry-run failed — needs a gemma4 variant / regenerate dockerfile-diffusiongemma.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-diffusiongemma.patch"
        grep -q 'sglang-diffusiongemma-pr28054.patch' container-build/Dockerfile.sglang-nightly \
            || die "DiffusionGemma Dockerfile patch verification failed"
        echo "DiffusionGemma Dockerfile patched"
    else
        echo "Skipping dockerfile-diffusiongemma.patch (recipe does not set APPLY_DIFFUSIONGEMMA_PR28054=1)"
    fi

    # 2f. Qwen3.6 mixed NVFP4 (PR #27906) Dockerfile patch — recipe-gated (see the
    #     apply_qwen36_mixed_nvfp4_patch determination above). Adds the COPY + RUN
    #     step that applies sglang-qwen36-mixed-nvfp4-pr27906.patch to the sglang
    #     source before `uv pip install ./python`. This patch uses trailing-context-
    #     only, so it STACKS after the dsv4 step (2c) when both are enabled in the
    #     production recipe — and also applies standalone. Must run AFTER 2c.
    if (( apply_qwen36_mixed_nvfp4_patch )); then
        echo "Applying dockerfile-qwen36-mixed-nvfp4.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-qwen36-mixed-nvfp4.patch" \
            || die "Qwen3.6 mixed NVFP4 Dockerfile patch dry-run failed — regenerate dockerfile-qwen36-mixed-nvfp4.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-qwen36-mixed-nvfp4.patch"
        grep -q 'sglang-qwen36-mixed-nvfp4-pr27906.patch' container-build/Dockerfile.sglang-nightly \
            || die "Qwen3.6 mixed NVFP4 Dockerfile patch verification failed"
        echo "Qwen3.6 mixed NVFP4 Dockerfile patched"
    else
        echo "Skipping dockerfile-qwen36-mixed-nvfp4.patch (recipe does not set APPLY_QWEN36_MIXED_NVFP4_PR27906=1)"
    fi

    # 2h. Qwen4-Exp / Qwen3.8-Flash-Next (PR #36497) Dockerfile patch — recipe-
    #     gated (see the apply_qwen4exp_patch determination above). Adds the
    #     COPY + RUN step that applies sglang-qwen4exp-pr36497.patch to the
    #     sglang source before `uv pip install ./python`. Trailing-context-only,
    #     so it STACKS after 2c (dsv4) and 2f (qwen36) and must run AFTER both.
    #     This patch is what makes the qwen4_exp architecture exist at all; the
    #     GB10-specific QSA decode fixes are a RUNTIME patch instead
    #     (roles/k8s_dgx/files/sglang_patches/p65_qsa_sm121_sparse_decode.py),
    #     so an image from this step alone still crashes at backend init on a
    #     Spark. Verify the pair with scripts/verify_sglang_image.sh.
    if (( apply_qwen4exp_patch )); then
        echo "Applying dockerfile-qwen4exp.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-qwen4exp.patch" \
            || die "Qwen4-Exp Dockerfile patch dry-run failed — regenerate dockerfile-qwen4exp.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-qwen4exp.patch"
        grep -q 'sglang-qwen4exp-pr36497.patch' container-build/Dockerfile.sglang-nightly \
            || die "Qwen4-Exp Dockerfile patch verification failed"
        echo "Qwen4-Exp Dockerfile patched"
    else
        echo "Skipping dockerfile-qwen4exp.patch (recipe does not set APPLY_QWEN4EXP_PR36497=1)"
    fi

    # 2i. Nemotron 3.5 Lightning speculative decoding (PR #36186 + the DFlash2
    #     prerequisites #35371/#35496) Dockerfile patch — recipe-gated (see the
    #     apply_nemotron35_spec_patch determination above). Adds the COPY + RUN
    #     step that applies sglang-nemotron35-spec-pr36186.patch to the sglang
    #     source before `uv pip install ./python`. Trailing-context-only, so it
    #     STACKS after 2c (dsv4), 2f (qwen36) and 2h (qwen4exp) and must run
    #     AFTER all three.
    if (( apply_nemotron35_spec_patch )); then
        echo "Applying dockerfile-nemotron35-spec.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-nemotron35-spec.patch" \
            || die "Nemotron 3.5 spec Dockerfile patch dry-run failed — regenerate dockerfile-nemotron35-spec.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-nemotron35-spec.patch"
        grep -q 'sglang-nemotron35-spec-pr36186.patch' container-build/Dockerfile.sglang-nightly \
            || die "Nemotron 3.5 spec Dockerfile patch verification failed"
        echo "Nemotron 3.5 spec Dockerfile patched"
    else
        echo "Skipping dockerfile-nemotron35-spec.patch (recipe does not set APPLY_NEMOTRON35_SPEC_PR36186=1)"
    fi

    # 2g. Floor-pin huggingface_hub (ARG HF_HUB_MIN_VERSION + gated uv pip
    #     install at the very END of the builder stage). Guards the Xet
    #     gated-repo download bug: hub's tree cache passed a redacted xetHash
    #     placeholder to hf_xet ("Unable to parse string as hex hash value"),
    #     killing every fresh snapshot_download of a gated model. Fixed in
    #     huggingface_hub v1.26.0; nothing in the build pins hub, so without a
    #     floor a rebuild can re-resolve back into the broken 1.2x window once
    #     the HF_HUB_DISABLE_XET=1 workaround is dropped. See
    #     patches/dockerfile-hf-hub-floor.patch + FIXED_UPSTREAM_HF_XET_BUG.md.
    #     Always applied — no-op when the recipe leaves HF_HUB_MIN_VERSION
    #     empty. MUST run LAST: the hunk is trailing-context-only on the
    #     dist-packages split so the floor install stays the final pip action in
    #     the builder stage (an earlier one could be undone by a later resolve).
    if [[ -f "${PATCHES_DIR}/dockerfile-hf-hub-floor.patch" ]]; then
        echo "Applying dockerfile-hf-hub-floor.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-hf-hub-floor.patch" \
            || die "hf-hub-floor Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-hf-hub-floor.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-hf-hub-floor.patch"
        grep -q 'ARG HF_HUB_MIN_VERSION' container-build/Dockerfile.sglang-nightly \
            || die "hf-hub-floor Dockerfile patch verification failed"
        echo "hf-hub-floor Dockerfile patched"
    fi

    # 2h. Exact-pin tokenizers (ARG TOKENIZERS_VERSION + gated uv pip install,
    #     after the hub floor and therefore the last pip action of the builder
    #     stage). SGLang v0.5.19 pins tokenizers==0.22.2 because 0.23.0rc0 breaks
    #     transformers' CLIPTokenizer, but the build does not honour that pin:
    #     missing_deps.py compares presence and not version, and the late
    #     transformers step installs with --pre, which lets pip resolve the RC
    #     inside transformers' own tokenizers>=0.22.0,<=0.23.0 range. The
    #     0.5.19-sm121 image built 2026-09-11 shipped 0.23.0-rc0 for that reason.
    #     See patches/dockerfile-tokenizers-pin.patch.
    #     Always applied — no-op when the recipe leaves TOKENIZERS_VERSION empty.
    #     MUST run after hf-hub-floor: both hunks are trailing-context-only on
    #     the dist-packages split, so the LAST one applied ends up closest to it.
    if [[ -f "${PATCHES_DIR}/dockerfile-tokenizers-pin.patch" ]]; then
        echo "Applying dockerfile-tokenizers-pin.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-tokenizers-pin.patch" \
            || die "tokenizers-pin Dockerfile patch dry-run failed — upstream Dockerfile drifted; regenerate dockerfile-tokenizers-pin.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-tokenizers-pin.patch"
        grep -q 'ARG TOKENIZERS_VERSION' container-build/Dockerfile.sglang-nightly \
            || die "tokenizers-pin Dockerfile patch verification failed"
        echo "tokenizers-pin Dockerfile patched"
    fi

    # 2i. Exact-pin xgrammar + sentencepiece (ARG XGRAMMAR_VERSION /
    #     SENTENCEPIECE_VERSION + gated uv pip install). SGLang v0.5.21 pins
    #     xgrammar==0.2.7 and sentencepiece==0.2.1, but the upstream Dockerfile
    #     installs xgrammar unpinned and missing_deps.py checks presence only.
    #     See patches/dockerfile-xgrammar-sentencepiece-pin.patch.
    #     Always applied, no-op when the recipe leaves both versions empty.
    #     MUST run after tokenizers-pin (trailing-context-only on the split).
    if [[ -f "${PATCHES_DIR}/dockerfile-xgrammar-sentencepiece-pin.patch" ]]; then
        echo "Applying dockerfile-xgrammar-sentencepiece-pin.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-xgrammar-sentencepiece-pin.patch" \
            || die "xgrammar-sentencepiece-pin Dockerfile patch dry-run failed, upstream Dockerfile drifted; regenerate dockerfile-xgrammar-sentencepiece-pin.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-xgrammar-sentencepiece-pin.patch"
        grep -q 'ARG XGRAMMAR_VERSION' container-build/Dockerfile.sglang-nightly \
            || die "xgrammar-sentencepiece-pin Dockerfile patch verification failed"
        echo "xgrammar-sentencepiece-pin Dockerfile patched"
    fi

    # dgxarley: drop flashinfer trtllm-gen cubins (sm100/103/107 only) in the builder; inert unless recipe PRUNE_FLASHINFER_TRTLLM_CUBINS=1.
    if [[ -f "${PATCHES_DIR}/dockerfile-sglang-prune-trtllm-cubins.patch" ]]; then
        echo "Applying dockerfile-sglang-prune-trtllm-cubins.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-sglang-prune-trtllm-cubins.patch" \
            || die "prune-trtllm-cubins Dockerfile patch dry-run failed, regenerate dockerfile-sglang-prune-trtllm-cubins.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-sglang-prune-trtllm-cubins.patch"
        grep -q 'ARG PRUNE_FLASHINFER_TRTLLM_CUBINS' container-build/Dockerfile.sglang-nightly \
            || die "prune-trtllm-cubins Dockerfile patch verification failed"
        echo "prune-trtllm-cubins Dockerfile patched"
    fi

    # dgxarley: pin triton (recipe TRITON_VERSION); MUST follow prune-trtllm-cubins (anchors on its block).
    if [[ -f "${PATCHES_DIR}/dockerfile-triton-pin.patch" ]]; then
        echo "Applying dockerfile-triton-pin.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-triton-pin.patch" \
            || die "triton-pin Dockerfile patch dry-run failed, regenerate dockerfile-triton-pin.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-triton-pin.patch"
        grep -q 'ARG TRITON_VERSION' container-build/Dockerfile.sglang-nightly \
            || die "triton-pin Dockerfile patch verification failed"
        echo "triton-pin Dockerfile patched"
    fi

    # dgxarley: swap orjson for meteorjson (recipe METEORJSON_VERSION); MUST follow triton-pin (anchors on its block).
    if [[ -f "${PATCHES_DIR}/dockerfile-meteorjson.patch" ]]; then
        echo "Applying dockerfile-meteorjson.patch..."
        patch --dry-run -p1 < "${PATCHES_DIR}/dockerfile-meteorjson.patch" \
            || die "meteorjson Dockerfile patch dry-run failed, regenerate dockerfile-meteorjson.patch"
        patch -p1 < "${PATCHES_DIR}/dockerfile-meteorjson.patch"
        grep -q 'ARG METEORJSON_VERSION' container-build/Dockerfile.sglang-nightly \
            || die "meteorjson Dockerfile patch verification failed"
        echo "meteorjson Dockerfile patched"
    fi

    # 3. Drop in the recipe file. run_build() parses it inline and calls
    #    `podman build` directly, bypassing container-build/build-image.sh
    #    (which uses `docker buildx build` — podman has no buildx subcommand).
    install -m 0644 "${PATCHES_DIR}/${RECIPE_NAME}.recipe" \
        "container-recipes/${RECIPE_NAME}.recipe"
    echo "Installed container-recipes/${RECIPE_NAME}.recipe"

    # 4. Defense-in-depth: also patch build-image.sh to replace
    #    `docker buildx build` with `docker build`. Our run_build() bypasses
    #    build-image.sh entirely, so this is not strictly required — but the
    #    patched clone is then also usable for any other recipe via podman,
    #    and re-runs of this script hard-reset the branch so there's no
    #    accumulation cost.
    echo "Applying build-image-sh-podman.patch..."
    patch --dry-run -p1 < "${PATCHES_DIR}/build-image-sh-podman.patch" \
        || die "build-image.sh patch dry-run failed — upstream build-image.sh drifted; regenerate build-image-sh-podman.patch"
    patch -p1 < "${PATCHES_DIR}/build-image-sh-podman.patch"
    grep -q '^BUILD_CMD=(docker build)$' container-build/build-image.sh \
        || die "build-image.sh patch verification failed"
    echo "build-image.sh patched"
}

# ============================================================================
# Build via remote podman socket
# ============================================================================

run_build() {
    log "Running podman build on '${PODMAN_CONNECTION}' (60–90 minutes expected)"
    cd "${CUDA_CONTAINERS_DIR}"

    # Source the recipe in a subshell so we can read the build-time values
    # without polluting our own environment, then pass them as --build-arg.
    # The script's own IMAGE_TAG is verified against the recipe for consistency.
    local recipe_file="container-recipes/${RECIPE_NAME}.recipe"
    [[ -f "${recipe_file}" ]] || die "Recipe not found: ${recipe_file}"

    local R_DOCKERFILE R_TARGET R_BASE_IMAGE R_FLASHINFER_VERSION
    local R_TRANSFORMERS_VERSION R_KERNELS_VERSION R_CUTLASS_DSL_VERSION R_AUDIO_DEPS R_ACCELERATE_DEPS R_HF_HUB_MIN_VERSION R_TOKENIZERS_VERSION R_XGRAMMAR_VERSION R_SENTENCEPIECE_VERSION R_SGLANG_VERSION R_SGLANG_REF R_IMAGE_TAG
    local R_FLASH_MLA_REPO R_FLASH_MLA_REF R_DSV4_KERNEL_REPO R_DSV4_KERNEL_REF R_DSV4_KERNEL_ARCH
    # shellcheck disable=SC1090
    source <(
        set -a
        # shellcheck disable=SC1090
        source "${recipe_file}"
        echo "R_DOCKERFILE='${DOCKERFILE}'"
        echo "R_TARGET='${TARGET}'"
        echo "R_BASE_IMAGE='${BASE_IMAGE}'"
        echo "R_FLASHINFER_VERSION='${FLASHINFER_VERSION}'"
        echo "R_TRANSFORMERS_VERSION='${TRANSFORMERS_VERSION}'"
        echo "R_KERNELS_VERSION='${KERNELS_VERSION:-}'"
        echo "R_CUTLASS_DSL_VERSION='${CUTLASS_DSL_VERSION:-}'"
        echo "R_AUDIO_DEPS='${AUDIO_DEPS:-}'"
        # default-on: `-` (not `:-`) so an unset recipe still bakes accelerate,
        # while an explicit ACCELERATE_DEPS="" in a recipe opts out (stays empty).
        echo "R_ACCELERATE_DEPS='${ACCELERATE_DEPS-accelerate}'"
        echo "R_HF_HUB_MIN_VERSION='${HF_HUB_MIN_VERSION:-}'"
        echo "R_TOKENIZERS_VERSION='${TOKENIZERS_VERSION:-}'"
        echo "R_XGRAMMAR_VERSION='${XGRAMMAR_VERSION:-}'"
        echo "R_SENTENCEPIECE_VERSION='${SENTENCEPIECE_VERSION:-}'"
        echo "R_SGLANG_VERSION='${SGLANG_VERSION}'"
        echo "R_SGLANG_REF='${SGLANG_REF}'"
        echo "R_FLASH_MLA_REPO='${FLASH_MLA_REPO:-}'"
        echo "R_FLASH_MLA_REF='${FLASH_MLA_REF:-}'"
        echo "R_DSV4_KERNEL_REPO='${DSV4_KERNEL_REPO:-}'"
        echo "R_DSV4_KERNEL_REF='${DSV4_KERNEL_REF:-main}'"
        echo "R_DSV4_KERNEL_ARCH='${DSV4_KERNEL_ARCH:-}'"
        echo "R_IMAGE_TAG='${IMAGE_TAG}'"
    )

    if [[ "${R_IMAGE_TAG}" != "${IMAGE_TAG}" ]]; then
        die "Recipe IMAGE_TAG (${R_IMAGE_TAG}) does not match script IMAGE_TAG (${IMAGE_TAG})"
    fi

    # CORE sm121 JIT-header patch: recipe knob (default 1) unless --no-sm121-core
    # forced it off. The sm121-debug patch stacks on it, so it cannot survive
    # alone; downgrade it with a warning rather than failing the build.
    APPLY_SM121_CORE="$(recipe_value APPLY_SGL_KERNEL_SM121)"
    APPLY_SM121_CORE="${APPLY_SM121_CORE:-1}"
    if [[ -n "${APPLY_SM121_CORE_OVERRIDE}" ]]; then
        APPLY_SM121_CORE="${APPLY_SM121_CORE_OVERRIDE}"
    fi
    if [[ "${APPLY_SM121_CORE}" != "1" ]] && (( APPLY_SM121_DEBUG )); then
        warn "sm121-debug patch stacks on the core sm121 patch, which is disabled — skipping the debug patch too"
        APPLY_SM121_DEBUG=0
    fi

    # Resolve the effective BASE_IMAGE once (may already be populated from
    # ensure_base_image_present). If nothing overrode the recipe, fall back
    # to the recipe's BASE_IMAGE value so the --build-arg is always set.
    resolve_base_image
    local effective_base_image="${EFFECTIVE_BASE_IMAGE:-${R_BASE_IMAGE}}"
    local effective_base_source="${BASE_IMAGE_SOURCE:-script default (xomoxcc)}"

    # Where the sgl-kernel tree sits inside the checkout. Recipe knob with a
    # default that reproduces the pre-v0.5.17 layout, so this is a no-op for
    # every older recipe. Must match the path carried by the CMakeLists patch
    # variants selected via SGL_KERNEL_PATCH_VARIANT in apply_patches().
    local effective_sgl_kernel_dir
    effective_sgl_kernel_dir="$(recipe_sgl_kernel_dir)"

    echo "Recipe values:"
    echo "  DOCKERFILE           = ${R_DOCKERFILE}"
    echo "  TARGET               = ${R_TARGET}"
    echo "  BASE_IMAGE (recipe)  = ${R_BASE_IMAGE}"
    echo "  BASE_IMAGE (in use)  = ${effective_base_image}  [${effective_base_source}]"
    echo "  FLASHINFER_VERSION   = ${R_FLASHINFER_VERSION}"
    echo "  TRANSFORMERS_VERSION = ${R_TRANSFORMERS_VERSION}"
    echo "  KERNELS_VERSION      = ${R_KERNELS_VERSION:-<unset, skipped>}"
    echo "  CUTLASS_DSL_VERSION  = ${R_CUTLASS_DSL_VERSION:-<unset, skipped>}"
    echo "  AUDIO_DEPS           = ${R_AUDIO_DEPS:-<unset, skipped>}"
    echo "  ACCELERATE_DEPS      = ${R_ACCELERATE_DEPS:-<empty, opted out>}"
    echo "  HF_HUB_MIN_VERSION   = ${R_HF_HUB_MIN_VERSION:-<unset, hub left as resolved>}"
    echo "  TOKENIZERS_VERSION   = ${R_TOKENIZERS_VERSION:-<unset, tokenizers left as resolved>}"
    echo "  XGRAMMAR_VERSION     = ${R_XGRAMMAR_VERSION:-<unset, xgrammar left as resolved>}"
    echo "  SENTENCEPIECE_VERSION= ${R_SENTENCEPIECE_VERSION:-<unset, sentencepiece left as resolved>}"
    echo "  SGLANG_VERSION       = ${R_SGLANG_VERSION}"
    echo "  SGLANG_REF           = ${R_SGLANG_REF}"
    echo "  FLASH_MLA_REPO       = ${R_FLASH_MLA_REPO:-<unset>}"
    echo "  FLASH_MLA_REF        = ${R_FLASH_MLA_REF:-<unset>}"
    echo "  DSV4_KERNEL_REPO     = ${R_DSV4_KERNEL_REPO:-<unset, V4 FlashMLA kernel skipped>}"
    echo "  DSV4_KERNEL_REF      = ${R_DSV4_KERNEL_REF:-main}"
    echo "  DSV4_KERNEL_ARCH     = ${R_DSV4_KERNEL_ARCH:-<unset>}"
    echo "  IMAGE_TAG            = ${IMAGE_TAG}"
    echo "  BUILD_JOBS           = ${BUILD_JOBS} (overrides Dockerfile ARG default of 2)"
    echo "  SGL_KERNEL_DIR       = ${effective_sgl_kernel_dir}  (recipe SGL_KERNEL_DIR; v0.5.17+ relocated the tree)"
    echo "  sgl-kernel patches:"
    echo "    sm121 JIT kernel   = $([ "${APPLY_SM121_CORE}" = "1" ] && echo APPLY || echo 'skip  (target removed upstream by PR #30448 on SGLang >= v0.5.16)')  (recipe APPLY_SGL_KERNEL_SM121 / --no-sm121-core)"
    echo "    sm121-debug        = $([ ${APPLY_SM121_DEBUG} -eq 1 ] && echo APPLY || echo skip)  (--sm121-debug opts in; runtime-gated by SGL_SM121_DEBUG_CUTLASS env)"
    echo "    arch-prune         = $([ ${APPLY_ARCH_PRUNE} -eq 1 ] && echo APPLY || echo skip)  (--no-arch-prune opts out)"
    echo "    disable-fa3        = $([ ${APPLY_DISABLE_FA3} -eq 1 ] && echo APPLY || echo skip)  (--keep-fa3 opts out)"
    echo "    skip-sm90-target   = $([ ${APPLY_SKIP_SM90_TARGET} -eq 1 ] && echo APPLY || echo skip)  (--keep-sm90-target opts out)"
    echo "    skip-flashmla      = $([ ${APPLY_SKIP_FLASHMLA} -eq 1 ] && echo APPLY || echo skip)  (--keep-flashmla opts out)"
    echo "  source patches (in apply_patches stage on x86):"
    echo "    gemma4-mtp PR24436 = (handled in apply_patches() — version-gated, see log above)"
    echo "    dsv4-nvfp4 PR25820 = (handled in apply_patches() — recipe-gated via APPLY_DSV4_NVFP4_PR25820, see log above)"
    echo "    tilelang-018-compat= (handled in apply_patches() — folded into APPLY_DSV4_NVFP4_PR25820 gate, see log above)"
    echo "    tilelang variant   = $(recipe_tilelang_variant || true)  (empty = canonical file; recipe TILELANG_PATCH_VARIANT)"
    echo "    sgl-kernel variant = $(recipe_sgl_kernel_variant || true)  (empty = -mainahead/canonical; recipe SGL_KERNEL_PATCH_VARIANT)"

    # The build context is container-build/ (contains Dockerfile + patches/
    # subdir). Podman streams it to the remote build host over the socket;
    # the build runs natively on arm64 and the result lands in the remote
    # host's local image store.
    echo "  PRUNE_FLASHINFER_TRTLLM_CUBINS = $(recipe_value PRUNE_FLASHINFER_TRTLLM_CUBINS || true)"
    echo "  TRITON_VERSION       = $(recipe_value TRITON_VERSION || true)"
    echo "  METEORJSON_VERSION   = $(recipe_value METEORJSON_VERSION || true)"
    podman --connection "${PODMAN_CONNECTION}" build \
        -f "container-build/${R_DOCKERFILE}" \
        --target "${R_TARGET}" \
        --build-arg "PRUNE_FLASHINFER_TRTLLM_CUBINS=$(recipe_value PRUNE_FLASHINFER_TRTLLM_CUBINS || true)" \
        --build-arg "TRITON_VERSION=$(recipe_value TRITON_VERSION || true)" \
        --build-arg "METEORJSON_VERSION=$(recipe_value METEORJSON_VERSION || true)" \
        --build-arg "BASE_IMAGE=${effective_base_image}" \
        --build-arg "FLASHINFER_VERSION=${R_FLASHINFER_VERSION}" \
        --build-arg "TRANSFORMERS_VERSION=${R_TRANSFORMERS_VERSION}" \
        --build-arg "KERNELS_VERSION=${R_KERNELS_VERSION:-}" \
        --build-arg "CUTLASS_DSL_VERSION=${R_CUTLASS_DSL_VERSION:-}" \
        --build-arg "AUDIO_DEPS=${R_AUDIO_DEPS:-}" \
        --build-arg "ACCELERATE_DEPS=${R_ACCELERATE_DEPS}" \
        --build-arg "HF_HUB_MIN_VERSION=${R_HF_HUB_MIN_VERSION:-}" \
        --build-arg "TOKENIZERS_VERSION=${R_TOKENIZERS_VERSION:-}" \
        --build-arg "XGRAMMAR_VERSION=${R_XGRAMMAR_VERSION:-}" \
        --build-arg "SENTENCEPIECE_VERSION=${R_SENTENCEPIECE_VERSION:-}" \
        --build-arg "SGLANG_VERSION=${R_SGLANG_VERSION}" \
        --build-arg "SGLANG_REF=${R_SGLANG_REF}" \
        --build-arg "FLASH_MLA_REPO=${R_FLASH_MLA_REPO:-}" \
        --build-arg "FLASH_MLA_REF=${R_FLASH_MLA_REF:-}" \
        --build-arg "DSV4_KERNEL_REPO=${R_DSV4_KERNEL_REPO:-}" \
        --build-arg "DSV4_KERNEL_REF=${R_DSV4_KERNEL_REF:-main}" \
        --build-arg "DSV4_KERNEL_ARCH=${R_DSV4_KERNEL_ARCH:-}" \
        --build-arg "BUILD_JOBS=${BUILD_JOBS}" \
        --build-arg "APPLY_SGL_KERNEL_ARCH_PRUNE=${APPLY_ARCH_PRUNE}" \
        --build-arg "APPLY_SGL_KERNEL_DISABLE_FA3=${APPLY_DISABLE_FA3}" \
        --build-arg "APPLY_SGL_KERNEL_SKIP_SM90_TARGET=${APPLY_SKIP_SM90_TARGET}" \
        --build-arg "APPLY_SGL_KERNEL_SKIP_FLASHMLA=${APPLY_SKIP_FLASHMLA}" \
        --build-arg "SGL_KERNEL_DIR=${effective_sgl_kernel_dir}" \
        --build-arg "APPLY_SGL_KERNEL_SM121=${APPLY_SM121_CORE}" \
        --build-arg "APPLY_SGL_KERNEL_SM121_DEBUG=${APPLY_SM121_DEBUG}" \
        -t "${IMAGE_TAG}" \
        -t "docker.io/${IMAGE_TAG}" \
        container-build/

    if ! podman --connection "${PODMAN_CONNECTION}" image exists "docker.io/${IMAGE_TAG}"; then
        die "Build finished but docker.io/${IMAGE_TAG} not present in remote image store — check podman build output above"
    fi
    echo "Remote build complete: ${IMAGE_TAG} (also tagged as docker.io/${IMAGE_TAG})"
}

# ============================================================================
# Patch-set acceptance gate (runs on the build host, before transfer + push)
# ============================================================================

run_verify() {
    if (( VERIFY_IMAGE == 0 )); then
        log "Skipping patch-set acceptance gate (--no-verify)"
        warn "Image is UNVERIFIED — do not promote it without running:"
        warn "  ${VERIFY_SCRIPT##*/} docker.io/${IMAGE_TAG} ${PODMAN_CONNECTION}"
        return
    fi

    log "Patch-set acceptance gate on ${PODMAN_CONNECTION}"

    # Deliberately the docker.io/ FQN: that is the tag run_build asserts exists
    # in the remote store, and a bare short name would send podman through
    # short-name resolution instead of hitting the freshly built image.
    #
    # No `|| true` — a failure here MUST abort the run. The gate sits before
    # transfer_image_from_remote and run_push precisely so a broken image costs
    # a minute of CPU instead of a 15-minute transfer plus a public push that
    # then has to be retracted.
    if ! "${VERIFY_SCRIPT}" "docker.io/${IMAGE_TAG}" "${PODMAN_CONNECTION}"; then
        cat >&2 <<EOF

The image built, but the patch-set acceptance gate FAILED (see above).
Nothing has been transferred to this host and nothing has been pushed.

The image is still in ${PODMAN_CONNECTION}'s podman store as
docker.io/${IMAGE_TAG}, so you can inspect it without rebuilding:

  scripts/verify_sglang_image.sh docker.io/${IMAGE_TAG} ${PODMAN_CONNECTION}

ANCHOR-DRIFT means a runtime patch under roles/k8s_dgx/files/sglang_patches/
no longer finds its anchor — the fix silently stops happening. A model-registry
regression means a patched/generated module is unimportable, which takes the
affected model classes out of SGLang with no top-level warning at runtime.
Both are fixed in the patch set, not in the image: correct the patch, then
rerun this script (the layer cache makes the rebuild cheap).

To promote anyway (you should not), rerun with --no-verify.
EOF
        die "Acceptance gate failed for ${IMAGE_TAG} — not transferring, not pushing"
    fi
}

# ============================================================================
# Transfer built image from remote to local
# ============================================================================

transfer_image_from_remote() {
    log "Copying docker.io/${IMAGE_TAG} from ${PODMAN_CONNECTION} to local image store"

    # If an older local copy exists under any of the possible tags, remove
    # it first so the save→load pipeline doesn't silently keep stale layers
    # around. `localhost/` is included because `podman load` of a short-name
    # RepoTag normalizes the reference to `localhost/...` — that tag would
    # otherwise linger across runs and keep old image layers dangling.
    podman image rm "${IMAGE_TAG}" 2>/dev/null || true
    podman image rm "docker.io/${IMAGE_TAG}" 2>/dev/null || true
    podman image rm "localhost/${IMAGE_TAG}" 2>/dev/null || true

    # Stream save → load so pv can show progress. Use the docker.io/ FQN
    # so the loaded image lands under the same name the downstream tools
    # (containerd, ansible, k3s) expect.
    #
    # Image size comes from `podman image inspect --format '{{.Size}}'` and
    # is passed to pv as -s so the progress bar can compute percent + ETA.
    # The raw byte total is echoed first — pv's -ptebar format does not
    # print the absolute target itself, only the running count and percent,
    # so without this line the user has no way to tell up-front how big
    # the transfer will be.
    local size size_human
    size=$(podman --connection "${PODMAN_CONNECTION}" image inspect \
            --format '{{.Size}}' "docker.io/${IMAGE_TAG}" 2>/dev/null || echo "")
    if [[ -n "${size}" ]] && command -v numfmt >/dev/null 2>&1; then
        size_human=$(numfmt --to=iec --suffix=B "${size}")
        echo "Transfer target: ${size_human} (${size} bytes)"
    elif [[ -n "${size}" ]]; then
        echo "Transfer target: ${size} bytes"
    else
        warn "Could not determine image size on ${PODMAN_CONNECTION}; pv will run without ETA"
    fi

    if command -v pv >/dev/null 2>&1; then
        local pv_args=(-ptebar)
        [[ -n "${size}" ]] && pv_args+=(-s "${size}")
        set -o pipefail
        podman --connection "${PODMAN_CONNECTION}" image save "docker.io/${IMAGE_TAG}" \
            | pv "${pv_args[@]}" \
            | podman image load \
            || die "streamed image transfer failed"
    else
        set -o pipefail
        podman --connection "${PODMAN_CONNECTION}" image save "docker.io/${IMAGE_TAG}" \
            | podman image load \
            || die "streamed image transfer failed"
    fi

    # `podman image save docker.io/${IMAGE_TAG} | podman image load` does NOT
    # preserve the `docker.io/` prefix on the receiving side: podman's loader
    # strips the registry component and re-applies the short name, which then
    # gets normalized to `localhost/${IMAGE_TAG}`. Retag unconditionally so
    # downstream `podman push docker.io/${IMAGE_TAG}` finds the image. `podman
    # tag` atomically moves the target tag, so this is safe even if the tag
    # already points elsewhere from a prior run.
    if podman image exists "localhost/${IMAGE_TAG}"; then
        podman tag "localhost/${IMAGE_TAG}" "docker.io/${IMAGE_TAG}"
    elif podman image exists "${IMAGE_TAG}"; then
        podman tag "${IMAGE_TAG}" "docker.io/${IMAGE_TAG}"
    fi

    podman image inspect "docker.io/${IMAGE_TAG}" >/dev/null \
        || die "Image not present locally after transfer — check podman output"
    echo "Image transferred: docker.io/${IMAGE_TAG}"
}

# ============================================================================
# Push (from x86, using x86's credentials)
# ============================================================================

run_push() {
    if (( PUSH_IMAGE == 0 )); then
        log "Skipping push (--no-push)"
        return
    fi

    log "Pushing docker.io/${IMAGE_TAG} to Docker Hub from x86"

    # Podman looks for auth in $REGISTRY_AUTH_FILE or $XDG_RUNTIME_DIR/containers/auth.json
    # (rootless) or /run/containers/<uid>/auth.json. Do a soft check against
    # the most common location; if missing, let `podman push` produce the
    # definitive error.
    local auth_file="${REGISTRY_AUTH_FILE:-${XDG_RUNTIME_DIR:-/run}/containers/auth.json}"
    if [[ ! -f "${auth_file}" ]]; then
        # Legacy fallback: docker config, which podman also reads.
        auth_file="${HOME}/.docker/config.json"
    fi
    if [[ ! -f "${auth_file}" ]]; then
        warn "No registry auth file found (checked \$REGISTRY_AUTH_FILE and ~/.docker/config.json)"
        echo "Run 'podman login docker.io -u xomoxcc' on this host, then re-run."
        die "Registry authentication missing"
    fi

    podman push "docker.io/${IMAGE_TAG}"
    echo "Image pushed: docker.io/${IMAGE_TAG}"
}

# ============================================================================
# Next steps
# ============================================================================

print_next_steps() {
    if (( NO_LOCAL_COPY == 1 )); then
        cat <<EOF

$(log "Remote-only build complete")

Image: ${IMAGE_TAG}
Location: docker.io/${IMAGE_TAG} in ${PODMAN_CONNECTION}'s podman store only
          (NOT on this control host, NOT pushed to Docker Hub)
Patch-set gate: $( (( VERIFY_IMAGE == 1 )) && echo "PASSED" || echo "SKIPPED (--no-verify) — image is UNVERIFIED" )

Next step — distribute to all 4 K3s nodes via the throwaway registry on
the build host (uses QSFP 200 GbE for the heavy transfers, source-fast-
path avoids the registry roundtrip for the build host itself):

  ./scripts/distrsm121image.sh --source ${REMOTE_HOST#*@} \\
      --registry-host <QSFP-IP of ${REMOTE_HOST#*@}>

Then redeploy:
  ansible-playbook k8s_dgx.yml --tags sglang

EOF
        return
    fi

    cat <<EOF

$(log "Build complete$( ((PUSH_IMAGE)) && echo " + push" || echo ", push skipped (--no-push)")")

Image: ${IMAGE_TAG}
Patch-set gate: $( (( VERIFY_IMAGE == 1 )) && echo "PASSED (0 ANCHOR-DRIFT, no model-registry regression)" || echo "SKIPPED (--no-verify) — image is UNVERIFIED, run scripts/verify_sglang_image.sh before promoting" )

Next steps (on the x86 control host in ~/pythondev_workspace/dgxarley):

1. Bump default_sglang_image in roles/k8s_dgx/defaults/main/sglang.yml:
     sglang_image: "${IMAGE_TAG}"

2. Bump SGLANG_EXPECTED_IMAGE in roles/k8s_dgx/files/sglang_launch.sh:
     SGLANG_EXPECTED_IMAGE="${IMAGE_TAG}"

3. Smoke-test against a stable profile FIRST (recommended: Qwen3.6-35B-A3B-FP8,
   our Hermes/LiteLLM default). Confirms image boots + NCCL/RoCE init works
   + token output is coherent (pattern-grep + token distribution + tail
   eyeball; see feedback_output_quality_evidence memory).

4. Then run the NVFP4-MoE matrix per the current matrix doc (TODO_0.5.12.md
   until a 0.5.13 successor exists):
     glm-4.7 → glm-5 → qwen3-235b → nemotron-3
     → qwen3.5-397b-a17b-nvfp4 (crash candidate, re-test with flashinfer_cutlass)
     → minimax-m2.5 PP=4    (crash candidate, re-test with flashinfer_cutlass)
   For the two crash models also try moe_runner_backend=flashinfer_cute_dsl
   (Cute-DSL FP4 GEMM, reland #23590).

   If this is a *gemma4* and/or flashinfer-bumped image: ALSO run the
   head_dim=512 / Gemma-4 flashinfer-attention test (FLASHINFER_0.6.12_TODO.md
   §7) — flip attention_backend triton→flashinfer on the Gemma-4 profiles and
   verify boot + BOTH CUDA-graph paths (CG-on and --disable-cuda-graph) before
   dropping the triton workaround.

5. Deploy:
     ansible-playbook k8s_dgx.yml --tags sglang

6. Watch logs:
     kubectl --context=ht@dgxarley -n sglang logs -f <head-pod>

7. Record results in a TESTLOG named per reference_testlog memory
   (driver + image tag + model), e.g.:
     TESTLOG_nv<driver>_sglang-${IMAGE_TAG##*:}_<model>.md
   <driver> = the actual NVIDIA driver on the node (nvidia-smi). Note the
   exact flashinfer version in the log body — the image tag alone does not
   disambiguate flashinfer bumps. Peak throughput, not aggregate (peak_not_agg).

8. On any SGLang version bump, re-check launch scripts / profiles for renamed
   SGLANG_* env vars before rollout (e.g. the 0.5.11→0.5.12 rename
   SGLANG_USE_JIT_ALL_REDUCE → SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2, #24297).

If a profile regresses vs the previous baseline, roll back sglang_image to the
last known-good image for that workload:
  - lean:          xomoxcc/dgx-spark-sglang:0.5.11-sm121
  - gemma4-NVFP4:  xomoxcc/dgx-spark-sglang:0.5.11-gemma4-sm121
  - or upstream scitrera/dgx-spark-sglang:0.5.11 / 0.5.12 if SM121 patches
    aren't critical for that workload.

EOF
}

# ============================================================================
# Main
# ============================================================================

main() {
    preflight
    ensure_podman_connection
    ensure_base_image_present
    prepare_cuda_containers
    apply_patches
    run_build
    # Gate FIRST: a failure here must cost a minute, not a 15 min transfer plus
    # a Docker Hub push. Runs regardless of --no-local-copy (the image is on the
    # build host either way, which is where the gate wants it).
    run_verify
    if (( NO_LOCAL_COPY == 0 )); then
        transfer_image_from_remote
        run_push
    else
        log "Skipping local copy + push (--no-local-copy) — image stays on ${PODMAN_CONNECTION}"
    fi
    print_next_steps
}

main "$@"
