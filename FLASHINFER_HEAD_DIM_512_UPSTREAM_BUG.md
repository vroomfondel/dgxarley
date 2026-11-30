# FlashInfer Upstream Bug: head_dim=512 not supported (Gemma-4 global attention)

## Status 2026-11-30 (re-verify; flashinfer v0.7.4 to v0.7.6 released, no prefill.cuh/persistent.cuh movement; new SM120 cute-dsl-prims head_dim 512 PR is a different path; deployed image now 0.5.23-sm121 on flashinfer 0.7.3)

flashinfer released v0.7.4 (2026-11-11), v0.7.5 (2026-11-18), v0.7.5.post1 (2026-11-20) and v0.7.6 (2026-11-25, GitHub "Latest"; `main` HEAD `46522d43`, 2026-11-30). `prefill.cuh` has no commit since `e5eda939` (#6908, 2026-11-05), `persistent.cuh` none since 2026-10-12, and the diff v0.7.3...v0.7.6 touches neither, so the `KTraits::IsInvalid()` / `CTA_TILE_Q` / `NUM_MMA_*` dispatch tracked here is unchanged. #3297 stays closed, #3576 merged, #3684/#4736/#5329 closed. New, adjacent but not this path: issue #10056 and PR #10063 (both open, 2026-11-26) add head_dim 512 to the SM120 `cute-dsl-prims` FP8 Q/K/V prefill backend for Gemma 4 global layers (SM120 hardware only, unmerged, FP8 query/KV, not the FA2 path SGLang uses); worth watching as a possible future SM12x path. #3170 (DGX Spark SM121 audit) is still open; PR #9457 (b12x FP4 GEMM on all SM12x) was closed unmerged.

SGLang has no tag since v0.5.23 (2026-11-02, pins flashinfer 0.7.2); SGLang `main` pins `flashinfer_python[cu13]==0.7.5.post1` (`1a88071a0a`, #51964, 2026-11-29; sgl-deep-gemm 0.2.9). The fa3 per-layer change (`62384de1ae`, #44399, 2026-11-06) is on `main` only, not in any tag; the `main` allowlist is `trtllm_mha, triton, fa4, fa3, ascend, intel_xpu, intel_amx, aiter` with `flashinfer` still excluded. Local state (corrects the 2026-11-10 sentence): the deployed image is `xomoxcc/dgx-spark-sglang:0.5.23-sm121` (since 2026-11-11), carrying flashinfer 0.7.3 on a torch 2.14.1 base; `attention_backend: triton` remains mandatory for all Gemma-4 profiles. Not re-tested locally: head_dim 512 behaviour of the FA2 path on the 0.7.3 image (moot while all profiles stay on triton). No action needed.

## Status 2026-11-10 (re-verify; flashinfer v0.7.3 released, no head_dim 512 / dispatch movement; SGLang pins now 0.7.1 / 0.7.2 / 0.7.3 across v0.5.22 / v0.5.23 / main; Gemma4 allowlist moved on main, flashinfer still excluded)

flashinfer released v0.7.2 (2026-10-15), v0.7.2.post1 (2026-10-23) and v0.7.3 (2026-11-04, now GitHub "Latest"); v0.7.4rc1/rc2 are pre-releases (`main` HEAD `7f30bea1`, 2026-11-10). `persistent.cuh` has no commits since 10-12. `prefill.cuh` has four, none touching the `KTraits::IsInvalid()` / `CTA_TILE_Q` / `NUM_MMA_*` dispatch tracked here: #5272 (`3044ec60`, FA2 per-(token, head) FP8 KV scale), #6574 (`5295d50a`, e4m3-query FA2 decode on SM120, validated only for head_dim 256), #6024 (`ac38c600`, NVFP4 scale-factor load overrun fix), #6908 (`e5eda939`, FA2 softmax rescale; not in v0.7.3). #3297 stays closed, #3576 merged, #3684/#4736/#5329 closed, and no head_dim=512 / SM120 / SM121 / Gemma issue or PR was opened or updated since 10-12.

SGLang released v0.5.22 (2026-10-19, pins flashinfer 0.7.1) and v0.5.23 (2026-11-02, Latest, pins 0.7.2); `main` (`170804b40a`, 2026-11-10) pins 0.7.3. The Gemma4 allowlist in the v0.5.23 `arg_groups/model_hook.py` is `("trtllm_mha", "triton", "fa4", "ascend", "intel_xpu", "intel_amx", "aiter")`; on `main` it moved to `arg_groups/model_overrides/gemma4.py` (`_BUILTIN_ATTENTION_BACKENDS`) and gained `fa3`, with `flashinfer` still excluded. `attention_backend: triton` remains mandatory for all Gemma-4 profiles. The deployed image `xomoxcc/dgx-spark-sglang:0.5.21-sm121` still carries flashinfer 0.6.18.post1. No action needed.

## Status 2026-10-12 (re-verify; SGLang main bumps flashinfer pin to 0.7.1; no prefill.cuh/persistent.cuh movement)

No flashinfer release since v0.7.1 (2026-10-09, still GitHub "Latest"); `main` HEAD is `ae312f7c` (2026-10-12). Zero commits to `prefill.cuh` or `persistent.cuh` since the 2026-10-11 check, and no head_dim=512 / SM120 / SM121 issues or PRs opened since. Issue #3297 remains closed (4 comments, unchanged since 2026-06-04), PR #3576 remains merged (2026-06-15), #3684, #4736 and #5329 unchanged.

SGLang v0.5.21 (2026-10-02) is still GitHub "Latest"; `main` HEAD is `f006fb49` (2026-10-12) and now pins `flashinfer_python[cu13]==0.7.1` (#43494, merged 2026-10-12), superseding the 0.7.0.post1 pin recorded in the 2026-10-11 section; the v0.5.21 tag still pins 0.6.18. The Gemma4 allowlist in `arg_groups/model_hook.py` is unchanged from 10-11 (`fa4` present, SM90-only; `flashinfer` still excluded). `attention_backend: triton` remains mandatory for all Gemma-4 profiles. The deployed image `xomoxcc/dgx-spark-sglang:0.5.21-sm121` still carries flashinfer 0.6.18.post1. No action needed.

## Status 2026-10-11 (re-verify; flashinfer v0.7.1 released, no prefill.cuh/persistent.cuh movement; SGLang main adds fa4 to the Gemma4 allowlist, SM90-only, out of scope)

flashinfer released v0.7.1 stable on 2026-10-09 (now GitHub "Latest", after rc4 on 10-06 and rc5 on 10-07). The diff v0.7.0.post1...v0.7.1 (401 commits) touches neither `prefill.cuh` nor `persistent.cuh`, and there are zero commits to either on `main` since the 2026-10-03 check (`main` HEAD `7cd20a82`, 2026-10-11); v0.7.1 highlights are MoE, KDA, cuDNN linear-attention and sparse-MLA work, none of it the `KTraits::IsInvalid()` / `CTA_TILE_Q` / `NUM_MMA_*` dispatch tracked here. Issue #3297 remains closed (4 comments, unchanged since 2026-06-04), PR #3576 remains merged (2026-06-15).

SGLang v0.5.21 (2026-10-02) is still GitHub "Latest"; `main` HEAD is `ad8b1e1f` (2026-10-11) and still pins `flashinfer_python[cu13]==0.7.0.post1`. The Gemma4 allowlist in `arg_groups/model_hook.py` changed on `main` only: commit `37678784` (2026-10-10, #42019, "[Gemma4][Attention] Enable Gemma4 FA4 on SM90 with head-dim 512 support") added `fa4`, so `accepted_backends = ("trtllm_mha", "triton", "fa4", "ascend", "intel_xpu", "intel_amx", "aiter")`. The v0.5.21 tag still has the old tuple without `fa4`. `flashinfer` remains excluded. The FA4 enablement is scoped to SM90 (Hopper), so it does not apply to SM121/GB10; worth watching for an SM12x FA4 path, which would be a possible future alternative to `triton`. `attention_backend: triton` remains mandatory for all Gemma-4 profiles (verified in `roles/k8s_dgx/model_profiles/`). Deployed image is now `xomoxcc/dgx-spark-sglang:0.5.21-sm121` (flashinfer 0.6.18.post1). No action needed.

## Status 2026-10-03 (re-verify; flashinfer v0.7.0.post1 and SGLang v0.5.21 released, both irrelevant to the tracked dispatch gap)

flashinfer released v0.7.0.post1 (2026-09-29, now GitHub "Latest"; diff against v0.7.0 is `aot.py`, `jit/gemm/core.py`, two tests and `version.txt`), then pre-releases v0.7.1rc1 (2026-09-30) and v0.7.1rc2 (2026-10-02). Zero commits to `prefill.cuh` since the 2026-09-28 check. One new commit touches `persistent.cuh`: `99c158c6` (2026-09-29, PR #5329, "specialize persistent BatchAttention for equal KV strides"), a shared-K/V-offset perf specialization of the same kind as `db0cdc26` (PR #4736) on the prefill side; it does not touch `KTraits::IsInvalid()` or the `CTA_TILE_Q`/`NUM_MMA_*` dispatch this doc tracks. Issue #3297 remains closed (4 comments, unchanged since 2026-06-04), PR #3576 remains merged (2026-06-15), both unchanged.

SGLang released v0.5.21 on 2026-10-02T01:09:04Z (now GitHub "Latest"), superseding v0.5.20; `main` HEAD is `7be5e347` (2026-10-03T09:21:55Z), and `main` now pins `flashinfer_python[cu13]==0.7.0.post1` (the v0.5.21 tag itself still pins 0.6.18). The Gemma4 attention-backend allowlist in `arg_groups/model_hook.py`, source-verified on `main`, is unchanged: `accepted_backends = ("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx", "aiter")`, `flashinfer` still excluded. `attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles. No action needed.

## Status 2026-09-28 (re-verify; no upstream movement)

No new flashinfer release since v0.7.0 stable (2026-09-22, still GitHub "Latest"); no v0.7.0.post1 exists. Zero commits to `prefill.cuh` and zero to `persistent.cuh` since the 2026-09-25 check (last touches remain `b8107c7f` 2026-09-17, NVFP4-KV-repack scoped, out of scope; and PR #3684, 2026-08-13, unchanged). Issue #3297 remains closed (4 comments, unchanged since 2026-06-04), PR #3576 remains merged (2026-06-15), both unchanged.

SGLang remains v0.5.20 (2026-09-18), still GitHub "Latest," no new release; `main` HEAD is now `df378bca` (2026-09-28T08:59:59Z). The Gemma4 attention-backend allowlist in `arg_groups/model_hook.py`, source-verified on `main`, is unchanged: `accepted_backends = ("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx", "aiter")`, `flashinfer` still excluded. `attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles. No action needed.

## Status 2026-09-25 (re-verify; no upstream movement; cluster confirmed on SGLang 0.5.20/flashinfer 0.6.18.post1)

No new flashinfer release since v0.7.0 stable (2026-09-22, still GitHub "Latest"); no v0.7.0.post1 exists. Zero commits to `prefill.cuh` since the 2026-09-22 check (last touch remains `b8107c7f`, 2026-09-17, NVFP4-KV-repack scoped, already out of scope). Zero commits to `persistent.cuh` since PR #3684 (2026-08-13, unchanged). Issue #3297 remains closed (4 comments, unchanged since 2026-06-04), PR #3576 remains merged (2026-06-15), both unchanged.

SGLang remains v0.5.20 (2026-09-18), still GitHub "Latest," no new release; `main` HEAD is now `434c2e3a` (2026-09-25T07:06:24Z). The Gemma4 attention-backend allowlist in `arg_groups/model_hook.py`, source-verified on `main`, is unchanged: `accepted_backends = ("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx", "aiter")`, `flashinfer` still excluded. `attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles.

**Deployment confirmed:** the cluster now runs `xomoxcc/dgx-spark-sglang:0.5.20-sm121` as the default image (`roles/k8s_dgx/defaults/main/sglang.yml:10`, commit `3214ed2`, 2026-09-22), recipe `scripts/patches/sglang-0.5.20-sm121.recipe`, `FLASHINFER_VERSION=0.6.18.post1` (unchanged from the 0.5.19 pin, as already noted in the 2026-09-22 entry below). No action needed.

## Status 2026-09-22 (re-verify; SGLang v0.5.20 released, Gemma4 allowlist unchanged; new prefill.cuh commit is NVFP4-KV-repack scoped, out of scope; flashinfer v0.7.0 stable ships)

flashinfer released three new versions since v0.6.18.post1 (2026-09-05): pre-releases v0.7.0rc3 (2026-09-16) and v0.7.0rc4 (2026-09-21), then v0.7.0 stable (2026-09-22, today, now GitHub "Latest"). One new commit touches `prefill.cuh` since the 2026-09-16 check: `b8107c7f` (2026-09-17, PR #5239, "Remove the SM100+ gate on the NVFP4 KV tile repack"), which removes the `__CUDA_ARCH_LIST__`-based `kTargetsSoftwareE2M1`/`kTargetsNativeE2M1` split and the `FLASHINFER_DISPATCH_FP4_REPACK` runtime-choice macro, folding `ENABLE_FP4_REPACK` to a compile-time `kPrefillLauncherRepacksFp4 = true` for the three FA2 prefill launchers (perf measurements showed the repack helps on SM100/SM120 too, not just below SM100 as originally assumed). It does not touch `KTraits::IsInvalid()` or the `CTA_TILE_Q`/`NUM_MMA_*` dispatch this doc tracks, and stays scoped to NVFP4 KV (no cluster profile uses NVFP4 KV cache, all `fp8_e4m3`) -- same out-of-scope pattern as PR #4769 on 2026-09-10. Confirmed byte-identical against the v0.7.0 tag: still no `IsInvalid()`/dispatch change. No commits to `persistent.cuh` since PR #3684 (2026-08-13, unchanged). v0.7.0's release notes include a separate "MLA H512 decode" fix (PR #4702, "select CGA reduction for MLA H512 decode") -- checked and confirmed unrelated: it is a TensorRT-LLM MLA (DeepSeek-style H576/V512 paged decode) CGA-reduction-kernel-selection fix, not the FA2/FA3 Gemma-4 global-attention prefill/decode dispatch this doc tracks. Issue #3297 remains closed (4 comments, unchanged since 2026-06-04), PR #3576 remains merged (2026-06-15), both unchanged.

SGLang released v0.5.20 on 2026-09-18T22:41:33Z, superseding v0.5.19 (2026-09-05) as GitHub "Latest." The Gemma4 attention-backend allowlist in `arg_groups/model_hook.py`, source-verified at the v0.5.20 tag, is unchanged from the 2026-09-16 `main` check: `accepted_backends = ("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx", "aiter")`, `flashinfer` still excluded. `attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles. No action needed.

## Status 2026-09-16 (re-verify; new AMD `aiter` allowlist entry, out of scope; no flashinfer/prefill.cuh/persistent.cuh movement)

No new flashinfer release since v0.6.18.post1 (2026-09-05, still GitHub "Latest"). One new commit touches `prefill.cuh` since the 2026-09-10 check: `db0cdc26` (2026-09-14, PR #4736, "perf(attention): specialize paged FA2 equal-stride KV"), a template-parameter specialization (`SAME_KV_STRIDES`) for the paged-KV V-offset load path; it does not touch `KTraits::IsInvalid()` or the `CTA_TILE_Q`/`NUM_MMA_*` dispatch this doc tracks. No commits to `persistent.cuh` since PR #3684 (2026-08-13, unchanged). Issue #3297 remains closed (4 comments, unchanged since 2026-06-04), PR #3576 remains merged (2026-06-15), both unchanged.

SGLang remains v0.5.19 (2026-09-05), no new release; `main` HEAD is now `2cbfaefb` (2026-09-16T08:57:15Z). The Gemma4 attention-backend allowlist in `arg_groups/model_hook.py` gained one entry: PR #38758 ("[AMD] Allow aiter attention backend for Gemma-4", merged 2026-09-12 as `0d1bea77`) adds `aiter` to `accepted_backends`, now `("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx", "aiter")`. `aiter` is AMD ROCm's attention backend (AMD Instinct hardware), not applicable to our NVIDIA SM121/GB10 cluster; `flashinfer` remains excluded. `attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles. No action needed.

## Status 2026-09-10 (re-verify; flashinfer v0.6.18.post1 and SGLang v0.5.19 released, both irrelevant to the tracked dispatch gap)

flashinfer **v0.6.18.post1** released 2026-09-05T03:19:53Z, now GitHub "Latest," superseding v0.6.18 (2026-08-29). Its only content vs v0.6.18 is a two-commit cherry-pick of PR #4931 ("Add option to skip checking active rows in TRTLLM ragged prefill") plus the version bump, nothing touching `prefill.cuh`'s FA2/FA3 dispatch or `persistent.cuh`. One new commit touches `prefill.cuh` since the 2026-09-03 check: PR [#4769](https://github.com/flashinfer-ai/flashinfer/pull/4769) ("perf(attention): repack NVFP4 KV tiles to 16-bit on targets without a native E2M1 convert", merged 2026-09-07 as `a4c17d77`), a perf-only optimization of the NVFP4 KV dequant path (builds on PR #3684's asymmetric qk=512/vo=256 work already cross-referenced on 2026-08-15). It does not touch `KTraits::IsInvalid()` or the `CTA_TILE_Q`/`NUM_MMA_*` dispatch this doc tracks, and stays scoped to NVFP4 KV (no cluster profile uses NVFP4 KV cache, all `fp8_e4m3`). No commits to `persistent.cuh` since PR #3684 (2026-08-13). Issue #3297 remains closed (4 comments, unchanged), PR #3576 remains merged (2026-06-15), both unchanged.

SGLang released **v0.5.19** on 2026-09-05T02:27:42Z, superseding v0.5.18 (2026-08-22) as GitHub "Latest." `main` HEAD is now `908226fe` (2026-09-10T11:22:24Z). The Gemma4 attention-backend allowlist (relocated to `arg_groups/model_hook.py` per the 2026-09-03 entry) is source-verified unchanged: `accepted_backends = ("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx")`, `flashinfer` still excluded. v0.5.19 adds a new attention backend, `fmha_v2` (SM90/120, PR #23112), but it is not in the Gemma4 allowlist and changes nothing here. **Adjacent but out of scope:** PR #32440 ("fix(gemma4): quantize MTP bridge projections", Gemma-4 FP8 MTP acceptance 0% to 60%), also shipped in v0.5.19, touches the MTP draft bridge projections, not the main-model attention-backend allowlist tracked here, noted so it is not mistaken for movement on the tracked bug (same pattern as the PR #25545 note on 2026-08-09). `attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles. No action needed.

## Status 2026-09-03 (flashinfer v0.6.18 stable ships PR #3684 NVFP4 cross-ref; SGLang Gemma4 allowlist relocated, content unchanged)

flashinfer **v0.6.18 stable** released 2026-08-29T02:01:33Z, now GitHub "Latest," superseding v0.6.17 (2026-08-11) and folding in the content of the v0.6.18rc10 pre-release noted in the 2026-08-28 entry below. Its release notes explicitly list "Gemma 4 gains asymmetric VO-split NVFP4 paged prefill on SM120/121," citing PR #3684, the NVFP4 qk=512/vo=256 cross-reference this doc has tracked since 2026-08-15. That PR is now in a stable release, no longer nightly-only, but it remains the NVFP4 KV-cache path, distinct from this doc's tracked BF16/fp8 head_dim=512 register-budget rejection, so it changes nothing about the tracked bug. Two new commits touch `prefill.cuh` since the 2026-08-28 check (`72e5c3ab`, 2026-09-01, "cut NVFP4 KV dequant instructions..."; `558dd20d`, 2026-09-02, "count NVFP4 scale-factor staging in the batch smem budget"), both follow-ups to PR #3684's NVFP4 work, neither touching the FA2/FA3 `IsInvalid()` dispatch this doc tracks. No commits to `persistent.cuh` since 2026-08-28.

SGLang remains **v0.5.18** (2026-08-22), still GitHub "Latest," no new release. `main` HEAD is now `f5866545` (2026-09-02T13:39:54Z). The Gemma4 attention-backend allowlist has been **relocated** (pure refactor, content unchanged) from `server_args.py:_handle_model_specific_adjustments` to `arg_groups/model_hook.py`, invoked via the override registry; source-verified on `main`: still `("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx")`, `flashinfer` still excluded. `attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles.

Issue #3297 remains closed (4 comments, unchanged), PR #3576 remains merged (2026-06-15), both unchanged. No action needed.

## Status 2026-08-28 (re-verify; SGLang v0.5.18 released, ships the intel_amx allowlist content flagged unreleased on 2026-08-21)

SGLang released **v0.5.18** on 2026-08-22T00:09:15Z, superseding v0.5.17 (2026-08-08) as
GitHub "Latest." This ships the `accepted_backends` content flagged as "changed on main,
not yet released" in the 2026-08-21 entry below: source-verified at the v0.5.18 tag,
`server_args.py:5672-5677` now reads `("trtllm_mha", "triton", "ascend", "intel_xpu",
"intel_amx")`, assert message at line 5683. `flashinfer` remains excluded;
`attention_backend: triton` remains permanently mandatory for all four Gemma-4 profiles on
our GPU cluster. This is additive CPU/Xeon-path housekeeping only, consistent with the
analysis already in this document.

SGLang `main` HEAD is now `d5670645` (2026-08-28T09:41:49Z, up from `dad6fd0f` on
2026-08-21); `_handle_model_specific_adjustments` is now at line 5764 on `main` (was 5268),
allowlist/assert block now at approximately lines 6210-6221 (was 5697-5711), pure line drift
from unrelated refactor work elsewhere in the file (710 PRs landed in v0.5.18 per its release
notes). The Gemma4 allowlist content itself is unchanged from the tag.

flashinfer still **v0.6.17 stable** (2026-08-11) as latest, no new stable release; latest
pre-release is **v0.6.18rc10** (2026-08-28, today), SM107/Rubin fixes only (PRs
#4786/#4789/#4790/#4792), nothing touching `prefill.cuh`/`persistent.cuh`/the head_dim=512
dispatch. PR #3684 (NVFP4 asymmetric qk=512/vo=256, merged 2026-08-13) remains merged and
remains out of any stable release, still nightly-only. No commit has touched `prefill.cuh` or
`persistent.cuh` since PR #4401 (2026-08-20, masked-softmax NaN fix, already noted as out of
scope in the 2026-08-21 entry below). Issue #3297 and PR #3576 unchanged (closed / merged).
No action needed.

## Status 2026-08-15 (re-verify, one new cross-reference)

SGLang still **v0.5.17** (released 2026-08-08, still GitHub "Latest"); main
HEAD at `0c072235` (2026-08-15T09:20:30Z). Two flashinfer releases shipped
since the 2026-08-09 entry: **v0.6.16.post4** (2026-08-10, a Python 3.10/3.11
`flashinfer.comm` import fix only, PR #4354) and **v0.6.17 stable**
(2026-08-11, now GitHub "Latest", supersedes v0.6.16.post3/v0.6.17rc5;
highlights are MoE EP production-readiness, an SM12x fused-MoE refresh with
an FP4 accuracy fix, the unified MoE API for MXFP4, Kimi K3/MiniMax-M3
decode, and Ulysses SP, plus the already-tracked SM90 CUTLASS MoE revert via
PR #4411). Neither release touches this doc's tracked BF16/fp8 `head_dim=512`
fix. Issue #3297 remains closed, PR #3576 remains merged, both unchanged. PR
#25545 (merged 2026-08-01) remains out of scope, MTP-draft attention backend
only, not the main-model allowlist tracked here.

**New cross-reference:** flashinfer PR
[#3684](https://github.com/flashinfer-ai/flashinfer/pull/3684)
("feat(attention): asymmetric VO-split NVFP4 paged prefill (qk=512/vo=256)
for Gemma-4 on SM120/121") merged to `main` 2026-08-13T01:14:01Z as commit
`8f9ad2000d`, the first commit touching `prefill.cuh`/`persistent.cuh` since
before 2026-08-01, i.e. it touches the exact watched files this doc tracks.
It is **not** the same fix as #3576, though: it adds NVFP4 (4-bit) KV-cache
attention for Gemma-4's asymmetric `head_dim_qk=512`/`head_dim_vo=256`
global-attention layers, keys `CTA_TILE_Q` on `head_dim_qk`, adds a
`DISPATCH_GQA_GROUP_SIZE` case for `group_size==6`, and fixes a standalone
NVFP4 split-KV correctness bug (radix/prefix-cache accuracy cliff with 4-bit
KV, split-KV gated off for NVFP4 dtype). Author-validated on RTX 5090/RTX PRO
6000 (SM120) and GB10/DGX Spark (SM121) via vLLM, not SGLang; no SGLang-side
adoption PR exists; not in any stable release (merged after v0.6.17), first
appears in nightly `v0.6.18-20260813`. This is a **different KV dtype**
(NVFP4) than this doc's tracked fix (Q=bf16, KV=bf16|fp8_e4m3), noted here
using the same cross-reference pattern as the existing PR #25545 note, so it
is not mistaken for movement on the tracked BF16/fp8 head_dim=512 gap. No
cluster profile uses NVFP4 KV cache today (all `fp8_e4m3`), so no immediate
action.

Source-verified: the Gemma4 attention-backend allowlist in `server_args.py`
is content byte-identical between the v0.5.17 tag and current `main` HEAD,
but the line numbers have drifted since `main` grew from 9560 to 9861 lines:
`_handle_model_specific_adjustments` is now at line 5163 on `main` (5039 on
the tag), and the allowlist tuple/assert are now at 5601/5606 on `main`
(5459/5464 on the tag). `attention_backend: triton` remains permanently
mandatory for all four Gemma-4 profiles.

## Status 2026-08-21 (re-verify; allowlist content changed on `main`, not yet released; new unrelated prefill.cuh commit)

SGLang still **v0.5.17** (2026-08-08), still GitHub "Latest"; `main` HEAD is
now `dad6fd0f` (2026-08-21T10:12:23Z, up from `0c072235` on 2026-08-15).
flashinfer still **v0.6.17 stable** (2026-08-11) as latest, no new stable
release since the 2026-08-15 check; flashinfer `main` HEAD is now `4927c0e1`
(2026-08-21T01:24:51Z).

PR #3684 (the NVFP4 asymmetric qk=512/vo=256 cross-reference, merged
2026-08-13) remains merged and remains **out of any stable release** (no
stable tag postdates the 2026-08-13 merge); still nightly-only
(`nightly-v0.6.18-20260813` onward). No SGLang-side adoption PR exists.
Issue #3297 and PR #3576 unchanged (closed / merged).

One new commit touches `prefill.cuh` since the 2026-08-15 check: flashinfer
PR [#4401](https://github.com/flashinfer-ai/flashinfer/pull/4401)
("fix(attention): handle extreme negative logits in masked softmax", merged
2026-08-20, commit `d7f2c646`). It fixes a NaN/sentinel-LSE bug in the
online-softmax update for fully-masked rows (bottom-right aligned causal
prefill, ragged one-key rows, empty split-KV chunks) by clamping the
exponent difference at `-inf` before `exp2`. This is a different failure
class than the `head_dim=512` register-budget `IsInvalid()` rejection
tracked in this doc (numerics vs. compile-time dispatch rejection) and does
not touch the dispatch table this doc watches. No action needed.

**The SGLang Gemma4 attention-backend allowlist changed content on `main`
(not yet in any release).** Commit `b6d76029` (2026-08-17, SGLang PR
#22498, "[CPU] Add support for Gemma4 on Xeon") refactored the check to
route through `self._resolved_attention_backends()` and expanded
`accepted_backends` from `("trtllm_mha", "triton", "ascend", "intel_xpu")`
to `("trtllm_mha", "triton", "ascend", "intel_xpu", "intel_amx")`, purely
additive (adds a CPU/Xeon backend path), it does not remove `triton` or
change flashinfer's exclusion. `_handle_model_specific_adjustments` is now
at line 5268 on `main` (was 5163 on 2026-08-15); the allowlist/assert block
is now at lines approximately 5697-5711 (assert message line 5710, was
5601/5606). The **v0.5.17 tag** itself is unaffected and remains
byte-identical to the finding quoted in the 2026-08-15 entry above
(`server_args.py:5459/5464`, tuple without `intel_amx`). `attention_backend:
triton` remains permanently mandatory for all four Gemma-4 profiles on our
GPU cluster; this is line-number/CPU-backend housekeeping only, no action
required.

## Status 2026-08-09 (re-verify only, no change)

SGLang **v0.5.17** released 2026-08-08 — the Gemma4 attention-backend
allowlist re-confirmed byte-identical both in v0.5.17's
`server_args.py:5449-5465` and on current `main` (tip `fcc5468c`,
2026-08-09): still `("trtllm_mha", "triton", "ascend", "intel_xpu")`,
`flashinfer` still hard-rejected; `attention_backend: triton` remains
permanently mandatory for all four Gemma-4 profiles. Flashinfer releases
since the 2026-08-03 entry: **v0.6.16.post2** (2026-08-06, tvm-ffi
v0.1.13-post2 ABI hotfix only), **v0.6.16.post3** (2026-08-08, now GitHub
"Latest"; single change = revert of the #3738 SM90 CUTLASS MoE backend,
PR #4412) and pre-releases through **v0.6.17rc5** (2026-08-08, same SM90
revert via #4411) — none touch `prefill.cuh`/`persistent.cuh` (no commits
to either file since before 2026-08-01) or the head_dim=512 dispatch.
Issue #3297 (closed) and PR #3576 (merged) unchanged, no new activity.
**Adjacent but out of scope:** SGLang PR #25545 ("[Spec] Add `trtllm_mha`
support for Gemma 4 MTP draft attention backend", merged 2026-08-01, ships
in v0.5.17) touches only the Frozen-KV-MTP **draft** backend selection
(`arg_groups/overrides.py`, `frozen_kv_mtp_*`), not the main-model
allowlist tracked here — noted so it is not mistaken for movement on the
open "trtllm_mha vs triton benchmark" follow-up below.

## Status 2026-08-03 (re-verify only, no change)

All tracked refs re-checked against live upstream state; every state matches
the 2026-07-28 entry below. Three flashinfer releases have shipped since then:
**v0.6.16 stable** (2026-07-31), **v0.6.16.post1** (2026-08-02) and the
pre-release **v0.6.17rc1** (2026-07-31). Their changelogs (MegaMoE, MiniMax
sparse attention, XQA decode, unified MoE API, confidential-compute
all-reduce, JIT cache) contain nothing touching the FA2/FA3 `prefill.cuh`
register-budget path, `head_dim=512` dispatch, or the SGLang Gemma4
allowlist. (PR #3897 "enable SM121 for NVFP4 attention", merged 2026-07-13,
also shipped in this window but is NVFP4-attention-kernel-specific, not the
BF16 FA2 register-budget issue tracked here — and moot anyway while the
SGLang allowlist blocks `flashinfer` for Gemma4.) SGLang is still at
**v0.5.16** (2026-07-25); the `Gemma4ForConditionalGeneration`
attention-backend allowlist in `server_args.py` re-confirmed byte-identical
on current `main`: `("trtllm_mha", "triton", "ascend", "intel_xpu")`.
`attention_backend: triton` remains permanently mandatory for all four
Gemma-4 profiles.

## Status 2026-07-28 (re-verify only, no change)

All items referenced below re-checked against live upstream state. Issue
#3297 still closed (2026-06-15), PR #3576 still merged (2026-06-15), PR
#2959/#3501/#3744/#3737 all still merged, matching every claim already in
this document. The only new flashinfer artifact since the 2026-07-23 status
below is a pre-release, **v0.6.16rc3** (2026-07-28), a single cubin-checksum
and Sm107a build fix with nothing touching attention dispatch. The SGLang
`Gemma4ForConditionalGeneration` attention-backend allowlist was re-verified
against source on the newest SGLang release, **v0.5.16** (2026-07-25,
newer than the v0.5.15 tag checked below): still `("trtllm_mha", "triton",
"ascend", "intel_xpu")`, flashinfer still not accepted. `triton` remains
permanently mandatory for all four Gemma-4 profiles.

## Status 2026-07-23 — flashinfer v0.6.14/v0.6.15/v0.6.15.post1 released; new SM12x NVFP4 MoE GEGLU progress (unvalidated); triton still mandatory

Three flashinfer releases postdate the 2026-06-29 status below: **v0.6.14**
(2026-07-02), **v0.6.15** (2026-07-17), **v0.6.15.post1** (2026-07-21).
Neither changes anything about the SGLang allowlist finding below —
`attention_backend: triton` remains permanently mandatory for all Gemma-4
profiles regardless of flashinfer version. But v0.6.14/v0.6.15 do contain
new, previously untracked upstream movement relevant to the **NVFP4** side of
Gemma-4 (see `SGLANG_GEMMA4_UPSTREAM_BUG.md`, not this doc's head_dim=512
scope):

- **v0.6.14** highlights "Gemma 4 and W4A16 on Blackwell RTX Pro and DGX
  Spark", bundling the already-tracked #3576 plus **new** PR #3501 ("Add
  gated tanh-GELU (GeluTanh) activation to CUTLASS fused MoE (GEMMA 4)",
  merged 2026-06-11) — validated only on H200/SM90 per the PR body.
- **v0.6.15** goes further: "Gemma 4 and MiniMax-M3 NVFP4 MoE now run on
  Blackwell SM12x (consumer / DGX Spark), enabled by two new NVFP4 MoE
  activation functions — gelu_tanh and swiglu_oai — added to the SM12x MoE
  path." This is PR [#3744](https://github.com/flashinfer-ai/flashinfer/pull/3744)
  (merged 2026-07-01, addresses flashinfer issue #3683, also adds
  zero-padding for non-128-aligned `intermediate_size` — the PR body names
  "Gemma-4's 704" explicitly) and PR #3737. This is a flashinfer-kernel-level
  path to the same GEGLU-activation gap that `SGLANG_GEMMA4_UPSTREAM_BUG.md`
  attributes to stalled SGLang PR #22928, independent of that PR merging.
  **Unvalidated on our cluster:** the Gemma image we run
  (`xomoxcc/dgx-spark-sglang:0.5.14-gemmadiffusion-sm121`) still pins
  flashinfer **0.6.13** (`scripts/patches/sglang-0.5.14-gemma4-diffusion-sm121.recipe:60`),
  not 0.6.15, and it's unconfirmed whether SGLang's MoE runner actually
  dispatches Gemma-4 NVFP4 through the flashinfer path that gained this
  activation. Cross-referenced in `SGLANG_GEMMA4_UPSTREAM_BUG.md`.
- No change to the head_dim=512/attention-backend finding itself: the SGLang
  allowlist (`server_args.py`, confirmed unchanged on `main` and tag
  `v0.5.15`) still hard-rejects `attention_backend=flashinfer` for
  `Gemma4ForConditionalGeneration` before any weight load. `triton` remains
  the only correct setting for all four Gemma-4 profiles.
- **Repo state confirmed 2026-07-23:** both BF16 profiles
  (`google-gemma-4-26b-a4b-it.yml`, `google-gemma-4-31b-it.yml`) are back on
  `attention_backend: "triton"` (breadcrumb comment documents the reverted
  2026-06-24 flashinfer flip) — the outstanding revert noted in the
  2026-06-29 status below and in `SGLANG_GEMMA4_UPSTREAM_BUG.md` is done.

## Status 2026-06-29 — SGLang allowlist permanently blocks `attention_backend=flashinfer` for Gemma4; TESTWEISE flip moot

**CRITICAL (cross-ref `FLASHINFER_0.6.12_TODO.local.md` update 2026-06-21):** SGLang's
`_handle_model_specific_adjustments` in `server_args.py` rejects
`attention_backend=flashinfer` for `Gemma4ForConditionalGeneration` via an explicit
allowlist **before any weight load**, with `AssertionError: "Gemma4 only supports
trtllm_mha, triton, or intel_xpu attention backend"`. Live-confirmed on the
`nvidia-gemma-4-31b-it-nvfp4.yml` profile. Consequences:

1. **PR #3576 is moot for Gemma4.** Even in flashinfer 0.6.13 stable, SGLang never
   routes Gemma4 to the flashinfer attention backend. #3576 can only benefit Gemma4
   if SGLang's allowlist is relaxed in a future release.
2. **The 2026-06-24 TESTWEISE flip** (`attention_backend: triton` → `flashinfer` on
   `google-gemma-4-26b-a4b-it.yml` and `google-gemma-4-31b-it.yml`) was applied without
   knowledge of the allowlist and must be reverted. `attention_backend: triton` is
   **permanently mandatory** for all Gemma-4 profiles — not "until validated on
   ≥ 0.6.13rc2". **Action: verify both BF16 profiles are back on `triton` and update
   stale "triton mandatory until flashinfer bumped" comments to say "triton permanently
   mandatory per SGLang allowlist".**
3. **The §7 follow-up items** (flip triton → flashinfer, test crash paths, benchmark
   flashinfer-attn vs triton-attn) are **superseded**. The open Gemma-4 attention
   optimization path is **`trtllm_mha` vs `triton`** — both allowlist-permitted;
   `trtllm_mha` routes through flashinfer's trtllm-gen kernels and may benefit from
   PR #3576 (unverified on our cluster).

## Status 2026-06-26 — flashinfer **v0.6.13 stable** released (2026-06-24T22:36Z); PR #3576 now in a STABLE release

PR #3576 (merged to `main` 2026-06-15, present in v0.6.13rc2) is now also in
**flashinfer 0.6.13 stable**, released 2026-06-24T22:36Z. v0.6.13 compares
against v0.6.12rc3, so all rc2 content — including #3576 — is in stable. This
**supersedes** the table entry below that listed "0.6.13 stable (bare tag) — not
released yet" and the per-PR cell that said #3576 "first appears in nightly
`v0.6.13-20260615`": #3576 is now shipped in a tagged stable release. The
preferred bump target is now `FLASHINFER_VERSION=0.6.13` (stable) rather than the
`0.6.13rc2` pin noted in the 2026-06-24 block. The `attention_backend: triton`
workaround is still required on any image whose flashinfer pin is < 0.6.13rc2.

## Status 2026-06-24 — BF16 Gemma profiles now pin the 0.6.13rc2 image (PR #3576 present); attention_backend flipped triton → flashinfer (TESTWEISE)

The two BF16 Gemma-4 profiles (`google-gemma-4-26b-a4b-it.yml`,
`google-gemma-4-31b-it.yml`) now pin
**`xomoxcc/dgx-spark-sglang:0.5.14-gemmadiffusion-sm121`** (flashinfer
**0.6.13rc2**, *testweise*), which **does contain PR #3576**. This **supersedes**
the 2026-06-19 claim below that "none of the images we ship or build today
contain #3576" and that the BF16 profiles run on `0.5.11-gemma4-sm121`
(flashinfer 0.6.11) — both are now stale.

**Flip applied 2026-06-24 (TESTWEISE):** the two BF16 profiles
(`google-gemma-4-26b-a4b-it.yml`, `google-gemma-4-31b-it.yml`) have now been
switched `attention_backend: triton` → **`flashinfer`** to exercise the §7
re-validation on the running image (both crash paths + flashinfer-vs-triton
benchmark). **Revert to `triton` if either crash path fires or flashinfer is not
faster** — triton remains the known-good fallback. The two NVFP4 profiles already
carried `attention_backend: flashinfer` (latent, blocked by other bugs upstream
of attention). The §7 Follow-up checklist below is now in progress, not pending.

## Status 2026-06-19 (image facts superseded by 2026-06-24) — v0.6.13rc2 (GitHub Latest, 2026-06-17) contains #3576; bump target identified

**The upstream fix has landed.** PR
[#3576](https://github.com/flashinfer-ai/flashinfer/pull/3576)
("feat(attention): head_dim=512 support for attention prefill & decode for
Gemma 4 on SM120/121") **merged into `main` on 2026-06-15** by maintainer
@bkryu, which **closed issue
[#3297](https://github.com/flashinfer-ai/flashinfer/issues/3297) as Done**.
Scope confirms our root cause: the old persistent kernel is restricted to
head_dim≤256 and new tile configs add hd=512 on SM12x (RTX PRO 6000 + DGX
Spark/GB10), prefill + decode, Q=bf16 / KV=bf16|fp8_e4m3 — covering both the
decode tuple (`NUM_MMA_KV=1, NUM_WARPS_Q=1, NUM_WARPS_KV=4`) and the
prefill/extend tuple (`NUM_MMA_KV=2, NUM_WARPS_Q=4, NUM_WARPS_KV=1`).

**BUT it is not in any release we can ship today:**

| Channel                                                              | Has #3576?                         |
|----------------------------------------------------------------------|------------------------------------|
| flashinfer **0.6.12** stable (our recipe override pin)               | ❌                                 |
| **0.6.13rc1** (2026-06-10)                                           | ❌                                 |
| Nightly **v0.6.13-20260615** and later (built off `main` post-merge) | ✅                                 |
| **v0.6.13rc2** (2026-06-17, GitHub "Latest")                         | ✅ (tagged after 2026-06-15 merge) |
| **0.6.13 stable** (released 2026-06-24)                              | ✅ (includes rc2 content)          |

Our deployed images are further back still — the `0.5.12` image pins
flashinfer **0.6.11.post1**, and the BF16 Gemma profiles run on
`xomoxcc/dgx-spark-sglang:0.5.11-gemma4-sm121` (flashinfer 0.6.11). **None of
the images we ship or build today contain #3576**, so the
`attention_backend: triton` workaround remains MANDATORY on all four Gemma-4
profiles for now. See the **Follow-up** section below for the bump trigger.

### Follow-up — monitor for the release that ships #3576

> **Update 2026-06-29: Release-monitoring items done; flashinfer-attn follow-up
> superseded by SGLang allowlist — see Status 2026-06-29 at the top of this document.
> Open item: `trtllm_mha`-vs-`triton` benchmark.**

- [x] **Watch for flashinfer 0.6.13 stable** (or a chosen nightly
  ≥ `v0.6.13-20260615` / `0.6.13.dev20260615`) containing PR #3576.
  Releases: <https://github.com/flashinfer-ai/flashinfer/releases>.

  > **Update 2026-06-19:** Release-Monitoring-Trigger has fired. **v0.6.13rc2**
  > (2026-06-17) is now the GitHub "Latest" release and **contains PR #3576**
  > (it was tagged after the 2026-06-15 merge; rc1 from 2026-06-10 does NOT
  > contain it). There is still no bare `v0.6.13` stable tag. rc2 is the
  > actionable bump target. Next step: pin `FLASHINFER_VERSION=0.6.13rc2` in
  > `scripts/patches/sglang-0.5.12-sm121.recipe:63`, rebuild the image, and
  > run the Gemma-4 flashinfer-attention test (both crash paths — CG-on decode
  > tuple and `--disable-cuda-graph` prefill/extend tuple). **The
  > `attention_backend: triton` workaround on all four Gemma-4 profiles remains
  > MANDATORY until the image is actually bumped to rc2 (or later) and both
  > crash paths are confirmed green.**

  > **Update 2026-06-26:** flashinfer **v0.6.13 stable** released 2026-06-24T22:36Z. ✓ Done.

- [x] When available, bump `FLASHINFER_VERSION` in
  `scripts/patches/sglang-0.5.12-sm121.recipe:63` (or pin the nightly) and
  rebuild the image. Verify in-image: `python3 -c "import flashinfer;
  print(flashinfer.__version__)"`.

  > **Update 2026-06-26:** Recipes bumped to `FLASHINFER_VERSION=0.6.13` stable;
  > see `FLASHINFER_0.6.12_TODO.local.md` update 2026-06-26. Re-build outstanding. ✓ Done (recipes).

- [ ] Flip `attention_backend: "triton"` → `"flashinfer"` on the **two BF16
  profiles** (`google-gemma-4-26b-a4b-it.yml:63`, `google-gemma-4-31b-it.yml:60`)
  and re-validate. The two NVFP4 profiles already carry
  `attention_backend: "flashinfer"` (latent — blocked by other bugs before
  attention; do not assume it works until those clear).

  > **Update 2026-06-29: MOOT — SGLang allowlist (see Status 2026-06-29).** SGLang rejects
  > `attention_backend=flashinfer` for `Gemma4ForConditionalGeneration` before weight load.
  > The 2026-06-24 TESTWEISE flip must be reverted; `triton` is permanently mandatory.

- [ ] **Test BOTH crash paths** — passing one does NOT imply the other:
  CG-on (decode tuple, fires at startup capture) and `--disable-cuda-graph`
  (prefill/extend tuple, fires on first forward).

  > **Update 2026-06-29: MOOT** — SGLang blocks `attention_backend=flashinfer` for
  > Gemma4 before weight load; crash paths unreachable.

- [ ] **Benchmark flashinfer-attn vs triton-attn** (peak throughput, see
  `feedback_peak_not_agg`) before flipping any profile flag in production —
  the only reason to leave triton is if flashinfer isn't actually faster.
  #3576's own DGX Spark/GB10 numbers (prefill 34.6 TFLOP/s @ s_qo=8192;
  decode KV-bandwidth-bound) suggest a win but it is unmeasured on our cluster.

  > **Update 2026-06-29: SUPERSEDED.** flashinfer-attn not selectable for Gemma4
  > (SGLang allowlist). See new `trtllm_mha`-vs-`triton` benchmark item below.

- [ ] **Benchmark `trtllm_mha` vs `triton` on Gemma-4** (peak throughput, see
  `feedback_peak_not_agg`). Both are allowlist-permitted. `trtllm_mha` routes through
  flashinfer's trtllm-gen kernels and may benefit from the head_dim=512 work in PR #3576
  (unverified on our cluster). Only replace `triton` if `trtllm_mha` is measurably
  faster on both decode and prefill paths.
- [ ] Update the "triton mandatory" comments in the two BF16 profiles
  (`google-gemma-4-26b-a4b-it.yml`, `google-gemma-4-31b-it.yml`) to state
  **"triton permanently mandatory per SGLang allowlist"** (not "until validated on
  ≥ 0.6.13rc2") and close out TODO §7 in `FLASHINFER_0.6.12_TODO.md`.

## Status 2026-06-14 (superseded by the 2026-06-16 entry above)

PR #3576 remains **OPEN and unmerged**. SGLang v0.5.13 (released 2026-06-13) ships flashinfer 0.6.12 (PR #26854) but does NOT contain the head_dim=512 fix — PR #3576 is not in v0.6.12 or v0.6.13rc1. `attention_backend: triton` workaround remains required on all Gemma-4 profiles. `scitrera/dgx-spark-sglang:0.5.13` not yet on DockerHub; cluster default stays on 0.5.12 images regardless.

## Status (re-verified 2026-06-11 — Fix-PR #3576 opened by maintainer)

**PR #2959 is necessary but NOT sufficient. The `head_dim=512` dispatch gap
persists in FlashInfer 0.6.11 / 0.6.11.post1 / 0.6.11.post2 / 0.6.11.post3
for a specific MMA-tile configuration that Gemma-4's global-attention
layers actually use on SM121.** FlashInfer shipped three post-releases
since the original discovery — v0.6.11.post1 (2026-05-13),
v0.6.11.post2 (2026-05-14), and v0.6.11.post3 (2026-05-15) — none
contains a fix for the missing dispatch tuple; their release notes
mention no `head_dim`, `prefill.cuh`, or Gemma-4 changes. As of
2026-05-31, **v0.6.12 stable shipped 2026-05-29** and still does **not**
contain the **two** missing `head_dim=512` dispatch instantiations — decode
`(NUM_MMA_Q=1, NUM_MMA_KV=1, NUM_WARPS_Q=1, NUM_WARPS_KV=4)` and prefill/extend
`(NUM_MMA_Q=1, NUM_MMA_KV=2, NUM_WARPS_Q=4, NUM_WARPS_KV=1)` (no `head_dim` /
`prefill.cuh` entry in the v0.6.12 changelog; see "What PR #2959 fixed" below
for both tuples and the CG-on-vs-eager reason only one shows per run).
**v0.6.13rc1 (2026-06-10) likewise contains NO head_dim=512 fix.**
Note also that SGLang 0.5.12 /
0.5.12.post1 still pin flashinfer at **0.6.11.post1**, so even moving to
the current default image `xomoxcc/dgx-spark-sglang:0.5.12.post1-sm121`
does not bring v0.6.12 — and would not fix this even if it did. Upstream
issue [#3297](https://github.com/flashinfer-ai/flashinfer/issues/3297)
had zero comments as of 2026-05-31; as of 2026-06-11 it has **4 comments**:
third-party repro (2026-06-03), our own root-cause analysis (2026-06-04),
maintainer @bkryu confirmation (2026-06-09) noting that PR #2959 covers only
trtllm kernels (not an option for SM120/121), and maintainer @bkryu
announcing PR #3576 (2026-06-11T05:37Z). Fix-PR #3576 is **open and unreviewed**
— not in v0.6.12 nor v0.6.13rc1; see "Upstream PRs" table below.
**The workaround (`attention_backend=triton`) remains required until #3576
merges, ships in a flashinfer release, and our image's flashinfer pin is
bumped to that release.** The bug was
prematurely marked "fixed" in the 2026-05-10 status; a fresh
`gemma-4-26b-a4b-it` BF16 matrix sweep on 2026-05-11 (image
`xomoxcc/dgx-spark-sglang:0.5.11-sm121`, flashinfer 0.6.11) shows that
`attention_backend: flashinfer` still crashes deterministically on every
Gemma-4 forward — exact same `Invalid configuration` error message, just at
a different `prefill.cuh` line (2978 instead of 2615).

Concrete results from the 2026-05-11 sweep (18 cases,
`results/sglang_nn4_tp4_ep1/gemma-4-26b-a4b-it/0.5.11/`):

| Backend combo                                                     |                               Result |
|-------------------------------------------------------------------|-------------------------------------:|
| `triton`-MoE + `flashinfer`-attn (Tests 01–03, all 3 CG variants) |                   3× `startup_crash` |
| `triton`-MoE + `triton`-attn (Tests 04–06)                        |                      3× outcome=13 ✓ |
| `fi_cutlass`-MoE + `flashinfer`-attn (Tests 07–09)                | 2× `startup_crash`, 1× `bench_crash` |
| `fi_cutlass`-MoE + `triton`-attn (Tests 10–12)                    |                      3× outcome=13 ✓ |
| `fi_cutedsl`-MoE + `flashinfer`-attn (Tests 13–15)                |                   3× `startup_crash` |
| `fi_cutedsl`-MoE + `triton`-attn (Tests 16–18)                    |                   3× `startup_crash` |

**Summary**: every `attention_backend: flashinfer` case fails. Every
`attention_backend: triton` case (with `triton`-MoE or `fi_cutlass`-MoE)
succeeds. The `flashinfer_cutedsl` MoE backend is independently broken on
Gemma-4 — separate failure mode, not covered by this doc.

The Triton-attention path remains the only working option for Gemma-4
under SGLang 0.5.11 on SM121 — same workaround as before, but now confirmed
to be **still required** on the current image generation, not just
"intentional pending A/B benchmark".

**Image situation today:**
- `xomoxcc/dgx-spark-sglang:0.5.11-sm121` and
  `xomoxcc/dgx-spark-sglang:0.5.11-gemma4-sm121` — both pin
  **`FLASHINFER_VERSION=0.6.11`** in their recipes. Despite the recipe
  comment that this would unblock fi-attn for Gemma-4 global layers,
  it does NOT — see the new dispatch-gap detail below.
- All four Gemma-4 model profiles
  (`google-gemma-4-26b-a4b-it.yml`, `google-gemma-4-31b-it.yml`,
  `bg-digitalservices-gemma-4-26b-a4b-it-nvfp4.yml`,
  `nvidia-gemma-4-31b-it-nvfp4.yml`) keep `attention_backend: triton` —
  this is the right setting, do not change.
- Stock SGLang **v0.5.11** (`scitrera/dgx-spark-sglang:0.5.11`) bumps
  flashinfer to 0.6.8.post1 — also still affected (one version below the
  0.6.11 we tested, but even 0.6.11 doesn't fix the dispatch gap).
- Legacy dev1 recipes (`sglang-sm121-dev1.recipe`,
  `sglang-gemma4-sm121-dev1.recipe`) pinned 0.6.8.post1 — still affected.
  (Both recipes removed 2026-06-19; recover from git history. The
  `0.5.10-20260429-*-sm121-dev1` images remain on Docker Hub for rollback.)

## What PR #2959 actually fixed vs. what's still missing

PR #2959 added `head_dim=512` support to a subset of the FlashInfer
`BatchPrefillWithPagedKVCacheDispatched` template parameter space — enough
to make `head_dim=512` syntactically valid in the dispatch table. But the
template is also parameterized by `NUM_MMA_Q × NUM_MMA_KV × NUM_WARPS_Q ×
NUM_WARPS_KV`, and **not all combinations of those parameters were
instantiated for `head_dim=512`**.

**TWO distinct tuples are missing**, not one. Both Gemma-4 models (26B-A4B
MoE *and* 31B dense) hit exactly these two at `head_dim=512`
(`NUM_MMA_D_QK = NUM_MMA_D_VO = 32`), both rejected at `prefill.cuh:2978`.
Re-verified 2026-06-04 from the raw head-pod logs of the 2026-05-11/15
0.5.11 sweep (`results/.../gemma-4-26b-a4b-it/0.5.11/` and
`.../gemma-4-31b-it/`):

| Path                           | Missing tuple                                           | Fires when                                                          |
|--------------------------------|---------------------------------------------------------|---------------------------------------------------------------------|
| **`forward_decode`**           | `NUM_MMA_Q=1 NUM_MMA_KV=1 NUM_WARPS_Q=1 NUM_WARPS_KV=4` | CUDA-graph **capture** (CG-on) → `startup_crash`                    |
| **`forward_extend`** (prefill) | `NUM_MMA_Q=1 NUM_MMA_KV=2 NUM_WARPS_Q=4 NUM_WARPS_KV=1` | **first forward** in eager / `--disable-cuda-graph` → `bench_crash` |

```
NUM_MMA_D_QK=32     (= head_dim / 16 = 512 / 16)   ← head_dim=512 on BOTH QK and VO
NUM_MMA_D_VO=32     (= 512 / 16)
NUM_MMA_Q=1         ← ALWAYS 1, in both tuples and across every crash (incl. dense 31B
                      with long prompts). Q is split across NUM_WARPS_Q, not MMA-Q.
```

So it is **not** purely the decode tile — the prefill/extend path does **not**
resolve either. You only ever observe one tuple per run: with CUDA graphs on,
SGLang captures the *decode* graph at startup, so the decode tuple aborts
capture before any request runs; in eager mode there's no capture, so the
very first forward is a *prefill* and the extend tuple aborts before decode is
ever reached. Neither run survives to touch the other path. The distinguishing
axes between the two are `NUM_MMA_KV` (1 vs 2) and the warp split
(`WARPS_Q × WARPS_KV` = 1×4 vs 4×1) — **not** `NUM_MMA_Q`.

The dispatch macro in `prefill.cuh:2978` enumerates the compiled template
instantiations and rejects these tuples as "Invalid configuration", asking
the user to file an upstream issue. The error is deterministic, fires on
the first global-attention layer, and is identical across all four TP ranks.

Note that this is a **separate** dispatch line from the original symptom in
the 2026-04 era of this doc (`prefill.cuh:2615`) — that one was the truly
unsupported `head_dim=512` itself. PR #2959 fixed the 2615 line; the 2978
line is a sister gap in the same dispatch macro. (Older flashinfer 0.6.8.post1
runs print the same two tuples at line 2615; #2959 only moved the macro to
2978 and left both tuples uninstantiated.)

## Affected models

Any model with `head_dim > 256` using `attention_backend=flashinfer`:

- `google/gemma-4-26B-A4B-it` (MoE, `global_head_dim=512` on full-attention layers)
- `google/gemma-4-31B-it` (dense, same `global_head_dim=512`)
- `bg-digitalservices/Gemma-4-26B-A4B-it-NVFP4` (NVFP4 MoE, same architecture)
- `nvidia/Gemma-4-31B-IT-NVFP4` (NVFP4 dense, same architecture)

Gemma-4 uses hybrid attention: sliding-window layers have `head_dim=256` (works
fine), but every 6th layer is a full-attention layer with `global_head_dim=512`
(crashes). The crash triggers on the first global-attention layer during forward.

Other models with standard `head_dim` (≤256) are unaffected.

## Symptom

Crash at the first global-attention layer, either during CUDA-graph capture
(CG-on → decode tuple) or on the first forward in eager mode (→ extend/prefill
tuple). Same dispatch macro, two slightly different line numbers depending on
FlashInfer version.

**Decode tuple** (CG-on, capture aborts):
```
RuntimeError: Error in function 'BatchPrefillWithPagedKVCacheDispatched'
  at flashinfer/data/include/flashinfer/attention/prefill.cuh:2978:
  FlashInfer Internal Error: Invalid configuration :
    NUM_MMA_Q=1 NUM_MMA_D_QK=32 NUM_MMA_D_VO=32 NUM_MMA_KV=1
    NUM_WARPS_Q=1 NUM_WARPS_KV=4
  please create an issue and report the issue to the developers.
```

**Extend/prefill tuple** (eager / `--disable-cuda-graph`, first forward aborts):
```
RuntimeError: Error in function 'BatchPrefillWithPagedKVCacheDispatched'
  at flashinfer/data/include/flashinfer/attention/prefill.cuh:2978:
  FlashInfer Internal Error: Invalid configuration :
    NUM_MMA_Q=1 NUM_MMA_D_QK=32 NUM_MMA_D_VO=32 NUM_MMA_KV=2
    NUM_WARPS_Q=4 NUM_WARPS_KV=1
  please create an issue and report the issue to the developers.
```

(`prefill.cuh:2615` in flashinfer ≤ 0.6.9; `prefill.cuh:2978` in 0.6.11 after
PR #2959 expanded the dispatch table — the dispatch logic was shifted lower
in the file, both tuples remained unsupported.)

Decode stack trace (CG-on, captured 2026-05-11 from a flashinfer-0.6.11 build):
```
gemma4_causal.py:529  self.self_attn(...)
  → gemma4_causal.py:367  self.attn(...)
    → radix_attention.py:138  forward_batch.attn_backend.forward(...)
      → base_attn_backend.py:95  self.forward_decode(...)
        → flashinfer_backend.py:920  decode_wrapper.forward(...)
          → flashinfer/decode.py:1509  self._cached_module.paged_run(...)
            → flashinfer/prefill.py:707  paged_run_func(...)
              → flashinfer/attention/prefill.cuh:2978  DISPATCH FAILS
```

Extend stack trace (eager, Test 02 / Test 08): the crash is in `forward_extend`
(`model_runner.py:3063` → `flashinfer_backend.py:813 forward_extend`), the
prefill counterpart of the decode trace above — same `prefill.cuh:2978`.

Wrapped in:
```
Exception: Capture cuda graph failed: ... Invalid configuration ...
  (Possible solutions hint: lower --mem-fraction-static / --cuda-graph-max-bs,
   disable --enable-torch-compile, or use --disable-cuda-graph)
```

The hint is misleading — `disable_cuda_graph: true` does NOT fix this; it just
trades the decode tuple for the extend tuple. Test 02
(`02_triton-moe_fi-attn_no-cuda-graph`) and Test 08 crash on `forward_extend`
with the `NUM_MMA_KV=2 NUM_WARPS_Q=4 NUM_WARPS_KV=1` tuple, i.e. the prefill
path is independently broken, not just CUDA-graph capture.

The `NUM_MMA_D_QK=NUM_MMA_D_VO=32` comes from `head_dim/16 = 512/16 = 32` (on
both QK and VO → genuine `head_dim=512`). Both dispatch gaps are compile-time
checks, not runtime kernel failures — deterministic, affect all TP ranks
simultaneously, fire before any benchmark workload runs.

## Root cause (verified from source 2026-06-04)

**This is NOT a missing dispatch-table entry — it is a register-budget
rejection that head_dim=512 categorically cannot pass in the FA2/FA3 prefill
kernel.** Earlier revisions of this doc called it a "missing instantiation PR
#2959 forgot to add"; reading the shipped `prefill.cuh` (flashinfer 0.6.11, in
`xomoxcc/dgx-spark-sglang:0.5.11-sm121`) disproves that.

### Why we always see exactly two tuples, both with `NUM_MMA_Q=1`

In `BatchPrefillWithPagedKVCacheDispatched`, `NUM_MMA_Q`, `NUM_WARPS_Q` and
`NUM_WARPS_KV` are **pure functions of `CTA_TILE_Q`** (`prefill.cuh:2923–2925`
calling `get_num_mma_q`/`get_num_warps_q`/`get_num_warps_kv`, lines 72–90).
`CTA_TILE_Q` is dispatched at runtime to one of `{16, 64, 128}`
(`DISPATCH_CTA_TILE_Q`, `utils.cuh:113`):

| `CTA_TILE_Q` | `NUM_MMA_Q` (>64→2) | `NUM_WARPS_Q` (>16→4) | `NUM_WARPS_KV` (=4/wq) |
|--------------|---------------------|-----------------------|------------------------|
| 16           | 1                   | 1                     | 4                      |
| 64           | 1                   | 4                     | 1                      |
| 128          | 2                   | 4                     | 1                      |

Our two crash tuples map **exactly**:
- **decode** (query-len 1 → `CTA_TILE_Q=16`): `NUM_MMA_Q=1 NUM_WARPS_Q=1 NUM_WARPS_KV=4`
- **prefill/extend** (`CTA_TILE_Q=64`): `NUM_MMA_Q=1 NUM_WARPS_Q=4 NUM_WARPS_KV=1`

`NUM_MMA_KV` is then derived at runtime from the smem/register budget
(`DISPATCH_NUM_MMA_KV(min(max_num_mma_kv_smem, max_num_mma_kv_reg), …)`,
line 2964) → 1 for decode, 2 for prefill in our logs. The prefill tuple is
**not** a "multi-MMA-Q" shape — its 64 query rows come from `NUM_WARPS_Q=4`
(4×16), with `NUM_MMA_Q=1`. `NUM_MMA_Q` only reaches 2 at `CTA_TILE_Q=128`,
which is never selected here: the head_dim=512 Q-smem tile alone
(`128 × 512 × 2 B = 128 KB`) won't fit. That's why `NUM_MMA_Q=1` in 100% of
crashes (228/228, both models incl. the dense 31B with long prompts).

### What actually rejects the config: `KTraits::IsInvalid()`

The error at `prefill.cuh:2978` fires because `KTraits::IsInvalid()`
(lines 158–165) returns `true`. The decisive clause (line 162):

```cpp
NUM_MMA_Q * (8 * NUM_MMA_D_VO + 2 * sizeof(DTypeQKAccum) * NUM_MMA_KV) >= 256
```

For head_dim=512, `NUM_MMA_D_VO = 512/16 = 32`, so `8 * NUM_MMA_D_VO = 256`
**hits the threshold on its own** — before any `NUM_MMA_Q` / `NUM_MMA_KV`
contribution. Evaluated for our tuples (BF16 → `DTypeQKAccum=float`, 4 B):
- decode  `1·(8·32 + 2·4·1) = 264 ≥ 256` → invalid
- prefill `1·(8·32 + 2·4·2) = 272 ≥ 256` → invalid

This is a **register-budget guard**: a head_dim=512 output tile needs ~256
accumulator registers/thread (8 regs × 32 VO-MMA tiles), at/over the
~255-reg/thread hardware limit. So **every** head_dim=512 configuration is
rejected by this kernel — any `NUM_MMA_Q≥1`, any `NUM_MMA_KV`, BF16 or
fp16-accum alike (the `8·32` term dominates regardless). The FA2/FA3 prefill
kernel categorically tops out near head_dim=256, exactly as PR #2959's own
description says:

> "FlashInfer FA2/FA3 kernels don't support head_dim > 256"

### Consequence for the fix

"Adding the missing tuple to the dispatch table" (the natural first instinct)
**will not work** for `BatchPrefillWithPagedKVCacheDispatched` — there is no
table to extend; `IsInvalid()` rejects head_dim=512 on register grounds.
PR #2959 added head_dim=512 to the **trtllm** kernels (per its title:
*"Add head_dim=512 support for trtllm attention kernels"*), a different code
path. The real bug is that SGLang's flashinfer decode/prefill wrapper on SM121
routes Gemma-4's head_dim=512 attention into this FA2 path
(`decode.py:1509 paged_run → prefill.py:707 → prefill.cuh`) instead of the
trtllm kernel. The fix lives at that dispatch decision, not in the FA2 tuple
table.

> **Confidence:** the `IsInvalid()` arithmetic and the `CTA_TILE_Q` mapping
> above are verified from the shipped 0.6.11 source. The "route to trtllm
> instead" conclusion is a strong inference from PR #2959's title — not yet
> traced end-to-end through the FlashInfer/SGLang wrapper dispatch logic.

## Workaround

**`attention_backend=triton`** — SGLang's Triton attention backend handles
`head_dim=512` correctly. PR #22079 in sgl-project/sglang added SM120/121-specific
block sizes for Triton attention that prevent the PTX register exhaustion that
originally affected Gemma-4 on GB200/sm100a. On our SM121/GB10 cluster, Triton
attention with `head_dim=512` works for both CG-on and eager modes.

This is the recommended workaround for all Gemma-4 model profiles until
FlashInfer gains `head_dim=512` support.

## Upstream PRs

| Repo                     | PR                                                               | Title                                                                                                                                                       | Status                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
|--------------------------|------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| flashinfer-ai/flashinfer | [#2959](https://github.com/flashinfer-ai/flashinfer/pull/2959)   | [Fmha] Add head_dim=512 support for trtllm attention kernels                                                                                                | **merged 2026-04-22** (in v0.6.10rc1 / v0.6.10 / v0.6.10.post1 / v0.6.11), but **incomplete** — covers neither the decode tuple `(NUM_MMA_KV=1, NUM_WARPS_Q=1, NUM_WARPS_KV=4)` nor the prefill/extend tuple `(NUM_MMA_KV=2, NUM_WARPS_Q=4, NUM_WARPS_KV=1)` (both `NUM_MMA_Q=1, head_dim=512`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| sgl-project/sglang       | [#22079](https://github.com/sgl-project/sglang/pull/22079)       | [nvidia] Gemma4 nvfp4 fix                                                                                                                                   | **merged** (2026-04-10)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| flashinfer-ai/flashinfer | [#3297](https://github.com/flashinfer-ai/flashinfer/issues/3297) | [Bug] head_dim=512 dispatch gap on SM121 (Gemma-4 global attention) — NUM_MMA_Q=1 NUM_MMA_KV=1 NUM_WARPS_Q=1 NUM_WARPS_KV=4 not instantiated after PR #2959 | **CLOSED as Done 2026-06-15** (filed 2026-05-12; closed by the merge of PR #3576). History: third-party repro 2026-06-03, our root-cause analysis 2026-06-04, maintainer @bkryu confirmation 2026-06-09 noting PR #2959 covers only trtllm kernels, @bkryu announcing PR #3576 2026-06-11.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| flashinfer-ai/flashinfer | [#3576](https://github.com/flashinfer-ai/flashinfer/pull/3576)   | feat(attention): head_dim=512 support for attention prefill & decode for Gemma 4 on SM120/121                                                               | **MERGED into `main` 2026-06-15** by @bkryu (filed 2026-06-11T05:32Z). Scope: adds head_dim=512 to the `backend='fa2'` path for `BatchDecodeWithPagedKVCacheWrapper`, `BatchPrefillWithPagedKVCacheWrapper`, `BatchPrefillWithRaggedKVCacheWrapper` — prefill + decode; Q=bfloat16, KV=bfloat16 or fp8_e4m3; explicitly targets SM12x (RTX PRO 6000, DGX Spark / GB10); restricts the old persistent kernel to head_dim≤256 and adds new tile configs for hd=512. Benchmarks on DGX Spark/GB10 (SM121): prefill hd512 34.6 TFLOP/s @ s_qo=8192; decode KV-bandwidth-bound. Files: `include/flashinfer/attention/prefill.cuh`, `persistent.cuh`, `utils.cuh`, jinja kernel instantiations, `flashinfer/aot.py`, `test_fp8_prefill.py`, `test_batch_decode_kernels.py`. **Absent from v0.6.12 / v0.6.13rc1; first appeared in nightly `v0.6.13-20260615`, then v0.6.13rc2 (2026-06-17), and is now in flashinfer 0.6.13 STABLE (released 2026-06-24). Workaround remains required until our image's flashinfer pin is bumped to ≥ 0.6.13rc2 — see the Follow-up section at the top.** |

PR #22079 in SGLang fixed the **Triton attention** side of the `head_dim=512`
problem (PTX register exhaustion on SM100a/GB200). The companion FlashInfer
attention fix (PR #2959) merged on 2026-04-22 and is in v0.6.10rc1+ (stable
release v0.6.10 was tagged 2026-05-04) — but, as the 2026-05-11 sweep proves,
**does not cover the two parameter tuples Gemma-4 actually hits on SM121**
(one on the decode path, one on prefill/extend — see "What PR #2959 fixed").

Our **`xomoxcc/dgx-spark-sglang:0.5.11-(gemma4-)sm121`** image (current
production for Gemma-4 profiles) pins **flashinfer 0.6.11**, which contains
PR #2959 but does not contain the still-missing instantiations. Therefore on
the currently deployed Gemma-4 image:
- `attention_backend=triton` works (PR #22079 fix active) — this is what
  the profiles use today, and it remains the only working option.
- `attention_backend=flashinfer` is **still broken** for Gemma-4 on SM121
  pending a follow-up FlashInfer release with the missing template
  instantiations.

**Upstream-Issue gefiled 2026-05-12**: [flashinfer-ai/flashinfer#3297](https://github.com/flashinfer-ai/flashinfer/issues/3297)
mit Repro-Konfig (`Gemma-4 26B-A4B-it`, TP=4, SM121, flashinfer 0.6.11,
`attention_backend=flashinfer`, `cuda_graph_max_bs=8`, BF16), vollem Stack-Trace
ab `prefill.cuh:2978`, den zwei fehlenden Dispatch-Tuples (decode + prefill),
betroffenen Modellen und Cross-Links auf verwandte Issues/PRs (#2959, #3016,
#2555, #3170, vllm#40677, Dao-AILab/flash-attention#2427).

**Issue-Verlauf (verifiziert 2026-06-11):** 4 Kommentare insgesamt — Third-Party-Repro
2026-06-03; unsere Root-Cause-Analyse 2026-06-04; Maintainer @bkryu
2026-06-09 bestätigt den Bug und weist darauf hin, dass PR #2959 nur
trtllm-Kernels abdeckt (kein Pfad für SM120/121); @bkryu kündigt 2026-06-11T05:37Z
Fix-PR [#3576](https://github.com/flashinfer-ai/flashinfer/pull/3576) an
("feat(attention): head_dim=512 support for attention prefill & decode for
Gemma 4 on SM120/121"). PR #3576 ist noch nicht in einem Release enthalten
(weder v0.6.12 noch v0.6.13rc1).

## Relationship to other bugs

- **Independent of** the Gemma-4 v0.5.10 Transformers fallback bugs
  (`SGLANG_GEMMA4_UPSTREAM_BUG.md`) — those are about missing native model
  implementation. This bug exists even WITH the native implementation.
- **Independent of** the FlashInfer FP4 dynamo tracing bug
  (`FLASHINFER_CUDA_VERSION_SUBPROCESS_UPSTREAM_BUG.md`) — different FlashInfer
  component (attention vs quantization).
- **Related to** SGLang issue #22277 (Gemma4 E4B fp8 KV cache crash with
  `num_kv_shared_layers > 0`) — same model family, different failure mode.

## Files

- `roles/k8s_dgx/model_profiles/google-gemma-4-26b-a4b-it.yml` — **must be on
  `attention_backend: triton` permanently** (SGLang allowlist, see Status 2026-06-29).
  The 2026-06-24 TESTWEISE flip to `flashinfer` was moot and **reverted 2026-07-23**
  (confirmed live: `attention_backend: "triton"` with a breadcrumb comment). The
  pinned `0.5.14-gemmadiffusion-sm121` / flashinfer 0.6.13rc2 image carries PR
  #3576, but SGLang blocks `attention_backend=flashinfer` for Gemma4 regardless
  of the flashinfer version.
- `roles/k8s_dgx/model_profiles/google-gemma-4-31b-it.yml` — same.
- NVFP4 profiles are blocked by other bugs before reaching this one, but
  would also need `attention_backend: triton` once unblocked.
- `matrixtest_matrices/sglang_nn4_tp4_ep1/gemma-4-26b-a4b-it/...0.5.11_..._n4_ep1.yaml` —
  the 2026-05-11 sweep that re-discovered this dispatch gap. All 9
  `attention_backend: flashinfer` test cases (Tests 01–03, 07–09, 13–15)
  crashed with the `Invalid configuration` error documented above. Reference
  data for the upstream issue.
- `results/sglang_nn4_tp4_ep1/gemma-4-26b-a4b-it/0.5.11/nv580.142_sglang-0.5.11_gemma-4-26b-a4b-it_4n_1pp_4tp_ep1_01_triton-moe_fi-attn/...head_*.log` —
  full head-pod log with the traceback and `prefill.cuh:2978` reference.
