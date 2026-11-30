# SGLang/vLLM Upstream Bugs: MoE + Expert Parallelism (moe_wna16 + modelopt_quant)

## Status

**Open upstream (vLLM only)** — re-verified 2026-06-11 (current default image `xomoxcc/dgx-spark-sglang:0.5.12.post1-sm121`). Bug exists in both SGLang and vLLM (code originated in vLLM PR #14447). Present in SGLang v0.5.10 (2026-04-06) and v0.5.10.post1 (2026-04-09, flashinfer bump only). SGLang v0.5.11 released 2026-05-05 ("The Tenacity Release"); **SGLang v0.5.12.post1 released 2026-05-26** — still contains no `moe_wna16` EP fix. **SGLang v0.5.13 — official GitHub Release published 2026-06-13** (~1081 commits ahead of v0.5.12.post1) — commit search over the v0.5.12.post1..v0.5.13 delta confirms **none of the tracked fix PRs (#20869, #21612, #21630, #23531, #20963) are in v0.5.13**. Contains the EPLB Qwen3 fix (PR #21822, merged 2026-04-09; verified ancestor of the v0.5.11 tag), but **does not contain a `moe_wna16` EP fix**: PR #21630 / #21612 / #20963 / #20869 are all still open and unchanged since their last activity (see below). vLLM v0.20.1 was tagged 2026-05-04 (point-release after v0.20.0 from 2026-04-27); **vLLM v0.20.2 released 2026-05-10** (point-release; release notes contain no `moe_wna16`/qzeros/EP fix); vLLM v0.21.0 released 2026-05-15; **vLLM v0.22.0 released 2026-05-29; vLLM v0.22.1 released 2026-06-05; vLLM v0.23.0 released 2026-06-15** — none of v0.22.0 / v0.22.1 / v0.23.0 contains a `moe_wna16` EP fix (v0.23.0 release notes mention no `moe_wna16`/qzeros/`expert_parallel`; PR #35598 still OPEN); the bug is still unpatched in vLLM. All other referenced PRs re-verified 2026-06-11: vllm#35598 unchanged since 2026-04-13 author rebase (still only initial Gemini bot review from 2026-02-28 — no human reviewer has engaged; mergify[bot] flagged a merge conflict 2026-05-23; 5 reviewers requested, none engaged), **vllm#36026 closed without merge by the author on 2026-04-25** after 8+ weeks with no maintainer review (author offered to reopen if needed); sglang#20869 stale since 2026-03-18, sglang#21630 stale since 2026-03-29, sglang#21612 stale since 2026-03-29, sglang#20963 still OPEN — no activity since b8zhong's 2026-05-27 review which noted significant merge conflicts. **Update 2026-05-31:** our report issue sglang#21602 was auto-closed by the stale bot on 2026-05-30 (no fix merged — workaround still required); PR #23531 last activity was 2026-04-30 (not 2026-05-10 as stated below).

**Re-verified 2026-06-14:** v0.5.13 is an official GitHub Release since 2026-06-13.
Source-confirmed in v0.5.13: (a) moe_wna16 qzeros EP bug unfixed — `w13_qzeros`
and `w2_qzeros` branches in `moe_wna16.py` still use `tp_rank` + global
`expert_id` without EP remapping; (b) modelopt NVFP4 input_scale else-branch EP
bug unfixed — `modelopt_quant.py` ~L1944-1946 still does
`w13_input_scale.max(dim=-1).values` without EP slicing; (c) ModelOptModelLoader
SHARDED_STATE bug unfixed — `loader.py` ~L2548 still raises on
`LoadFormat.SHARDED_STATE`. All three monkey-patches still required. PRs
#20869/#21630/#21612/#23531/#20963 still OPEN; vLLM PR #35598 still OPEN (merge
conflict); EPLB bug stays FIXED. Issue #24502 still OPEN.

**Update 2026-06-19:** (a) SGLang PRs #20869 and #21630 were **closed without
merge on 2026-06-18** by maintainer `hnyls2002` (closed as superseded). The EP
input-scale slicing, `CutlassMoEParams num_local_experts`, and SM120 MoE-backend
auto-resolution they carried are now on `main`, but are **NOT in v0.5.13** (tag
cut 2026-06-11, before these fixes committed). All three monkey-patches in
`sglang_launch.sh` / `sglang_shard_launch.sh` remain required on any released
version including v0.5.13. (b) **vLLM v0.23.0 released 2026-06-15** — release
notes confirmed to contain no `moe_wna16` / qzeros / EP fix; vLLM PR #35598
remains OPEN (last updated 2026-05-23); bug still unpatched in vLLM.

**Clarification 2026-06-24 — EP input-scale slicing ("else-branch") NOT yet on main:**
The 2026-06-19 update above says the EP input-scale slicing "is now on main"
(carried by #20869/#21630). Source inspection of `modelopt_quant.py` on main
(post-2026-06-22) contradicts this for the `else` branch: ~lines 2061-2062 still
read `layer.w13_input_scale.max(dim=-1).values` with **no EP slicing**. The
`_slice_scale()` helper and `moe_ep_rank` exist only inside the `elif` block
(flashinfer_cutlass/trtllm path). What DID land on main via the closed PRs:
`CutlassMoEParams num_local_experts` fix and SM120 MoE-backend auto-routing. The
**`else`-branch `w13_input_scale` EP slice** (the fix tracked by PR #23531 and
our monkey-patch) remains **absent from main and all releases** — the
monkey-patch is still required. PR #23531 still OPEN.

**Re-verified 2026-06-24 — SHARDED_STATE dispatch FIXED on main (NOT in v0.5.13):**
PR #25820 ("[NVIDIA] Support NVFP4 MoE for DeepSeek-V4", merged 2026-06-22)
fixes the `ModelOptModelLoader` SHARDED_STATE dispatch bug: `get_model_loader()`
(`loader.py` ~line 3140) now short-circuits to `ShardedStateLoader` before
`ModelOptModelLoader` is ever returned when `load_format==SHARDED_STATE`. The
fix arrived via #25820, not via the long-open PR #21612 (which remains open).
The fix is **not in v0.5.13** (tag cut 2026-06-11, before the 2026-06-22 merge).
The loader-dispatch monkey-patch in `sglang_launch.sh` / `sglang_shard_launch.sh`
is still required on any released image; it can be removed once a release or
Docker image carries post-2026-06-22 main.

**Re-verified 2026-06-29 — SHARDED_STATE monkey-patch now REMOVABLE on v0.5.14+:**
SGLang **v0.5.14** released 2026-06-26 and ships PR #25820 (merged 2026-06-22).
The threshold stated in the 2026-06-24 update above ("can be removed once a release
or Docker image carries post-2026-06-22 main") is now met. **Action item: the
`ModelOptModelLoader` SHARDED_STATE loader-dispatch monkey-patch in `sglang_launch.sh`
and `sglang_shard_launch.sh` can be removed on any image built from v0.5.14+.**
**Done 2026-11-10:** removed from `sglang_shard_launch.sh` (all profiles and
`default_sglang_image` are on 0.5.14+); `sglang_launch.sh` no longer carried it.
All three remaining bugs — (a) `moe_wna16` qzeros EP (vLLM PR #35598 still open,
vLLM still at v0.23.0), (b) NVFP4 input_scale `else`-branch EP slicing (SGLang
PR #23531 still open), (c) `_shuffle_rows_torch` `a_map`/`c_map` OOB (separate
doc `SGLANG_NVFP4_SHUFFLE_ROWS_OOB_UPSTREAM_BUG.md`) — remain unfixed in v0.5.14.
PR #27588 ("[quantization] NVFP4 MoE: split fused w13 gate/up global scales",
in v0.5.14) is a different correctness fix and does not address the EP slicing issue.

**Re-verified 2026-07-06:** vLLM **v0.24.0 released 2026-06-29** — release notes
contain no `moe_wna16`/qzeros/`expert_parallel` fix; PR #35598 is still OPEN,
no activity since 2026-05-23 (stalled). Bug (a) remains unpatched through
vLLM v0.24.0.

**Re-verified 2026-07-23:** SGLang **v0.5.15 released 2026-07-10**, **v0.5.15.post1
released 2026-07-14** — source-confirmed on the v0.5.15.post1 tag: `modelopt_quant.py`'s
`else` branch still reads `layer.w13_input_scale.max(dim=-1).values.to(torch.float32)`
with no EP slicing, byte-identical to the bug described here; the fix tracked by PR
#23531 is not in either release. vLLM **v0.25.0 released 2026-07-11**, **v0.25.1
released 2026-07-14** — neither contains a `moe_wna16`/qzeros/`expert_parallel` fix; PR
#35598 is still OPEN, no activity since 2026-05-23. **Forward-looking note:** SGLang PR
[#30448](https://github.com/sgl-project/sglang/pull/30448) ("Refactor FP4 quantization
and remove deprecated JIT kernels"), merged to `main` 2026-07-14 but **NOT in any
release yet** (the file is still present, unchanged, in v0.5.15.post1), deletes
`python/sglang/jit_kernel/nvfp4.py` and strips `cutlass_moe_fp4` out of
`cutlass_moe.py` entirely; `ModelOptNvFp4FusedMoEMethod.create_moe_runner` now raises
`NotImplementedError` for `moe_runner_backend=cutlass` instead of constructing
`CutlassMoEParams`. Once a release ships this, the "CutlassMoEParams uses global
num_experts with EP" bug below becomes moot (the code path is gone, not fixed in
place) and our documented `cutlass`-backend fallback will hard-error — `triton` and
`flashinfer_cutlass` are unaffected, and the `else`-branch input-scale bug (PR #23531)
is untouched by #30448 and remains required.

**Re-verified 2026-07-28:** SGLang **v0.5.16 released 2026-07-25** (tag created
2026-07-24). Source-confirmed on the v0.5.16 tag that the 2026-07-23
forward-looking note above has now materialized: `python/sglang/jit_kernel/nvfp4.py`
returns 404 via the GitHub contents API (file deleted, not just modified), and
`sglang/srt/layers/moe/cutlass_moe.py` no longer contains a `cutlass_moe_fp4`
function (only `cutlass_fused_experts_fp8` remains). `ModelOptNvFp4FusedMoEMethod.create_moe_runner`
in `modelopt_quant.py` (~line 2452 on v0.5.16) now reads:
`if moe_runner_backend.is_cutlass(): raise NotImplementedError("moe_runner_backend=cutlass
is not supported for NVFP4 MoE. Use --moe-runner-backend flashinfer_cutlass instead.")`.
**This means the two sections below, "Deeper Issue: cutlass_fp4_group_mm CUDA kernel
assert with EP" and "CutlassMoEParams uses global num_experts with EP", are historical
as of v0.5.16: the buggy code path was deleted, not fixed in place.** Any image built
from v0.5.16+ cannot select `moe_runner_backend=cutlass` for NVFP4 MoE at all; it hard-errors
with a clear `NotImplementedError` instead of the silent assertion/crash documented below.
`triton` and `flashinfer_cutlass` remain the only viable NVFP4 MoE backends, `flashinfer_cutlass`
is already the cluster default and is unaffected either way.

The **`else`-branch input-scale EP-slicing bug is NOT touched by v0.5.16**: source-confirmed
`modelopt_quant.py` still reads `layer.w13_input_scale.max(dim=-1).values.to(torch.float32)`
with no EP slicing (same line as in v0.5.15.post1), so that monkey-patch remains required.
PR #23531, PR #21612, and PR #20963 are all still OPEN with no new activity since the
2026-07-23 check. Issue #24502 is still OPEN.

The **`moe_wna16` qzeros EP bug is confirmed unchanged on both sides**: source-inspected
SGLang v0.5.16 `moe_wna16.py` (still `tp_rank = get_parallel().tp_rank` and direct
`param.data[expert_id, ...]` indexing, no EP remap) and vLLM **v0.26.0** (released
2026-07-27, `vllm/model_executor/layers/quantization/moe_wna16.py` still `tp_rank =
get_tensor_model_parallel_rank()` and the same unguarded `param.data[expert_id, ...]`
pattern, byte-for-byte the same bug as documented). vLLM v0.26.0 release notes contain
no `moe_wna16`/qzeros/`expert_parallel` fix. vLLM PR #35598 is still OPEN, no activity
since 2026-05-23. Bug (a) remains unpatched through vLLM v0.26.0.

**Re-verified 2026-08-15:** SGLang **v0.5.17** (tag `b6a09f38f`, 2026-08-08) is
still the latest release, no new SGLang release since the 2026-07-28 check.
The v0.5.17 release notes contain no `moe_wna16`/qzeros/`flashinfer_cutlass`/
`input_scale`/`expert_parallel` mentions. Source-confirmed on the v0.5.17 tag:
`moe_wna16.py` still has `tp_rank = get_parallel().tp_rank` at line 458, and
the unguarded `param.data[expert_id, ...]` indexing is unchanged in both the
`w13_qzeros` branch (lines 500/502) and the `w2_qzeros` branch (line 504),
byte-for-byte the same bug, only line-shifted from the doc's earlier v0.5.9
reference (491-504). Bug (b), the `modelopt_quant.py` `else`-branch
`input_scale` EP-slicing gap, drifted to ~line 2278 on v0.5.17
(`w13_input_scale = layer.w13_input_scale.max(dim=-1).values.to(torch.float32)`,
still no EP slice); the `_slice_scale()` helper (lines 2262-2272) remains
confined to the `elif` `flashinfer_cutlass`/`trtllm` branch. On the vLLM side,
**v0.27.0 released 2026-08-10** and **v0.27.1 released 2026-08-11** (latest):
release notes have no `moe_wna16`/qzeros/`expert_parallel` hits, and
`vllm/model_executor/layers/quantization/moe_wna16.py` on the v0.27.1 tag
still has `tp_rank = get_tensor_model_parallel_rank()` at line 575 with the
same unguarded pattern at lines 613-625, bug unchanged, line-shifted from the
doc's 492-505. PR/issue states re-checked: vLLM #35598 still OPEN, idle since
2026-05-23; SGLang #23531 still OPEN, idle since 2026-04-30; #21612 still
OPEN, idle since 2026-03-29 (moot, SHARDED_STATE already fixed via #25820);
#20963 still OPEN, idle since 2026-05-27; #21630/#20869 remain CLOSED
(2026-06-18). Issue #24502 is still OPEN with new activity, three comments on
2026-06-29/07-16/07-17 (`ronhuafeng`, `b8zhong`, `kenzhangwangshu`) converging
on `flashinfer_cutedsl` + DeepEP + `low_latency` (#25525) as the intended path
instead of `flashinfer_trtllm`. This is a Blackwell/DeepEP topic, not directly
relevant to SM121/GB10, and offers no fix for the bugs tracked here. All three
monkey-patches (p20, p23, p28) remain consistent with the current state. Our
cluster image is now `xomoxcc/dgx-spark-sglang:0.5.17-sm121` (repo commit
`59d7912`).

**Re-verified 2026-08-21:** No new SGLang release (still v0.5.17) or vLLM
release (still v0.27.1) since the 2026-08-15 check; all tracked PRs/issues
unchanged (vLLM #35598 OPEN idle since 2026-05-23, #36026 CLOSED; SGLang
#23531/#21612/#20963 OPEN with no new activity, #21630/#20869/#21602/#21603
CLOSED unchanged, #24502 OPEN with no new comments since 2026-07-17); all
three monkey-patches (p20, p23, p28) remain required and unchanged.

**Re-verified 2026-08-28:** SGLang **v0.5.18** released 2026-08-22 (tag `71de97b264b04dcd514cf904003028aefe9775c8`). Release notes contain no `moe_wna16`/qzeros/`input_scale`/`expert_parallel` fix (grepped the full release body; only unrelated NVFP4 MoE hits: CuTeDSL NVFP4 MoE quantization #28354, MiniMax NVFP4-on-SM100 routing #32229, MoE deferred finalize #33618). Source-confirmed on the v0.5.18 tag: `moe_wna16.py` still has `tp_rank = get_parallel().tp_rank` at line 458 and the unguarded `param.data[expert_id, ...]` indexing at lines 500/502 (`w13_qzeros`) and 504 (`w2_qzeros`), identical line numbers to the v0.5.17 tag, no drift. `modelopt_quant.py`'s `else`-branch `w13_input_scale = layer.w13_input_scale.max(dim=-1).values...` (no EP slice) is now at line 2450 on the v0.5.18 tag (was ~2278 on v0.5.17); `_slice_scale()` remains confined to the `elif` flashinfer_cutlass/trtllm branch. Confirmed unchanged on `main` too (`upstream/main` HEAD `d56706459c8e52ec3ab1c41dae778e4fe03e0da3`, 2026-08-28): `moe_wna16.py` lines identical (458/500/502/504), `modelopt_quant.py` else-branch now at line 2499. On the vLLM side, **v0.27.0** (2026-08-10) and **v0.28.0** (released 2026-08-26, latest) are new since the 2026-08-15 check that had only seen v0.27.1: neither release's notes mention `moe_wna16`/qzeros/`expert_parallel`, and `vllm/model_executor/layers/quantization/moe_wna16.py` on the v0.28.0 tag still has `tp_rank = get_tensor_model_parallel_rank()` at line 581 with the same unguarded pattern at lines 624/626/629, bug unchanged, line-shifted from v0.27.1's 575/613-625.

PR/issue state changes since 2026-08-21: SGLang PR [#21612](https://github.com/sgl-project/sglang/pull/21612) was auto-closed by the stale bot 2026-08-26 (no fix merged, "no updates in 149 days") — already moot for us since the SHARDED_STATE dispatch bug it targeted was separately fixed via PR #25820 (2026-06-22), so this closure changes no conclusion, only PR state (open to closed). vLLM PR [#35598](https://github.com/vllm-project/vllm/pull/35598) received a stale-bot warning comment on 2026-08-22 ("automatically closed if no further activity occurs within 30 days") but remains OPEN; no maintainer has engaged. SGLang #23531 (idle since 2026-04-30), #20963 (idle since 2026-05-27), and #24502 (idle since 2026-07-17) all unchanged. #21630/#20869/#21602/#21603 remain CLOSED unchanged. All three monkey-patches (p20, p23, p28) remain required and unchanged. Our cluster image is unchanged at `xomoxcc/dgx-spark-sglang:0.5.17-sm121`.

**Re-verified 2026-09-02:** No new SGLang release (still v0.5.18, 2026-08-22)
or vLLM release (still v0.28.0, 2026-08-26) since the 2026-08-28 check.
`moe_wna16.py` untouched on both SGLang `main` (270 commits since 2026-08-28,
none touching the file) and vLLM `main` (728 commits since v0.28.0, none
touching the file); `modelopt_quant.py`'s `else`-branch EP-slicing gap also
untouched. PR/issue states unchanged: SGLang #23531 OPEN idle since
2026-04-30, #20963 OPEN idle since 2026-05-27, #24502 OPEN idle since
2026-07-17, #21630/#20869/#21602/#21603/#21612 all CLOSED unchanged; vLLM
#35598 OPEN, still no maintainer engagement since the 2026-08-22 stale-bot
warning. All three monkey-patches (p20, p23, p28) remain required and
unchanged. Cluster image unchanged at `xomoxcc/dgx-spark-sglang:0.5.17-sm121`.

**Re-verified 2026-09-10:** SGLang **v0.5.19** released 2026-09-05 (tag
`0bcd822377da7b5718e674eaf9c870d349424dd1`). Release notes contain no
`moe_wna16`/qzeros/`input_scale`/`expert_parallel` fix. Source-confirmed on
the v0.5.19 tag: `moe_wna16.py` still has `tp_rank = get_parallel().tp_rank`
at line 458 and the unguarded `param.data[expert_id, ...]` indexing at
lines 500/502 (`w13_qzeros`) and 504 (`w2_qzeros`), identical line numbers
to v0.5.17/v0.5.18, no drift. `modelopt_quant.py`'s `else`-branch
`w13_input_scale = layer.w13_input_scale.max(dim=-1).values...` (no EP
slice) is now at line 2559 on the v0.5.19 tag (was 2499/2450 previously);
`_slice_scale()` remains confined to the `elif` flashinfer_cutlass/trtllm/
cutedsl branch. On the vLLM side, **v0.28.0** (2026-08-26) and **v0.29.0**
(released 2026-09-09, latest) are new since the 2026-08-28 check: neither
release's notes mention `moe_wna16`/qzeros/`expert_parallel`, and
`vllm/model_executor/layers/quantization/moe_wna16.py` on the v0.29.0 tag
still has `tp_rank = get_tensor_model_parallel_rank()` at line 580 with the
same unguarded pattern at lines 623/625/628, bug unchanged, line-shifted
from v0.28.0's 581/624/626/629.

PR/issue state changes since 2026-09-02: SGLang PR
[#20963](https://github.com/sgl-project/sglang/pull/20963) ("[Nvidia]1/N
Modelopt Quantization Refactorization", the long-tracked vehicle for the EP
input-scale and CutlassMoEParams fixes) was **auto-closed by the stale bot
on 2026-09-07** ("no updates in 103 days"), not merged; `mergedAt` is null.
Its last real activity was b8zhong's 2026-05-27 review. This was the PR
this doc's "Related Upstream Issues & PRs" section flagged to "watch ...
for the NVFP4 input_scale and CutlassMoEParams fixes to appear in a
release", that vehicle is now dead (administratively closed, zero merged
code), and no successor PR has appeared. vLLM PR
[#35598](https://github.com/vllm-project/vllm/pull/35598) remains OPEN,
stale-labeled since 2026-08-22 ("automatically closed if no further
activity occurs within 30 days"), still no maintainer engagement, not yet
auto-closed as of today (30-day window runs to roughly 2026-09-21). SGLang
#23531 remains OPEN, idle since 2026-04-30; #24502 remains OPEN, idle since
2026-07-17; #21630/#20869/#21602/#21603/#21612 remain CLOSED unchanged. All
three monkey-patches (p20, p23, p28) remain required and unchanged.
Cluster image unchanged at `xomoxcc/dgx-spark-sglang:0.5.17-sm121`.

**Re-verified 2026-09-16:** No new SGLang release (still v0.5.19, 2026-09-05)
or vLLM release (still v0.29.0, 2026-09-09). PR/issue state change since
2026-09-10: SGLang issue [#24502](https://github.com/sgl-project/sglang/issues/24502)
("flashinfer_trtllm MoE runner has no DeepEP fused func registered") was
**auto-closed by the stale bot today, 2026-09-16**, last real activity a
2026-07-17 comment confirming `flashinfer_cutedsl + deepep + low_latency` as
the practical workaround, no fix merged, purely administrative. Not our bug's
code path (targets DeepEP registry dispatch, not `moe_wna16`/`modelopt_quant.py`
EP-slicing), so no conclusion changes. SGLang #23531 remains OPEN, idle since
2026-04-30. vLLM PR #35598 remains OPEN, still stale-labeled since 2026-08-22,
not yet auto-closed (projected window still about 5 days out). Source-verified
p20/p23/p28 anchors are all intact against the v0.5.19 tag (`moe_wna16.py`
line 495 `if "w13_qzeros" in weight_name:`; `modelopt_quant.py` else-branch
input-scale code verbatim; p28's `CutlassMoEParams` target confirmed still
absent since PR #30448, so it self-gates as a no-op, unchanged from prior
cycles): none needed re-anchoring in the 2026-09-11 patch pass (commit
958c98d), consistent with their absence from that commit's changed-file
list. **Local note: cluster image bumped from
`xomoxcc/dgx-spark-sglang:0.5.17-sm121` to
`xomoxcc/dgx-spark-sglang:0.5.19-sm121`** (repo commits f36d51b/958c98d/
5c07a34, 2026-09-11..15), the prior two status entries' "Cluster image
unchanged at 0.5.17-sm121" lines are now stale and should read 0.5.19-sm121;
this entry's own source-checks were run directly against the v0.5.19 tag, so
no substantive conclusion changes.

> **Re-verified 2026-09-22:** SGLang **v0.5.20** released 2026-09-18 (tag
> commit `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`), now the latest
> release, superseding v0.5.19. Release notes contain no
> `moe_wna16`/qzeros/`input_scale`/`expert_parallel` fix; the one adjacent
> note is PR #32114, which deletes the `cutlass_mla` attention backend, the
> non-Marlin `gptq` path and the AWQ AOT dequantize kernel, and removes
> `auto-round`'s and `moe_wna16`'s non-Marlin GPU fallback, none of which
> touches the qzeros weight-loader branches tracked here (source-confirmed,
> see below). Source-confirmed on the v0.5.20 tag: `moe_wna16.py`'s diff
> against v0.5.19 is purely a formatter pass (one blank line removed, one
> assert reformatted from `assert (...), "msg"` to `assert ..., ("msg")`),
> no logic change. `tp_rank = get_parallel().tp_rank` now at line 457 (was
> 458); the unguarded `param.data[expert_id, ...]` indexing now at lines
> 499/501 (`w13_qzeros`) and 503 (`w2_qzeros`), same pattern, same bug.
> `modelopt_quant.py`'s `else`-branch `w13_input_scale =
> layer.w13_input_scale.max(dim=-1).values.to(torch.float32)` (no EP slice)
> is now at line 2633 (was 2559 on v0.5.19); `_slice_scale()` (def now at
> line 2616) remains confined to the `elif` flashinfer_cutlass/trtllm/cutedsl
> branch. p28's `CutlassMoEParams` target remains absent (unchanged since PR
> #30448 in v0.5.16), still self-gates as a no-op.
>
> On the vLLM side, **v0.30.0** released today, 2026-09-22, superseding
> v0.29.0 (2026-09-09). Its release notes list a `moe_wna16` loading fix
> under the Intel XPU section, but it is PR #52651 ("[Bugfix][Quantization]
> [XPU] Fix moe_wna16 linear weight loading"), source-diff-confirmed to
> patch an unrelated bug: `MoeWNA16Config.get_quant_method`'s LINEAR
> delegate path was not carrying `packed_modules_mapping` through to the
> GPTQ/AWQ config it rebuilds, so fused names (`qkv_proj`, `gate_up_proj`)
> resolved to `UnquantizedLinearMethod`. Nothing in the
> `moe_wna16_weight_loader` closure or the qzeros EP branches is touched;
> confirmed directly on the v0.30.0 tag, `tp_rank =
> get_tensor_model_parallel_rank()` now at line 595 (was 580 on v0.29.0,
> shifted by PR #52651's unrelated additions earlier in the file) and the
> unguarded `param.data[expert_id, ...]` pattern still at lines 638/640/643,
> bug unchanged. **vLLM PR #35598's projected auto-close (around
> 2026-09-21, flagged last cycle) did not happen:** still OPEN, still
> stale-labeled since 2026-08-22, 2 comments total, no new activity. SGLang
> #23531 remains OPEN, idle since 2026-04-30. All three monkey-patches
> (p20, p23, p28) remain required and unchanged. Local note: cluster image
> stays at `xomoxcc/dgx-spark-sglang:0.5.19-sm121`; a v0.5.20-sm121 image is
> being prepared (repo commits 63e72da/f3f29e1, 2026-09-22) but not yet
> built or deployed, no effect on this doc's conclusions yet.

> **Re-verified 2026-09-25:** No new SGLang release since v0.5.20 (2026-09-18,
> still latest). No new vLLM release since v0.30.0 (2026-09-22, still
> latest). **vLLM PR #35598 was auto-closed by the stale bot on
> 2026-09-24T01:45:23Z** ("automatically closed due to inactivity"),
> confirmed via the issue timeline: labeled `stale` 2026-08-22, no further
> human comment, closed by `github-actions[bot]`, not merged, not reopened.
> This is the same administrative-closure pattern already logged for SGLang
> #21602/#21603 and issue #24502 elsewhere in this doc, it does not fix the
> bug, it just ends the PR's open lifetime. The "Related Upstream Issues &
> PRs" list below still describes #35598 as open and should now be read as
> superseded by this entry. SGLang #23531 remains OPEN, idle since
> 2026-04-30, no change. Local note: repo commit `3214ed2` (dated 2026-09-22
> per `git log`) flipped `default_sglang_image` to
> `xomoxcc/dgx-spark-sglang:0.5.20-sm121`; the live cluster is now confirmed
> running that image on all sglang pods (checked today via `kubectl`). This
> doc's 2026-09-22 entry already source-confirmed `moe_wna16.py` and
> `modelopt_quant.py` directly against the v0.5.20 tag (formatter-only diff,
> qzeros/EP-scale bug unchanged, only line-shifted), so nothing new to
> re-verify now that v0.5.20 is live. All three monkey-patches (p20, p23,
> p28) remain required and unchanged.

> **Re-verified 2026-09-28:** No new SGLang release since v0.5.20 (2026-09-18,
> still latest). No new vLLM release since v0.30.0 (2026-09-22, still
> latest). `moe_wna16.py` unchanged on `main` (HEAD `df378bca42`,
> 2026-09-28T16:59:59+08:00): `tp_rank = get_parallel().tp_rank` at line 457,
> unguarded `param.data[expert_id, ...]` at lines 499/501/503, byte-for-byte
> the same bug. `modelopt_quant.py`'s `else`-branch `w13_input_scale` (no EP
> slice) drifted to line 2725-2726 on `main` (unrelated churn since
> v0.5.20's line 2633); still unfixed. New on `main` only, not fixing our
> bug: a new `_input_scale_to_local_experts()` helper (line 2283) and a
> `_build_mega_moe_weights()` method appeared, EP-aware, but wired only into
> a new `moe_a2a_backend=megamoe` path, not into the tracked `else` branch.
> Worth re-checking on future cycles in case a follow-up PR reuses it there.
> SGLang #23531 remains OPEN, idle since 2026-04-30. vLLM #35598 stays
> CLOSED (2026-09-24), no reopen. The "Related Upstream Issues & PRs" static
> list's vLLM #35598 line was corrected today to reflect the 2026-09-24
> closure. New adjacent PR spotted, not ours: sgl-project/sglang#37796
> ("2-bit experts, expert streaming, N-contiguous GEMV", open) touches a
> different `moe_wna16.py` code path (generic GPTQ zeros unpack), not the
> qzeros EP-remap closure. All three monkey-patches (p20, p23, p28) remain

> **Re-verified 2026-10-11:** No new SGLang tag since v0.5.21 (2026-10-02);
> `git tag --contains e289989933` still returns nothing, so the moe_wna16
> qzeros fix (PR #41807) is in no release. No commits to `moe_wna16.py` on
> `main` (`ad8b1e1f85`, 2026-10-10) since 2026-10-03. Offline replay of the
> patch set (real patch modules against git-archive trees): `p20` applies on
> v0.5.21 but reports ANCHOR-DRIFT (no write, no crash) on `main`, as
> predicted, so it becomes a warning-only no-op on the first image that
> contains `e289989933`; `p23` applies on v0.5.21 and `main`. Correction to
> the 2026-10-03 entry: `p28` is NOT required: its gate (`CutlassMoEParams` in
> `modelopt_quant.py`) has not matched since v0.5.16 (PR #30448) and it logs
> "gate not matched, skipping" on v0.5.21 and `main`; the live patches for
> this doc are `p20` (until `e289989933` ships) and `p23`. The modelopt `else`
> branch (`w13_input_scale = layer.w13_input_scale.max(dim=-1).values...`, no
> EP slice) is still unfixed on `main` (line 2738);
> `_input_scale_to_local_experts()` remains used only in the MegaMoE
> `w2_input_scale` paths. New `modelopt_quant.py` commits since 2026-10-03
> (`d20bdc1443` per-token NVFP4 ReLU2 #39199, `8ad24fb560` cached exclusion-
> pattern compile #42927, `10edb05e72` placement refactor) do not touch it.
> Local `p70` (fused-tail `is_layer_excluded` scope) is unrelated to this bug.
> SGLang #23531 remains OPEN (idle since 2026-04-30), #20963 CLOSED, adjacent
> #37796 OPEN (idle since 2026-09-14). vLLM v0.31.0 (2026-10-05) still has the
> unguarded `tp_rank` / `param.data[expert_id, ...]` qzeros loader in
> `moe_wna16.py`; vLLM #35598 stays CLOSED (2026-09-24).

> **Re-verified 2026-10-12:** No new SGLang tag since v0.5.21 (2026-10-02); `git tag --contains e289989933` and `37678784c6` still return nothing. upstream/main HEAD `f006fb49ec` (2026-10-12) has no commits to `moe_wna16.py` or `modelopt_quant.py` since 2026-10-11. Offline replay is unchanged: `p20` applies on v0.5.21 and reports ANCHOR-DRIFT (no write) on `main`; `p23` applies on both; `p28` logs "gate not matched, skipping" on both. vLLM tag `v0.31.1rc0` (`e37e51dd24`, 2026-10-06, prerelease; latest release still v0.31.0) changes only the `w13_qzeros` w1/w3 boundary to `shard_size // bit8_pack_factor`; the loader still uses `tp_rank` and an unguarded `param.data[expert_id, ...]`, so the qzeros EP bug is still present. SGLang #23531 and #37796 remain OPEN, vLLM #35598 remains CLOSED.

> **Re-verified 2026-11-10:** SGLang **v0.5.22** (`35ce313293`, 2026-10-13) and **v0.5.23** (`7df5dd09bc`, 2026-10-28, release notes 2026-11-02) are new; both contain `e289989933` (#41807, qzeros EP/TP sharding fix), so the qzeros half is now fixed in a tagged release. Offline replay (bare tag, no recipe source patches): `p20` reports ANCHOR-DRIFT (no write) on v0.5.22, v0.5.23 and `main` (HEAD `170804b40a`, 2026-11-10) because `moe_wna16.py` now uses `layer.moe_tp_rank` and `_local_expert_ids()`; on v0.5.21 (the image in use) it still applies. `p20` is therefore redundant for any image >= 0.5.22 and only needed while the image stays on v0.5.21. `p23` still applies on v0.5.22, v0.5.23 and `main`: the generic `else` branch in `modelopt_quant.py` (`w13_input_scale = layer.w13_input_scale.max(dim=-1).values...`, line 2820 on `main`) is still unsliced. `p28` and `p26` log "gate not matched, skipping" everywhere (`CutlassMoEParams` and `cutlass_moe_fp4` no longer exist in `python/sglang/srt`). SGLang #23531 was CLOSED 2026-10-28 unmerged ("superseded", but the `_slice_scale` claim does not cover the else-branch) and #37796 CLOSED 2026-10-14 unmerged. vLLM: `moe_wna16.py` at v0.33.0 and v0.34.0rc0 still uses `tp_rank` with unguarded `param.data[expert_id, ...]` (bug unchanged); #35598 remains CLOSED.

> **Re-verified 2026-11-30:** No SGLang tag after v0.5.23 (`7df5dd09bc`); `main` HEAD `21ef22b439`. The image is now `xomoxcc/dgx-spark-sglang:0.5.23-sm121`, so `p20` (qzeros EP) is RETIRED, not merely skipped: the file is removed from `roles/k8s_dgx/files/sglang_patches/` and has a 2026-11-30 entry in `RETIRED_PATCHES.md` (precondition: the only two active image pins and all five live pods are on 0.5.23-sm121; `vllm_launch.sh` and the inline qzeros heredoc in `sglang_shard_launch.sh` are untouched); the change takes effect at the next deploy. Before retirement `p20` already reported "gate not matched, skipping" on v0.5.23 and `main` (offline replay). `p23` stays: it still applies on v0.5.23 and `main` (`modelopt_quant.py:2809` / `:2953`, generic `else` branch still unsliced; `_slice_scale` only in the cutedsl branch). PR #45520 (`2814704596`, 2026-11-29, per-layer MoE runner resolution for modelopt-nvfp4) rewrote parts of that file; that it does not slice the `else` input scale is inferred from reading the `else` branch on `main`, not from a full diff read. #23531 and #37796 remain CLOSED. vLLM v0.34.0 (2026-11-16) and `main` (`09cfb1a603`) `moe_wna16.py` still use `tp_rank` with unguarded `param.data[expert_id, ...]`; bug (a) unchanged there.

> **Re-verified 2026-10-03:** SGLang v0.5.21 was released 2026-10-02
> (v0.5.20 previous); at that tag `moe_wna16.py` still has the bug
> (`tp_rank = get_parallel().tp_rank`, unguarded `param.data[expert_id, ...]`)
> and `modelopt_quant.py`'s generic `else` branch
> `w13_input_scale = layer.w13_input_scale.max(dim=-1).values...` is
> unchanged at line 2726. **The qzeros half is now FIXED on `main`:** PR
> [#41807](https://github.com/sgl-project/sglang/pull/41807) ("Shard MoE
> WNA16 and Quark INT4-FP8 weights by the MoE placement") merged
> 2026-09-30T20:25:39Z as `e289989933`, not yet in any tag (v0.5.21 predates
> it). It replaces `tp_rank = get_parallel().tp_rank` with
> `layer.moe_tp_rank` and writes the qzeros through a new
> `_local_expert_ids(layer, expert_id)` helper (EPLB physical replicas, then
> the EP slice via `_map_global_expert_id_to_local_expert_id`), so global
> expert ids are no longer used to index the local `param.data`. That covers
> the bug this doc describes (global expert id used as local index, wrong TP
> rank under EP). `p20_moe_wna16_qzeros_ep.py` becomes redundant on the
> first image that contains `e289989933` (expected v0.5.22+; its anchor will
> drift, so it should noop with a warning, confirm before deploying). The
> modelopt half is NOT fixed: on `main` HEAD (`7be5e3473c`) the `else`
> branch is at line 2734 with no EP slice. `_input_scale_to_local_experts()`
> (line 2283) is used only for `w2_input_scale` in the `moe_a2a_backend=megamoe`
> branch (line 2702), and the only other EP slice (`_slice_scale`,
> `enable_flashinfer_cutedsl_moe` branch) predates this window, so neither
> covers the tracked branch. Only new `modelopt_quant.py` commit since
> 09-28 is `5423a4d885` (MegaMoE W13 layout, #39388), unrelated. SGLang
> #23531 remains OPEN (idle since 2026-04-30), #20963 CLOSED, adjacent #37796
> OPEN (idle since 2026-09-14). vLLM v0.30.0 is still latest (no new
> release, no re-check needed); vLLM #35598 stays CLOSED (2026-09-24).
> Patches p23 and p28 remain required and unchanged; p20 required until an
> image with `e289989933` ships.
> required and unchanged.

- vLLM: [PR #35598](https://github.com/vllm-project/vllm/pull/35598) — open since 2026-02-28, not merged. Author rebased onto `main` on 2026-04-13 (commit `c56eae0e`, merge-from-main only, no code changes); prior rebase 2026-03-05. Still only the initial Gemini bot review from 2026-02-28 — no human reviewer has engaged (mergify[bot] flagged a merge conflict 2026-05-23; 5 reviewers requested, none engaged; re-verified 2026-06-11)
- vLLM: [PR #36026](https://github.com/vllm-project/vllm/pull/36026) — fix wrong num_experts in moe_wna16 kernel dispatch. **Closed without merge 2026-04-25** by author (`weiguangli-io`) citing 8+ weeks with no maintainer review; offered to reopen if it becomes relevant. The sub-bug it fixed (kernel dispatch num_experts) remains unaddressed in vLLM `main`
- SGLang: no upstream issue or PR filed for the modelopt half; the moe_wna16 qzeros half was fixed independently by PR #41807 (see Related Upstream Issues & PRs)

Files:
- SGLang: `sglang/srt/layers/quantization/moe_wna16.py`, lines 491–504 (v0.5.9)
- vLLM: `vllm/model_executor/layers/quantization/moe_wna16.py`, lines 492–505

## Affected Configuration

- Quantization: `moe_wna16` (AWQ/GPTQ 4-bit MoE models with `zero_point: true`)
- Expert Parallelism: `ep_size > 1`
- Tensor Parallelism: `tp_size > 1`
- Tested with: Qwen3-235B-A22B MoE (128 experts), TP=2, EP=2, AWQ 4-bit

Models with `zero_point: false` (symmetric quantization) are **not affected** — qzeros loading is skipped entirely via early return.

## The Bug

The `moe_wna16_weight_loader` closure in `MoeWNA16Method.get_weight_loader()` has three code paths:

1. `if "w13_qzeros" in weight_name` — custom inline logic for gate/up qzeros
2. `elif "w2_qzeros" in weight_name` — custom inline logic for down qzeros
3. `else` — delegates to `FusedMoE.weight_loader` (handles qweight, scales)

The `else` path correctly calls `layer._map_global_expert_id_to_local_expert_id()` for EP remapping and uses the MoE-local TP rank for slicing. The qzeros paths bypass this and have **two bugs**:

### Bug 1: Global expert_id instead of local EP index

```python
# BUGGY: expert_id is global (0-127), param.data has shape [64, ...] with EP=2
param.data[expert_id, : shard_size // 2] = tensor   # IndexError when expert_id >= 64
```

The weight loader is called for all 128 experts on every rank. `FusedMoE.weight_loader` maps global → local and skips non-local experts. The qzeros branches index directly with the global id.

### Bug 2: Global tp_rank instead of MoE-local tp_rank

```python
# BUGGY: tp_rank is global (0 or 1), but moe_tp_size = tp_size/ep_size = 1 with EP=2
tensor = loaded_weight.view(layer.moe_tp_size, -1, loaded_weight.size(1))[tp_rank]
# view creates dimension of size 1, tp_rank=1 → IndexError
```

With EP, MoE layers don't use TP splitting (`moe_tp_size = 1`). The correct index is `layer.moe_tp_rank` (or equivalently `tp_rank % layer.moe_tp_size`), which is 0 on both ranks.

## Root Cause

The qzeros branches were written as special cases that bypass the generic `FusedMoE.weight_loader`. They handle the tensor reshaping differently from qweight/scales (different view dimensions), which is why they can't simply delegate. But they failed to replicate the EP-aware expert remapping and MoE-local TP rank logic that `FusedMoE.weight_loader` provides.

## Fix

For each qzeros branch, add EP remapping and use MoE-local TP rank:

```python
if "w13_qzeros" in weight_name:
    _local_id = layer._map_global_expert_id_to_local_expert_id(expert_id)
    if _local_id == -1:
        return
    _moe_tp_rank = tp_rank % layer.moe_tp_size  # or: layer.moe_tp_rank
    tensor = loaded_weight.view(
        layer.moe_tp_size, -1, loaded_weight.size(1)
    )[_moe_tp_rank]
    if shard_id == "w1":
        param.data[_local_id, : shard_size // 2] = tensor
    else:
        param.data[_local_id, shard_size // 2 :] = tensor
elif "w2_qzeros" in weight_name:
    _local_id = layer._map_global_expert_id_to_local_expert_id(expert_id)
    if _local_id == -1:
        return
    _moe_tp_rank = tp_rank % layer.moe_tp_size
    param.data[_local_id] = loaded_weight.view(
        loaded_weight.size(0), layer.moe_tp_size, -1
    )[:, _moe_tp_rank]
```

The fix is a no-op when `ep_size=1`: `_local_id == expert_id` (identity mapping) and `_moe_tp_rank == tp_rank` (modulo has no effect).

## Our Workaround

We monkey-patch `moe_wna16.py` at container startup in `sglang_launch.sh` and `sglang_shard_launch.sh` (Python string-replace before SGLang starts). Same pattern as the existing ShardedStateLoader progress-logging patch.

## Caveat: Is moe_wna16 + EP even the right combination?

The reason `moe_wna16` was originally chosen is to avoid the **Marlin repack memory peak**.
Without `--quantization moe_wna16`, SGLang auto-detects `AWQMarlinConfig`, which repacks
AWQ weights into Marlin format at load time. During repack, old and new tensors coexist in
GPU memory — for Qwen3-235B-A22B AWQ with TP=2, this peaks at ~109 GB per GPU (vs. 128 GB
available on DGX Spark).

However, this calculation assumes **TP=2 without EP**. With EP=2, the memory situation changes
fundamentally:

- **TP=2 only**: each GPU holds all 128 experts (TP-split) → ~62 GB weights, ~109 GB repack peak
- **TP=2 + EP=2**: each GPU holds only 64 experts (full weight per expert) → ~31–35 GB weights, ~55–60 GB repack peak → **fits comfortably in 128 GB**

This means the original motivation for `moe_wna16` (avoiding repack OOM) **disappears with EP**.
The standard `AWQMarlinConfig` code path goes through `FusedMoE.weight_loader`, which is
fully EP-aware and well-tested. The `moe_wna16` code path, by contrast, has the qzeros bug
documented above — precisely because it bypasses `FusedMoE.weight_loader` for a niche case
that few people apparently test with EP.

**Practical takeaway**: When using EP, consider dropping `quantization: "moe_wna16"` and
letting auto-detection use `AWQMarlinConfig` instead. This avoids the bug entirely and uses
the mainstream, well-tested code path. The monkey-patch documented here remains valid for
anyone who does need `moe_wna16 + EP` (e.g., on GPUs with less memory headroom), but it may
be solving a problem that doesn't need to exist.

## Additional Bug: EPLB crashes with Qwen3MoE and Qwen3.5MoE — **FIXED upstream, in v0.5.11+**

**Upstream status** (re-verified 2026-05-21):
- Qwen3.5: fixed via [PR #19767](https://github.com/sgl-project/sglang/pull/19767) (merged 2026-03-09, included in v0.5.10)
- Qwen3: [PR #21461](https://github.com/sgl-project/sglang/pull/21461) — closed without merge 2026-03-30 (CI failure), superseded by #21822
- Qwen3: [PR #21822](https://github.com/sgl-project/sglang/pull/21822) — **merged 2026-04-09 at 07:13 UTC** and shipped in **v0.5.11 (2026-05-05)** plus v0.5.12 (2026-05-16). Addresses `AttributeError: 'LazyValue' object has no attribute 'keys'` in `eplb_manager.py` for Qwen3 MoE. (Duplicate [PR #21820](https://github.com/sgl-project/sglang/pull/21820) was closed same day in favour of #21822.) **Not in v0.5.10.post1**: that tag was cut on 2026-04-09 at 03:21 UTC — ~4h *before* #21822 was merged — so the EPLB fix missed post1 by a few hours but is now stable in every release we run.

**Practical status on our cluster:** RESOLVED. The cluster runs v0.5.11+ images everywhere, so re-enabling `--enable-eplb` on Qwen3 MoE no longer requires the static-assignment workaround documented below. The original failure analysis below is retained for archaeological reference (and because the same `routed_experts_weights_of_layer` pattern can resurface in any future model class that omits the attribute).

When `--enable-eplb` is active with EP, the `EPLBManager` crashes after its first rebalance
interval (default: 1000 forward passes):

```
File ".../sglang/srt/eplb/eplb_manager.py", line 110, in _compute_update_layer_ids_chunks
    list(self._model_runner.model.routed_experts_weights_of_layer.keys())
AttributeError: 'Qwen3MoeForCausalLM' object has no attribute 'routed_experts_weights_of_layer'
```

The EPLB rebalancer needs models to expose a `routed_experts_weights_of_layer` property
(a dict mapping layer IDs to their expert weight tensors) so it can transfer weights between
GPUs. Neither `Qwen3MoeForCausalLM` nor `Qwen3_5MoeForConditionalGeneration` implements this —
likely only `DeepseekV3ForCausalLM` (or similar) was tested with EPLB.

**Impact**: The crash kills the scheduler, which triggers SIGQUIT → full restart of both nodes.
This happens reliably after ~1000 inference passes (~8 min wall time under moderate load).

**Confirmed failing on both architectures:**

| Model class                                                  | Image                  | Date       | Pod                    |
|--------------------------------------------------------------|------------------------|------------|------------------------|
| `Qwen3MoeForCausalLM` (Qwen3-235B-A22B)                      | 0.5.9-t5               | 2026-03-19 | sglang-head-855c5799c4 |
| `Qwen3_5MoeForConditionalGeneration` (Qwen3.5-122B-A10B-FP8) | 0.5.9-dev2-acab24a7-t5 | 2026-03-20 | sglang-head-5d7585955  |

The Qwen3.5 crash on dev2-acab24a7-t5 proves that [PR #19767](https://github.com/sgl-project/sglang/pull/19767)
("Fix qwen3.5 mtp eplb related issues", merged 2026-03-09) is either not included in
commit `acab24a7` (2026-03-11), or does not actually fix the `routed_experts_weights_of_layer`
attribute for `Qwen3_5MoeForConditionalGeneration` despite the claim. The exact same
`AttributeError` on the same code path (`eplb_manager.py:110`) occurs.

**Workaround**: Disable EPLB (`--enable-eplb` removed). EP=2 still works with static expert
assignment (experts 0–63 → GPU 0, experts 64–127 → GPU 1). The static assignment is suboptimal
if expert activation is highly skewed, but in practice Qwen3-235B shows ~0.82 balancedness
which is acceptable.

## Additional Bug: modelopt_quant.py NVFP4 input_scale not EP-aware

### Status

**Reported** 2026-03-28: [sgl-project/sglang#21602](https://github.com/sgl-project/sglang/issues/21602) — **auto-closed by the stale bot 2026-05-30, no fix merged; workaround still required (re-verified on v0.5.12.post1 by source inspection — no EP fix in this section either).** Bug exists in SGLang `sglang/srt/layers/quantization/modelopt_quant.py`, class `ModelOptNvFp4FusedMoEMethod`.

Three competing fix PRs have been filed (none merged as of 2026-06-11):
- [PR #20869](https://github.com/sgl-project/sglang/pull/20869) (2026-03-18) — broader fix: EP-slices input_scale, passes `num_local_experts` to `CutlassMoEParams`, extends SM120 support. No human review, stale since 2026-03-18. Likely to be superseded by the #20963 modelopt refactoring (see below)
- [PR #21630](https://github.com/sgl-project/sglang/pull/21630) (2026-03-29) — narrower fix: only the `else` branch (non-FlashInfer backends). Code updated 2026-03-29, no review yet
- [PR #23531](https://github.com/sgl-project/sglang/pull/23531) (2026-04-23, `jybsuper` / Yanbin Jiang) — "[Quant] Fix NVFP4 MoE input scale EP sharding in generic post-load path". Newest entrant, addresses the same root cause via the generic post-load path. **OPEN, last activity 2026-04-30** (re-verified 2026-05-31). Cited by downstream issue #24502 (see below) as essentially equivalent to our private monkey-patch

Maintainer feedback on [#21602](https://github.com/sgl-project/sglang/issues/21602) (2026-03-30): maintainer `wenscarl` confirmed the bug is real but noted that `w13_input_scale` shape is model-dependent — some models (e.g. DSR1 NVFP4) require the full `num_experts` dimension. The fix needs to be model-aware rather than a blanket slice to `num_local_experts`. The broader modelopt refactoring ([PR #20963](https://github.com/sgl-project/sglang/pull/20963)) is likely the vehicle for this fix.

### Downstream issue citing our bug

[sgl-project/sglang#24502](https://github.com/sgl-project/sglang/issues/24502) (`kenzhangwangshu`, opened 2026-05-06, OPEN) — "[Bug] `flashinfer_trtllm` MoE runner has no DeepEP fused func registered — blocks EP+NVFP4 on Blackwell". Different bug (missing `(runner=FLASHINFER_TRTLLM, a2a=deepep)` registry entry in `moe/moe_runner/runner.py:71/74`), but explicitly references our [#21602](https://github.com/sgl-project/sglang/issues/21602) and [PR #23531](https://github.com/sgl-project/sglang/pull/23531) as a stacking dependency:

> Adjacent bug in the same area: #21602 / PR #23531 — even with `deep_gemm` the modelopt loader needs an EP-slice fix. Worth fixing this issue and #21602 together so EP+NVFP4 has at least one working path.

> We have a downstream patch for the modelopt loader EP-slice issue (essentially equivalent to #23531) that gets us past weight load — but inference still fails because of this runner-registry gap.

Reproduced on B300 SXM6 with `lukealonso/MiniMax-M2.7-NVFP4` and `nvidia/DeepSeek-R1-NVFP4` across `latest-cu130-runtime` (0.5.10.post1) and `dev-cu13` images. Implication for our cluster: not on the SM121/GB10 critical path (we don't run `flashinfer_trtllm` — that's Blackwell-only), but confirms there is currently **no working `(runner, a2a=deepep)` pair for NVFP4** anywhere — `flashinfer_trtllm` is unregistered and the only registered runner with DeepEP (`deep_gemm`) uses a deprecated `forward_deepgemm_contiguous` that asserts on first inference.

### Affected Configuration

- Quantization: `modelopt_fp4` (NVFP4-quantized MoE models)
- Expert Parallelism: `ep_size > 1`
- Backend: the `else` fallback branch in `process_weights_after_loading` (i.e., when neither `enable_flashinfer_cutlass_moe`, `enable_flashinfer_trtllm_moe`, nor `enable_flashinfer_cutedsl_moe` is active — this is the path hit by the **shard job** which doesn't configure a MoE runner backend)
- Tested with: nvidia/MiniMax-M2.5-NVFP4 (256 experts), TP=2, EP=2, shard job on 0.5.9-dev2-acab24a7-t5

The `flashinfer_cutlass` and `trtllm` branches are **not affected** (they reduce input_scale to a scalar via `.max()`). The `cutedsl` branch is **not affected** (it has a `_slice_scale()` helper that correctly slices to local experts).

### The Bug

In `process_weights_after_loading()`, the `else` branch computes:

```python
w13_input_scale = layer.w13_input_scale.max(dim=-1).values.to(torch.float32)  # shape: (num_experts,)
w2_input_scale = layer.w2_input_scale                                          # shape: (num_experts,)
```

These are then multiplied with EP-local weight scales:

```python
(w13_input_scale * w13_weight_scale_2).to(torch.float32)  # (256,) * (128,) → RuntimeError
(w2_input_scale * layer.w2_weight_scale_2).to(torch.float32)  # same
```

`w13_weight_scale_2` has shape `(num_local_experts,)` = 128 with EP=2, but `w13_input_scale` remains at `(num_experts,)` = 256.

### Root Cause

`w13_input_scale` and `w2_input_scale` are allocated as global tensors (flagged with `_sglang_require_global_experts = True`) because the weight loader fills them for all experts. The `cutedsl` branch correctly slices them to local experts via `_slice_scale()`, but this helper is defined inside the `elif` block and is not available to the `else` branch. The `else` branch was never tested with EP > 1.

### Crash Output

```
[2026-03-27 18:41:27 TP0 EP0] Scheduler hit an exception:
  File ".../modelopt_quant.py", line 1560, in process_weights_after_loading
    (w13_input_scale * w13_weight_scale_2).to(torch.float32),
RuntimeError: The size of tensor a (256) must match the size of tensor b (128) at non-singleton dimension 0
```

### Fix

Add EP-aware slicing in the `else` branch, same logic as `_slice_scale()`:

```python
        else:
            w13_input_scale = layer.w13_input_scale.max(dim=-1).values.to(torch.float32)
            w2_input_scale = layer.w2_input_scale
            # EP-aware slicing: no-op when ep_size=1
            if layer.moe_ep_size > 1:
                _ep_start = layer.moe_ep_rank * layer.num_local_experts
                _ep_end = _ep_start + layer.num_local_experts
                w13_input_scale = w13_input_scale[_ep_start:_ep_end]
                w2_input_scale = w2_input_scale[_ep_start:_ep_end]
```

### Our Workaround

Monkey-patched in `sglang_launch.sh` and `sglang_shard_launch.sh` (same string-replace pattern as the `moe_wna16` patch). The patch inserts the EP slicing block after the two assignments in the `else` branch.

## Additional Bug: ModelOptModelLoader doesn't support sharded_state load format

### Status

**Reported** as of 2026-03-28: [sgl-project/sglang#21603](https://github.com/sgl-project/sglang/issues/21603). Bug exists in SGLang `sglang/srt/model_loader/loader.py`, class `ModelOptModelLoader`. **Issue auto-closed by stale bot 2026-05-28 — no fix merged; workaround still required.**

- Fix PR: [#21612](https://github.com/sgl-project/sglang/pull/21612) — "fix: fix sharded state for ModelOptModelLoader", opened 2026-03-28 with unit tests. Delegates to `ShardedStateLoader` when `load_format=sharded_state` and model is already quantized. Stalled as of 2026-04-09 (only Gemini auto-review, no human review; still open/unmerged as of 2026-05-29)

### Affected Configuration

- Quantization: `modelopt_fp4` (NVFP4-quantized models)
- Load format: `sharded_state` (pre-sharded checkpoints from `save_sharded_model`)
- Any model loaded through `ModelOptModelLoader` with `--load-format sharded_state`
- Tested with: nvidia/MiniMax-M2.5-NVFP4, pre-sharded TP=2 EP=2, on 0.5.9-dev2-acab24a7-t5

Non-NVFP4 models (FP8, AWQ, etc.) are **not affected** — they use `DefaultModelLoader` or `ShardedStateLoader` directly.

### The Bug

`ModelOptModelLoader` inherits from `DefaultModelLoader`. For pre-quantized models (the common case for NVFP4), `load_model()` calls `super().load_model()` → `DefaultModelLoader._prepare_weights()`. This method handles `LoadFormat.AUTO`, `SAFETENSORS`, `PT`, `MISTRAL`, `NPCACHE`, and `DUMMY` — but **not `SHARDED_STATE`**, raising:

```
ValueError: Unknown load_format: LoadFormat.SHARDED_STATE
```

Meanwhile, `ShardedStateLoader` (which handles `SHARDED_STATE`) is a separate class inheriting from `BaseModelLoader`, not `DefaultModelLoader`. The two loaders are not composed.

### Root Cause

`ModelOptModelLoader` inherits `DefaultModelLoader` whose `_prepare_weights()` doesn't handle `LoadFormat.SHARDED_STATE` → raises `ValueError: Unknown load_format`. `ShardedStateLoader` (which handles `SHARDED_STATE`) is a separate class inheriting `BaseModelLoader` — the two are not composed.

**Note**: After fixing the loader dispatch, we initially hit a secondary `IndexError` (tensor shape mismatch during shard loading). This was **not an upstream bug** but a config issue on our side: the shard job didn't pass `moe_runner_backend`, causing `process_weights_after_loading` to take a different branch (per-expert 1D scales) than serving (scalar scales via `flashinfer_cutlass`). Fixed by passing `SGLANG_MOE_RUNNER_BACKEND` to the shard job so both use the same code path.

### Fix

In `ModelOptModelLoader.load_model()`, check for `SHARDED_STATE` and delegate to `ShardedStateLoader`:

```python
if model_config._is_already_quantized():
    if self.load_config.load_format == LoadFormat.SHARDED_STATE:
        _sharded_loader = ShardedStateLoader(self.load_config)
        return _sharded_loader.load_model(
            model_config=model_config, device_config=device_config
        )
    return super().load_model(...)
```

### Our Workaround

- **Loader dispatch**: monkey-patched in `sglang_launch.sh` and `sglang_shard_launch.sh` (delegates to `ShardedStateLoader` when `load_format == SHARDED_STATE`)
- **Shard job config**: `SGLANG_MOE_RUNNER_BACKEND` env var added to shard job containers in `sglang_shard.yml`, passed through to `Engine()` in `sglang_save_sharded.py` — ensures consistent `process_weights_after_loading` branches between shard and serving

## Additional Bug: CutlassMoEParams uses global num_experts with EP

**Historical as of v0.5.16 (2026-07-25): the code path this section describes
(`_maybe_init_cutlass_moe_params()` and `cutlass_moe_fp4()`) no longer exists in
released SGLang. It was removed by PR #30448, not fixed in place. `moe_runner_backend=cutlass`
for NVFP4 MoE now raises a clean `NotImplementedError` instead. Kept below for
archaeological reference and because it explains why our `flashinfer_cutlass` default
was chosen. See the 2026-07-28 status entry above.**

### Status

**Unreported** as of 2026-04-09. Bug exists in SGLang v0.5.10rc0, v0.5.10, and v0.5.10.post1
`sglang/srt/layers/quantization/modelopt_quant.py`, method
`_maybe_init_cutlass_moe_params()`, and
`sglang/srt/layers/moe/cutlass_moe.py`, function `cutlass_moe_fp4()`.

### Affected Configuration

- Quantization: `modelopt_fp4` (NVFP4-quantized MoE models)
- Expert Parallelism: `ep_size > 1`
- MoE runner backend: `triton` (which falls back to `cutlass_moe_fp4` for FP4)
- Tested with: nvidia/MiniMax-M2.5-NVFP4 (256 experts), TP=2, EP=2, v0.5.10rc0

The `flashinfer_cutlass` backend takes a different code path and is **not affected**
by this specific assertion — but has its own issues with CUDA graph capture JIT OOM.

### The Bug

`_maybe_init_cutlass_moe_params()` in `modelopt_quant.py` creates `CutlassMoEParams`
with `num_experts=layer.num_experts` (global, 256). With EP=2, each rank only holds
128 experts — the weight tensors `w1_fp4` and `w2_fp4` have shape `[128, ...]`.

In `cutlass_moe_fp4()`, the assertion on line 419 checks:

```python
e_w1, nx2_w1, half_k_w1 = w1_fp4.shape          # e_w1 = 128 (local)
assert e_w1 == e_w2 and e_w1 == params.num_experts  # params.num_experts = 256 (global)
# → AssertionError: ('Number of experts must match', ' between weights.')
```

Additionally, `prepare_moe_input()` on line 98 receives `params.num_experts` (256),
but `topk_ids` only reference local expert indices 0–127. All internal tensors
(strides, expert_offsets, problem_sizes) are sized for 256 experts instead of 128.

### Traceback

```
File ".../modelopt_quant.py", line 2010, in apply
    output = cutlass_moe_fp4(
File ".../cutlass_moe.py", line 419, in cutlass_moe_fp4
    assert e_w1 == e_w2 and e_w1 == params.num_experts, (
AssertionError: ('Number of experts must match', ' between weights.')
```

### Fix

Use `layer.num_local_experts` instead of `layer.num_experts` when creating
`CutlassMoEParams`. This is a no-op when `ep_size=1` (num_local_experts == num_experts).

```python
# In _maybe_init_cutlass_moe_params():
layer.cutlass_moe_params = CutlassMoEParams(
    CutlassMoEType.BlockscaledFP4,
    device,
    num_experts=layer.num_local_experts,  # was: layer.num_experts
    intermediate_size_per_partition=inter_size,
    hidden_size=hidden_size,
)
```

Note: PR #20869 (open, 2026-03-18) already includes this fix as part of a broader
EP-awareness patch for `modelopt_quant.py`, but has not been merged.

### Deeper Issue: cutlass_fp4_group_mm CUDA kernel assert with EP

**Historical as of v0.5.16 (2026-07-25): PR #30448 deleted `python/sglang/jit_kernel/nvfp4.py`
(the file containing the kernel this section discusses) entirely, so the assert below
cannot fire anymore on a v0.5.16+ image, not because it was fixed, but because the code
it lived in is gone. See the 2026-07-28 status entry above and the full analysis in
`SGLANG_NVFP4_SHUFFLE_ROWS_OOB_UPSTREAM_BUG.md`.**

> **Update 2026-04-11:** Re-running with `CUDA_LAUNCH_BLOCKING=1` (commit `bdc069e`)
> showed that `nvfp4_blockwise_moe.cuh:78` is **not** the origin of the fault — it is
> the first synchronizing kernel after an out-of-bounds `index_select` inside
> `scaled_fp4_experts_quant` → `_shuffle_rows_torch`. The real root cause and
> reproduction details are documented separately in
> [`SGLANG_NVFP4_SHUFFLE_ROWS_OOB_UPSTREAM_BUG.md`](SGLANG_NVFP4_SHUFFLE_ROWS_OOB_UPSTREAM_BUG.md).
> The section below is kept for historical context — the symptom is real, the
> attribution to the CUTLASS C++ kernel is not.

Even after fixing `CutlassMoEParams` to use `num_local_experts`, the underlying
CUTLASS FP4 MoE GEMM kernel (`nvfp4_blockwise_moe.cuh:78`) triggers a device-side
assert when called with EP-sliced expert tensors. This is a compiled C++/CUDA kernel
— not patchable from Python.

```
File ".../sglang/jit_kernel/nvfp4.py", line 504, in _cutlass_fp4_group_mm_custom_op
    module.cutlass_fp4_group_mm(
RuntimeError: Runtime check failed at .../sglang/jit_kernel/csrc/moe/nvfp4_blockwise_moe.cuh:78:
    CUDA error: device-side assert triggered
```

Tested: nvidia/MiniMax-M2.5-NVFP4 (256 experts), TP=2, EP=2, v0.5.10rc0,
`moe_runner_backend=triton` (which falls back to `cutlass_moe_fp4` for NVFP4).
The Python-level `CutlassMoEParams` patch (num_local_experts) resolves the
assertion in `cutlass_moe_fp4()`, but the CUTLASS kernel itself does not support
EP-partitioned expert tensors.

**Impact**: `moe_runner_backend: "triton"` is **unusable** with NVFP4 + EP > 1.
The only working MoE backend for NVFP4 + EP is `flashinfer_cutlass`, which uses
a different code path that does not go through `cutlass_moe_fp4`.

### Our Workaround

The `CutlassMoEParams` Python-level fix is monkey-patched in `sglang_launch.sh`
and `sglang_shard_launch.sh`: `sed` replaces `layer.num_experts` with
`layer.num_local_experts` in both the `CutlassMoEParams` constructor call and
the cache-invalidation check. The patch is guarded by a grep for the upstream
comment `# global num experts` — if upstream fixes this, the patch auto-skips.

However, the CUDA kernel-level issue cannot be patched. For NVFP4 + EP > 1, use
`moe_runner_backend: "flashinfer_cutlass"` (not `"triton"`).

## Related Upstream Issues & PRs

### Directly addressing our bugs
- SGLang [PR #41807](https://github.com/sgl-project/sglang/pull/41807): shard MoE WNA16 and Quark INT4-FP8 weights by the MoE placement. **Merged 2026-09-30** as `e289989933`; fixes the moe_wna16 qzeros EP half on `main`, not in v0.5.21
- vLLM [PR #35598](https://github.com/vllm-project/vllm/pull/35598): fix moe_wna16 qzeros EP (closed unmerged by the stale bot 2026-09-24, no maintainer review)
- SGLang [PR #21461](https://github.com/sgl-project/sglang/pull/21461) — fix EPLB Qwen3 missing `routed_experts_weights_of_layer` (closed without merge 2026-03-30, CI failure)
- SGLang [PR #19767](https://github.com/sgl-project/sglang/pull/19767) — fix EPLB Qwen3.5 (merged 2026-03-09)
- SGLang [#21602](https://github.com/sgl-project/sglang/issues/21602) — our report: NVFP4 input_scale not EP-aware (**auto-closed by stale bot 2026-05-30, no fix merged; workaround still required**)
  - Fix PR: [#20869](https://github.com/sgl-project/sglang/pull/20869) — broader fix incl. CutlassMoEParams + SM120 (**closed without merge 2026-06-18**, superseded; substance on `main` but not in v0.5.13)
  - Fix PR: [#21630](https://github.com/sgl-project/sglang/pull/21630) — narrower fix, else-branch only (**closed without merge 2026-06-18**, superseded; substance on `main` but not in v0.5.13)
  - Fix PR: [#23531](https://github.com/sgl-project/sglang/pull/23531) — "[Quant] Fix NVFP4 MoE input scale EP sharding in generic post-load path" by `jybsuper` (open, 2026-04-23)
  - Cited by: [#24502](https://github.com/sgl-project/sglang/issues/24502) — Blackwell EP+NVFP4 runner-registry bug stacks on top of #21602; references our issue + PR #23531 as a prerequisite fix
- SGLang [#21603](https://github.com/sgl-project/sglang/issues/21603) — our report: ModelOptModelLoader doesn't support sharded_state (**auto-closed by stale bot 2026-05-28, no fix merged; workaround still required**)
  - Fix PR: [#21612](https://github.com/sgl-project/sglang/pull/21612) — fix sharded state for ModelOptModelLoader (open, awaiting review)

### Related but not fixing our bugs
- vLLM #12647 — moe_wna16 AssertionError (KV cache conflict, unrelated)
- vLLM #22961 — TypeError in moe_wna16_weight_loader (return_success param, unrelated)
- vLLM PR #14447 — introduced moe_wna16 marlin kernel (origin of this code)
- vLLM [PR #36026](https://github.com/vllm-project/vllm/pull/36026) — fix wrong num_experts in moe_wna16 kernel dispatch (**closed without merge 2026-04-25** by author due to no maintainer review; different sub-bug)
- SGLang PR #17137 — non-Marlin WNA16MoE port (does not fix EP bug)
- SGLang #14158 — update_weights_from_tensor for WNA16MoE (unrelated)
- SGLang [PR #13715](https://github.com/sgl-project/sglang/pull/13715) — fix EPLB + FP4 weight tensor filtering (merged, different issue)
- SGLang [PR #20963](https://github.com/sgl-project/sglang/pull/20963) — Nvidia modelopt refactoring (1/N). Under active review: reviewer `Edwardf0t1` asked for end-to-end verification 2026-03-31, author `wenscarl` responded 2026-04-01 and posted 3 further inline review responses 2026-04-06. Received fresh collaborator review from `b8zhong` on 2026-05-27 noting significant merge conflicts (still open/unmerged, no activity since; re-verified 2026-06-11). Migrates the NVFP4 code as-is — was the expected vehicle for EP-awareness fixes (#20869, #21630); those PRs are now closed (superseded, on `main` as of 2026-06-18). Watch this PR for the NVFP4 input_scale and CutlassMoEParams fixes to appear in a release
- SGLang [PR #21822](https://github.com/sgl-project/sglang/pull/21822) — EPLB/Qwen3 fix. **Merged 2026-04-09**. Addresses `LazyValue.keys()` AttributeError. Will be in next release after v0.5.10.post1
