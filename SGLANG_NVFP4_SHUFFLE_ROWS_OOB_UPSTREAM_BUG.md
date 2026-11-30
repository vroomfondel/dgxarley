# SGLang Upstream Bug: `cutlass_moe_fp4` `a_map` uninitialized-memory OOB under EP

## Status (re-verified 2026-06-11)

**Partial progress, semantic fix invalidated.** 2026-04-11 session outcome
(no further investigation since; PR #20869 still stale at upstream — last
activity 2026-03-18, re-checked 2026-06-11; PR #21630 also still open, last
activity 2026-03-29, re-checked 2026-06-11; issue #20011 closed 2026-04-11).
Bug remains present in v0.5.11, v0.5.12, and v0.5.12.post1 (released
2026-05-26; NVFP4 weight-loading changes #25190/#25107 landed but **not** the
`_shuffle_rows_torch` OOB fix), and our dev1 image. **Note (2026-05-31):**
PR #19493 ("[Perf][Moe] improve cutlass_moe_fp4 performance by using
`apply_router_weight_on_input`") merged to `main` 2026-05-26 — it replaces the
post-GEMM `c2 = shuffle_rows(c2, c_map, …) + mul + sum` sequence with a fused
`apply_shuffle_mul_sum(c2, output, c_map, weights)` call, but does **not** touch
the `a_map`/`c_map`
`torch.empty` allocations or `_shuffle_rows_torch`, so the OOB is unaddressed.
It is also NOT in 0.5.12.post1 (main-only), so the monkey-patch still applies.

**Update 2026-06-11:** SGLang v0.5.13 tag cut 2026-06-11T08:09:52Z (~1081 commits
ahead of v0.5.12.post1; published as a full GitHub Release on 2026-06-13 — the
earlier "bare git tag, no GitHub Release page yet" wording is superseded).
v0.5.13 contains:
- PR #26496 ("Changes for SM120 perf and usability for NVFP4", merged 2026-06-04) —
  changes SM120 NVFP4 default backend to CUTLASS (does **not** fix the
  `_shuffle_rows_torch` `a_map`/`c_map` `torch.empty` OOB)
- PR #26861 ("Reduce transient allocations in NVFP4 MoE setup", merged 2026-06-04) —
  reduces transient allocations in NVFP4 MoE setup (does **not** fix the OOB)
- PR #19493 (merged 2026-05-26, replaces the post-GEMM `shuffle_rows + mul + sum`
  sequence with fused `apply_shuffle_mul_sum(c2, output, c_map, weights)`) — **IS**
  in v0.5.13; the "Open: semantic fix" candidate 2 (c_map-based scatter pollution)
  needs re-evaluation against the fused `apply_shuffle_mul_sum` path on v0.5.13+
  images before any semantic fix attempt

The `_shuffle_rows_torch` OOB on `a_map` remains unaddressed in v0.5.13. The
workaround (flashinfer_cutlass) is unchanged. The cluster-level workaround
remains: NVFP4 MoE profiles default to `moe_runner_backend: flashinfer_cutlass`,
which avoids `cutlass_moe_fp4` entirely (see CLAUDE.md "NVFP4 MoE runner is
model-specific, not global"):

- **Crash is fixed**: the device-side assert at `nvfp4_blockwise_moe.cuh:78`
  no longer fires — `torch.empty → torch.zeros` on `a_map`/`c_map` in
  `cutlass_moe_fp4` eliminates the immediate OOB.
- **Output is garbage**: generated tokens are meaningless (repeated `!`
  characters, Chinese junk chars) even though the pipeline no longer
  crashes. The "non-local slots multiply by zero weights" hypothesis
  behind `torch.zeros` is wrong — the fake-gathered row-0 values DO
  contribute to the final output.
- **Our `sgl-kernel-sm121.patch` was unnecessary**: an A/B test with
  the vanilla upstream `scitrera/dgx-spark-sglang:0.5.10` image (no
  sm121 CUTLASS patches) produced the same behavior — no cuh:78
  crash, same garbage output. Auto-carveout on SM121 already picks
  a valid stage count; CUTLASS#3144 either doesn't apply to this
  kernel's tile shapes or was fixed at the CUTLASS level we're
  pulling. The sm121 kernel patches remain in `scripts/patches/`
  as documented defense-in-depth in case #3144 resurfaces for
  other models or tile shapes.

The `_shuffle_rows_torch` OOB itself is now fully explained and the
surface fix works, but the semantic path needs a second layer of fix
(topk_weights masking or c2/c_map scatter discipline) before the
triton/cutlass MoE backend under EP produces correct outputs. That
work is in progress — see "Open: semantic fix" below.

**Unreported as a root-cause analysis** upstream, but adjacent work exists:

- [PR #20869](https://github.com/sgl-project/sglang/pull/20869) ("fix(moe): support EP
  for modelopt FP4 MoE weight processing") — **closed without merge 2026-06-18** by
  maintainer `hnyls2002` (closed as superseded; re-verified 2026-06-19). Was stale
  since 2026-03-18 with no review activity. Fixes the two earlier errors in the chain
  (shape mismatch on input-scales, `num_experts != num_local_experts` assertion)
  with Python-level changes to `modelopt_quant.py`, but **does not fix the
  `_shuffle_rows_torch` OOB described here**. The PR author instead sidesteps
  it by changing `server_args.py` to auto-route SM120 to the `flashinfer_cutlass`
  backend, which bypasses `cutlass_moe_fp4` entirely. Its substance is now on
  `main` but is absent from v0.5.13 (tag cut before the closure).
- [PR #21630](https://github.com/sgl-project/sglang/pull/21630) — narrower
  overlapping fix for the same input-scale slicing, **closed without merge 2026-06-18**
  by maintainer `hnyls2002` (closed as superseded; re-verified 2026-06-19; was stale
  since 2026-03-29). Substance is now on `main` but absent from v0.5.13.
- [Issue #20011](https://github.com/sgl-project/sglang/issues/20011) — same
  class of bug on 8×B200 + Kimi-K2-Thinking-NVFP4, surfacing as an IMA via
  NCCL watchdog instead of the device-side assert. **Closed 2026-04-11** (same
  day as our debug session) with no code fix merged — likely manual or duplicate
  closure; the underlying `_shuffle_rows_torch` OOB remains unfixed upstream.

**Update 2026-06-19:** PRs #20869 and #21630 were **closed without merge on 2026-06-18** by maintainer `hnyls2002`, marked as superseded. The functionality they carried — EP input-scale slicing (`_slice_scale`), `CutlassMoEParams` with `num_local_experts`, and SM120 MoE-backend auto-resolution — is now handled on `main`. However, **none of this landed in v0.5.13** (tag cut 2026-06-11, before the fixes were committed to `main`). The **`_shuffle_rows_torch` OOB is separately still unfixed** in all released versions including v0.5.13 and is not addressed by anything in those PRs. The `flashinfer_cutlass` workaround remains unchanged.

**Re-verified 2026-06-29:** SGLang **v0.5.14** released 2026-06-26. The v0.5.14 release notes contain no fix for the `_shuffle_rows_torch` `a_map`/`c_map` `torch.empty` OOB under EP — no mention of `_shuffle_rows_torch`, `a_map`, `c_map`, or any `cutlass_moe_fp4` EP OOB fix. PR #27588 ("[quantization] NVFP4 MoE: split fused w13 gate/up global scales", merged 2026-06-15, included in v0.5.14) is a separate correctness fix for checkpoints with per-half gate/up quantization and does **not** address the `a_map` OOB. The `flashinfer_cutlass` workaround remains required and unchanged.

**Re-verified 2026-07-23 — upstream is DELETING this code path, not fixing it (not
yet released):** SGLang **v0.5.15** (2026-07-10) and **v0.5.15.post1** (2026-07-14)
still ship the unmodified buggy file — confirmed via the GitHub contents API that
`python/sglang/jit_kernel/nvfp4.py` is byte-identical (19594 bytes) between v0.5.15
and v0.5.15.post1, so the `_shuffle_rows_torch` OOB is unaddressed in the latest
release. However, PR [#30448](https://github.com/sgl-project/sglang/pull/30448)
("Refactor FP4 quantization and remove deprecated JIT kernels"), merged to `main`
2026-07-14, **deletes `python/sglang/jit_kernel/nvfp4.py` in its entirety** — the file
containing both `_shuffle_rows_torch` and `scaled_fp4_experts_quant` — and removes
`cutlass_moe_fp4` from `cutlass_moe.py`; `ModelOptNvFp4FusedMoEMethod.create_moe_runner`
now raises `NotImplementedError` for `moe_runner_backend=cutlass` (forcing
`flashinfer_cutlass`/trtllm-gen instead). Confirmed via `gh api .../contents/...`: the
file is 404 on `main` but still present in v0.5.15.post1 — i.e. **not in any tagged
release yet**. Once a release ships this commit, this entire bug doc becomes
historical: the buggy function will no longer exist to patch, rather than being fixed
in place. The `flashinfer_cutlass` workaround (already our default for NVFP4+EP) is
unaffected either way. Re-verify against the next release tag after v0.5.15.post1.

**Re-verified 2026-07-28: RESOLVED BY REMOVAL in v0.5.16 (released 2026-07-25).**
The threshold from the entry above is now met. Source-confirmed via the GitHub
contents API: `python/sglang/jit_kernel/nvfp4.py` returns 404 on the `v0.5.16` tag
(the file is gone, not just changed), and `sglang/srt/layers/moe/cutlass_moe.py` on
`v0.5.16` no longer defines `cutlass_moe_fp4` (only the unrelated `cutlass_fused_experts_fp8`
remains). `ModelOptNvFp4FusedMoEMethod.create_moe_runner` in `modelopt_quant.py` now
raises `NotImplementedError` for `moe_runner_backend=cutlass` on NVFP4 MoE, directing
callers to `flashinfer_cutlass` instead. This confirms the whole bug chain documented
in this file (`_shuffle_rows_torch`, `scaled_fp4_experts_quant`, `cutlass_moe_fp4`, the
`a_map`/`c_map` uninitialized-memory OOB, and the still-open semantic-fix investigation
below) is now historical for any SGLang image built from v0.5.16 onward, resolved by
the buggy code being deleted, not by an in-place fix.

**Practical consequence for our cluster.** ~~Our default SGLang image is currently pinned
to `xomoxcc/dgx-spark-sglang:0.5.15.post1-sm121` (`roles/k8s_dgx/defaults/main/sglang.yml`),
which still contains the buggy `jit_kernel/nvfp4.py`. Our `torch.empty` to `torch.zeros`
monkey patch (`roles/k8s_dgx/files/sglang_patches/p26_cutlass_moe_zeroinit.py`) is
therefore **still required as long as the image stays on 0.5.15.post1 or earlier**.~~
**Update 2026-08-07: the image bump HAS happened** — `default_sglang_image` is
`xomoxcc/dgx-spark-sglang:0.5.16-sm121` since commit `5371537` (2026-08-03). Per the
paragraph's own threshold, `p26_cutlass_moe_zeroinit.py` is now a **no-op** on the live
image (its anchor file `jit_kernel/nvfp4.py` is gone — re-confirmed 404 on `main` and on
the v0.5.16 tag): the patch self-noops with an anchor-drift warning at pod start (by
`_patchlib.py` design, never raises). It is still auto-discovered by the
`p[0-9][0-9]_*.py` fileglob in `sglang_instance.yml`, i.e. dead weight in the patch
chain. **Follow-up:** retire p26 via `RETIRED_PATCHES.md` — a config change, so per
house rules only with explicit approval; this doc update does not touch the patch chain.

**Re-verified 2026-08-15:** still resolved by removal on **v0.5.17** as well
(tag `b6a09f38f`, 2026-08-08, no new SGLang release since the 2026-07-28
check). `python/sglang/jit_kernel/nvfp4.py` still returns 404 via the GitHub
contents API on the v0.5.17 tag, and `cutlass_moe.py` still has no
`cutlass_moe_fp4` function (only `cutlass_fused_experts_fp8` remains). Our
cluster image has since been bumped again to
`xomoxcc/dgx-spark-sglang:0.5.17-sm121` (repo commit `59d7912`);
`p26_cutlass_moe_zeroinit.py` remains a self-noop on this image too, its
anchor still absent. The standing follow-up (retire p26 via
`RETIRED_PATCHES.md`, needs approval) remains open.

**Re-verified 2026-08-21:** Still resolved by removal, no new SGLang release
since v0.5.17. Confirmed on `upstream/main` (HEAD `dad6fd0f04`):
`jit_kernel/nvfp4.py` absent, `cutlass_moe.py` still has no
`cutlass_moe_fp4`. Cluster image unchanged at
`xomoxcc/dgx-spark-sglang:0.5.17-sm121`; `p26_cutlass_moe_zeroinit.py`
remains a self-noop; the standing follow-up to retire p26 via
`RETIRED_PATCHES.md` (not yet created) remains open, needs approval.

**Re-verified 2026-08-28:** Still resolved by removal on **v0.5.18** (released 2026-08-22, tag commit `71de97b264b04dcd514cf904003028aefe9775c8`; no fix-in-place, this only confirms the deletion persists). Source-confirmed on the v0.5.18 tag: `python/sglang/jit_kernel/nvfp4.py` does not exist in the tree, and `sglang/srt/layers/moe/cutlass_moe.py` still has no `cutlass_moe_fp4` function (only `cutlass_fused_experts_fp8` remains). Same on `upstream/main` (HEAD `d56706459c8e52ec3ab1c41dae778e4fe03e0da3`, 2026-08-28). Cluster image unchanged at `xomoxcc/dgx-spark-sglang:0.5.17-sm121` (repo commit `59d7912`); `p26_cutlass_moe_zeroinit.py` remains a self-noop, its anchor still absent. `RETIRED_PATCHES.md` still does not exist. The standing follow-up to retire p26 via `RETIRED_PATCHES.md` remains open, still needs explicit approval per house rules.

**Re-verified 2026-09-02:** Still resolved by removal, no new SGLang release
since v0.5.18 (2026-08-22). Confirmed via GitHub contents API:
`python/sglang/jit_kernel/nvfp4.py` still 404 on `main` (HEAD
`f5866545186f27a8a01c1a083e8c32809b5506f3`), `cutlass_moe.py` still has zero
occurrences of `cutlass_moe_fp4`. Cluster image unchanged at
`xomoxcc/dgx-spark-sglang:0.5.17-sm121`; `p26_cutlass_moe_zeroinit.py` remains
a self-noop. `RETIRED_PATCHES.md` still does not exist; the standing
follow-up to retire p26 remains open, still needs explicit approval.

**Re-verified 2026-09-10:** Still resolved by removal, SGLang **v0.5.19**
released 2026-09-05. `python/sglang/kernels/jit/` (renamed from
`jit_kernel/`, per the directory-move note on PR #20963's 2026-09-07
stale-bot closure) has no `nvfp4.py` MoE-shuffle module, and
`cutlass_moe.py` on the v0.5.19 tag still has zero occurrences of
`cutlass_moe_fp4`. Cluster image unchanged at
`xomoxcc/dgx-spark-sglang:0.5.17-sm121`; `p26_cutlass_moe_zeroinit.py`
remains a self-noop. `RETIRED_PATCHES.md` still does not exist; the
standing follow-up to retire p26 remains open, still needs explicit
approval.

**Re-verified 2026-09-16:** Still resolved by removal, no new SGLang release
since v0.5.19 (2026-09-05, still latest), nothing new to re-check on
`python/sglang/kernels/jit/` or `cutlass_moe.py`. **Local infrastructure
update: `roles/k8s_dgx/files/sglang_patches/RETIRED_PATCHES.md` now exists**
(created in the 2026-09-11 patch re-anchor pass, commit 958c98d, for an
unrelated patch, `p61_flashinfer_fp4_allow.py`), so the prior entries'
"`RETIRED_PATCHES.md` still does not exist" lines are now stale. However,
`p26_cutlass_moe_zeroinit.py` is confirmed NOT listed in it, the standing
follow-up to retire p26 remains open and unactioned, still needs explicit
approval per house rules; the file's existence only removes the "no template
yet" blocker, it does not retire p26 by itself. **Local note: cluster image
bumped from `xomoxcc/dgx-spark-sglang:0.5.17-sm121` to
`xomoxcc/dgx-spark-sglang:0.5.19-sm121`** (repo commits f36d51b/958c98d/
5c07a34, 2026-09-11..15); `p26_cutlass_moe_zeroinit.py` remains a self-noop
on the new image too, its `target_contains` gate on the removed
`nvfp4.py`/`cutlass_moe_fp4` symbols stays unmet, unaffected by the bump.

> **Re-verified 2026-09-22:** Still resolved by removal, SGLang **v0.5.20**
> released 2026-09-18 (tag commit
> `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`), now the latest release.
> Confirmed directly against the v0.5.20 tag: `python/sglang/jit_kernel/nvfp4.py`
> does not exist (the whole `jit_kernel/` path is gone, superseded by
> `python/sglang/kernels/jit/`, which has no `nvfp4.py` MoE-shuffle module),
> and `sglang/srt/layers/moe/cutlass_moe.py` still has zero occurrences of
> `cutlass_moe_fp4` (only `cutlass_fused_experts_fp8` remains).
> `p26_cutlass_moe_zeroinit.py` remains a self-noop, its `torch.empty`
> anchor still absent. `RETIRED_PATCHES.md` still does not list p26, the
> standing follow-up to retire it remains open and unactioned, still needs
> explicit approval per house rules. Independent corroboration: the user's
> own new `scripts/patches/sglang-0.5.20-sm121.recipe` (added today, repo
> commit 63e72da, for the not-yet-built v0.5.20 SM121 image) separately
> confirms the same finding in its own verification notes
> ("`python/sglang/jit_kernel/csrc/moe/nvfp4_blockwise_moe.cuh` has not
> returned in v0.5.20, verified 2026-09-22, and `cutlass_moe_fp4()` is
> still absent"). No change to this doc's conclusions. Local note: cluster
> image stays at `xomoxcc/dgx-spark-sglang:0.5.19-sm121`, a v0.5.20-sm121
> image is being prepared but not yet built or deployed.

> **Re-verified 2026-09-25:** Still resolved by removal, no new SGLang
> release since v0.5.20 (2026-09-18, still latest per `gh release list`).
> Nothing new to re-check on `jit_kernel/nvfp4.py` or `cutlass_moe_fp4`
> (already source-confirmed absent on the v0.5.20 tag in the 2026-09-22
> entry). `p26_cutlass_moe_zeroinit.py` remains a self-noop, its
> `torch.empty` anchor still absent. `RETIRED_PATCHES.md` still does not
> list p26 (re-checked today), the standing follow-up to retire it remains
> open and unactioned. Local note: repo commit `3214ed2` (dated 2026-09-22
> per `git log`) flipped `default_sglang_image` to
> `xomoxcc/dgx-spark-sglang:0.5.20-sm121`; the live cluster is now confirmed
> running that image on all sglang pods (checked today via `kubectl`). No
> change to this doc's conclusions now that v0.5.20 is actually deployed
> instead of merely built.

> **Re-verified 2026-09-28:** Still resolved by removal, no new SGLang
> release since v0.5.20 (2026-09-18, still latest). Confirmed via
> `git ls-tree` on upstream `main` (HEAD `df378bca42`, 2026-09-28): no
> `nvfp4.py` MoE-shuffle module anywhere in the tree, and `cutlass_moe.py`
> (untouched since 2026-09-25) still has no `cutlass_moe_fp4` function. The
> one intervening commit, `38ec649048` (kernel-directory reorg, merged
> 2026-09-26), does not touch `cutlass_moe.py` or reintroduce any
> shuffle-rows code. `p26_cutlass_moe_zeroinit.py` remains a self-noop.
> `RETIRED_PATCHES.md` still does not list p26; the standing follow-up to
> retire it remains open and unactioned, needs explicit approval. Local
> note: `default_sglang_image` confirmed unchanged at
> `xomoxcc/dgx-spark-sglang:0.5.20-sm121`.
>
> **Re-verified 2026-10-03:** Still resolved by removal. SGLang **v0.5.21** was published 2026-10-02 (tag commit `e00930c548`), now the latest release. Confirmed at the v0.5.21 tag and on upstream `main` (HEAD `7be5e3473c`, 2026-10-03): no `nvfp4.py` MoE-shuffle module exists, and `cutlass_moe.py` contains no `cutlass_moe_fp4` or `_shuffle_rows_torch` (its only top-level function is `cutlass_fused_experts_fp8`). Its sole change since v0.5.20 is a one-line import-path move (`silu_and_mul_clamp` to `sglang.kernels.ops.moe.dsv4`); no commits since the 2026-09-26 reorg `38ec649048`. No new related issue or PR after 2026-09-28. `p26_cutlass_moe_zeroinit.py` remains a self-noop; `RETIRED_PATCHES.md` still does not list p26, and the retirement follow-up remains open and needs explicit approval. Local note: `default_sglang_image` unchanged at `xomoxcc/dgx-spark-sglang:0.5.20-sm121`.
>
> **Re-verified 2026-10-11:** Still resolved by removal. No new SGLang release since v0.5.21 (2026-10-02, `e00930c548`). On the v0.5.21 tag and on upstream/main (HEAD `ad8b1e1f85`, 2026-10-10) `sglang/srt/layers/moe/cutlass_moe.py` contains no `cutlass_moe_fp4` or `_shuffle_rows_torch`, no `nvfp4.py` MoE-shuffle module exists, and `cutlass_moe.py` has no commits since 2026-10-03. No new related issue or PR found for `cutlass_moe_fp4` or `shuffle_rows` after 2026-10-03. `p26_cutlass_moe_zeroinit.py` remains a self-noop (anchor absent); `RETIRED_PATCHES.md` (under `roles/k8s_dgx/files/sglang_patches/`) still lists only p61, p26 is not listed, and retirement remains approval-gated. Correction to the 10-03 local note: the deployed image is `xomoxcc/dgx-spark-sglang:0.5.21-sm121` since repo commit `5a42af7` (2026-10-03), not 0.5.20.
>
> **Re-verified 2026-10-12:** Still resolved by removal. No new SGLang tag since v0.5.21; `cutlass_moe.py` has no commits since 2026-10-03 and no `cutlass_moe_fp4` / `_shuffle_rows_torch` on v0.5.21 or `main` (HEAD `f006fb49ec`). No new related issue or PR (adjacent perf tracker #19637 closed 2026-10-12, unrelated to the OOB). `p26` still logs "gate not matched, skipping" on both trees. Correction to the 2026-10-11 local note: `RETIRED_PATCHES.md` now lists p61 and p67 (p67 retired in `d2ae7b2`); p26 is still not listed and its retirement remains approval-gated.
>
> **Re-verified 2026-11-10:** Still resolved by removal. v0.5.22 (2026-10-13), v0.5.23 (2026-10-28) and `main` (HEAD `170804b40a`) have no `cutlass_moe_fp4` / `_shuffle_rows_torch`; `cutlass_moe.py` took only `299a75ac5d`, `693d333306` and `ac3db731b3` (#45917, fp8 routing metadata) since 2026-10-12, with `shuffle_rows` now imported from `sglang.kernels.ops.moe`. `p26` logs "gate not matched, skipping" on v0.5.21, v0.5.22, v0.5.23 and `main`. #20869 and #21630 remain CLOSED unmerged. No new related issue or PR found. `p26` is still not in `RETIRED_PATCHES.md`; retirement remains approval-gated.

> **Re-verified 2026-11-30:** Still resolved by removal. No SGLang tag after v0.5.23; `cutlass_moe.py` on v0.5.23 and `main` (`21ef22b439`) holds only `cutlass_fused_experts_fp8` (the remaining `a_map`/`c_map` `torch.empty` at `:186-187` / `:185-186` belong to the fp8 path, `shuffle_rows` is used at `:208` on `main`). `p26` logged "gate not matched, skipping" on both (offline replay) and is now RETIRED together with `p28`: both files are removed from `roles/k8s_dgx/files/sglang_patches/` and have 2026-11-30 entries in `RETIRED_PATCHES.md` (precondition: the only two active image pins and all five live pods are on 0.5.23-sm121); the change takes effect at the next deploy. No new related issue or PR since 2026-11-10.

Bug exists in SGLang v0.5.10, v0.5.10.post1, v0.5.11, v0.5.12, v0.5.12.post1, v0.5.13, and **v0.5.14** (released 2026-06-26 — `_shuffle_rows_torch` OOB unaddressed; see Status section above).

The final root cause (uninitialized `torch.empty` on `a_map`) was identified
during our sm121 CUTLASS SMEM debug session on 2026-04-11 after chasing it
through three wrong suspects — see "The ordeal" below.

Files:
- `sglang/jit_kernel/nvfp4.py`, function `scaled_fp4_experts_quant` (calls `_shuffle_rows_torch` at line ~300)
- `sglang/jit_kernel/nvfp4.py`, function `_shuffle_rows_torch` at line 257 (performs the OOB `index_select`)
- Called from `sglang/srt/layers/moe/cutlass_moe.py`, `cutlass_moe_fp4` line ~451
- Called from `sglang/srt/layers/quantization/modelopt_quant.py`, `ModelOptNvFp4FusedMoEMethod.apply` line ~2027

This is the actual root cause of the device-side assert previously observed at
`sglang/jit_kernel/csrc/moe/nvfp4_blockwise_moe.cuh:78` (documented in
`SGLANG_TP_EP_MOE_UPSTREAM_BUG.md`, section "Deeper Issue: cutlass_fp4_group_mm CUDA kernel assert with EP").
With `CUDA_LAUNCH_BLOCKING=1` the crash surfaces one kernel earlier, inside
`scaled_fp4_experts_quant`, before the FP4 group-GEMM is ever launched — so the
CUTLASS kernel itself is not necessarily broken, it was just the first synchronous
point after an out-of-bounds `index_select` on a preceding stream.

## Affected Configuration

- Quantization: `modelopt_fp4` (NVFP4-quantized MoE models)
- Expert Parallelism: `ep_size > 1`
- MoE runner backend: `triton` (which falls back to `cutlass_moe_fp4` for NVFP4) — also `cutlass` direct, same code path
- Tested with: `nvidia/Qwen3-235B-A22B-NVFP4` (128 experts), TP=4, EP=4, `scitrera/dgx-spark-sglang:0.5.10`, SM121 (GB10)

The `flashinfer_cutlass` MoE runner backend takes a different code path
(`flashinfer` fused MoE) and is **not affected** — it does not go through
`cutlass_moe_fp4` → `scaled_fp4_experts_quant`.

## The Bug

`cutlass_moe_fp4` quantizes the routed hidden states per expert by calling
`scaled_fp4_experts_quant`, which internally builds a `dst2src_map` (= `a_map`)
and shuffles the input rows to group tokens by destination expert:

```python
# sglang/jit_kernel/nvfp4.py, _shuffle_rows_torch (line 257)
output = input_tensor.index_select(0, dst2src_map.to(dtype=torch.int64))
```

The actual root cause is a **pure Python-level uninitialized-memory bug**:

```python
# sglang/srt/layers/moe/cutlass_moe.py, cutlass_moe_fp4 (lines 436-437)
a_map = torch.empty((topk_ids.numel()), dtype=torch.int32, device=device)
c_map = torch.empty((topk_ids.numel()), dtype=torch.int32, device=device)
prepare_moe_input(topk_ids, ..., a_map, c_map, params.num_experts, ...)
```

Under EP > 1, `StandardDispatcher` remaps `topk_ids` from global expert IDs
(0..127 for Qwen3-235B, 0..255 for MiniMax-M2.5) to local IDs [0..num_local_experts-1]
with **-1 sentinels** for experts that belong to other EP ranks.

`prepare_moe_input` dispatches a CUDA kernel `compute_arg_sorts` that iterates
`blockIdx.x` over `[0, num_experts)` and, for each block, scans the flat
`topk_ids` looking for entries equal to its own `expert_id`. When it finds
one, it atomically increments an offset counter and writes
`a_map[slot] = i / topk` (the source row index in the local token tensor `a`).

The critical observation: **there is no block for `expert_id = -1`**. Slots
in `a_map` whose corresponding `topk_ids[i]` is -1 are therefore **never
written**. They retain whatever `torch.empty` allocated — uninitialized GPU
memory, i.e. garbage.

Downstream, `_shuffle_rows_torch` does `input_tensor.index_select(0, a_map)`
on the **full** `a_map` (including the garbage slots), and the garbage values
trip torch's CUDA `vectorized_gather_kernel` bounds check:

```
/build/pytorch/aten/src/ATen/native/cuda/IndexKernelUtils.cu:16:
    vectorized_gather_kernel: block: [..], thread: [..]
    Assertion `ind >=0 && ind < ind_dim_size
        && "vectorized gather kernel index out of bounds"` failed.
```

(Thousands of such lines in the log — one per thread in the failing launches.)

## The ordeal (how we got here)

This bug cost an entire afternoon of debugging across three wrong suspects,
mainly because every layer of the failure chain lied about where the crash
was coming from. The full chain:

1. **First suspect: our sm121 CUTLASS SMEM-budget patch.** The initial symptom
   was a RuntimeError at `nvfp4_blockwise_moe.cuh:78` during the first forward
   pass of any NVFP4 MoE model. Our `sgl-kernel-sm121.patch` (StageCount<2> +
   Cooperative schedule) targets exactly that kernel, so it was the obvious
   suspect. We tried alternate tile shapes (<_128,_64,_128>, <_64,_128,_128>) —
   all of those failed CUTLASS template deduction at compile time
   ([`cute/atom/copy_traits_sm90_tma.hpp:744`](https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/copy_traits_sm90_tma.hpp),
   TMA SLayout static_assert). So we left the patch at its working config and
   looked elsewhere.

2. **Second suspect: upstream kernel before our CUTLASS GEMM.** We built
   `sgl-kernel-sm121-debug.patch` which inserts two diagnostic probes in
   `run_fp4_blockwise_scaled_group_mm_sm120()`:

   - An **entry probe** right after `const cudaStream_t stream = ...` and
     BEFORE `get_cached_workspace()`, calling `cudaStreamSynchronize` +
     `cudaGetLastError`. If the stream is already in error state at entry,
     some kernel launched BEFORE this function was called must have asserted.
   - A **post-launch probe** immediately after `gemm_op.run()` returns.

   Both probes are gated on `DGXARLEY_SM121_DEBUG` env var (runtime), and the
   whole patch is opt-in via `APPLY_SGL_KERNEL_SM121_DEBUG=1` build-arg. After
   one rebuild + redeploy we saw:

   ```
   [dgxarley sm121-debug] sm120 PRE-WORKSPACE stream error:
   sync=710 (device-side assert triggered) last=710 (device-side assert triggered)
   -- UPSTREAM kernel asserted, not our cutlass GEMM
   ```

   on both TP0/EP0 and TP2/EP2 — deterministic, all ranks, every forward pass.
   This definitively proved our CUTLASS GEMM is never even reached: some
   kernel launched BEFORE `run_fp4_blockwise_scaled_group_mm_sm120()` is the
   one asserting, and the `cuh:78` line is just the next `cudaMallocAsync`
   sync-point that happens to surface it.

3. **Third suspect: the real one — `_shuffle_rows_torch`'s `index_select`.**
   We added `CUDA_LAUNCH_BLOCKING=1` to the sglang pod env (via the
   ConfigMap in `roles/k8s_dgx/tasks/sglang.yml`), forcing every CUDA kernel
   launch to be synchronous so asserts surface at their actual launch site
   instead of at the next sync. That gave the real traceback:

   ```
   File ".../cutlass_moe.py", line 451, in cutlass_moe_fp4
       rep_a_fp4, rep_a_blockscale = scaled_fp4_experts_quant(...)
   File ".../jit_kernel/nvfp4.py", line 300, in scaled_fp4_experts_quant
       input_tensor = _shuffle_rows_torch(...)
   File ".../jit_kernel/nvfp4.py", line 257, in _shuffle_rows_torch
       output = input_tensor.index_select(0, dst2src_map.to(dtype=torch.int64))
   torch.AcceleratorError: CUDA error: device-side assert triggered
   ```

   Plus thousands of lines of:

   ```
   /build/pytorch/aten/src/ATen/native/cuda/IndexKernelUtils.cu:16:
   vectorized_gather_kernel: Assertion
   `ind >= 0 && ind < ind_dim_size` failed
   ```

   spread across many blocks and threads — **systemic**, not an edge case.

4. **Wrong root-cause hypothesis.** Initial theory: `params.num_experts`
   is passed as global (128) but the weights are local (32), so
   `prepare_moe_input` builds offsets over 128 buckets and something in
   the output references slots that don't exist in the local `a` tensor.
   This turned out to be half-right — the num_experts mismatch is a bug
   (fixed by PR #20869 hunks 1+2), but it is NOT the cause of the `a_map`
   OOB. The real cause is one layer deeper.

5. **Three parallel upstream-analysis agents** dissected the full code
   path in a single afternoon: (a) the native
   `sgl-kernel/csrc/moe/prepare_moe_input.cu` kernel source, (b) the
   Python call site in `cutlass_moe.py` + `modelopt_quant.py` including
   how `StandardDispatcher` remaps `topk_ids`, and (c) a GitHub search
   for existing upstream issues/PRs. Agent (a) revealed the
   `compute_arg_sorts` kernel has no `ep_rank` parameter and writes
   `a_map[slot] = i / topk` **only** where `topk_ids[i] == expert_id`.
   Agent (c) found PR #20869, whose description explicitly documents the
   same "topk_ids=-1 for non-local experts" failure mode as error #4 —
   and admits it is sidestepped by flashinfer_cutlass auto-routing
   rather than fixed in-place.

6. **Synthesis.** Combining all three: `a_map` is `torch.empty` (uninitialized),
   the kernel only writes slots for local experts, the -1 slots from
   the dispatcher remap leave matching positions in `a_map` as garbage,
   and `index_select` then trips on the garbage. Fix hypothesis:
   `torch.empty` → `torch.zeros`. Zero is always a valid row index;
   the fake-gathered rows for -1 slots should get grouped-gemm'd into
   garbage outputs which multiply by the (assumed) zeroed topk_weights
   for those slots and vanish in the final reduction.

7. **Crash gone, output garbage.** After deploying the `torch.zeros`
   monkey-patch via `sglang_launch.sh` the cuh:78 assert stopped
   firing, both debug probes went green (`sm120 pre-workspace clean`
   + `sm120 post-launch OK`), and sglang served its first
   `moe_runner_backend=triton` forward pass on SM121 with EP=4. But
   the generated tokens were meaningless — repeated `!` characters
   and Chinese filler like `豬`. The "non-local slots contribute zero"
   assumption was wrong: either the dispatcher does NOT zero
   topk_weights for -1 slots, or the fake output goes through the
   c2/c_map scatter and pollutes a real output row. The crash fix
   works at the surface level but is semantically incomplete.

8. **Vanilla upstream A/B test invalidates the CUTLASS patch.** To
   isolate whether our `sgl-kernel-sm121.patch` was ever necessary, we
   switched the pod image from our custom `xomoxcc/dgx-spark-sglang:
   0.5.10-sm121` to the upstream `scitrera/dgx-spark-sglang:0.5.10`.
   Same python monkey-patches (ConfigMap-mounted sglang_launch.sh),
   no sgl-kernel-level patches, no debug probes. Result: identical
   behavior — no cuh:78 crash, same garbage output. This definitively
   proves:

   - `StageCountAutoCarveout` on SM121 already picks a valid stage
     count for the Sm120 blockscaled CollectiveBuilder's default
     Pingpong schedule. The 99 KiB SMEM budget (per CUTLASS#3144) is
     respected automatically for the `<_128,_128,_128>` tile shape
     and `<1,1,1>` cluster shape in this specific kernel.
   - The earlier rejected "Cooperative alone with
     StageCountAutoCarveout" attempt (see patch header of
     `sgl-kernel-sm121.patch`, "Previous iterations that did NOT
     work") was actually fine at the CUTLASS level — we rejected
     it only because the cuh:78 crash persisted, not realizing the
     crash came from the downstream Python OOB that would have hit
     any stage-count configuration.
   - CUTLASS#3144 may still apply to other kernels, tile shapes, or
     build configurations — the SMEM budget fact is objective —
     but for THIS kernel it does not. The `sgl-kernel-sm121.patch`
     and the entire debug infrastructure around it stays in
     `scripts/patches/` as documented defense-in-depth, but is not
     required by the current deployment.

The net outcome after steps 1-8: we chased a phantom CUTLASS issue
for most of the session, and the actual bug was always purely in
the Python code ~4 layers up the call stack. Our surface fix
(`torch.zeros`) gets past the crash site but does not make the
output semantically correct — that requires a second layer of
investigation into how non-local slots propagate through the
grouped GEMM and scatter-back. The scitrera A/B test means we also
don't need a custom SGLang image for correctness; the build chain
in `scripts/` remains operational for future SM121 work but
the current production config can ship on the stock upstream
image.

## Why this was previously misattributed to `cutlass_fp4_group_mm`

Without `CUDA_LAUNCH_BLOCKING=1`, the async OOB `index_select` does not fault
synchronously. The CUDA context is poisoned, and the **next** kernel launch that
synchronizes — `cutlass_fp4_group_mm` inside `nvfp4_blockwise_moe.cuh` — is the
one that surfaces the error to the host, giving the misleading traceback:

```
File ".../sglang/jit_kernel/nvfp4.py", line 504, in _cutlass_fp4_group_mm_custom_op
    module.cutlass_fp4_group_mm(
RuntimeError: Runtime check failed at .../nvfp4_blockwise_moe.cuh:78:
    CUDA error: device-side assert triggered
```

The CUTLASS C++ kernel at `nvfp4_blockwise_moe.cuh:78` is a `TORCH_CHECK` that
happens to be the first synchronization point after the bad stream — it is
**not** the origin of the fault. Re-running with
`CUDA_LAUNCH_BLOCKING=1` (set in our Ansible playbook via commit `bdc069e`,
2026-04-11) pins the fault to the preceding `index_select` in
`_shuffle_rows_torch`.

## Traceback (with `CUDA_LAUNCH_BLOCKING=1`)

```
[2026-04-11 17:45:51 TP2 EP2] Scheduler hit an exception: Traceback (most recent call last):
  ...
  File ".../sglang/srt/layers/quantization/modelopt_quant.py", line 2027, in apply
    output = cutlass_moe_fp4(
  File ".../sglang/srt/layers/moe/cutlass_moe.py", line 451, in cutlass_moe_fp4
    rep_a_fp4, rep_a_blockscale = scaled_fp4_experts_quant(
  File ".../sglang/jit_kernel/nvfp4.py", line 300, in scaled_fp4_experts_quant
    input_tensor = _shuffle_rows_torch(
  File ".../sglang/jit_kernel/nvfp4.py", line 257, in _shuffle_rows_torch
    output = input_tensor.index_select(0, dst2src_map.to(dtype=torch.int64))
torch.AcceleratorError: CUDA error: device-side assert triggered
```

(Config: `nvidia/Qwen3-235B-A22B-NVFP4`, TP=4, EP=4, `moe_runner_backend=triton`
→ falls back to `cutlass_moe_fp4`, NCCL socket transport, 4 × GB10/SM121.)

## Relationship to the other two `modelopt_quant`/CUTLASS EP bugs

This bug is the **third** problem in the same EP/NVFP4 code path, downstream of
two Python-level bugs already documented in `SGLANG_TP_EP_MOE_UPSTREAM_BUG.md`:

1. `CutlassMoEParams(num_experts=layer.num_experts, ...)` — should be
   `num_local_experts`. Monkey-patched at container startup.
2. `ModelOptNvFp4FusedMoEMethod.process_weights_after_loading` else-branch
   doesn't EP-slice `w13_input_scale` / `w2_input_scale`. Monkey-patched at
   container startup. (See also upstream issue #21602 and PRs #20869 / #21630.)
3. **This bug.** After the two Python patches are applied, `scaled_fp4_experts_quant`
   still produces an OOB `dst2src_map` under EP because the expert-offset /
   row-mapping logic inside this helper was not updated for EP-local row
   tensors. Unlike (1) and (2), this one is in a JIT-kernel Python helper
   whose logic still assumes global-expert indexing.

## The Fix (surface level, incomplete)

**Status: this eliminates the crash but produces garbage output. Do not ship
as-is. See "Open: semantic fix" below.**



The root cause is uninitialized memory, so the fix is trivial once you know
where to look: replace `torch.empty` with `torch.zeros` for `a_map` and
`c_map` in `cutlass_moe_fp4` (lines 436-437 in v0.5.10).

```python
# sglang/srt/layers/moe/cutlass_moe.py, cutlass_moe_fp4 lines 436-437
# WAS:
a_map = torch.empty((topk_ids.numel()), dtype=torch.int32, device=device)
c_map = torch.empty((topk_ids.numel()), dtype=torch.int32, device=device)
# NOW:
a_map = torch.zeros((topk_ids.numel()), dtype=torch.int32, device=device)
c_map = torch.zeros((topk_ids.numel()), dtype=torch.int32, device=device)
```

Why this works:

- Zero is always a valid row index into `a` on every rank that receives
  tokens (i.e. `a.size(0) > 0`).
- `prepare_moe_input` still only writes the slots for local experts. The
  `-1` slots now read as 0 instead of garbage, so `a.index_select(0, a_map)`
  no longer OOBs.
- Non-local slots fake-gather row 0 of `a`, get grouped-gemm'd with fake
  FP4 quantization, and then combine with `topk_weights`. The dispatcher
  already zeros the topk_weights for -1 slots, so the fake outputs
  multiply by zero and vanish in the final reduction.
- Cost: a few CUDA multiply-by-zero cycles per non-local slot. No
  semantic change.
- No-op when `ep_size=1` (dispatcher doesn't write -1 sentinels in that
  case, so every slot is written by `compute_arg_sorts` regardless of
  `empty` vs `zeros`).

This is a strictly simpler and more direct fix than what upstream PR #20869
does — the PR touches `modelopt_quant.py` to pass `num_local_experts` and
slice input scales (both necessary, both already monkey-patched by us at
container start — see `roles/k8s_dgx/files/sglang_launch.sh`), but then
gives up on `cutlass_moe_fp4` and instead changes `server_args.py` to
auto-route SM120 to `flashinfer_cutlass`. The PR author acknowledges that
the `cutlass_moe_fp4` codepath remains broken; our one-line `torch.empty`
→ `torch.zeros` change is the first actual fix we are aware of.

## Our Workaround

Applied as a Python monkey-patch at container startup via
`roles/k8s_dgx/files/sglang_launch.sh` (same mechanism as the two earlier
`modelopt_quant.py` EP fixes already in that script):

```python
# Patch cutlass_moe.py: a_map/c_map zero-init for EP shuffle_rows OOB
old = '''    num_topk = topk_ids.shape[1]
    device = a.device
    a_map = torch.empty((topk_ids.numel()), dtype=torch.int32, device=device)
    c_map = torch.empty((topk_ids.numel()), dtype=torch.int32, device=device)'''
new = '''    num_topk = topk_ids.shape[1]
    device = a.device
    a_map = torch.zeros((topk_ids.numel()), dtype=torch.int32, device=device)
    c_map = torch.zeros((topk_ids.numel()), dtype=torch.int32, device=device)'''
```

The patch is discriminated from the unrelated FP8 `torch.empty` call at
`cutlass_moe.py:145-146` (inside `cutlass_fused_experts_fp8`, not affected
by this bug) by the surrounding `num_topk = topk_ids.shape[1]` context
line, which only exists in `cutlass_moe_fp4`.

With this patch applied, `moe_runner_backend: "triton"` and
`moe_runner_backend: "cutlass"` should both work under EP > 1 for
NVFP4 models. Until it is verified end-to-end on the GB10 cluster, the
previous workaround — `moe_runner_backend: "flashinfer_cutlass"` — remains
the safe choice and matches the 4-node Qwen3-235B NVFP4 test matrix
winner (`TESTLOGS/sglang_nn4_tp4_ep4/qwen-3-235b-a22b-nvfp4/`).

## Reproduction

1. Deploy an NVFP4 MoE model with EP > 1 on SGLang v0.5.10 (SM121/Blackwell):
   ```yaml
   moe_runner_backend: "triton"          # or "cutlass"
   fp4_gemm_backend: "flashinfer_cutlass"
   quantization: "modelopt_fp4"
   tp_size: 4
   ep_size: 4
   ```
2. Set `CUDA_LAUNCH_BLOCKING=1` in the worker environment to surface the real
   crash location (otherwise it appears at `nvfp4_blockwise_moe.cuh:78`).
3. Send any inference request. The scheduler crashes during the first
   `forward_extend` of the first layer that dispatches routed experts,
   with the traceback shown above.

Remove `CUDA_LAUNCH_BLOCKING=1` for normal operation once the torch.zeros
monkey-patch is in place and verified — it carries significant overhead from
serialized kernel launches.

## Verification (crash elimination only, NOT end-to-end correctness)

The first clean run of the triton MoE backend **without** the cuh:78 crash,
2026-04-11 18:24 UTC, after deploying the three sglang_launch.sh python
monkey-patches (modelopt_quant.py EP input-scale slicing + num_local_experts,
plus our new cutlass_moe.py a_map/c_map zero-init):

```
[2026-04-11 18:24:04] INFO:     10.68.2.1:0 - "GET /v1/models HTTP/1.1" 200 OK
[2026-04-11 18:24:19] INFO:     10.68.2.1:0 - "GET /v1/models HTTP/1.1" 200 OK
[dgxarley sm121-debug] sm120 pre-workspace clean (num_experts=32)
[dgxarley sm121-debug] sm120 post-launch OK (num_experts=32)
[dgxarley sm121-debug] sm120 pre-workspace clean (num_experts=32)
[dgxarley sm121-debug] sm120 post-launch OK (num_experts=32)
```

Three independent signals of success:

1. **`num_experts=32`** — not 128. Confirms the two existing
   `modelopt_quant.py` monkey-patches (CutlassMoEParams uses
   `num_local_experts`, input scales sliced per EP rank) are applied and
   effective. These came from PR #20869 hunks 1+2, already in
   `sglang_launch.sh` from a previous debug session.

2. **`sm120 pre-workspace clean`** — the entry-probe from
   `sgl-kernel-sm121-debug.patch` sees NO prior stream-error state when
   `run_fp4_blockwise_scaled_group_mm_sm120()` is called. Directly proves
   the `torch.empty` → `torch.zeros` fix in `cutlass_moe.py` worked:
   `_shuffle_rows_torch`'s `a.index_select(0, a_map)` no longer OOBs, so
   the stream reaches the CUTLASS GEMM entry in a clean state.

3. **`sm120 post-launch OK`** — the exit-probe after `gemm_op.run()`
   returns with `cudaSuccess`. First time our
   `sgl-kernel-sm121.patch` (StageCount<2> + `KernelPtrArrayTma
   WarpSpecializedCooperative`) has executed a real GEMM launch. The
   patch itself was designed in `CUTLASS_NVFP4_SM121_PRD.md` around
   the 99 KiB SM121 SMEM budget and the CUTLASS#3144 root-cause
   numbers, but until today could never be verified end-to-end
   because the upstream `shuffle_rows` OOB was crashing the pipeline
   two layers earlier.

Config that produced these lines:

- Model: `nvidia/Qwen3-235B-A22B-NVFP4` (128 routed experts, top-8)
- Topology: TP=4, EP=4 on 4 × DGX Spark GB10 (SM121), NCCL socket
- Image: `scitrera/dgx-spark-sglang:0.5.10-sm121` (our sm121 build with
  `sgl-kernel-sm121.patch` + `sgl-kernel-sm121-debug.patch` compiled in)
- Pod env: `DGXARLEY_SM121_DEBUG=1` (probe output), `CUDA_LAUNCH_BLOCKING=1`
  (kept on for the verification run so any regression would still surface
  at its actual launch site)
- Runtime monkey-patches from `sglang_launch.sh`: modelopt_quant.py
  EP-aware input-scale slicing, modelopt_quant.py CutlassMoEParams
  num_local_experts, cutlass_moe.py a_map/c_map zero-init
- Backend: `moe_runner_backend=triton` (the previously-broken path).
  The `flashinfer_cutlass` winner config was not needed for this run.

## Open: semantic fix (Variante B — in progress)

The `torch.zeros` patch gets past the crash but the output is garbage.
This means at least one of the assumptions behind the "fake-gather row 0
multiplies by zero weight and vanishes" story is wrong. Candidates to
investigate in order:

1. **`topk_weights` are NOT zeroed for -1 slots.** `StandardDispatcher`'s
   `local_expert_mapping` may only remap `topk_ids` (global → local or
   -1 sentinel) without touching the parallel `topk_weights` tensor.
   If that is the case, non-local slots carry their original (non-zero)
   softmax weights, and the fake row-0 gather contributes to the final
   reduction with real weight. Verification path: read
   `python/sglang/srt/layers/moe/token_dispatcher/standard.py` around
   the `local_expert_mapping` call and see if it also masks
   `topk_weights`.

2. **`c2` is `torch.empty`.** Independently of `a_map`, the grouped-GEMM
   OUTPUT tensor `c2` in `cutlass_moe_fp4` is also allocated with
   `torch.empty` (line ~471 in v0.5.10). The GEMM only writes the
   `expert_offsets[num_experts]`-sized active range; positions beyond
   that remain uninitialized. The downstream
   `apply_shuffle_mul_sum(c2, output, c_map, topk_weights)` then scatters
   based on `c_map`, and since our fix zero-initialized `c_map`, the
   non-written positions now all scatter into output row 0 — adding
   garbage `c2` values multiplied by `topk_weights[non_local]`.
   Candidate fix: also zero-init `c2` (and any other intermediate
   tensors that the grouped GEMM only partially writes — `intermediate`,
   `rep_a_fp4`, `rep_a_blockscale`).

3. **The scatter direction is wrong for our padded layout.**
   `apply_shuffle_mul_sum` may iterate `c2.size(0)` positions and
   unconditionally scatter, not knowing that only the
   `expert_offsets[-1]`-prefix is meaningful. Fix would be to pass an
   explicit `valid_length` parameter or truncate `c2` before the
   scatter.

4. **A completely separate EP bug.** Possible that
   `cutlass_moe_fp4`'s grouped GEMM has additional assumptions about
   `a` being fully-replicated-for-routing rather than locally-sharded,
   and our monkey-patches cover only two of several required changes.

Next debug step: add a small print-probe after `prepare_moe_input` to
inspect the actual `a_map`, `c_map`, `topk_weights` values on one rank
for one batch, then trace which positions get written by the GEMM and
which scatter path they take. If (2) turns out to be the issue, the
fix is another one-line monkey-patch in `sglang_launch.sh`. If (1),
the fix is a `topk_weights.masked_fill_(topk_ids == -1, 0)` injection
before the `cutlass_moe_fp4` call.

## Follow-ups (after the semantic fix lands)

- Remove `CUDA_LAUNCH_BLOCKING=1` from the sglang ConfigMap env vars
  once the semantic fix is validated — the serialized-kernel overhead
  was needed only to pin the assert site during debugging. (Already
  set back to `"0"` after the crash-fix verification.)
- Submit a PR to `sgl-project/sglang` with the combined fix
  (`torch.zeros` for `a_map`/`c_map`/`c2` + whatever masking is
  needed) on top of the (still unmerged) PR #20869 hunks. Rationale:
  keep `cutlass_moe_fp4` operational under EP instead of letting
  upstream permanently sidestep it by auto-routing to
  `flashinfer_cutlass`, which matters for NVFP4 MoE models where
  `triton`/`cutlass` may have a latency edge.
- Re-run the 4-node Qwen3-235B NVFP4 test matrix
  (`TESTLOGS/sglang_nn4_tp4_ep4/qwen-3-235b-a22b-nvfp4/`) once
  correct outputs are confirmed, to see whether the `triton` /
  `cutlass` backends outperform the `flashinfer_cutlass` winner
  (Test 17: 11.28 / 34.60 / 42.70 tok/s at n=1 / n=4 peak / n=8 peak).
- The `sgl-kernel-sm121.patch`, `sgl-kernel-sm121-debug.patch`, and
  all four `sgl-kernel-*.patch` build-time optimizations stay in
  `scripts/patches/` as retained infrastructure. Not required by the
  current deployment (vanilla upstream image handles SM121 correctly
  for this tile shape), but re-usable if CUTLASS#3144 resurfaces for
  other kernels or tile shapes, and the build+distribute chain in
  `scripts/` is generic infrastructure beyond this specific session.
