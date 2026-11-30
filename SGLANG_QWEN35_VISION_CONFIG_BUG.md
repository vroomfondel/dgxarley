# Qwen3.5 vision_config dict bug (transformers 5.x + SGLang ≤ 0.5.14, unresolved upstream)

> **Re-verified 2026-05-18:** v0.5.12 (released 2026-05-16) does **not** fix
> this — release notes contain no vision_config / Qwen3.5 config fix. Code at
> `python/sglang/srt/configs/qwen3_5.py` is structurally unchanged (same
> hand-written `__init__` that gets bypassed by transformers 5.x's
> auto-generated init for sub-configs). PR #22839 still open (last update
> 2026-04-15), no merge. Monkey-patch in `sglang_launch.sh` still required.
>
> **Re-verified 2026-06-11:** PR #22839 still open (last update 2026-04-15),
> PR #22618 still open (last update 2026-04-14). `qwen3_5.py` untouched on
> main and `release/v0.5.13` since 2026-04-16. **v0.5.13** (official GitHub
> Release published 2026-06-13) does **not** contain a fix.
> Monkey-patch in `sglang_launch.sh` still required.
>
> **Re-verified 2026-06-14:** v0.5.13 is an official GitHub Release since
> 2026-06-13. PR #22839 still OPEN (last update 2026-06-11); PR #22618 still
> OPEN. The v0.5.13 GitHub Release contains no Qwen3.5 vision_config fix —
> `qwen3_5.py` still lacks `from_dict`/`__post_init__` upstream. Monkey-patch
> in `sglang_launch.sh` still required.
>
> **Re-verified 2026-06-24:** PR #22839 still OPEN (no activity since
> 2026-06-11); PR #22618 still OPEN (no activity since 2026-04-14).
> `qwen3_5.py` on main unchanged — no `from_dict` / `__post_init__` added,
> auto-generated `__init__` bypass still present. No fix in v0.5.13.
> Monkey-patch in `sglang_launch.sh` still required.
> Note: v0.5.13.post1 (2026-06-15) is a bare git tag with no GitHub Release
> page and no scitrera Docker image — it is not a delivery vehicle.
>
> **Re-verified 2026-06-30:** SGLang **v0.5.14** (released 2026-06-26) contains
> no upstream fix — `qwen3_5.py` still lacks `from_dict`/`__post_init__` on
> main and `release/v0.5.14`. PR **#22839** still OPEN (no activity since
> 2026-06-11); PR **#22618** still OPEN (no activity since 2026-04-14). Cluster
> image bumped to `xomoxcc/dgx-spark-sglang:0.5.14-sm121` on 2026-06-29.
> Monkey-patch (`PATCH_GET_CONFIG_EOF`) in `sglang_launch.sh` still required.
>
> **Update 2026-06-12:** PR #22839 received a new third-party comment on
> 2026-06-11T20:28Z (user `SeedSource`) confirming the bug is still present on
> SGLang 0.5.13 and identifying a second broken sub-config in the same scope:
> `norm_topk_prob` accessed via `text_config`. Exact quote (truncated at 600
> chars per API): *"Confirming this is still live and now blocks two paths: on
> stock 0.5.12/0.5.13 + transformers 5.x, Qwen3.5-397B-A17B-NVFP4 cannot load
> at all — we hit the vision_config promotion failure this PR fixes, plus a
> second sub-config in the same scope (norm_topk_prob via text_config).
> Reproduced June 11 on 4x DGX Spark; dgxarley's published workaround is
> semantically correct but file-level patching is required since transformers
> 5.x binds __post_init__ at class creation."*
> The `norm_topk_prob via text_config` failure is an additional attribute
> access on the still-dict `text_config`; our monkey-patch converts all dict
> sub-configs generically and already covers this case. No further cluster
> action required.
>
> **Re-verified 2026-07-23:** SGLang **v0.5.15** (released 2026-07-10) and
> **v0.5.15.post1** (2026-07-14) checked — `qwen3_5.py` unchanged on both
> `main` and the `v0.5.15` tag (still no `from_dict`/`__post_init__`, same
> auto-generated-`__init__` bypass). PR **#22839** still **OPEN**, no
> activity since 2026-06-11 (now 6+ weeks); PR **#22618** still **OPEN**, no
> activity since 2026-04-14. Issue #20973 remains **CLOSED** (unrelated
> checkpoint-specific bug, not this one). Monkey-patch (`PATCH_GET_CONFIG_EOF`)
> in `sglang_launch.sh` still required.
>
> **Re-verified 2026-07-28:** Checked against SGLang **v0.5.16** (released
> 2026-07-25, now the latest release). `qwen3_5.py`'s last content-changing
> commit on `main` is still the 2026-04-16 transformers 5.5.3 upgrade, so
> v0.5.16 does not touch it. PR #22839 still **OPEN**, no activity since
> 2026-06-11. PR #22618 still **OPEN**, no activity since 2026-04-14. No
> change to this doc's conclusions. Monkey-patch (`PATCH_GET_CONFIG_EOF`) in
> `sglang_launch.sh` still required.
>
> **Re-verified 2026-08-09:** Checked against SGLang **v0.5.17** (released
> 2026-08-08, now the latest release). `qwen3_5.py` on the v0.5.17 tag still
> has no `from_dict`/`__post_init__` anywhere (only five plain `__init__`
> methods), and no commits have touched the file since the 2026-07-28 check.
> PR #22839 still **OPEN** (no activity since 2026-06-11), PR #22618 still
> **OPEN** (no activity since 2026-04-14). v0.5.17's Qwen3.5 release-note
> items (#31220, #31382, #32401, #32022) are all unrelated — none touch the
> `sub_configs`/vision_config conversion. Root cause unchanged, monkey-patch
> still required.
>
> **Re-verified 2026-08-15:** SGLang **v0.5.17** (released 2026-08-08) remains
> the latest release, no newer tag exists. `qwen3_5.py` is byte-identical
> between `main` and the v0.5.17 tag; the last content-changing commit is
> still the 2026-04-16 transformers 5.5.3 upgrade (34fef07a). No
> `from_dict`/`__post_init__` anywhere in the file, which now has six plain
> `__init__` methods (the 2026-08-09 entry counted five, a minor correction).
> The file's own comment at lines 126-129 still documents the exact bypass
> mechanism, a `kw_only=True` dataclass auto-`__init__` in transformers
> v5.5.3+ that skips dict-to-config conversion, without shipping a fix. PR
> #22839 still **OPEN**, no activity since 2026-06-11. PR #22618 still
> **OPEN**, no activity since 2026-04-14. Monkey-patch
> (`PATCH_GET_CONFIG_EOF`) in `sglang_launch.sh` still required.
>
> **Re-verified 2026-08-21:** SGLang v0.5.17 (released 2026-08-08) remains
> the latest release; no commits have touched
> `python/sglang/srt/configs/qwen3_5.py` on `main` since the 2026-08-15
> check. PR #22839 still **OPEN**, no activity since 2026-06-11 (now 10+
> weeks). PR #22618 still **OPEN**, no activity since 2026-04-14. Root cause
> unchanged, monkey-patch (`PATCH_GET_CONFIG_EOF`) in `sglang_launch.sh`
> still required.
>
> **Re-verified 2026-08-28:** SGLang **v0.5.18** (released 2026-08-22, now
> the latest release) checked. `qwen3_5.py` on the v0.5.18 tag and on `main`
> (HEAD `d5670645`, 2026-08-28) is unchanged since the 2026-08-15 check: last
> content-changing commit is still the 2026-04-16 transformers-5.5.3 upgrade
> (`34fef07a`), still six plain `__init__` methods, no `from_dict`/
> `__post_init__` anywhere. PR **#22839** still **OPEN**, no activity since
> 2026-06-11 (now 11+ weeks). **PR #22618 status changed: now CLOSED
> (2026-08-28, today), NOT merged** (`mergedAt`/`mergeCommit` both null).
> Closed by `github-actions[bot]`, but not by the usual per-issue inactivity
> timer: the bot's comment cites a new idle-PR-cap policy ("you have 6 PRs
> open and none updated in 7 days, over our soft cap of 5 for idle PRs"),
> asking the author to reopen the two or three most wanted. The underlying
> `linear_attn.in_proj_a.input_scale` quantization-guard gap (same symptom
> family as #20973, a different bug from the vision_config dict issue this
> doc describes) remains open and unfixed; treat the "Related issues" entry
> below as closed unmerged 2026-08-28, unresolved, rather than open. No
> transformers change to the root cause: v5.16.0/v5.16.1 (2026-08-26)
> release notes contain no `PretrainedConfig`/`sub_configs`/auto-init
> changes. Monkey-patch (`PATCH_GET_CONFIG_EOF`) in `sglang_launch.sh` still
> required.
>
> **Re-verified 2026-09-02:** No new SGLang release since v0.5.18
> (2026-08-22, still latest). `python/sglang/srt/configs/qwen3_5.py` has no
> commits since the 2026-08-20 window; confirmed byte-identical on `main`
> HEAD (`f5866545`, 2026-09-02T13:39:54Z) to the 2026-08-28 check: still six
> plain `__init__` methods, no `from_dict`/`__post_init__` anywhere. PR
> **#22839** still **OPEN**, no activity since 2026-06-11 (now 12+ weeks).
> PR **#22618** remains **CLOSED** (closed 2026-08-28 under the idle-PR
> soft-cap policy), no reopen and no new timeline activity since the closing
> comment. No transformers release since v5.16.0/v5.16.1 (2026-08-26); no
> `huggingface/transformers` PR merged since then touches
> `sub_configs`/`PretrainedConfig` auto-init. Root cause and monkey-patch
> requirement unchanged. Aside, not this bug: `python/sglang/srt/models/qwen3_5.py`
> (a different file, the GatedDeltaNet weight loader referenced in the
> "Related issues" #22618 discussion) has dropped the
> `quant_config.get_name() == "modelopt_fp4"` guard #22618 quoted, as part
> of unrelated Qwen3.5/3.8 quant refactors (e.g. #31220, merged 2026-07-30,
> predates this audit window and already correctly noted here as unrelated
> to the vision_config bug). Whether this incidentally resolves #22618's
> compressed-tensors symptom is unconfirmed; does not touch
> `configs/qwen3_5.py` and does not change this doc's tracked bug.
> Monkey-patch (`PATCH_GET_CONFIG_EOF`) in `sglang_launch.sh` still
> required.
>
> **Re-verified 2026-09-10:** No new SGLang release since v0.5.19 (2026-09-05,
> now latest). `python/sglang/srt/configs/qwen3_5.py` confirmed byte-identical
> on the v0.5.19 tag and on `main` HEAD (`908226fea2df`,
> 2026-09-10T19:22:24+08:00) to the 2026-09-02 check: last content-changing
> commit is still the 2026-04-15/16 transformers-5.5.3 upgrade (`34fef07a`),
> still no `from_dict`/`__post_init__`. PR **#22839** still **OPEN**, no
> activity since 2026-06-11 (now 13+ weeks). PR **#22618** remains **CLOSED**
> (idle-cap closure from 2026-08-28), no reopen. New transformers release:
> **v5.17.0** published 2026-09-09 (`gh release list -R
> huggingface/transformers`), checked in full: its only listed breaking
> change is a vision-RoPE unification (#48105), unrelated to
> `PretrainedConfig`/`sub_configs` auto-init, and its sole Qwen3VL-adjacent
> item is a test-expected-output-drift fix (#48376), not a config-class
> change. Root cause and monkey-patch requirement (`PATCH_GET_CONFIG_EOF` in
> `sglang_launch.sh`) unchanged.
>
> **Re-verified 2026-09-16:** No new SGLang release since v0.5.19 (2026-09-05,
> still latest). `python/sglang/srt/configs/qwen3_5.py` confirmed unchanged:
> last content-changing commit is still `34fef07a` (2026-04-16), verified
> against current `main` HEAD `2cbfaefbf93` (2026-09-16T08:57:15Z, six days
> newer than the 2026-09-10 check's HEAD). **Tracking change: PR #22839 is
> now CLOSED.** Closed 2026-09-15T01:23:57Z by the `github-actions` idle-PR
> bot ("no updates in 95 days"), same closure mechanism that closed PR
> #22618 on 2026-08-28. Not merged, not superseded by other work; the bot's
> closing comment additionally lists several sglang directory moves since
> the PR was opened (`sgl-kernel/` -> `python/sglang/kernels/aot/`,
> `python/sglang/jit_kernel/` -> `python/sglang/kernels/jit/`, `docs/` ->
> `docs/docs/`, `test/srt/` -> `test/registered/`), meaning a reopen would
> need a rebase/retarget, not just a bump. Both fix vehicles this doc tracks
> (#22839 and #22618) are now closed unmerged. No new transformers release
> since v5.17.0 (2026-09-09, already checked last cycle). Root cause and
> monkey-patch requirement unchanged.
>
> Local-fix note (not an upstream change, flagged for doc accuracy): this
> doc's repeated phrase "Monkey-patch (`PATCH_GET_CONFIG_EOF`) in
> `sglang_launch.sh` still required" is stale as a location pointer.
> `sglang_launch.sh` no longer contains a `PATCH_GET_CONFIG_EOF` marker
> (grep confirms zero hits); the patch was migrated to a standalone file
> during the 2026-07-16 patch-refactor and now lives at
> `roles/k8s_dgx/files/sglang_patches/p57_hf_config_get_config.py`
> (re-anchored again 2026-08-28 for v0.5.18's gguf-sidecar-config changes to
> `get_config()`). The underlying claim, that our patch is still required,
> remains correct; only the file reference is outdated.
>
> **Re-verified 2026-09-22:** SGLang **v0.5.20** released 2026-09-18 (tag
> commit `94602c9c2b`), now the latest release.
> `python/sglang/srt/configs/qwen3_5.py` confirmed unchanged: `git log
> v0.5.19..v0.5.20` for the file returns no commits, and `git show
> v0.5.20:...qwen3_5.py` is unchanged from the 2026-09-16 check, still six
> plain `__init__` methods, no `from_dict`/`__post_init__` anywhere; last
> content-changing commit remains `34fef07a` (2026-04-16). p57's anchor
> re-checked against `sglang/srt/utils/hf_transformers/config.py` on the
> v0.5.20 tag: the `OLD_GGUF_SIDECAR` variant (the `is_gguf and not
> gguf_has_sidecar_config` branch with the three-line raise, in place since
> the 2026-08-28 v0.5.18 re-anchor) is byte-identical at lines 328-337, so
> the patch still applies unmodified, no re-anchor needed this cycle.
> `_ensure_sub_configs` (`hf_transformers/common.py`) is unchanged and still
> called only from the Mistral parser path (`mistral_utils.py:387`), not the
> generic "hf" parser path used by Qwen3.5/Qwen3-VL, so the root cause (dict
> sub-configs bypassing conversion outside the Mistral path) remains live.
> PR #22839 and PR #22618 remain CLOSED unmerged (idle-bot closures from
> 2026-09-15 and 2026-08-28 respectively), no reopen, no new activity. No
> new transformers release since v5.17.0 (2026-09-09, already checked last
> cycle). v0.5.20's release notes (713 PRs) list several Qwen3.5 items (GDN
> prefill/perf tuning, MTP-under-PP fix, AMD MXFP4 quantization work) but
> none touch `sub_configs`/`PretrainedConfig` auto-init or
> `configs/qwen3_5.py`. Root cause and monkey-patch requirement
> (`p57_hf_config_get_config.py`) unchanged.
>
> **Re-verified 2026-09-25:** No new SGLang release since v0.5.20
> (2026-09-18, still latest). No new transformers release since v5.17.0
> (2026-09-09, already checked last cycle; next-newest is v5.16.1). No
> commits since 2026-09-22 to `python/sglang/srt/configs/qwen3_5.py`
> (checked, empty). One commit touched
> `srt/utils/hf_transformers/config.py` since then (`40048f6e5`,
> 2026-09-23, DiffusionGemma serving support, PR #34061) but is unrelated
> to Qwen3.5/Mistral config parsing and does not touch the p57 anchor
> region. PR #22839 and PR #22618 remain CLOSED unmerged, no reopen.
> Local note: the cluster's default image moved to
> `xomoxcc/dgx-spark-sglang:0.5.20-sm121` (commit `3214ed2`, 2026-09-22),
> so `p57_hf_config_get_config.py` now applies against the deployed 0.5.20
> image; its anchor was already verified against the v0.5.20 tag on
> 2026-09-22, no re-check needed here. Root cause and monkey-patch
> requirement unchanged.
>
> **Re-verified 2026-09-28:** No new SGLang release since v0.5.20
> (2026-09-18, still latest per `gh release list`). No new transformers
> release since v5.17.0 (2026-09-09, still latest). No commits since
> 2026-09-25 to `python/sglang/srt/configs/qwen3_5.py` or to
> `srt/utils/hf_transformers/` at all (checked via `git log
> --since=2026-09-25 upstream/main`, both empty); confirmed on `main` HEAD
> (`df378bca42`, 2026-09-28T16:59:59+08:00) still six plain `__init__`
> methods, no `from_dict`/`__post_init__` anywhere. PR #22839 and PR #22618
> remain CLOSED unmerged, no reopen. Root cause and monkey-patch
> requirement (`p57_hf_config_get_config.py`) unchanged.

> **Re-verified 2026-10-03:** SGLang v0.5.21 was released 2026-10-02
> (previous v0.5.20). At the v0.5.21 tag and on `main` HEAD
> (`7be5e3473c`, 2026-10-03T02:21:55-0700),
> `python/sglang/srt/configs/qwen3_5.py` is unchanged: still six plain
> `__init__` methods, no `from_dict`/`__post_init__`, and zero commits to it
> since 2026-09-28. `srt/utils/hf_transformers/` saw only the transformers
> 5.17.0 pin bump (`547286bb5a`, #39012) and an unrelated model-support
> commit (`79cafec013`). transformers v5.18.0 (2026-09-30) is new; SGLang
> `main` pins 5.17.0 and this doc's behaviour was not re-tested on 5.18.0.
> PR #22839 and PR #22618 remain CLOSED unmerged, no reopen. Root cause and
> monkey-patch requirement (`p57_hf_config_get_config.py`) unchanged on
> v0.5.21.


> **Re-verified 2026-10-11:** No new SGLang release since v0.5.21 (2026-10-02,
> still latest). `python/sglang/srt/configs/qwen3_5.py` has no commits since
> 2026-10-03; on `main` HEAD (`ad8b1e1f85`, 2026-10-10) it still has six plain
> `__init__` methods and no `from_dict`/`__post_init__`.
> `srt/utils/hf_transformers/` saw one commit, `d1ba943016` (EmbeddingGemma 2,
> #42782, +1 line in `config.py`), which does not touch the `get_config()`
> tail. SGLang `main` now pins transformers 5.19.0 (`11972e5207`, #42784,
> 2026-10-07; was 5.17.0); transformers v5.19.0 was released 2026-10-06. This
> doc's behaviour was not re-tested on 5.18/5.19. Offline replay of
> `p57_hf_config_get_config.py` against the v0.5.21 tag and `main` HEAD
> patches cleanly (repo commit `5a42af7` also recorded 0 anchor drift for the
> deployed `0.5.21-sm121` image). PR #22839 and PR #22618 remain CLOSED
> unmerged. Root cause and monkey-patch requirement unchanged.
>
> **Re-verified 2026-10-12:** No new SGLang release since v0.5.21 (2026-10-02).
> `python/sglang/srt/configs/qwen3_5.py` has no commits since 2026-10-03 and on
> `main` HEAD (`f006fb49ec`) still has no `from_dict`/`__post_init__`;
> `srt/utils/hf_transformers/` has no commits since `d1ba943016`. New on main:
> `166b4ae7fc` (#43688, "Adapt to transformers 5.18 / 5.19 changes",
> 2026-10-12) touches `configs/granitemoehybrid.py`, `hy_v4.py`,
> `qwen4_exp.py`, `hf_transformers_patches.py` and others, but not
> `qwen3_5.py` or the `get_config()` tail. Offline replay of
> `p57_hf_config_get_config.py` against the v0.5.21 tag and `main` HEAD
> patches cleanly and is idempotent. PR #22839 and PR #22618 remain CLOSED
> unmerged. Root cause and monkey-patch requirement unchanged.
>
> **Re-verified 2026-11-10:** SGLang v0.5.22 (2026-10-19) and v0.5.23 (2026-11-02, latest) contain no fix; both pin `transformers==5.19.0` (v0.5.21 pinned 5.12.1). `python/sglang/srt/configs/qwen3_5.py` has no commits since 2026-10-12 and on `main` HEAD (`170804b40a`) still has no `from_dict`/`__post_init__`. Offline replay of `p57_hf_config_get_config.py` patches cleanly and is idempotent on v0.5.21, v0.5.22 and v0.5.23. New on `main`: `93cfea6b12` (PR #48758, 2026-11-05) moved `python/sglang/srt/utils/hf_transformers/` to `python/sglang/srt/hf_transformers/`, so p57's `target="sglang/srt/utils/hf_transformers/config.py"` no longer exists there (not yet in any tag; the anchor itself still applies when the file is placed at the old path). p57 needs an `alt_targets` entry for `sglang/srt/hf_transformers/config.py` before the first tag that contains the move. PR #22839 and PR #22618 remain CLOSED unmerged. Root cause and monkey-patch requirement unchanged.
>
> **Re-verified 2026-11-30:** No SGLang tag after v0.5.23; `main` HEAD `21ef22b439`. `qwen3_5.py` still has no `from_dict`/`__post_init__` and no commit since 2026-10-12; PR #22839 and #22618 remain CLOSED; no new related issue or PR since 2026-11-10. `93cfea6b12` (PR #48758) is still only on `main`, not in any tag. The 2026-11-10 TODO is done: `p57` and `p58` now carry `alt_targets` for `sglang/srt/hf_transformers/{config,tokenizer}.py`; offline replay patches both on v0.5.23 (old path) and on `main` `21ef22b439` (new path), the second run reports "already applied", and the patched v0.5.23 tree is byte-identical to what the previous versions produce. Root cause and monkey-patch requirement unchanged.


## Summary

`Qwen3VLMoeVisionModel.__init__` crashes with `AttributeError: 'dict' object has no attribute 'hidden_size'` when loading Qwen3.5-397B-A17B-NVFP4 (and likely any Qwen3.5/Qwen3-VL model) on SGLang 0.5.10 with transformers 5.5.0.

## Root Cause

Transformers 5.x auto-generates `__init__` for `PretrainedConfig` subclasses that declare `sub_configs`. This auto-generated init uses dataclass-style `setattr(self, field.name, value)` to set attributes directly from kwargs, **bypassing** the manual dict-to-config conversion in the hand-written `__init__`:

```python
# Qwen3_5Config.__init__ (sglang/srt/configs/qwen3_5.py)
def __init__(self, vision_config=None, ...):
    if isinstance(vision_config, dict):
        self.vision_config = self.sub_configs["vision_config"](**vision_config)  # NEVER REACHED
```

The auto-generated init calls `__post_init__()` instead, but the conversion logic lives in `__init__`, not `__post_init__`. Result: `config.vision_config` remains a raw `dict`.

When `Qwen3VLMoeVisionModel` (qwen3_vl.py:307) accesses `vision_config.hidden_size`, it fails because `dict` has no attributes — only keys.

### Why only Qwen3_5MoeConfig?

`Qwen3_5Config` (the non-MoE parent) works because its `__init__` IS the hand-written one. But `Qwen3_5MoeConfig` inherits `Qwen3_5Config` and declares its own `sub_configs`:

```python
class Qwen3_5MoeConfig(Qwen3_5Config):
    model_type = "qwen3_5_moe"
    sub_configs = {
        "vision_config": Qwen3_5MoeVisionConfig,
        "text_config": Qwen3_5MoeTextConfig,
    }
```

Transformers 5.x sees `sub_configs` and generates a new `__init__` for `Qwen3_5MoeConfig`, shadowing the inherited one from `Qwen3_5Config`.

Verified: `Qwen3_5MoeConfig.__init__ is Qwen3_5Config.__init__` → `False`.

### Reproduction

```python
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeConfig

config = Qwen3_5MoeConfig.from_pretrained(
    "nvidia/Qwen3.5-397B-A17B-NVFP4", trust_remote_code=True
)
print(type(config.vision_config))  # <class 'dict'> — should be VisionConfig
print(config.vision_config.hidden_size)  # AttributeError!
```

## Affected versions

- **SGLang:** 0.5.10 through 0.5.14 (unresolved upstream; any version with `Qwen3_5MoeConfig` in `_CONFIG_REGISTRY`)
- **Transformers:** 5.5.0 (any 5.x with auto-generated `__init__` for sub_configs)
- **Models:** `nvidia/Qwen3.5-397B-A17B-NVFP4`, likely all Qwen3.5-MoE variants

Not affected: pure text models (no `vision_config`), non-MoE Qwen3.5 (uses parent `__init__` directly).

## Symptoms

Two cascading crashes:

1. **`vision_config`**: `AttributeError: 'dict' object has no attribute 'hidden_size'` at `qwen3_vl.py:307`
2. **`text_config`**: `AttributeError: 'PreTrainedConfig' object has no attribute 'layers_block_type'` at `qwen3_5.py:919` — the language model constructor receives a generic `PreTrainedConfig` instead of `Qwen3_5MoeTextConfig`

Both are caused by the same root issue: dict sub-configs not converted to their proper config classes.

## Monkey-patch (sglang_launch.sh)

Injects `__post_init__` into `Qwen3_5Config` (inherited by `Qwen3_5MoeConfig`) that converts dict sub-configs to their proper config classes. The auto-generated `__init__` calls `__post_init__` after setting all fields, so this is the correct hook point.

```python
def __post_init__(self, **kwargs):
    for key, config_cls in self.sub_configs.items():
        val = getattr(self, key, None)
        if isinstance(val, dict):
            setattr(self, key, config_cls(**val))
    super().__post_init__(**kwargs)
```

Guard: `grep -q 'class Qwen3_5MoeConfig'` + no `__post_init__` already present.

## Proper fix (upstream)

Two options:

1. **SGLang fix:** Move the dict-to-config conversion into `__post_init__()` (which the auto-generated init DOES call) instead of `__init__`:
   ```python
   class Qwen3_5Config(PretrainedConfig):
       def __post_init__(self, **kwargs):
           if isinstance(self.vision_config, dict):
               self.vision_config = self.sub_configs["vision_config"](**self.vision_config)
           if isinstance(self.text_config, dict):
               self.text_config = self.sub_configs["text_config"](**self.text_config)
           super().__post_init__(**kwargs)
   ```

2. **Transformers fix:** The auto-generated `__init__` should respect `sub_configs` and auto-convert dict values to the declared config classes, same as what the hand-written init does.

## Related issues

### sgl-project/sglang#20973 — `linear_attn.in_proj_a.input_scale` not found

Reported for `AxionML/Qwen3.5-35B-A3B-NVFP4` on DGX Spark. Different root cause: that checkpoint appears to have quantized linear_attn layers, causing `input_scale` parameters that the model code doesn't expect.

**Does NOT affect `nvidia/Qwen3.5-397B-A17B-NVFP4`:** the official NVIDIA NVFP4 checkpoint correctly excludes linear_attn from quantization (all `linear_attn.*` in the `ignore` list). The checkpoint has 0 `input_scale` params for linear_attn layers — only MoE expert layers are quantized (92,160 `input_scale` params = 512 experts × 3 projections × 60 layers).

### sgl-project/sglang#22618 — Qwen3.5 `linear_attn` quantization guard for compressed-tensors NVFP4

PR opened 2026-04-12, status **OPEN** (re-verified 2026-06-11, last touched 2026-04-14 — no movement since). Fixes silent weight-dropping for `compressed-tensors` NVFP4 checkpoints of Qwen3.5 hybrid models (RedHatAI/Qwen3.5-35B-A3B-NVFP4, RedHatAI/Qwen3.5-122B-A10B-NVFP4). Related to #20973 (same `linear_attn.in_proj_a.input_scale` symptom, different checkpoint format). **Not the same bug as the vision_config dict issue documented here** — this is a quantization guard issue in `qwen3_5.py`, not a `sub_configs` / auto-generated `__init__` problem.

## Upstream references

- [PR #22839](https://github.com/sgl-project/sglang/pull/22839) — "fix(config): Add from_dict() for Qwen3VL config classes" (opened 2026-04-15 by `libermeng`, **OPEN** as of 2026-06-11 — no movement since 2026-04-15 author push, not in v0.5.11/v0.5.12/v0.5.13/v0.5.14). Addresses the same root cause this doc describes ("Transformers 5.5.0+ natively supports Qwen3-VL, causing `AutoConfig.from_pretrained()` to skip sglang's config conversion logic. This leaves nested `vision_config` and `text_config` as dicts instead of config objects."). Different fix vehicle than ours: adds a `from_dict()` classmethod to `Qwen3VLConfig`/`Qwen3VLMoeConfig`/`Qwen3_5Config`/`Qwen3_5MoeConfig` and registers them in `_CONFIG_REGISTRY`, instead of hooking `__post_init__`. Also fixes `Qwen3_5MoeTextConfig` MoE attributes. Includes 9 unit tests. CI re-run requested 2026-04-15 — no human review since. **Not yet merged → our monkey-patch is still required.**
- Related: transformers 5.x `PretrainedConfig.__init_subclass__` auto-init behavior
- Related: sgl-project/sglang#20973 (different Qwen3.5 NVFP4 checkpoint, different bug)
