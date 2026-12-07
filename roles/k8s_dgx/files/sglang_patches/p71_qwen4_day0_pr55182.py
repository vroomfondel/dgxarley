"""[dgxarley] Qwen4 day-0 support: backport of upstream sglang PR #55182 onto SGLang v1.0.0.

Pinned to PR head 87c7111d60cd96885c2df5a4f0b6f7ceefd45c95 ("Qwen4 day-0 support", open on main). Replaces
the earlier p71 (a port of the slimmer PR #55220). RadixArk/Qwen4-35B-A3B-NVFP4 ships `model_type: qwen4_moe`
/ `Qwen4MoeForConditionalGeneration`, which v1.0.0 does not know.

Included: every non-test, non-docs file of the PR (39 edited + 3 new, 177 edit pairs in `_p71_hunks.py`):
configs/qwen4_exp.py (alias configs, normaliser, kv_fp4_quant), hf_transformers (AutoConfig registration,
parse() hook), models/qwen4_exp.py + qwen3_5.py (dense/MoE via num_experts, FP4 K/V round trip), QSA stack
(qwen_sparse_attn_backend, qsa/{metadata,graph_metadata,qsa_indexer,sparse_attn}, qsa_kv_pool, ring sizing),
FP4 KV cache `fp4_e4m3_block16` (kv_cache_dtype, choices, kv_cache_hook, kv_cache_configurator,
fp4_kv_cache_quant_method, new Triton modules fp4_compressed_kv.py + qsa_fp4_sparse_decode.py), dedicated
`qwen4` reasoning/tool-call parsers (new function_call/qwen4_detector.py), chat/responses/protocol changes,
template auto-detection, paged_experts (inert unless enabled), GDN packed-verify matching, SM120 launch config.
New CLI surface: `--kv-cache-dtype fp4_e4m3_block16` (also the `auto` default for Qwen4 on Blackwell, which
includes SM121), `--reasoning-parser qwen4`, `--tool-call-parser qwen4`, `--qsa-indexer-dtype fp8_e4m3`
(platform check admits SM90/SM100/SM12x; TileLang fp8 GEMM numerics on SM121 are unvalidated).

SM121 (GB10) vs SM120: `platform.is_blackwell` covers major 12, so the FP4 KV gates pass on SM121. The
in-place FP4 sparse decode (`_sm120_fp4_sparse_decode`) uses `utils.is_sm120()` = exactly (12, 0) and the
native-FP4 trtllm path needs `is_sm100_supported()`, so SM121 takes the gather + dequant-to-BF16 scratch
path, then `_resolve_flash_attn_varlen_func`: KDA kernel (p72 widens its topology) when
`can_use_kda_qwen38_qsa_sm121` holds (decode, bf16, D=256, bs<=128), else the default flash_attn varlen.

Skipped: test/ and docs/ files; the FlyDSL guard (`kv_scales is None and flydsl_decode ...`) because v1.0.0
has no FlyDSL sparse decode.

Hand-resolved (the PR hunk rejected on v1.0.0; resolved text is what the data module carries):
* fused_sigmoid_gating_recurrent.py: signature context drifted; v1.0.0 has no `round_beta_to_input_dtype`
  (main-only), so the kernel gets a minimal ROUND_BETA_TO_INPUT_DTYPE constexpr + `round_state_to_bf16` param.
* arg_groups/choices.py, arg_groups/fields/model.py, mem_cache/kv_cache_dtype.py: surrounding lines drifted.
* serving_chat.py: anchor is the `minimax_m3_vl` block, v1.0.0 has no `gigachat4` neighbour.
* hf_transformers/common.py: import context drifted. config.py x3: v1.0.0 parse() has no
  speculators/`config_dict` prologue, so `get_config_dict` is added at the head of parse() (as old p71 did).
* models/qwen4_exp.py: runtime_context/utils import blocks drifted (no `get_model` import yet).
* gdn_backend.py x2, gdn_triton.py x2: v1.0.0 has no `round_beta_to_input_dtype` plumbing or
  `TritonGDNKernel.__init__`; added `match_packed_verify` only, `precision` starts as `{}`.
* qwen_sparse_attn_backend.py x5: imports (`envs`, `fused_sigmoid_mul`), the two SM12x helper functions
  (anchor was the main-only FlyDSL resolver), the `_resolve_flash_attn_varlen_func` split into
  default + SM121 dispatcher (old body differs), `forward_decode` wrapper, `kv_scales` to the trtllm call.

Gate: SGLANG_MODEL contains "Qwen4" (every other model, incl. Qwen3.8-Flash-Next, is untouched) and
configs/qwen4_exp.py lacks `class Qwen4MoeConfig`. That marker is also written by this patch, so it is
written LAST and only when every other file is fully applied: if a sibling file drifts, the marker stays
absent and the next start retries (edits are idempotent per pair, `new` is the already-applied probe).
Per file all-or-nothing; across files a drift leaves Qwen4 partly patched (ANCHOR-DRIFT line, Qwen4 will
not load). Once the pinned image carries #55182 natively the marker is present and the patch is a no-op.

Interplay: p57 (hf_transformers/config.py, get_config tail) and p65/p66/p72 (kda_kernels) run on other
anchors; p72 must keep running after this patch. Delete when the image carries #55182 natively.
"""

import os

import _patchlib
from _patchlib import Patch, gate_model, target_contains, write_source

CONFIGS = "sglang/srt/configs/qwen4_exp.py"
GATE = gate_model("Qwen4") and not target_contains(CONFIGS, "class Qwen4MoeConfig")


def _file_done(target: str, edits: list[tuple[str, str]]) -> bool:
    try:
        with open(os.path.join(_patchlib.DIST_PACKAGES, target)) as fh:
            code = fh.read()
    except OSError:
        return False
    return all(new in code for _, new in edits)


def _apply_file(target: str, edits: list[tuple[str, str]]) -> bool:
    patch = Patch(name="Qwen4 day-0 (#55182)", target=target)

    @patch.run
    def _apply(p: Patch) -> None:
        for old, new in edits:
            p.replace_unique(old, new)

    return _file_done(target, edits)


def _apply_all() -> None:
    from _p71_hunks import EDITS, NEW_FILES

    ok = True
    for target, edits in EDITS.items():
        if target != CONFIGS:
            ok = _apply_file(target, edits) and ok
    for target, source in NEW_FILES.items():
        ok = write_source(os.path.join(_patchlib.DIST_PACKAGES, target), source, "Qwen4 day-0 module") and ok
    if ok:
        _apply_file(CONFIGS, EDITS[CONFIGS])
    else:
        print(
            "ANCHOR-DRIFT: p71: a sibling file drifted, configs/qwen4_exp.py left unpatched so the next start retries"
        )


if GATE:
    _apply_all()
else:
    print("[patch] p71_qwen4_day0_pr55182: gate not matched, skipping")
