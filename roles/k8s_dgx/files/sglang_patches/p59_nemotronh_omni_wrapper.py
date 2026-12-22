"""[dgxarley] NemotronH VL/Omni wrapper MoE routing — upstream PR #25024 (OPEN, not in
v0.5.13), rebased onto v0.5.13. Three small Python edits across 3 files.

Symptom (nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 on SM121/GB10):
  cutlass_moe.py cutlass_moe_fp4 -> AssertionError "mismatch in expected `n`"
  (nx2_w1 == intermediate_size_per_partition * 2) during flashinfer autotune.
Cause: the NemotronH MoE defaults hook only matched bare NemotronHForCausalLM, so
the VL/Omni wrapper archs (NemotronH_Nano_VL_V2 / _Nano_Omni_Reasoning_V3) bypassed
it. Their LLM sub-config nests under hf_config.llm_config (not top-level / text_config),
so the MoE-config resolution was skipped -> backend stayed AUTO -> fell through to the
sm_100-only cutlass_moe_fp4 with a mismatched intermediate size. Even an explicit
moe_runner_backend=flashinfer_cutlass in the profile doesn't fix it -- the hook also
does the llm_config field resolution this needs.
Fix (PR #25024): (1) server_args dispatch list includes the wrapper archs;
(2) NemotronH overrides read fields from hf_config.llm_config for wrappers;
(3) scheduler.init_moe_gemm_config resolves the LLM sub-config via hf_text_config.
Drop this block once PR #25024 lands in a release tag we use (the anchor-drift guards
make it a safe no-op if the targets are already changed, e.g. on a future baked image).

RE-ANCHORED 2026-07-16: sub-patch (1) originally targeted the standalone
arg_groups/nemotron_h_hook.py, which no longer exists on this image -- upstream
ABSORBED it into arg_groups/overrides.py::_nemotron_h_overrides (module docstring:
"absorbed from the retired arg_groups/nemotron_h_hook.py"). BUT that absorption did
NOT carry over the wrapper-arch fix: the @_register_for(...) decorator on
_nemotron_h_overrides still only lists the two bare NemotronH archs, so the VL/Omni
wrappers still dispatch to NO override function at all (verified: zero hits for
NemotronH_Nano_VL_V2 / _Nano_Omni_Reasoning_V3 anywhere in overrides.py/server_args.py/
scheduler.py on this image) -- same bug, new home. Sub-patch (1) below now targets
overrides.py: extends the decorator to the wrapper archs AND keeps the llm_config
field resolution for mlp_hidden_act. Sub-patches (2)/(3) are unchanged (still apply).

No model gate, no env gate: unconditional, same as the original heredoc (only the
per-file anchor-drift checks decide whether each sub-patch applies) -- with ONE
exception since 2026-08-28: sub-patch (3) is gated on the server_args.py dispatch
branch still existing, because the Nemotron-3.5 spec source patch (PR #36186,
applied by the 0.5.18 recipe) deletes it in favour of the override registry that
sub-patch (1) already extends. Gate false there = nothing to do, not drift.

Note on the shared MARKER and `Patch.replace`'s already-applied probe: the original
script checked `marker in s` ONCE, up front, over the whole sub-patch (3), before
touching any of the 3 anchors in that file. `_patchlib.Patch.replace` checks its
probe per-call instead, and MARKER text is only injected by the *second* of the 3
edits (the body-header rewrite) -- so only that call passes `marker=MARKER`
explicitly; the other two calls use the default probe (their own `new` text, which
is unique in the file), so a MARKER already present in the file from edit 2 does not
cause edits 1/3 to be misjudged as "already applied" before they've actually run.


RE-ANCHORED 2026-09-11 for v0.5.19: the one big arg_groups/overrides.py was split
into arg_groups/model_overrides/<model>.py declarations (the per-arch
@_register_for decorator dispatch went from 28 uses to 1), and overrides.py stays
as a re-export shim. _nemotron_h_overrides now lives in model_overrides/
nemotron_h.py, so sub-patch (1) targets that path FIRST and falls back to
overrides.py via alt_targets for <= v0.5.18 images (both files exist on v0.5.19,
only the new one carries the declaration). The decorator and the mlp_hidden_act
assert are textually unchanged; only the body header needed a second spelling
(model_config = model_config_of(server_args) instead of
server_args.get_model_config()).
"""

from _patchlib import Patch, target_contains

MARKER = "# [patch] _sgl_nemotronh_omni_wrapper_"

# --- 1) the _nemotron_h_overrides declaration (formerly nemotron_h_hook.py) ---
# v0.5.19 split the one big overrides.py into arg_groups/model_overrides/<model>.py
# and left overrides.py behind as a re-export shim, so the NEW path is tried FIRST:
# on v0.5.19 both files exist and only the new one carries the declaration, while
# on <= v0.5.18 the new path does not exist and alt_targets falls back.
patch_overrides = Patch(
    name="NemotronH VL/Omni wrapper: overrides dispatch + llm_config resolution",
    target="sglang/srt/arg_groups/model_overrides/nemotron_h.py",
    alt_targets=("sglang/srt/arg_groups/overrides.py",),
)

_OUR_WRAPPER_ARCHS = '    "NemotronH_Nano_VL_V2",\n    "NemotronH_Nano_Omni_Reasoning_V3",\n'

OLD_1A = '@_register_for("NemotronHForCausalLM", "NemotronHPuzzleForCausalLM")\n'
NEW_1A = (
    '@_register_for(\n    "NemotronHForCausalLM",\n    "NemotronHPuzzleForCausalLM",\n' + _OUR_WRAPPER_ARCHS + ")\n"
)

# >= v0.5.20: upstream registered ONE wrapper arch itself ("NemotronH_Omni_Reasoning_V3",
# note: no "_Nano"), reflowing the call onto several lines. Our two archs are
# different names and are still missing, so the edit stands; it just has to
# append to the list upstream now ships instead of building it from the one-line
# form. Both spellings must keep working (one ConfigMap, instances on different
# pinned images), hence replace_any.
OLD_1A_V0520 = (
    "@_register_for(\n"
    '    "NemotronHForCausalLM",\n'
    '    "NemotronHPuzzleForCausalLM",\n'
    '    "NemotronH_Omni_Reasoning_V3",\n'
    ")\n"
)
NEW_1A_V0520 = (
    "@_register_for(\n"
    '    "NemotronHForCausalLM",\n'
    '    "NemotronHPuzzleForCausalLM",\n'
    '    "NemotronH_Omni_Reasoning_V3",\n' + _OUR_WRAPPER_ARCHS + ")\n"
)


def _body_header_variant(accessor: str) -> tuple[str, str]:
    """(old, new) for one spelling of the override body's header."""
    old = (
        "    model_arch = hf_config.architectures[0]\n"
        f"    model_config = {accessor}\n"
        "    overrides: Dict[str, Any] = {}\n"
        "\n"
        "    is_modelopt = model_config.quantization in [\n"
    )
    new = (
        "    " + MARKER + " (PR #25024, re-anchored 2026-07-16 onto\n"
        "    # upstream-absorbed _nemotron_h_overrides; the decorator above\n"
        "    # was extended to also dispatch the VL/Omni wrapper archs, which upstream\n"
        "    # never registered here -> they fell through with NO overrides at all.\n"
        "    # NemotronH config fields live on inner llm_config for the wrappers, on\n"
        "    # hf_config for standalone.\n"
        "    model_arch = hf_config.architectures[0]\n"
        f"    model_config = {accessor}\n"
        '    nemotron_h_cfg = getattr(model_config.hf_config, "llm_config", model_config.hf_config)\n'
        "    overrides: Dict[str, Any] = {}\n"
        "\n"
        "    is_modelopt = model_config.quantization in [\n"
    )
    return old, new


BODY_HEADER_VARIANTS = [
    _body_header_variant("server_args.get_model_config()"),  # <= v0.5.18
    # >= v0.5.19: the declaration modules read the config through the helper.
    _body_header_variant("model_config_of(server_args)"),
]
OLD_1C = '        assert model_config.hf_config.mlp_hidden_act == "relu2"\n'
NEW_1C = '        assert nemotron_h_cfg.mlp_hidden_act == "relu2"\n'

# >= v0.5.20: upstream wrapped the assert in a ternary that resolves the inner
# config for ONE wrapper arch ("NemotronH_Omni_Reasoning_V3", no "_Nano"). Our two
# archs are not in it, and hf_text_config is not the same thing as llm_config for
# them anyway -- that mismatch is the whole reason this patch exists. So replace
# the ternary WITH the arch-agnostic nemotron_h_cfg the body-header edit already
# defines; `language_config` has no other reader in the file (checked 2026-09-22),
# so nothing is left dangling.
OLD_1C_V0520 = (
    "        language_config = (\n"
    "            model_config.hf_text_config\n"
    '            if model_arch == "NemotronH_Omni_Reasoning_V3"\n'
    "            else hf_config\n"
    "        )\n"
    '        assert language_config.mlp_hidden_act == "relu2"\n'
)


OLD_OMNI_ARCHS = '_OMNI_ARCHS = ("NemotronH_Nano_Omni_Reasoning_V3", "NemotronH_Omni_Reasoning_V3")\n'
NEW_OMNI_ARCHS = (
    "_OMNI_ARCHS = (\n"
    '    "NemotronH_Nano_VL_V2",\n'
    '    "NemotronH_Nano_Omni_Reasoning_V3",\n'
    '    "NemotronH_Omni_Reasoning_V3",\n'
    ")\n"
)


@patch_overrides.run
def apply_overrides(p: Patch) -> None:
    if "_OMNI_ARCHS" in p.code:
        # >= v1.0.1: both Omni archs and the hf_text_config resolution are native; only Nano VL V2 is missing.
        p.replace(
            OLD_OMNI_ARCHS, NEW_OMNI_ARCHS, marker='"NemotronH_Nano_VL_V2",', what="_OMNI_ARCHS includes Nano VL V2"
        )
        return
    p.replace_any(
        [
            (OLD_1A, NEW_1A),  # <= v0.5.19
            (OLD_1A_V0520, NEW_1A_V0520),  # >= v0.5.20
        ],
        marker='"NemotronH_Nano_Omni_Reasoning_V3",',
        what="decorator dispatch list (VL/Omni wrapper archs)",
    )
    p.replace_any(BODY_HEADER_VARIANTS, marker=MARKER, what="body-header llm_config resolution")
    p.replace_any(
        [
            (OLD_1C, NEW_1C),  # <= v0.5.19
            (OLD_1C_V0520, NEW_1C),  # >= v0.5.20
        ],
        marker='assert nemotron_h_cfg.mlp_hidden_act == "relu2"',
        what="mlp_hidden_act assert reads nemotron_h_cfg",
    )


# --- 2) managers/scheduler.py: init_moe_gemm_config via hf_text_config ---
# ABSORBED UPSTREAM in v0.5.20: init_moe_gemm_config now falls back to
# self.model_config.hf_text_config when hf_config has no text_config, which is
# exactly what this sub-patch injects. Gate on the OLD getattr() form rather than
# reporting ANCHOR-DRIFT, so on v0.5.20 this logs one honest "gate not matched"
# line and the drift report stays a work list. <= v0.5.19 images still need it.
_SCHEDULER = "sglang/srt/managers/scheduler.py"

patch_scheduler = Patch(
    name="NemotronH VL/Omni wrapper: scheduler.py hf_text_config resolution",
    target=_SCHEDULER,
    # The `or MARKER` arm keeps the gate idempotent: after a first pass the old
    # comment is gone (this patch replaced it), and without it a second run would
    # report "gate not matched" for an edit that IS applied.
    when=target_contains(
        _SCHEDULER,
        "# For the MM models, check the text_config for MoE settings",
    )
    or target_contains(_SCHEDULER, MARKER),
)

OLD_2 = (
    "        # For the MM models, check the text_config for MoE settings\n"
    "        config_to_check = getattr(\n"
    '            self.model_config.hf_config, "text_config", self.model_config.hf_config\n'
    "        )\n"
)
NEW_2 = (
    "        " + MARKER + " (PR #25024) — resolve the LLM sub-config via\n"
    "        # hf_text_config so NemotronH VL/Omni wrappers (nest under llm_config) are\n"
    "        # not skipped (else initialize_moe_config is skipped -> MoE backend AUTO).\n"
    "        config_to_check = self.model_config.hf_text_config\n"
)


@patch_scheduler.run
def apply_scheduler(p: Patch) -> None:
    p.replace(OLD_2, NEW_2, marker=MARKER, what="init_moe_gemm_config uses hf_text_config")


# --- 3) server_args.py: add wrapper archs to the NemotronH dispatch ---
_SERVER_ARGS = "sglang/srt/server_args.py"
# The dispatch branch this sub-patch widens. PR #36186 (the Nemotron-3.5 spec
# source patch this recipe applies, APPLY_NEMOTRON35_SPEC_PR36186) DELETES the
# whole branch and moves the NemotronH defaults into the override registry --
# which sub-patch (1) above already covers. So on such an image there is nothing
# left to widen here: gate on the branch instead of reporting ANCHOR-DRIFT, so
# the gate report stays a work list. Sub-patches (1)/(2) are unaffected.
_NEMOTRON_DISPATCH = '        elif model_arch in ["NemotronHForCausalLM", "NemotronHPuzzleForCausalLM"]:\n'

patch_server_args = Patch(
    name="NemotronH VL/Omni wrapper: server_args.py dispatch list",
    target=_SERVER_ARGS,
    when=target_contains(_SERVER_ARGS, _NEMOTRON_DISPATCH),
)

OLD_3 = _NEMOTRON_DISPATCH
NEW_3 = (
    "        " + MARKER.lstrip() + " (PR #25024): add VL/Omni wrapper archs\n"
    "        elif model_arch in ["
    '"NemotronHForCausalLM", "NemotronHPuzzleForCausalLM", '
    '"NemotronH_Nano_VL_V2", "NemotronH_Nano_Omni_Reasoning_V3"]:\n'
)


@patch_server_args.run
def apply_server_args(p: Patch) -> None:
    p.replace(OLD_3, NEW_3, marker=MARKER, what="NemotronH dispatch includes VL/Omni wrappers")
