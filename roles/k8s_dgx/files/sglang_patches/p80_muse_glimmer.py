"""[dgxarley] Muse Glimmer 1.5 on SGLang v1.0.1: backports of two upstream sglang PRs.

* #59492 (branch muse-glimmer-1.5): W4A16_NVFP4 embeddings, quantized DFlash2 draft, 1.5 vision position grid
  and video preprocessing. The FP4 KV cache hunks of the PR are left out.
* #60199 (open): TP > num_key_value_heads (2) on the quantized path; k_proj/v_proj are replicated and each rank
  keeps one KV head. TP <= 2 is unaffected.

All files are checked before the first write. Delete when the image carries both.
"""

import os

import _patchlib
from _patchlib import Patch, gate_model

NAME = "Muse Glimmer 1.5 (#59492, #60199)"


def _drifted(target: str, edits: list[tuple[str, str]]) -> str | None:
    try:
        with open(os.path.join(_patchlib.DIST_PACKAGES, target)) as fh:
            code = fh.read()
    except OSError as exc:
        return str(exc)
    for old, new in edits:
        if new not in code and code.count(old) != 1:
            return f"anchor {old.strip().splitlines()[0]!r} found {code.count(old)} times"
    return None


def _apply_file(target: str, edits: list[tuple[str, str]]) -> None:
    patch = Patch(name=NAME, target=target)

    @patch.run
    def _apply(p: Patch) -> None:
        for old, new in edits:
            p.replace_unique(old, new)


def _apply_all() -> None:
    from _p80_hunks import EDITS

    drift = {target: why for target, edits in EDITS.items() if (why := _drifted(target, edits))}
    for target, why in drift.items():
        print(f"ANCHOR-DRIFT: {os.path.basename(target)}: {NAME}: {why}")
    if drift:
        return
    for target, edits in EDITS.items():
        _apply_file(target, edits)


if gate_model("Muse-Glimmer"):
    _apply_all()
else:
    print("[patch] p80_muse_glimmer: gate not matched, skipping")
