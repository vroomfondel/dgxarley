"""[dgxarley] Mistral 5 (NemoChonk) support on SGLang 1.0.1: backport of upstream PR #59290
(head fefdb1a4ff90, open) plus edits for SM12x. DRAFT, not GPU-tested.

SM12x edits: MXFP4 routed experts on the Marlin MoE runner with the clamped squared ReLU, BF16 trunk
instead of MXFP8, GDP linear attention on the Triton FLA kernels (FlashInfer's GDP has no sm121 kernel).

Needs the original checkpoint (mistralai/NemoChonk-Nano-95B-A7B-Preview), not an NVFP4 repack.
Delete when the image carries #59290 or a successor natively.
"""

import os

import _patchlib
from _patchlib import Patch, gate_model, write_source

NAME = "Mistral 5 (#59290)"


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
    from _p81_hunks import EDITS, NEW_FILES

    drift = {target: why for target, edits in EDITS.items() if (why := _drifted(target, edits))}
    for target, why in drift.items():
        print(f"ANCHOR-DRIFT: {os.path.basename(target)}: {NAME}: {why}")
    if drift:
        return
    ok = True
    for target, source in NEW_FILES.items():
        ok = write_source(os.path.join(_patchlib.DIST_PACKAGES, target), source, NAME) and ok
    if ok:
        for target, edits in EDITS.items():
            _apply_file(target, edits)


if gate_model("NemoChonk"):
    _apply_all()
else:
    print("[patch] p81_mistral5_pr59290: gate not matched, skipping")
