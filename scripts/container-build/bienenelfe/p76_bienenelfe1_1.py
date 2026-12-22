"""[dgxarley] Bienenelfe 1.1 (Aleph Alpha) model support, baked into the image at build time (install_bienenelfe.py).

Architectures `Kolibri1_1ForCausalLM` / `Bienenelfe1_1ForCausalLM` (model_type `kolibri1_1` / `bienenelfe1_1`), target
checkpoints pdchristian/Bienenelfe-1.1-NVFP4 (ModelOpt NVFP4 W4A4, attention TP=1) and Aleph-Alpha/Bienenelfe-1.1
(block FP8, attention TP 1 or 2). SGLang v1.0.0 and v1.0.1 have no such model.

Adds three new files, sourced from the sibling data modules (`_p76_*.py`, not run on their own): srt/configs/bienenelfe1_1.py, srt/models/bienenelfe1_1_ops.py (torch-only routing, NVFP4 rounding,
indexer/selector), srt/models/bienenelfe1_1.py (the model). Edits two existing files: hf_transformers/common.py
(registers the config classes) and configs/model_config.py (`indexed_attention` counts as full attention, so the
hybrid sliding-window pool recognises the 40 sliding + 10 indexed layers).

Design: 40 sliding layers go through RadixAttention (SWA pool, window 512). The 10 indexed layers run a plain-torch
path (`_indexed_attend`, an `eager_on_graph` break) that reads and writes the full-pool KV of the 4 producer layers
directly. The pool holds the RAW (unrounded) post-norm keys and values; NVFP4 rounding is applied on every read, so
the block summaries (mean of raw keys) need no second store and stay correct under slot reuse. Decode needs
`--cuda-graph-backend-decode breakable` (with p78) or disabled: a full graph would capture the host-side selection. At
attention TP 1 the projections are replicated. At TP 2 q/k/v are column-parallel, o row-parallel (24 query / 2 KV heads
per rank, needs unquantized projections), and every rank projects the routing heads of KV head 0 with `RouteProjection`.

No gate: the code is inert for every other model (registry entries and the `indexed_attention` layer type only).
Idempotent. Delete when SGLang ships the model natively.
"""

import os

import _patchlib
from _patchlib import Patch, write_module, write_source

HERE = os.path.dirname(os.path.abspath(__file__))

COMMON = "sglang/srt/hf_transformers/common.py"
MODEL_CONFIG = "sglang/srt/configs/model_config.py"

NEW_FILES = (
    ("_p76_config.py", "sglang/srt/configs/bienenelfe1_1.py", "Bienenelfe config classes", write_module),
    ("_p76_ops.py", "sglang/srt/models/bienenelfe1_1_ops.py", "Bienenelfe torch ops", write_module),
    ("_p76_model.py", "sglang/srt/models/bienenelfe1_1.py", "Bienenelfe model", write_source),
)

REGISTER_OLD = """for name, cls in _CONFIG_REGISTRY.items():
    try:
        AutoConfig.register(name, cls)
"""
REGISTER_NEW = (
    """try:  # dgxarley p76
    from sglang.srt.configs.bienenelfe1_1 import BIENENELFE_CONFIG_CLASSES

    _CONFIG_REGISTRY.update({cls.model_type: cls for cls in BIENENELFE_CONFIG_CLASSES})
except ImportError:
    pass

"""
    + REGISTER_OLD
)

LAYER_TYPES_OLD = """    layer_types = list(layer_types[:num_layers])
    if set(layer_types) != {"sliding_attention", "full_attention"}:"""
LAYER_TYPES_NEW = """    layer_types = ["full_attention" if t == "indexed_attention" else t for t in layer_types[:num_layers]]  # dgxarley p76
    if set(layer_types) != {"sliding_attention", "full_attention"}:"""


def apply_edits() -> None:
    config_patch = Patch(name="Bienenelfe config registry", target=COMMON)

    @config_patch.run
    def _register(p: Patch) -> None:
        p.replace(REGISTER_OLD, REGISTER_NEW, marker="from sglang.srt.configs.bienenelfe1_1 import")

    layer_patch = Patch(name="indexed_attention as full attention", target=MODEL_CONFIG)

    @layer_patch.run
    def _layers(p: Patch) -> None:
        p.replace(LAYER_TYPES_OLD, LAYER_TYPES_NEW, marker='t == "indexed_attention"')


def write_files() -> bool:
    ok = True
    for source_name, target, what, writer in NEW_FILES:
        try:
            with open(os.path.join(HERE, source_name)) as fh:
                source = fh.read()
        except OSError as exc:
            print(f"ANCHOR-DRIFT: p76: {source_name} unreadable ({exc})")
            ok = False
            continue
        ok = writer(os.path.join(_patchlib.DIST_PACKAGES, target), source, what) and ok
    return ok


if write_files():
    apply_edits()
else:
    print("ANCHOR-DRIFT: p76: new files not written, registry and model_config left unpatched")
