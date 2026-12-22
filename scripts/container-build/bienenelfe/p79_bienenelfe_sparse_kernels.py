"""[dgxarley] Fast sparse-attention backend for Bienenelfe 1.1: Aleph Alpha's NVFP4 CuTe/CUDA kernels in SGLang.

Baked in at build time (install_bienenelfe.py); at run time inert unless SGLANG_BIENENELFE_SPARSE_KERNELS=1 AND the model
config has `kv_source_layers`, both checked when the KV pool is built. Installs (without touching the torch path of p76):
  * srt/layers/attention/bienenelfe_kernels/ : the vLLM-independent kernel modules of aleph-alpha-inference 4.0.0 (Apache-2.0)
    plus flash-attention's cache_utils (BSD-3-Clause), copied from ./kernels next to this file;
  * srt/layers/attention/bienenelfe_sparse_layout.py (record layout, block-table/sizing logic), bienenelfe_sparse_attn.py
    (scratch arena, runtime cache, forward-batch binding `kernel_indexed_attend`);
  * srt/mem_cache/bienenelfe_sparse_pool.py (128-token page-record KV pool for the producer layers of the full sub-pool).
Edit: mem_cache/kv_cache_configurator.py `_build_hybrid_swa_kv_pool` passes the pool as SWAKVPool's `full_kv_pool_class`
(v1.0.1: as `hybrid_pool_class`'s).

Requires --page-size 128 (a token slot is page * 128 + offset, the slot the kernels append at), kv-cache-dtype bfloat16 for the
sliding layers, 4 or 2 KV heads per rank (attention TP 1 or 2). The model switches over by calling `kernel_indexed_attend`
from `_indexed_attend`.
Union-tile prefill (FA4) is not shipped: FA4's SM120 forward has no paged-KV/block-sparsity support, prefill uses the direct kernel.

Idempotent. Delete when SGLang ships the model with its own backend.
"""

import os
import shutil

import _patchlib
from _patchlib import Patch, write_module, write_source

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIGURATOR = "sglang/srt/mem_cache/kv_cache_configurator.py"
KERNEL_DIR = "sglang/srt/layers/attention/bienenelfe_kernels"
SOURCE_MTIME = 1_700_000_000  # fixed so ninja never sees newer sources than a cached extension build

NEW_MODULES = (
    (
        "_p79_layout.py",
        "sglang/srt/layers/attention/bienenelfe_sparse_layout.py",
        "Bienenelfe sparse layout",
        write_module,
    ),
    ("_p79_pool.py", "sglang/srt/mem_cache/bienenelfe_sparse_pool.py", "Bienenelfe sparse KV pool", write_source),
    (
        "_p79_attn.py",
        "sglang/srt/layers/attention/bienenelfe_sparse_attn.py",
        "Bienenelfe sparse adapter",
        write_source,
    ),
)

POOL_OLD = """        token_to_kv_pool = SWAKVPool(
            size=full_max_total_num_tokens,
            size_swa=size_swa,
"""
POOL_NEW = (
    """        full_kv_pool_class = None
        if getattr(self.model_config.hf_config, "kv_source_layers", None) is not None:  # dgxarley p79
            from sglang.srt.layers.attention.bienenelfe_sparse_layout import sparse_kernels_enabled

            if sparse_kernels_enabled():
                from sglang.srt.mem_cache.bienenelfe_sparse_pool import make_full_pool_class

                full_kv_pool_class = make_full_pool_class(
                    self.model_config.hf_config,
                    full_attention_layer_ids,
                    max_decode_rows=get_schedule().max_running_requests,
                    max_prefill_rows=get_schedule().chunked_prefill_size,
                    context_limit=self.model_config.context_len,
                )
"""
    + POOL_OLD
)
POOL_OLD_V101 = POOL_OLD.replace("SWAKVPool(", "(hybrid_pool_class or SWAKVPool)(")
POOL_NEW_V101 = POOL_NEW.replace(POOL_OLD, POOL_OLD_V101)
ARGS_OLD = """            token_to_kv_pool_class=swa_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
"""
ARGS_NEW = """            token_to_kv_pool_class=swa_pool_class,
            full_kv_pool_class=full_kv_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
"""


def copy_kernels() -> bool:
    source = os.path.join(HERE, "kernels")
    try:
        names = sorted(
            n for n in os.listdir(source) if not n.startswith(".") and os.path.isfile(os.path.join(source, n))
        )
    except OSError as exc:
        print(f"ANCHOR-DRIFT: p79: kernel sources unreadable in {source} ({exc})")
        return False
    if not any(name.endswith(".py") for name in names):
        print(f"ANCHOR-DRIFT: p79: no kernel sources in {source}")
        return False
    target = os.path.join(_patchlib.DIST_PACKAGES, KERNEL_DIR)
    try:
        os.makedirs(target, exist_ok=True)
        for name in names:
            path = os.path.join(target, name)
            shutil.copyfile(os.path.join(source, name), path)
            os.utime(path, (SOURCE_MTIME, SOURCE_MTIME))
        init = os.path.join(target, "__init__.py")
        with open(init, "w") as fh:
            fh.write("# dgxarley p79: vendored Aleph Alpha Bienenelfe kernels, see LICENSE.aleph-alpha\n")
        os.utime(init, (SOURCE_MTIME, SOURCE_MTIME))
    except OSError as exc:
        print(f"ANCHOR-DRIFT: p79: kernels could not be written ({exc})")
        return False
    print(f"Wrote {KERNEL_DIR}: {len(names) + 1} files")
    return True


def write_modules() -> bool:
    ok = True
    for source_name, target, what, writer in NEW_MODULES:
        try:
            with open(os.path.join(HERE, source_name)) as fh:
                source = fh.read()
        except OSError as exc:
            print(f"ANCHOR-DRIFT: p79: {source_name} unreadable ({exc})")
            ok = False
            continue
        ok = writer(os.path.join(_patchlib.DIST_PACKAGES, target), source, what) and ok
    return ok


def apply_edits() -> None:
    pool_patch = Patch(name="Bienenelfe sparse KV pool hook", target=CONFIGURATOR)

    @pool_patch.run
    def _hook(p: Patch) -> None:
        p.replace_any(
            [(POOL_OLD, POOL_NEW), (POOL_OLD_V101, POOL_NEW_V101)],
            marker="make_full_pool_class(",
            what="SWAKVPool hook",
        )
        p.replace(ARGS_OLD, ARGS_NEW, marker="full_kv_pool_class=full_kv_pool_class,")


if copy_kernels() and write_modules():
    apply_edits()
else:
    print("ANCHOR-DRIFT: p79: kernels or adapter not written, KV pool hook left unpatched")
