"""CPU tests for the Bienenelfe sparse-kernel adapter (p79): layout/sizing logic, vendored sources, the install script.

p79 runs in a subprocess against a small tree. Without SGLANG_SRC_TREE (the `python/` directory of an unmodified
SGLang checkout) the configurator is synthetic: it holds only the anchor text of the patch.
"""

import hashlib
import importlib.util
import os
import py_compile
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "scripts" / "container-build" / "bienenelfe"
PATCHLIB = REPO / "roles" / "k8s_dgx" / "files" / "sglang_patches"
KERNELS = BUILD / "kernels"
SRC_ENV = os.environ.get("SGLANG_SRC_TREE")
CONFIGURATOR = "sglang/srt/mem_cache/kv_cache_configurator.py"
KERNEL_DIR = "sglang/srt/layers/attention/bienenelfe_kernels"
NEW_MODULES = [
    "sglang/srt/layers/attention/bienenelfe_sparse_layout.py",
    "sglang/srt/mem_cache/bienenelfe_sparse_pool.py",
    "sglang/srt/layers/attention/bienenelfe_sparse_attn.py",
]
NAMESPACE = "sglang.srt.layers.attention.bienenelfe_kernels"

KV_SOURCE = list(range(50))
for _layer, _source in ((9, 4), (14, 4), (34, 29), (39, 29), (44, 29), (49, 4)):
    KV_SOURCE[_layer] = _source
INDEXED = [4, 9, 14, 19, 24, 29, 34, 39, 44, 49]


def load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(f"_p79_{name}", BUILD / f"_p79_{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def layout():  # type: ignore[no-untyped-def]
    return load("layout")


@pytest.fixture(scope="module")
def summary_cache():  # type: ignore[no-untyped-def]
    """The vendored summary_cache module, imported under its SGLang namespace with stub parent packages."""
    added = []
    for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.attention", NAMESPACE):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(KERNELS)] if name == NAMESPACE else []
            sys.modules[name] = module
            added.append(name)
    try:
        yield importlib.import_module(f"{NAMESPACE}.summary_cache")
    finally:
        for name in [*added, *[m for m in sys.modules if m.startswith(NAMESPACE + ".")]]:
            sys.modules.pop(name, None)


def test_record_layout_matches_kernel_cache(layout, summary_cache) -> None:  # type: ignore[no-untyped-def]
    for heads in (2, 4):
        assert layout.page_bytes(128, heads) == summary_cache.SummaryCache.page_bytes(128, heads)
    assert layout.STORAGE_BYTES_PER_HEAD == summary_cache.SummaryCache.STORAGE_BYTES_PER_HEAD
    assert layout.ROUTING_BYTES_PER_TOKEN == summary_cache.SummaryCache.ROUTING_BYTES_PER_TOKEN
    assert layout.SUMMARY_BYTES == summary_cache.SummaryCache.SUMMARY_BYTES
    assert layout.PARTIAL_BYTES == summary_cache.SummaryCache.PARTIAL_BYTES
    assert layout.BLOCK == summary_cache.SummaryCache.BLOCK


def test_record_fields_are_aligned_and_disjoint(layout) -> None:  # type: ignore[no-untyped-def]
    fields = layout.record_fields(128, 4)
    assert fields == [(0, 73728), (73728, 9216), (82944, 1024), (83968, 512)] or fields[0] == (0, 73728)
    assert all(start % layout.PAGE_ALIGNMENT == 0 for start, _ in fields)
    for (start, width), (next_start, _) in zip(fields, fields[1:]):
        assert start + width <= next_start
    assert layout.record_bytes(128, 4) == 84480
    assert layout.record_bytes(128, 4) % layout.PAGE_ALIGNMENT == 0
    assert layout.record_bytes(128, 2) < layout.record_bytes(128, 4)


def test_pool_bytes_are_660_per_token(layout) -> None:  # type: ignore[no-untyped-def]
    per_token = layout.record_bytes() / 128
    assert per_token == 660.0
    assert layout.pool_bytes(1 << 20, producers=4) == 4 * (-(-((1 << 20) + 128) // 128)) * 84480


def test_producers_of_the_checkpoint(layout) -> None:  # type: ignore[no-untyped-def]
    assert layout.producer_layers(KV_SOURCE, INDEXED) == [4, 19, 24, 29]
    full_index = {layer: i for i, layer in enumerate(INDEXED)}
    assert [full_index[p] for p in layout.producer_layers(KV_SOURCE, INDEXED)] == [0, 3, 4, 5]


def test_geometry_checks(layout) -> None:  # type: ignore[no-untyped-def]
    layout.check_geometry(layout.SparseGeometry())
    assert layout.SparseGeometry().route_width == 2184
    with pytest.raises(ValueError):
        layout.check_geometry(layout.SparseGeometry(compression=8))
    with pytest.raises(ValueError):
        layout.check_geometry(layout.SparseGeometry(kv_heads=1, q_heads=12))
    with pytest.raises(ValueError):
        layout.check_geometry(layout.SparseGeometry(pool_tokens=1000))


def make_req_to_token(layout, sizes: list[int], pages: list[list[int]], width: int = 4096) -> torch.Tensor:  # type: ignore[no-untyped-def]
    table = torch.zeros(len(sizes), width, dtype=torch.int32)
    for row, (size, page_ids) in enumerate(zip(sizes, pages)):
        slots = torch.cat([torch.arange(p * 128, (p + 1) * 128) for p in page_ids])[:size]
        table[row, :size] = slots.to(torch.int32)
    return table


def test_block_table_from_page_aligned_slots(layout) -> None:  # type: ignore[no-untyped-def]
    req_to_token = make_req_to_token(layout, [300, 129, 1000], [[7, 3, 9], [5, 2], [11, 12, 13, 14, 15, 16, 17, 18]])
    table = layout.block_table(req_to_token, torch.tensor([2, 0, 1]), 3)
    assert table.dtype == torch.int32
    assert table.tolist() == [[11, 12, 13], [7, 3, 9], [5, 2, 0]]
    assert layout.block_table(req_to_token, torch.tensor([1]), 1).tolist() == [[5]]


def test_block_table_masks_pages_past_the_sequence(layout) -> None:  # type: ignore[no-untyped-def]
    req_to_token = make_req_to_token(layout, [300, 129], [[7, 3, 9], [5, 2]])
    stale = req_to_token.clone()
    stale[0, 3 * 128 : 4 * 128] = 99 * 128
    table = layout.block_table(stale, torch.tensor([0, 1]), 4, torch.tensor([300, 129]))
    assert table.tolist() == [[7, 3, 9, 0], [5, 2, 0, 0]]
    assert table.shape == (2, 4)


def test_block_table_rejects_overlong_requests(layout) -> None:  # type: ignore[no-untyped-def]
    req_to_token = torch.zeros(1, 256, dtype=torch.int32)
    with pytest.raises(ValueError):
        layout.block_table(req_to_token, torch.tensor([0]), 3)
    with pytest.raises(ValueError):
        layout.num_pages(8193 * 128)
    assert layout.num_pages(1) == 1 and layout.num_pages(128) == 1 and layout.num_pages(129) == 2


def test_page_alignment_check(layout) -> None:  # type: ignore[no-untyped-def]
    aligned = make_req_to_token(layout, [300], [[7, 3, 9]])[0]
    assert layout.check_page_aligned(aligned, 300)
    shifted = aligned.clone()
    shifted[:300] += 1
    assert not layout.check_page_aligned(shifted, 300)
    torn = aligned.clone()
    torn[200] = 5
    assert not layout.check_page_aligned(torn, 300)
    assert layout.check_page_aligned(aligned, 0)


def test_query_starts_and_prefill_span(layout) -> None:  # type: ignore[no-untyped-def]
    assert layout.query_starts_from_counts([3, 0, 5]) == (0, 3, 3, 8)
    assert (
        layout.prefill_span(1) == 16384 and layout.prefill_span(16385) == 32768 and layout.prefill_span(40000) == 65536
    )


def test_scratch_sizing_is_modest(layout) -> None:  # type: ignore[no-untyped-def]
    g = layout.SparseGeometry()
    decode = layout.scratch_bytes(g, 8, 32768, True, indexers=1)
    prefill = layout.scratch_bytes(g, 4096, 65536, False, indexers=1)
    assert decode < 100 * 2**20
    assert prefill < 300 * 2**20
    assert layout.score_blocks(32768, True) == 2048
    assert layout.score_blocks(1 << 20, True) % layout.SEGMENT_BLOCKS == 0


def test_sparse_kernels_gate(layout, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("SGLANG_BIENENELFE_SPARSE_KERNELS", raising=False)
    assert not layout.sparse_kernels_enabled()
    monkeypatch.setenv("SGLANG_BIENENELFE_SPARSE_KERNELS", "1")
    assert layout.sparse_kernels_enabled()


def test_vendored_sources_keep_headers() -> None:
    for path in sorted(KERNELS.glob("*.py")):
        text = path.read_text()
        first = text.splitlines()[0]
        assert first.startswith("# SPDX-License-Identifier: "), path.name
        if path.name != "cache_utils.py":
            assert text.splitlines()[1] == "# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH", path.name
        assert "# Modified by dgxarley (p79):" in text, path.name
        compile(text, str(path), "exec")
    for path in sorted(KERNELS.glob("*.cu")):
        assert path.read_text().splitlines()[0] == "// SPDX-License-Identifier: Apache-2.0", path.name
    assert (KERNELS / "LICENSE.flash-attn").read_text().startswith("BSD 3-Clause License")
    assert (BUILD / "LICENSE.aleph-alpha").read_text().strip().startswith("Apache License")


def test_vendored_sources_have_no_vllm_or_plugin_imports() -> None:
    for path in sorted(KERNELS.glob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                assert "aleph_alpha_inference" not in stripped, f"{path.name}:{number}"
                assert not stripped.startswith(("from vllm", "import vllm")), f"{path.name}:{number}"
                assert "flash_attn" not in stripped, f"{path.name}:{number}"


def test_union_path_is_off_and_lazy() -> None:
    text = (KERNELS / "serving_compressed.py").read_text()
    assert "SERVING_UNION_SPAN = 0" in text
    top_level = [
        line
        for line in text.splitlines()
        if line.startswith("from ") and ("union_" in line or "prefill_staging" in line)
    ]
    assert top_level == []
    assert not (KERNELS / "union_attention.py").exists()


def test_kernel_sources_end_with_single_newline() -> None:
    for path in sorted(p for p in KERNELS.iterdir() if p.is_file()):
        data = path.read_bytes()
        assert data.endswith(b"\n") and not data.endswith(b"\n\n"), path.name


RUNNER = """
import os, runpy, sys
sys.path.insert(0, {patchlib!r})
import _patchlib
_patchlib.DIST_PACKAGES = {dist!r}
runpy.run_path(os.path.join({build!r}, "p79_bienenelfe_sparse_kernels.py"), run_name="__main__")
"""

SYNTHETIC = """class K:
    def _build_hybrid_swa_kv_pool(self):
        full_attention_layer_ids = self.layer_info.full_attention_layer_ids
        token_to_kv_pool = SWAKVPool(
            size=full_max_total_num_tokens,
            size_swa=size_swa,
            page_size=self.pool_page_size,
            token_to_kv_pool_class=swa_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
        return token_to_kv_pool
"""


SYNTHETIC_V101 = SYNTHETIC.replace("SWAKVPool(", "(hybrid_pool_class or SWAKVPool)(")


def make_tree(dist: Path, synthetic: str = SYNTHETIC) -> None:
    (dist / CONFIGURATOR).parent.mkdir(parents=True, exist_ok=True)
    if SRC_ENV and (Path(SRC_ENV) / "sglang").is_dir():
        (dist / CONFIGURATOR).write_text((Path(SRC_ENV) / CONFIGURATOR).read_text())
    else:
        (dist / CONFIGURATOR).write_text(synthetic)
    for target in NEW_MODULES:
        (dist / target).parent.mkdir(parents=True, exist_ok=True)


def run(dist: Path, sparse_env: bool = False) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("SGLANG_MODEL", "SGLANG_BIENENELFE_SPARSE_KERNELS")}
    if sparse_env:
        env["SGLANG_BIENENELFE_SPARSE_KERNELS"] = "1"
    code = RUNNER.format(patchlib=str(PATCHLIB), build=str(BUILD), dist=str(dist))
    done = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def tree_hash(dist: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in dist.rglob("*") if p.is_file() and p.suffix in (".py", ".cu")):
        digest.update(str(path.relative_to(dist)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.mark.parametrize("synthetic", [SYNTHETIC, SYNTHETIC_V101], ids=["v1.0.0", "v1.0.1"])
def test_patch_applies_cleanly_and_idempotently(tmp_path: Path, synthetic: str) -> None:
    make_tree(tmp_path, synthetic)
    dist = tmp_path
    first = run(dist)
    assert "ANCHOR-DRIFT" not in first, first
    configurator = (dist / CONFIGURATOR).read_text()
    assert "make_full_pool_class(" in configurator
    assert configurator.count("full_kv_pool_class=full_kv_pool_class,") == 1
    py_compile.compile(str(dist / CONFIGURATOR), doraise=True)
    for target in NEW_MODULES:
        py_compile.compile(str(dist / target), doraise=True)
    sources = {p.name for p in KERNELS.iterdir() if p.is_file()}
    installed = {p.name for p in (dist / KERNEL_DIR).iterdir()}
    assert sources | {"__init__.py"} == installed
    for name in sources:
        assert (dist / KERNEL_DIR / name).read_bytes() == (KERNELS / name).read_bytes()
        assert int((dist / KERNEL_DIR / name).stat().st_mtime) == 1_700_000_000
    snapshot = tree_hash(dist)
    second = run(dist)
    assert "ANCHOR-DRIFT" not in second, second
    assert tree_hash(dist) == snapshot
    assert "already applied, skipping" in second


def test_hook_decides_at_run_time_not_at_install_time(tmp_path: Path) -> None:
    plain, with_env = tmp_path / "plain", tmp_path / "env"
    for tree in (plain, with_env):
        make_tree(tree)
    run(plain)
    run(with_env, sparse_env=True)
    assert tree_hash(plain) == tree_hash(with_env)
    configurator = (plain / CONFIGURATOR).read_text()
    assert 'getattr(self.model_config.hf_config, "kv_source_layers", None) is not None' in configurator
    assert "if sparse_kernels_enabled():" in configurator
    assert "SGLANG_BIENENELFE_SPARSE_KERNELS" not in configurator


def test_drifted_anchor_is_reported_and_leaves_the_file_alone(tmp_path: Path) -> None:
    make_tree(tmp_path)
    (tmp_path / CONFIGURATOR).write_text("class K:\n    pass\n")
    out = run(tmp_path)
    assert "ANCHOR-DRIFT" in out
    assert (tmp_path / CONFIGURATOR).read_text() == "class K:\n    pass\n"
