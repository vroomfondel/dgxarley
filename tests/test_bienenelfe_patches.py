"""Tests for the build-time install of the Bienenelfe port (scripts/container-build/bienenelfe/install_bienenelfe.py).

The installer runs in a subprocess against a small tree. Without SGLANG_SRC_TREE (the `python/` directory of an
unmodified SGLang checkout) the tree is synthetic: each target holds only the anchor text of its patch, once with
the v1.0.0 and once with the v1.0.1 spelling of the two anchors that differ.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "scripts" / "container-build" / "bienenelfe"
PATCHLIB = REPO / "roles" / "k8s_dgx" / "files" / "sglang_patches"
INSTALL = BUILD / "install_bienenelfe.py"
SRC_ENV = os.environ.get("SGLANG_SRC_TREE")

TARGETS = [
    "sglang/srt/hf_transformers/common.py",
    "sglang/srt/configs/model_config.py",
    "sglang/srt/parser/reasoning_parser.py",
    "sglang/srt/entrypoints/openai/serving_chat.py",
    "sglang/srt/entrypoints/openai/serving_responses.py",
    "sglang/srt/parser/reasoning_parser_names.py",
    "sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py",
    "sglang/srt/mem_cache/kv_cache_configurator.py",
]
NEW_FILES = [
    "sglang/srt/configs/bienenelfe1_1.py",
    "sglang/srt/models/bienenelfe1_1_ops.py",
    "sglang/srt/models/bienenelfe1_1.py",
    "sglang/srt/layers/attention/bienenelfe_sparse_layout.py",
    "sglang/srt/layers/attention/bienenelfe_sparse_attn.py",
    "sglang/srt/mem_cache/bienenelfe_sparse_pool.py",
]
KERNEL_DIR = "sglang/srt/layers/attention/bienenelfe_kernels"
CONSTANTS = """
import json, os, runpy, sys, tempfile
sys.path.insert(0, {patchlib!r})
import _patchlib
_patchlib.DIST_PACKAGES = tempfile.mkdtemp()
out = {{}}
for name in ("p76_bienenelfe1_1", "p77_bienenelfe_reasoning", "p78_bcg_decode_dataclass_output", "p79_bienenelfe_sparse_kernels"):
    ns = runpy.run_path(os.path.join({build!r}, name + ".py"), run_name="constants")
    out.update({{k: v for k, v in ns.items() if k.isupper() and isinstance(v, str)}})
print(json.dumps(out))
"""


def _constants() -> dict[str, str]:
    code = CONSTANTS.format(patchlib=str(PATCHLIB), build=str(BUILD))
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    constants: dict[str, str] = json.loads(done.stdout.splitlines()[-1])
    return constants


def make_tree(dist: Path, v101: bool = False) -> None:
    for target in NEW_FILES:
        (dist / target).parent.mkdir(parents=True, exist_ok=True)
    if SRC_ENV and (Path(SRC_ENV) / "sglang").is_dir():
        for target in TARGETS:
            (dist / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(SRC_ENV) / target, dist / target)
        return
    c = _constants()
    suffix = "_V101" if v101 else ""
    files = {
        TARGETS[0]: "_CONFIG_REGISTRY = {}\n" + c["REGISTER_OLD"] + "    except ValueError:\n        pass\n",
        TARGETS[1]: "def f(layer_types, num_layers):\n" + c["LAYER_TYPES_OLD"] + "\n        return None\n",
        TARGETS[2]: "class Qwen3Detector:\n    pass\n\n\n"
        + c["DETECTOR_ANCHOR"]
        + "    DetectorMap = {\n"
        + c["MAP_OLD"]
        + "    }\n",
        TARGETS[3]: "class S:\n    def f(self, request):\n" + c["CHAT_OLD"] + " tokens\n            return False\n",
        TARGETS[4]: "class R:\n    def f(self, request):\n" + c["RESPONSES_OLD"] + "\n        return False\n",
        TARGETS[5]: "REASONING_PARSER_NAMES = [\n" + c["NAMES_OLD"] + "]\n",
        TARGETS[6]: "import torch\n\n\n"
        + c["HELPER_ANCHOR"]
        + "object):\n    def a(self):\n        if output:\n"
        + c["ALLOC_OLD"]
        + "\n\n    def s(self):\n        if output:\n"
        + c["SLICE_OLD" + suffix]
        + "\n\n    def c(self):\n"
        + c["COPY_OLD"]
        + '\n            "x")\n',
        TARGETS[7]: "class K:\n    def _build_hybrid_swa_kv_pool(self):\n"
        "        full_attention_layer_ids = self.layer_info.full_attention_layer_ids\n"
        + c["POOL_OLD" + suffix]
        + "            page_size=self.pool_page_size,\n"
        + c["ARGS_OLD"]
        + "        return token_to_kv_pool\n",
    }
    for target, text in files.items():
        (dist / target).parent.mkdir(parents=True, exist_ok=True)
        (dist / target).write_text(text)


def install(dist: Path, sparse_env: bool = False, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("SGLANG_MODEL", "SGLANG_BIENENELFE_SPARSE_KERNELS")}
    if sparse_env:
        env["SGLANG_BIENENELFE_SPARSE_KERNELS"] = "1"
        env["SGLANG_MODEL"] = "pdchristian/Bienenelfe-1.1-NVFP4"
    done = subprocess.run(
        [sys.executable, "-I", str(INSTALL), "--dist-packages", str(dist), "--patchlib-dir", str(PATCHLIB)],
        env=env,
        capture_output=True,
        text=True,
    )
    if check:
        assert done.returncode == 0, done.stdout + done.stderr
    return done


def tree_hash(dist: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in dist.rglob("*") if p.is_file() and p.suffix in (".py", ".cu", "")):
        digest.update(str(path.relative_to(dist)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(params=[False, True], ids=["v1.0.0", "v1.0.1"])
def dist(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    make_tree(tmp_path, v101=request.param)
    return tmp_path


def test_install_is_clean_and_idempotent(dist: Path) -> None:
    first = install(dist)
    assert "ANCHOR-DRIFT" not in first.stdout
    assert "Bienenelfe port installed" in first.stdout
    for target in NEW_FILES:
        assert (dist / target).stat().st_size > 0
    snapshot = tree_hash(dist)
    second = install(dist)
    assert "ANCHOR-DRIFT" not in second.stdout
    assert tree_hash(dist) == snapshot
    assert second.stdout.count("already applied, skipping") >= 8


def test_edits_land_where_expected(dist: Path) -> None:
    install(dist)
    assert "BIENENELFE_CONFIG_CLASSES" in (dist / TARGETS[0]).read_text()
    assert '"indexed_attention"' in (dist / TARGETS[1]).read_text()
    parser = (dist / TARGETS[2]).read_text()
    assert "class BienenelfeDetector(Qwen3Detector)" in parser
    assert '"bienenelfe": BienenelfeDetector' in parser
    assert 'self.reasoning_parser == "bienenelfe"' in (dist / TARGETS[3]).read_text()
    assert 'self.reasoning_parser == "bienenelfe"' in (dist / TARGETS[4]).read_text()
    assert '"bienenelfe",' in (dist / TARGETS[5]).read_text()
    assert "_bcg_map_dataclass(output" in (dist / TARGETS[6]).read_text()
    assert "make_full_pool_class(" in (dist / TARGETS[7]).read_text()
    model = (dist / NEW_FILES[2]).read_text()
    assert "EntryClass = [Bienenelfe1_1ForCausalLM, Kolibri1_1ForCausalLM]" in model
    assert "SPDX-License-Identifier: Apache-2.0" in model


def test_kernels_and_licenses_are_installed(dist: Path) -> None:
    install(dist)
    sources = {p.name for p in (BUILD / "kernels").iterdir() if p.is_file()}
    for name in sources:
        assert (dist / KERNEL_DIR / name).read_bytes() == (BUILD / "kernels" / name).read_bytes()
    assert (dist / KERNEL_DIR / "LICENSE.flash-attn").is_file()
    license_text = (BUILD / "LICENSE.aleph-alpha").read_bytes()
    for directory in {str(Path(t).parent) for t in NEW_FILES} | {KERNEL_DIR}:
        assert (dist / directory / "LICENSE.aleph-alpha").read_bytes() == license_text, directory


def test_build_time_env_does_not_change_the_result(tmp_path: Path) -> None:
    plain, with_env = tmp_path / "plain", tmp_path / "env"
    for tree in (plain, with_env):
        make_tree(tree)
    install(plain)
    install(with_env, sparse_env=True)
    assert tree_hash(plain) == tree_hash(with_env)


@pytest.mark.parametrize("victim", [1, 2, 3, 6, 7])
def test_anchor_drift_is_fatal(dist: Path, victim: int) -> None:
    (dist / TARGETS[victim]).write_text("def f():\n    return 1\n")
    done = install(dist, check=False)
    assert done.returncode != 0
    assert "BIENENELFE-INSTALL-FAILED" in done.stderr
    assert "ANCHOR-DRIFT" in done.stderr


def test_missing_target_is_fatal(dist: Path) -> None:
    (dist / TARGETS[4]).unlink()
    done = install(dist, check=False)
    assert done.returncode != 0
    assert "BIENENELFE-INSTALL-FAILED" in done.stderr


def test_missing_sglang_is_fatal(tmp_path: Path) -> None:
    done = install(tmp_path, check=False)
    assert done.returncode != 0
    assert "no sglang package" in done.stderr


def test_source_headers_and_license_present() -> None:
    assert "Apache License" in (BUILD / "LICENSE.aleph-alpha").read_text()
    for name in ("_p76_ops.py", "_p76_model.py", "_p76_config.py"):
        head = (BUILD / name).read_text().splitlines()[:12]
        assert any("SPDX-License-Identifier: Apache-2.0" in line for line in head), name
        assert any("Aleph Alpha GmbH" in line for line in head), name
        assert any(line.startswith("# Modified") for line in head), name


def test_port_is_not_part_of_the_runtime_patch_set() -> None:
    names = {p.name for p in PATCHLIB.iterdir()}
    assert not any(n.startswith(("p76", "p77", "p78", "p79", "_p76", "_p79")) for n in names)
    assert "LICENSE.aleph-alpha" not in names
    assert not (REPO / "roles" / "k8s_dgx" / "files" / "bienenelfe_kernels").exists()
    tasks = (REPO / "roles" / "k8s_dgx" / "tasks" / "sglang_instance.yml").read_text()
    assert "bienenelfe-kernels" not in tasks and "bienenelfe_kernels" not in tasks


def test_build_wiring() -> None:
    recipes = REPO / "scripts" / "patches"
    assert "\nAPPLY_BIENENELFE_PORT=1\n" in (recipes / "sglang-1.0.1-sm121.recipe").read_text()
    assert "APPLY_BIENENELFE_PORT" not in (recipes / "sglang-1.0.0-sm121.recipe").read_text()
    dockerfile = (REPO / "scripts" / "container-build" / "Dockerfile.sglang-nightly").read_text()
    assert "ARG APPLY_BIENENELFE_PORT=0" in dockerfile
    assert "install_bienenelfe.py --import-smoke" in dockerfile
    assert "APPLY_BIENENELFE_PORT=${GATE_BIENENELFE}" in (REPO / "scripts" / "build_sm121_image.sh").read_text()
