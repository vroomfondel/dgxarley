"""Build-time installer of the Bienenelfe 1.1 port into the installed `sglang` package (Dockerfile step APPLY_BIENENELFE_PORT).

Runs the four patch scripts next to this file in filename order against DIST_PACKAGES, then proves the result: any
ANCHOR-DRIFT or skipped patch is fatal (unlike at pod start), every new file must exist and compile, the vendored kernels
must be byte-identical to their sources, and the licence text must sit next to the derived files. Idempotent.

    python3 install_bienenelfe.py [--dist-packages DIR] [--patchlib-dir DIR] [--import-smoke]

`_patchlib.py` is not stored here: the build script stages it from roles/k8s_dgx/files/sglang_patches/ (single source).
"""

import argparse
import ast
import contextlib
import filecmp
import io
import os
import runpy
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIST = "/usr/local/lib/python3.12/dist-packages"
SCRIPTS = (
    "p76_bienenelfe1_1.py",
    "p77_bienenelfe_reasoning.py",
    "p78_bcg_decode_dataclass_output.py",
    "p79_bienenelfe_sparse_kernels.py",
)
NEW_FILES = (
    "sglang/srt/configs/bienenelfe1_1.py",
    "sglang/srt/models/bienenelfe1_1_ops.py",
    "sglang/srt/models/bienenelfe1_1.py",
    "sglang/srt/layers/attention/bienenelfe_sparse_layout.py",
    "sglang/srt/layers/attention/bienenelfe_sparse_attn.py",
    "sglang/srt/mem_cache/bienenelfe_sparse_pool.py",
)
EDITED_FILES = (
    "sglang/srt/hf_transformers/common.py",
    "sglang/srt/configs/model_config.py",
    "sglang/srt/parser/reasoning_parser.py",
    "sglang/srt/parser/reasoning_parser_names.py",
    "sglang/srt/entrypoints/openai/serving_chat.py",
    "sglang/srt/entrypoints/openai/serving_responses.py",
    "sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py",
    "sglang/srt/mem_cache/kv_cache_configurator.py",
)
KERNEL_DIR = "sglang/srt/layers/attention/bienenelfe_kernels"
LICENSE = "LICENSE.aleph-alpha"
SMOKE = (
    "import sglang.srt.configs.bienenelfe1_1 as c; assert c.BIENENELFE_CONFIG_CLASSES;"
    "from sglang.srt.parser.reasoning_parser import BienenelfeDetector, ReasoningParser;"
    "assert 'bienenelfe' in ReasoningParser.DetectorMap;"
    "from sglang.srt.parser.reasoning_parser_names import REASONING_PARSER_NAMES as n; assert 'bienenelfe' in n;"
    "import sglang.srt.layers.attention.bienenelfe_sparse_layout as l; assert not l.sparse_kernels_enabled();"
    "print('import smoke ok')"
)


def fail(message: str) -> None:
    print(f"BIENENELFE-INSTALL-FAILED: {message}", file=sys.stderr)
    sys.exit(1)


def run_script(name: str) -> str:
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            runpy.run_path(os.path.join(HERE, name), run_name="__main__")
    except BaseException as exc:  # noqa: BLE001 - a build step must not continue after any failure
        print(buffer.getvalue(), end="")
        fail(f"{name} raised {type(exc).__name__}: {exc}")
    output = buffer.getvalue()
    print(output, end="")
    for line in output.splitlines():
        if "ANCHOR-DRIFT" in line or "gate not matched" in line:
            fail(f"{name}: {line.strip()}")
    return output


def install_licenses(dist: str) -> None:
    source = os.path.join(HERE, LICENSE)
    dirs = {os.path.dirname(path) for path in NEW_FILES} | {KERNEL_DIR}
    for directory in sorted(dirs):
        shutil.copyfile(source, os.path.join(dist, directory, LICENSE))


def check_syntax(path: str, label: str) -> None:
    try:
        with open(path) as fh:
            ast.parse(fh.read(), path, feature_version=(3, 12))
    except (SyntaxError, ValueError) as exc:
        fail(f"{label} does not compile: {exc}")


def verify(dist: str) -> None:
    for relative in NEW_FILES + EDITED_FILES:
        path = os.path.join(dist, relative)
        if not os.path.isfile(path):
            fail(f"{relative} missing after install")
        check_syntax(path, relative)
    source = os.path.join(HERE, "kernels")
    target = os.path.join(dist, KERNEL_DIR)
    for name in sorted(
        n for n in os.listdir(source) if os.path.isfile(os.path.join(source, n)) and not n.startswith(".")
    ):
        if not filecmp.cmp(os.path.join(source, name), os.path.join(target, name), shallow=False):
            fail(f"vendored kernel {name} differs from its source")
    for name in sorted(os.listdir(target)):
        if name.endswith(".py"):
            check_syntax(os.path.join(target, name), f"{KERNEL_DIR}/{name}")
    for directory in {os.path.dirname(path) for path in NEW_FILES} | {KERNEL_DIR}:
        if not os.path.isfile(os.path.join(dist, directory, LICENSE)):
            fail(f"{LICENSE} missing in {directory}")


def import_smoke(dist: str) -> None:
    env = dict(os.environ, PYTHONPATH=dist + os.pathsep + os.environ.get("PYTHONPATH", ""))
    for gate in ("SGLANG_BIENENELFE_SPARSE_KERNELS", "SGLANG_MODEL"):
        env.pop(gate, None)
    done = subprocess.run([sys.executable, "-c", SMOKE], env=env, capture_output=True, text=True)
    print(done.stdout, end="")
    if done.returncode != 0:
        fail(f"import smoke failed: {done.stderr.strip()[-2000:]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist-packages", default=DEFAULT_DIST)
    parser.add_argument("--patchlib-dir", default=HERE)
    parser.add_argument("--import-smoke", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, args.patchlib_dir)
    sys.path.insert(0, HERE)
    try:
        import _patchlib
    except ImportError as exc:
        fail(f"_patchlib not found in {args.patchlib_dir} ({exc})")
    _patchlib.DIST_PACKAGES = args.dist_packages
    if not os.path.isdir(os.path.join(args.dist_packages, "sglang")):
        fail(f"no sglang package in {args.dist_packages}")

    for name in SCRIPTS:
        run_script(name)
    install_licenses(args.dist_packages)
    verify(args.dist_packages)
    if args.import_smoke:
        import_smoke(args.dist_packages)
    print("Bienenelfe port installed")


if __name__ == "__main__":
    main()
