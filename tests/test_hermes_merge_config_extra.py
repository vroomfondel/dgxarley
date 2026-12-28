"""Tests for free config keys: the hermes_config_overlay filter and their removal in hermes_merge_config.py."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROLE = Path(__file__).resolve().parent.parent / "roles/k8s_infra"
SCRIPT = ROLE / "files/hermes_merge_config.py"
BUILTIN = "approvals:\n  mode: smart\n  timeout: 600\n"

_spec = importlib.util.spec_from_file_location(
    "hermes_config_overlay", ROLE / "filter_plugins/hermes_config_overlay.py"
)
assert _spec and _spec.loader
_filter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_filter)
overlay = _filter.hermes_config_overlay


def merge(tmp_path: Path, seed: str, profiles: str = "[]") -> dict[str, Any]:
    code = SCRIPT.read_text(encoding="utf-8")
    for name in ("seed-config", "seed-secret", "opt/data"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
        code = code.replace(f"/{name}", str(tmp_path / name))
    (tmp_path / "seed-config/config.yaml").write_text(seed, encoding="utf-8")
    (tmp_path / "seed-config/profiles.json").write_text(profiles, encoding="utf-8")
    (tmp_path / "seed-secret/.env").write_text("A=b\n", encoding="utf-8")
    env = {**os.environ, "MERGE_UID": str(os.getuid()), "MERGE_GID": str(os.getgid())}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    return read(tmp_path / "opt/data/config.yaml")


def read(path: Path) -> dict[str, Any]:
    merged: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return merged


def test_filter_leaves_the_text_alone_without_extras() -> None:
    assert overlay(BUILTIN, {}, None) == BUILTIN


def test_filter_lets_the_later_overlay_win() -> None:
    text = overlay(BUILTIN, {"approvals": {"timeout": 1}, "a": {"b": 1}}, {"approvals": {"timeout": 2}})
    assert yaml.safe_load(text) == {"approvals": {"mode": "smart", "timeout": 2}, "a": {"b": 1}}


def test_dropped_keys_leave_the_live_config_and_profiles(tmp_path: Path) -> None:
    profiles = '[{"name": "work"}]'
    live = tmp_path / "opt/data/config.yaml"
    profile = tmp_path / "opt/data/profiles/work/config.yaml"
    state = tmp_path / "opt/data/.config_extra_paths.json"
    merge(tmp_path, BUILTIN, profiles)
    live.write_text(yaml.safe_dump({**read(live), "browser": {"mine": 1}}), encoding="utf-8")

    extra = {"browser": {"cdp_url": "x"}, "added": {"deep": {"key": 1}}, "approvals": {"timeout": 1}}
    merged = merge(tmp_path, overlay(BUILTIN, extra), profiles)
    assert merged["browser"] == {"mine": 1, "cdp_url": "x"}
    assert read(profile)["added"] == {"deep": {"key": 1}}
    assert state.exists()

    merged = merge(tmp_path, BUILTIN, profiles)
    for config in (merged, read(profile)):
        assert "added" not in config
        assert config["approvals"] == {"mode": "smart", "timeout": 600}
    assert merged["browser"] == {"mine": 1}
    assert not state.exists()


def test_no_state_file_without_extras(tmp_path: Path) -> None:
    merge(tmp_path, BUILTIN)
    assert not (tmp_path / "opt/data/.config_extra_paths.json").exists()
