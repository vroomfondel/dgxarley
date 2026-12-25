"""Tests for the Crawl4AI handling of roles/k8s_infra/files/hermes_merge_config.py."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT = Path(__file__).resolve().parent.parent / "roles/k8s_infra/files/hermes_merge_config.py"
NAME = "dgxarley-crawl4ai"
ON = {"web": {"backend": "searxng", "extract_backend": NAME, "crawl4ai_url": "http://c"}}
OFF = {"web": {"backend": "searxng"}}


def merge(tmp_path: Path, user: dict[str, Any], ops: dict[str, Any]) -> dict[str, Any]:
    code = SCRIPT.read_text(encoding="utf-8")
    for name in ("seed-config", "seed-secret", "opt/data"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
        code = code.replace(f"/{name}", str(tmp_path / name))
    (tmp_path / "seed-config/config.yaml").write_text(yaml.safe_dump(ops), encoding="utf-8")
    (tmp_path / "seed-secret/.env").write_text("A=b\n", encoding="utf-8")
    (tmp_path / "opt/data/config.yaml").write_text(yaml.safe_dump(user), encoding="utf-8")
    env = {**os.environ, "MERGE_UID": str(os.getuid()), "MERGE_GID": str(os.getgid())}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    merged: dict[str, Any] = yaml.safe_load((tmp_path / "opt/data/config.yaml").read_text(encoding="utf-8"))
    return merged


def test_on_keeps_the_users_plugins_and_is_idempotent(tmp_path: Path) -> None:
    user = {"plugins": {"enabled": ["google", "hermes-mobile-app-connector"]}}
    first = merge(tmp_path, user, ON)
    assert first["plugins"]["enabled"] == ["google", "hermes-mobile-app-connector", NAME]
    assert first["web"]["extract_backend"] == NAME
    assert merge(tmp_path, first, ON) == first


def test_on_without_plugins_section(tmp_path: Path) -> None:
    assert merge(tmp_path, {}, ON)["plugins"]["enabled"] == [NAME]


def test_on_with_disabled_list(tmp_path: Path) -> None:
    ops = {**ON, "plugins": {"disabled": ["dashboard_auth/nous"]}}
    merged = merge(tmp_path, {"plugins": {"enabled": ["google"]}}, ops)
    assert merged["plugins"] == {"enabled": ["google", NAME], "disabled": ["dashboard_auth/nous"]}


def test_off_removes_every_trace(tmp_path: Path) -> None:
    merged = merge(tmp_path, merge(tmp_path, {"plugins": {"enabled": ["google"]}}, ON), OFF)
    assert merged["plugins"]["enabled"] == ["google"]
    assert merged["web"] == {"backend": "searxng"}


def test_off_leaves_a_users_own_backend_alone(tmp_path: Path) -> None:
    user = {"web": {"extract_backend": "firecrawl"}, "plugins": {"enabled": ["google"]}}
    merged = merge(tmp_path, user, OFF)
    assert merged["web"]["extract_backend"] == "firecrawl"
    assert merged["plugins"]["enabled"] == ["google"]


def test_earlier_plugin_name_is_replaced(tmp_path: Path) -> None:
    user = {"plugins": {"enabled": ["google", "old-crawl4ai", "crawl4ai"]}, "web": {"extract_backend": "old-crawl4ai"}}
    merged = merge(tmp_path, user, ON)
    assert merged["plugins"]["enabled"] == ["google", "crawl4ai", NAME]
    assert merged["web"]["extract_backend"] == NAME
    off = merge(tmp_path, user, OFF)
    assert off["plugins"]["enabled"] == ["google", "crawl4ai"]
    assert off["web"] == {"backend": "searxng"}
