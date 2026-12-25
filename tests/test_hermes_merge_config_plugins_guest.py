"""Tests for plugins.disabled and the anonymous Nous guest in roles/k8s_infra/files/hermes_merge_config.py."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT = Path(__file__).resolve().parent.parent / "roles/k8s_infra/files/hermes_merge_config.py"
GUEST = {"auth_method": "anonymous", "anon_token": "t"}
NOUS_OFF = {"nous": {"guest": False}}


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


def write_auth(home: Path, nous: dict[str, Any]) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "auth.json"
    store = {
        "version": 1,
        "active_provider": "nous",
        "providers": {"nous": nous},
        "credential_pool": {"nous": [], "openai-api": [{"k": "v"}]},
    }
    path.write_text(json.dumps(store), encoding="utf-8")
    return path


def test_ops_disabled_leaves_enabled_and_keeps_the_users_disabled(tmp_path: Path) -> None:
    user = {"plugins": {"enabled": ["google", "weixin", "mine"], "disabled": ["theirs"]}}
    ops = {"plugins": {"disabled": ["weixin", "qqbot", "google"]}}
    merged = merge(tmp_path, user, ops)
    assert merged["plugins"] == {"enabled": ["mine"], "disabled": ["weixin", "qqbot", "google", "theirs"]}
    assert merge(tmp_path, merged, ops) == merged


def test_guest_is_removed_from_every_home_and_the_shared_store(tmp_path: Path) -> None:
    data = tmp_path / "opt/data"
    paths = [write_auth(data, GUEST), write_auth(data / "profiles/work", GUEST)]
    (data / "shared").mkdir()
    shared = data / "shared/nous_auth.json"
    shared.write_text(json.dumps(GUEST), encoding="utf-8")
    merge(tmp_path, {}, NOUS_OFF)
    for path in paths:
        store = json.loads(path.read_text(encoding="utf-8"))
        assert store["providers"] == {}
        assert store["credential_pool"] == {"openai-api": [{"k": "v"}]}
        assert store["active_provider"] is None
        assert path.stat().st_mode & 0o777 == 0o600
    assert not shared.exists()


def test_a_signed_in_account_stays(tmp_path: Path) -> None:
    data = tmp_path / "opt/data"
    account = {"auth_method": "oauth", "refresh_token": "r"}
    path = write_auth(data, account)
    (data / "shared").mkdir()
    shared = data / "shared/nous_auth.json"
    shared.write_text(json.dumps(account), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    merge(tmp_path, {}, NOUS_OFF)
    assert path.read_text(encoding="utf-8") == before
    assert shared.exists()


def test_guest_stays_while_the_portal_is_on(tmp_path: Path) -> None:
    path = write_auth(tmp_path / "opt/data", GUEST)
    merge(tmp_path, {}, {})
    assert json.loads(path.read_text(encoding="utf-8"))["providers"] == {"nous": GUEST}
