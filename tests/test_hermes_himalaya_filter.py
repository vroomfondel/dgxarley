"""Tests for roles/k8s_infra/filter_plugins/hermes_himalaya.py (himalaya accounts of the Hermes users)."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
PLUGIN = REPO / "roles" / "k8s_infra" / "filter_plugins" / "hermes_himalaya.py"

_spec = importlib.util.spec_from_file_location("hermes_himalaya", PLUGIN)
assert _spec is not None and _spec.loader is not None
hermes_himalaya: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hermes_himalaya)

from ansible.errors import AnsibleFilterError  # type: ignore[import-untyped]  # noqa: E402


def account(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "own",
        "email": "alice@own.example",
        "password": "pw",
        "imap_host": "imap.own.example",
        "smtp_host": "smtp.own.example",
    }
    base.update(over)
    return base


def user(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"username": "alice", "enabled": True, "email": {"password": "agent-pw"}}
    base.update(over)
    return base


def test_no_block_is_off_and_email_untouched() -> None:
    u = user()
    r = hermes_himalaya.resolve_himalaya(u)
    assert r["himalaya"] == {"enabled": False, "accounts": []}
    assert r["email"] == u["email"]
    assert "himalaya" not in u, "input not mutated"


def test_defaults_and_overrides() -> None:
    r = hermes_himalaya.resolve_himalaya(
        user(
            himalaya={
                "accounts": [
                    account(),
                    account(
                        name="work",
                        email="a@work.example",
                        login="alice",
                        display_name="Alice",
                        imap_port=143,
                        smtp_port=465,
                        imap_encryption="none",
                        default="true",
                        save_copy=False,
                        folder_aliases={"sent": "Gesendet"},
                    ),
                ]
            }
        )
    )
    assert r["himalaya"]["enabled"] is True
    own, work = r["himalaya"]["accounts"]
    assert own == {
        "name": "own",
        "email": "alice@own.example",
        "login": "alice@own.example",
        "password": "pw",
        "display_name": "",
        "imap_host": "imap.own.example",
        "imap_port": 993,
        "imap_encryption": "tls",
        "smtp_host": "smtp.own.example",
        "smtp_port": 587,
        "smtp_encryption": "start-tls",
        "default": False,
        "save_copy": True,
        "folder_aliases": {"inbox": "INBOX"},
    }
    assert work["login"] == "alice"
    assert (work["imap_port"], work["imap_encryption"]) == (143, "none")
    assert (work["smtp_port"], work["smtp_encryption"]) == (465, "tls")
    assert work["default"] is True
    assert work["save_copy"] is False
    assert work["folder_aliases"] == {"inbox": "INBOX", "sent": "Gesendet"}


def test_first_account_becomes_default() -> None:
    r = hermes_himalaya.resolve_himalaya(user(himalaya={"accounts": [account(), account(name="b")]}))
    assert [a["default"] for a in r["himalaya"]["accounts"]] == [True, False]


def test_independent_of_email_gateway() -> None:
    no_email = user(himalaya={"accounts": [account()]})
    del no_email["email"]
    assert hermes_himalaya.resolve_himalaya(no_email)["himalaya"]["enabled"] is True
    gateway_off = user(email={"enabled": False}, himalaya={"accounts": [account()]})
    assert hermes_himalaya.resolve_himalaya(gateway_off)["himalaya"]["enabled"] is True


@pytest.mark.parametrize(
    "u",
    [
        user(himalaya={"enabled": False, "accounts": [account()]}),
        user(himalaya={"enabled": "false", "accounts": [account()]}),
        user(enabled=False, himalaya={"accounts": "not validated"}),
        user(himalaya={"accounts": []}),
    ],
)
def test_off(u: dict[str, Any]) -> None:
    assert hermes_himalaya.resolve_himalaya(u)["himalaya"]["accounts"] == []
    assert hermes_himalaya.resolve_himalaya(u)["himalaya"]["enabled"] is False


@pytest.mark.parametrize(
    ("himalaya", "message"),
    [
        ("x", "must be a mapping"),
        ({"accounts": "own"}, "must be a list"),
        ({"accounts": ["own"]}, "must be a mapping"),
        ({"accounts": [account(), account()]}, "used twice"),
        ({"accounts": [account(name="Bad Name")]}, "must match"),
        ({"accounts": [account(password="")]}, "password missing"),
        ({"accounts": [account(imap_host=None)]}, "imap_host missing"),
        ({"accounts": [account(smtp_encryption="ssl")]}, "must be one of"),
        ({"accounts": [account(imap_port="x")]}, "not a number"),
        ({"accounts": [account(typo=1)]}, "unknown keys"),
        ({"accounts": [account(folder_aliases=["x"])]}, "folder_aliases must be a mapping"),
        ({"accounts": [account(default=True), account(name="b", default=True)]}, "more than one default"),
    ],
)
def test_errors(himalaya: Any, message: str) -> None:
    with pytest.raises(AnsibleFilterError, match=message):
        hermes_himalaya.resolve_himalaya(user(himalaya=himalaya))


def test_list_filter() -> None:
    assert [
        u["himalaya"]["enabled"]
        for u in hermes_himalaya.hermes_resolve_himalaya([user(), user(himalaya={"accounts": [account()]})])
    ] == [False, True]
    with pytest.raises(AnsibleFilterError):
        hermes_himalaya.hermes_resolve_himalaya("nope")
