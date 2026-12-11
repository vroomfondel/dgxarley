"""Tests for roles/k8s_infra/filter_plugins/hermes_himalaya.py (himalaya accounts of the Hermes users)."""

import importlib.util
import shutil
import subprocess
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

RELAYS = {"k3smaster": "10.87.2.10"}


def imap_smtp(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "own",
        "email": "alice@own.example",
        "backend": "imap",
        "imap": {"host": "imap.own.example", "password": "pw"},
        "send_backend": "smtp",
        "smtp": {"host": "smtp.own.example", "password": "pw"},
    }
    base.update(over)
    return base


def send_only(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "privat",
        "email": "jst@example.org",
        "backend": "none",
        "send_backend": "sendmail",
        "sendmail": {"host": "k3smaster"},
    }
    base.update(over)
    return base


def user(*accounts: Any, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"username": "alice", "enabled": True, "email": {"password": "agent-pw"}}
    if accounts:
        base["himalaya"] = {"accounts": list(accounts)}
    base.update(over)
    return base


def resolve(u: dict[str, Any], relays: dict[str, str] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = hermes_himalaya.resolve_himalaya(u, RELAYS if relays is None else relays)
    return result


def _without(d: dict[str, Any], key: str) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k != key}


def test_no_block_is_off_and_email_untouched() -> None:
    u = user()
    r = resolve(u)
    assert r["himalaya"] == {"enabled": False, "accounts": []}
    assert r["email"] == u["email"]
    assert "himalaya" not in u, "input not mutated"


def test_imap_smtp_defaults() -> None:
    (a,) = resolve(user(imap_smtp()))["himalaya"]["accounts"]
    assert a == {
        "name": "own",
        "email": "alice@own.example",
        "display_name": "",
        "reply_to": [],
        "default": True,
        "save_copy": True,
        "folder_aliases": {"inbox": "INBOX"},
        "backend": "imap",
        "imap": {
            "host": "imap.own.example",
            "port": 993,
            "encryption": "tls",
            "login": "alice@own.example",
            "password": "pw",
        },
        "send_backend": "smtp",
        "smtp": {
            "host": "smtp.own.example",
            "port": 587,
            "encryption": "start-tls",
            "login": "alice@own.example",
            "password": "pw",
        },
        "sendmail": None,
    }


def test_imap_smtp_overrides() -> None:
    a, b = resolve(
        user(
            imap_smtp(),
            imap_smtp(
                name="work",
                email="a@work.example",
                display_name="Alice",
                default="true",
                save_copy=False,
                folder_aliases={"sent": "Gesendet"},
                imap={"host": "imap.w", "port": 143, "encryption": "none", "login": "alice", "password": "x"},
                smtp={"host": "smtp.w", "port": 465, "login": "alice", "password": "y"},
            ),
        )
    )["himalaya"]["accounts"]
    assert a["default"] is False and b["default"] is True
    assert (b["imap"]["port"], b["imap"]["encryption"], b["imap"]["login"]) == (143, "none", "alice")
    assert (b["smtp"]["port"], b["smtp"]["encryption"]) == (465, "tls")
    assert b["save_copy"] is False
    assert b["folder_aliases"] == {"inbox": "INBOX", "sent": "Gesendet"}


def test_send_only_via_named_relay() -> None:
    (a,) = resolve(user(send_only(display_name="J")))["himalaya"]["accounts"]
    assert (a["backend"], a["imap"], a["smtp"], a["save_copy"]) == ("none", None, None, False)
    assert a["sendmail"] == {
        "host": "k3smaster",
        "port": 25,
        "encryption": "none",
        "cmd": "msmtp --host=$K3SMASTER_IP --port=25 --tls=off --auth=off --from=jst@example.org --read-recipients",
    }


def test_send_only_via_node() -> None:
    (a,) = resolve(user(send_only(sendmail={"host": "node"})))["himalaya"]["accounts"]
    assert a["sendmail"]["cmd"].startswith("msmtp --host=$NODE_IP --port=25 --tls=off ")


def test_sendmail_other_host_quoted_and_tls() -> None:
    (a,) = resolve(
        user(send_only(email="o'brien@x.example", sendmail={"host": "relay.example; rm -rf /", "port": 587}))
    )["himalaya"]["accounts"]
    assert a["sendmail"]["cmd"] == (
        "msmtp --host='relay.example; rm -rf /' --port=587 --tls=on --tls-starttls=on --auth=off"
        " --from='o'\"'\"'brien@x.example' --read-recipients"
    )
    (b,) = resolve(user(send_only(sendmail={"host": "node", "encryption": "tls", "port": 465})))["himalaya"]["accounts"]
    assert "--port=465 --tls=on --tls-starttls=off" in b["sendmail"]["cmd"]


def test_without_relay_map_a_name_is_a_plain_host() -> None:
    (a,) = resolve(user(send_only()), {})["himalaya"]["accounts"]
    assert a["sendmail"]["cmd"].startswith("msmtp --host=k3smaster --port=25 --tls=on --tls-starttls=on ")


def test_imap_with_sendmail() -> None:
    account = _without(imap_smtp(send_backend="sendmail", sendmail={"host": "node"}), "smtp")
    (a,) = resolve(user(account))["himalaya"]["accounts"]
    assert a["imap"]["host"] == "imap.own.example" and a["save_copy"] is True and a["smtp"] is None


def test_first_account_becomes_default() -> None:
    r = resolve(user(imap_smtp(), send_only()))
    assert [a["default"] for a in r["himalaya"]["accounts"]] == [True, False]


def test_independent_of_email_gateway() -> None:
    no_email = user(send_only())
    del no_email["email"]
    assert resolve(no_email)["himalaya"]["enabled"] is True
    assert resolve(user(send_only(), email={"enabled": False}))["himalaya"]["enabled"] is True


@pytest.mark.parametrize(
    "u",
    [
        user(himalaya={"enabled": False, "accounts": [send_only()]}),
        user(himalaya={"enabled": "false", "accounts": [send_only()]}),
        user(enabled=False, himalaya={"accounts": "not validated"}),
        user(himalaya={"accounts": []}),
    ],
)
def test_off(u: dict[str, Any]) -> None:
    r = resolve(u)["himalaya"]
    assert (r["enabled"], r["accounts"]) == (False, [])


@pytest.mark.parametrize(
    ("account", "message"),
    [
        (_without(send_only(), "backend"), "backend: must be one of"),
        (send_only(backend="pop3"), "backend: must be one of"),
        (_without(send_only(), "send_backend"), "send_backend: must be one of"),
        (send_only(backend="imap"), "imap must be a mapping"),
        (_without(imap_smtp(), "smtp"), "smtp must be a mapping"),
        (_without(send_only(), "sendmail"), "sendmail must be a mapping"),
        (send_only(imap={"host": "x", "password": "y"}), "block 'imap' given but not selected"),
        (send_only(smtp={"host": "x", "password": "y"}), "block 'smtp' given but not selected"),
        (imap_smtp(sendmail={"host": "node"}), "block 'sendmail' given but not selected"),
        (imap_smtp(imap={"host": "x"}), "imap: password missing"),
        (imap_smtp(smtp={"password": "x"}), "smtp: host missing"),
        (imap_smtp(smtp={"host": "x", "password": "y", "typo": 1}), "smtp: unknown keys"),
        (send_only(sendmail={"host": "node", "password": "x"}), "sendmail: unknown keys"),
        (send_only(sendmail={"host": "node", "encryption": "ssl"}), "must be one of"),
        (send_only(sendmail={"host": "node", "port": "x"}), "not a number"),
        (send_only(save_copy=True), "save_copy needs backend: imap"),
        (send_only(name="Bad Name"), "must match"),
        (send_only(email=""), "email missing"),
        (send_only(typo=1), "unknown keys"),
        (send_only(folder_aliases=["x"]), "folder_aliases must be a mapping"),
        ("privat", "must be a mapping"),
    ],
)
def test_account_errors(account: Any, message: str) -> None:
    with pytest.raises(AnsibleFilterError, match=message):
        resolve(user(account))


@pytest.mark.parametrize(
    ("himalaya", "message"),
    [
        ("x", "must be a mapping"),
        ({"accounts": "own"}, "must be a list"),
        ({"accounts": [send_only(), send_only()]}, "used twice"),
        ({"accounts": [send_only(default=True), send_only(name="b", default=True)]}, "more than one default"),
    ],
)
def test_block_errors(himalaya: Any, message: str) -> None:
    with pytest.raises(AnsibleFilterError, match=message):
        resolve(user(himalaya=himalaya))


@pytest.mark.parametrize(
    ("relays", "message"),
    [
        ({"k3smaster": ""}, "has no address"),
        ({"node": "1.2.3.4"}, "reserved"),
        ({"k3s-master": "1.2.3.4"}, "must match"),
        ({"1k": "1.2.3.4"}, "must match"),
    ],
)
def test_relay_host_errors(relays: dict[str, str], message: str) -> None:
    with pytest.raises(AnsibleFilterError, match=message):
        resolve(user(), relays)
    with pytest.raises(AnsibleFilterError, match=message):
        hermes_himalaya.hermes_himalaya_relay_env(relays)


def test_relay_env() -> None:
    assert hermes_himalaya.hermes_himalaya_relay_env({"k3smaster": "10.87.2.10", "backup_mx": "10.0.0.9"}) == [
        {"name": "BACKUP_MX_IP", "value": "10.0.0.9"},
        {"name": "K3SMASTER_IP", "value": "10.87.2.10"},
    ]
    assert hermes_himalaya.hermes_himalaya_relay_env(None) == []


def test_list_filter() -> None:
    users = [user(), user(send_only())]
    assert [u["himalaya"]["enabled"] for u in hermes_himalaya.hermes_resolve_himalaya(users, RELAYS)] == [False, True]
    with pytest.raises(AnsibleFilterError):
        hermes_himalaya.hermes_resolve_himalaya("nope")


def _reply_to_cmd(reply_to: Any) -> str:
    account = resolve(user(send_only(reply_to=reply_to)))["himalaya"]["accounts"][0]
    assert isinstance(account["sendmail"], dict)
    cmd: str = account["sendmail"]["cmd"]
    return cmd


def _run_reply_to(cmd: str, message: str, awk: str) -> str:
    pipeline = cmd.split(" | msmtp ", 1)[0].replace("awk ", f"{awk} ", 1)
    out = subprocess.run(["dash", "-c", pipeline], input=message.encode(), capture_output=True, check=True)
    return out.stdout.decode()


def test_reply_to_resolved() -> None:
    assert resolve(user(send_only()))["himalaya"]["accounts"][0]["reply_to"] == []
    assert resolve(user(send_only(reply_to="a@x.example")))["himalaya"]["accounts"][0]["reply_to"] == ["a@x.example"]
    cmd = _reply_to_cmd(["a@x.example", "b@y.example"])
    assert cmd.startswith("awk -v r='a@x.example, b@y.example' ")
    assert cmd.endswith(
        " | msmtp --host=$K3SMASTER_IP --port=25 --tls=off --auth=off --from=jst@example.org --read-recipients"
    )
    assert resolve(user(send_only()))["himalaya"]["accounts"][0]["sendmail"]["cmd"].startswith("msmtp ")


@pytest.mark.parametrize(
    ("account", "message"),
    [
        (send_only(reply_to="Jo <jo@x.example>"), "not a plain address"),
        (send_only(reply_to="jo@x.example\nBcc: evil@x.example"), "not a plain address"),
        (send_only(reply_to=["ok@x.example", 3]), "address or a list"),
        (send_only(reply_to={"a": "b"}), "address or a list"),
        (imap_smtp(reply_to="a@x.example"), "reply_to needs send_backend: sendmail"),
    ],
)
def test_reply_to_errors(account: Any, message: str) -> None:
    with pytest.raises(AnsibleFilterError, match=message):
        resolve(user(account))


@pytest.mark.skipif(shutil.which("dash") is None, reason="dash missing")
@pytest.mark.parametrize("awk", [a for a in ("mawk", "gawk", "awk") if shutil.which(a)])
@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_reply_to_injected(awk: str, eol: str) -> None:
    cmd = _reply_to_cmd("o'neil@x.example")
    msg = eol.join(["From: a@x.example", "Subject: s", "", "Reply-To: body@x.example", ""])
    want = eol.join(
        ["From: a@x.example", "Subject: s", "Reply-To: o'neil@x.example", "", "Reply-To: body@x.example", ""]
    )
    assert _run_reply_to(cmd, msg, awk) == want
    kept = eol.join(["From: a@x.example", "reply-to: own@x.example", "", "body", ""])
    assert _run_reply_to(cmd, kept, awk) == kept
    headers_only = eol.join(["From: a@x.example", "Subject: s"]) + eol
    assert _run_reply_to(cmd, headers_only, awk) == headers_only + "Reply-To: o'neil@x.example\n"
