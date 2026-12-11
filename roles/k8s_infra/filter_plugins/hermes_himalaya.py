"""himalaya CLI accounts of the Hermes agents: the user's own mailboxes from ``hermes_users[*].himalaya.accounts``.

``hermes_resolve_himalaya`` normalizes every user's ``himalaya`` block into ``enabled`` plus a list of complete
accounts (ports, encryption, login, default), so the config template only renders. The agent's own mailbox
(``email.*``) is never an account here; it belongs to the email gateway.
"""

from collections.abc import Callable, Mapping, Sequence
import re
from typing import Any

from ansible.errors import AnsibleFilterError  # type: ignore[import-untyped]

ACCOUNT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
ENCRYPTIONS = ("tls", "start-tls", "none")
REQUIRED_KEYS = ("name", "email", "password", "imap_host", "smtp_host")
ACCOUNT_KEYS = frozenset(
    {
        *REQUIRED_KEYS,
        "login",
        "display_name",
        "imap_port",
        "imap_encryption",
        "smtp_port",
        "smtp_encryption",
        "default",
        "save_copy",
        "folder_aliases",
    }
)


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _port(value: Any, where: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AnsibleFilterError(f"{where}: port {value!r} is not a number") from exc


def _encryption(value: Any, port: int, implicit_tls_port: int, where: str) -> str:
    if value in (None, ""):
        return "tls" if port == implicit_tls_port else "start-tls"
    if value not in ENCRYPTIONS:
        raise AnsibleFilterError(f"{where}: must be one of {list(ENCRYPTIONS)}, got {value!r}")
    return str(value)


def _account(raw: object, at: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise AnsibleFilterError(f"{at} must be a mapping")
    unknown = sorted(set(raw) - ACCOUNT_KEYS)
    if unknown:
        raise AnsibleFilterError(f"{at}: unknown keys {unknown}")
    for key in REQUIRED_KEYS:
        if str(raw.get(key, "") or "") == "":
            raise AnsibleFilterError(f"{at}: {key} missing")
    name = str(raw["name"])
    if not ACCOUNT_NAME_RE.match(name):
        raise AnsibleFilterError(f"{at}: name {name!r} must match {ACCOUNT_NAME_RE.pattern}")
    aliases = raw.get("folder_aliases") or {}
    if not isinstance(aliases, Mapping):
        raise AnsibleFilterError(f"{at}: folder_aliases must be a mapping")
    imap_port = _port(raw.get("imap_port", 993), at)
    smtp_port = _port(raw.get("smtp_port", 587), at)
    return {
        "name": name,
        "email": str(raw["email"]),
        "login": str(raw.get("login") or raw["email"]),
        "password": str(raw["password"]),
        "display_name": str(raw.get("display_name") or ""),
        "imap_host": str(raw["imap_host"]),
        "imap_port": imap_port,
        "imap_encryption": _encryption(raw.get("imap_encryption"), imap_port, 993, f"{at}.imap_encryption"),
        "smtp_host": str(raw["smtp_host"]),
        "smtp_port": smtp_port,
        "smtp_encryption": _encryption(raw.get("smtp_encryption"), smtp_port, 465, f"{at}.smtp_encryption"),
        "default": _as_bool(raw.get("default", False)),
        "save_copy": _as_bool(raw.get("save_copy", True)),
        "folder_aliases": {"inbox": "INBOX"} | {str(k): str(v) for k, v in aliases.items()},
    }


def resolve_himalaya(user: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of *user* whose ``himalaya`` block carries ``enabled`` and the normalized ``accounts``.

    Args:
        user: One ``hermes_users`` entry.

    Returns:
        The user; ``himalaya.enabled`` is true when accounts are configured, the user is enabled and
        ``himalaya.enabled`` is not false. Otherwise ``accounts`` is empty.

    Raises:
        AnsibleFilterError: Malformed block or account, duplicate name, more than one default account.
    """
    out = dict(user)
    where = f"hermes_users[{user.get('username', '')}].himalaya"
    raw = user.get("himalaya")
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise AnsibleFilterError(f"{where} must be a mapping")
    himalaya = dict(raw)
    out["himalaya"] = himalaya
    extra = himalaya.get("accounts") or []
    switched_on = _as_bool(himalaya.get("enabled", True)) and _as_bool(user.get("enabled", False))
    himalaya["enabled"] = False
    himalaya["accounts"] = []
    if not switched_on:
        return out
    if not isinstance(extra, Sequence) or isinstance(extra, str):
        raise AnsibleFilterError(f"{where}.accounts must be a list")
    accounts = [_account(a, f"{where}.accounts[{i}]") for i, a in enumerate(extra)]
    names = [a["name"] for a in accounts]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise AnsibleFilterError(f"{where}: account names used twice {dupes}")
    defaults = [a["name"] for a in accounts if a["default"]]
    if len(defaults) > 1:
        raise AnsibleFilterError(f"{where}: more than one default account {defaults}")
    if accounts and not defaults:
        accounts[0]["default"] = True
    himalaya["accounts"] = accounts
    himalaya["enabled"] = bool(accounts)
    return out


def hermes_resolve_himalaya(users: object) -> list[dict[str, Any]]:
    """Return *users* with every ``himalaya`` block resolved (see :func:`resolve_himalaya`)."""
    if not isinstance(users, Sequence) or isinstance(users, str):
        raise AnsibleFilterError("hermes_resolve_himalaya: hermes_users must be a list")
    return [resolve_himalaya(u) for u in users]


class FilterModule:
    """Ansible entry point."""

    def filters(self) -> dict[str, Callable[..., Any]]:
        """Return the filters this plugin provides."""
        return {"hermes_resolve_himalaya": hermes_resolve_himalaya}
