"""himalaya CLI accounts of the Hermes agents: the user's own mailboxes from ``hermes_users[*].himalaya.accounts``.

``hermes_resolve_himalaya`` validates and normalizes every user's ``himalaya`` block into ``enabled`` plus a list of
complete accounts, so the config template only renders. The agent's own mailbox (``email.*``) is never an account
here; it belongs to the email gateway.

Every account picks its backends explicitly: ``backend`` (reading: ``imap`` | ``none``) and ``send_backend``
(``smtp`` | ``sendmail``), each configured in the block of the same name. ``sendmail`` runs msmtp without login,
for relays that authorize by source address (himalaya's own SMTP client refuses servers that offer no AUTH). Its
``host`` may be ``node`` (the Postfix of the pod's own node, ``$NODE_IP`` from the downward API) or a name of the
``relay_hosts`` filter argument (e.g. ``k3smaster``, address in ``$<NAME>_IP``, see ``hermes_himalaya_relay_env``).
``reply_to`` (sendmail only, himalaya has no default headers) is added by an awk step in front of msmtp unless the
message already carries a Reply-To.
"""

from collections.abc import Callable, Mapping, Sequence
import re
import shlex
from typing import Any

from ansible.errors import AnsibleFilterError  # type: ignore[import-untyped]

ACCOUNT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
RELAY_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
NODE_HOST = "node"
ENCRYPTIONS = ("tls", "start-tls", "none")
BACKENDS = ("imap", "none")
SEND_BACKENDS = ("smtp", "sendmail")
ACCOUNT_KEYS = frozenset(
    {
        "name",
        "email",
        "display_name",
        "default",
        "save_copy",
        "folder_aliases",
        "reply_to",
        "backend",
        "send_backend",
        "imap",
        *SEND_BACKENDS,
    }
)
LOGIN_KEYS = frozenset({"host", "port", "encryption", "login", "password"})
SENDMAIL_KEYS = frozenset({"host", "port", "encryption"})
ADDRESS_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$")
REPLY_TO_AWK = (
    'BEGIN{h=1}h&&tolower(substr($0,1,9))=="reply-to:"{s=1}'
    'h&&($0==""||$0=="\\r"){h=0;if(!s)print "Reply-To: " r $0}{print}'
    'END{if(h&&!s)print "Reply-To: " r}'
)
MSMTP_TLS = {"tls": "--tls=on --tls-starttls=off", "start-tls": "--tls=on --tls-starttls=on", "none": "--tls=off"}


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _port(value: Any, where: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AnsibleFilterError(f"{where}: port {value!r} is not a number") from exc


def _encryption(value: Any, default: str, where: str) -> str:
    if value in (None, ""):
        return default
    if value not in ENCRYPTIONS:
        raise AnsibleFilterError(f"{where}.encryption: must be one of {list(ENCRYPTIONS)}, got {value!r}")
    return str(value)


def _block(raw: Mapping[str, Any], key: str, allowed: frozenset[str], at: str) -> Mapping[str, Any]:
    block = raw.get(key)
    if not isinstance(block, Mapping):
        raise AnsibleFilterError(f"{at}.{key} must be a mapping (required by the chosen backend)")
    unknown = sorted(set(block) - allowed)
    if unknown:
        raise AnsibleFilterError(f"{at}.{key}: unknown keys {unknown}")
    if str(block.get("host", "") or "") == "":
        raise AnsibleFilterError(f"{at}.{key}: host missing")
    return block


def _login_server(
    raw: Mapping[str, Any], key: str, default_port: int, tls_port: int, email: str, at: str
) -> dict[str, Any]:
    block = _block(raw, key, LOGIN_KEYS, at)
    if str(block.get("password", "") or "") == "":
        raise AnsibleFilterError(f"{at}.{key}: password missing")
    port = _port(block.get("port", default_port), f"{at}.{key}")
    return {
        "host": str(block["host"]),
        "port": port,
        "encryption": _encryption(block.get("encryption"), "tls" if port == tls_port else "start-tls", f"{at}.{key}"),
        "login": str(block.get("login") or email),
        "password": str(block["password"]),
    }


def _relay_env_name(name: str) -> str:
    return f"{name.upper()}_IP"


def _relays(relay_hosts: Mapping[str, str] | None) -> dict[str, str]:
    relays = {str(k): str(v or "") for k, v in (relay_hosts or {}).items()}
    for name, address in relays.items():
        if name == NODE_HOST:
            raise AnsibleFilterError(f"hermes_himalaya_relay_hosts: {NODE_HOST!r} is reserved for the pod's own node")
        if not RELAY_NAME_RE.match(name):
            raise AnsibleFilterError(f"hermes_himalaya_relay_hosts: name {name!r} must match {RELAY_NAME_RE.pattern}")
        if not address:
            raise AnsibleFilterError(f"hermes_himalaya_relay_hosts: {name!r} has no address")
    return relays


def _reply_to(value: Any, at: str) -> list[str]:
    if value in (None, "", []):
        return []
    addresses = [value] if isinstance(value, str) else value
    if not isinstance(addresses, Sequence) or not all(isinstance(a, str) for a in addresses):
        raise AnsibleFilterError(f"{at}.reply_to: must be an address or a list of addresses")
    for address in addresses:
        if not ADDRESS_RE.match(address):
            raise AnsibleFilterError(f"{at}.reply_to: {address!r} is not a plain address (no display name)")
    return list(addresses)


def _sendmail(
    raw: Mapping[str, Any], email: str, reply_to: Sequence[str], relays: Mapping[str, str], at: str
) -> dict[str, Any]:
    """Return the msmtp settings and command line; relay hosts (node, named relays) default to no TLS."""
    block = _block(raw, "sendmail", SENDMAIL_KEYS, at)
    host = str(block["host"])
    relay = host == NODE_HOST or host in relays
    if host == NODE_HOST:
        host_arg = "$NODE_IP"
    elif host in relays:
        host_arg = "$" + _relay_env_name(host)
    else:
        host_arg = shlex.quote(host)
    port = _port(block.get("port", 25), f"{at}.sendmail")
    encryption = _encryption(block.get("encryption"), "none" if relay else "start-tls", f"{at}.sendmail")
    cmd = (
        f"msmtp --host={host_arg} --port={port} {MSMTP_TLS[encryption]} --auth=off"
        f" --from={shlex.quote(email)} --read-recipients"
    )
    if reply_to:
        cmd = f"awk -v r={shlex.quote(', '.join(reply_to))} {shlex.quote(REPLY_TO_AWK)} | {cmd}"
    return {"host": host, "port": port, "encryption": encryption, "cmd": cmd}


def _choice(raw: Mapping[str, Any], key: str, choices: Sequence[str], at: str) -> str:
    value = raw.get(key)
    if value not in choices:
        raise AnsibleFilterError(f"{at}.{key}: must be one of {list(choices)}, got {value!r}")
    return str(value)


def _account(raw: object, at: str, relays: Mapping[str, str]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise AnsibleFilterError(f"{at} must be a mapping")
    unknown = sorted(set(raw) - ACCOUNT_KEYS)
    if unknown:
        raise AnsibleFilterError(f"{at}: unknown keys {unknown}")
    for key in ("name", "email"):
        if str(raw.get(key, "") or "") == "":
            raise AnsibleFilterError(f"{at}: {key} missing")
    name = str(raw["name"])
    if not ACCOUNT_NAME_RE.match(name):
        raise AnsibleFilterError(f"{at}: name {name!r} must match {ACCOUNT_NAME_RE.pattern}")
    email = str(raw["email"])
    backend = _choice(raw, "backend", BACKENDS, at)
    send_backend = _choice(raw, "send_backend", SEND_BACKENDS, at)
    for key in ("imap", *SEND_BACKENDS):
        if key in raw and key not in (backend, send_backend):
            raise AnsibleFilterError(f"{at}: block {key!r} given but not selected as backend/send_backend")
    save_copy = _as_bool(raw.get("save_copy", backend == "imap"))
    if save_copy and backend != "imap":
        raise AnsibleFilterError(f"{at}: save_copy needs backend: imap to store the copy")
    reply_to = _reply_to(raw.get("reply_to"), at)
    if reply_to and send_backend != "sendmail":
        raise AnsibleFilterError(f"{at}: reply_to needs send_backend: sendmail")
    aliases = raw.get("folder_aliases") or {}
    if not isinstance(aliases, Mapping):
        raise AnsibleFilterError(f"{at}: folder_aliases must be a mapping")
    return {
        "name": name,
        "email": email,
        "display_name": str(raw.get("display_name") or ""),
        "reply_to": reply_to,
        "default": _as_bool(raw.get("default", False)),
        "save_copy": save_copy,
        "folder_aliases": {"inbox": "INBOX"} | {str(k): str(v) for k, v in aliases.items()},
        "backend": backend,
        "imap": _login_server(raw, "imap", 993, 993, email, at) if backend == "imap" else None,
        "send_backend": send_backend,
        "smtp": _login_server(raw, "smtp", 587, 465, email, at) if send_backend == "smtp" else None,
        "sendmail": _sendmail(raw, email, reply_to, relays, at) if send_backend == "sendmail" else None,
    }


def resolve_himalaya(user: Mapping[str, Any], relay_hosts: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return a copy of *user* whose ``himalaya`` block carries ``enabled`` and the normalized ``accounts``.

    Args:
        user: One ``hermes_users`` entry.
        relay_hosts: Name -> address of the SMTP relays usable as ``sendmail.host`` (``node`` is reserved).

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
    relays = _relays(relay_hosts)
    if not switched_on:
        return out
    if not isinstance(extra, Sequence) or isinstance(extra, str):
        raise AnsibleFilterError(f"{where}.accounts must be a list")
    accounts = [_account(a, f"{where}.accounts[{i}]", relays) for i, a in enumerate(extra)]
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


def hermes_resolve_himalaya(users: object, relay_hosts: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Return *users* with every ``himalaya`` block resolved (see :func:`resolve_himalaya`)."""
    if not isinstance(users, Sequence) or isinstance(users, str):
        raise AnsibleFilterError("hermes_resolve_himalaya: hermes_users must be a list")
    return [resolve_himalaya(u, relay_hosts) for u in users]


def hermes_himalaya_relay_env(relay_hosts: Mapping[str, str] | None) -> list[dict[str, str]]:
    """Return the container env (``[{name, value}]``) holding the addresses of the named relays, e.g. K3SMASTER_IP."""
    return [{"name": _relay_env_name(n), "value": a} for n, a in sorted(_relays(relay_hosts).items())]


class FilterModule:
    """Ansible entry point."""

    def filters(self) -> dict[str, Callable[..., Any]]:
        """Return the filters this plugin provides."""
        return {
            "hermes_resolve_himalaya": hermes_resolve_himalaya,
            "hermes_himalaya_relay_env": hermes_himalaya_relay_env,
        }
