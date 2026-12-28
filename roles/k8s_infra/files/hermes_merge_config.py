# Strategic merge of ops-managed keys into /opt/data/config.yaml +
# /opt/data/.env, run by the hermes-agent `merge-config` initContainer.
#
# We can NOT mount the seed files as subPath of a ConfigMap/Secret directly —
# that makes them bind-mounts, and Hermes' `atomic_yaml_write()` does rename(2)
# over the target which fails with EBUSY on bind-mounts (the original 2026 trace
# was triggered by a Settings -> Theme save).
#
# Strategy: every top-level key present in the seed (provider, default-model,
# base_url for config.yaml; OPENAI_API_KEY for .env) is enforced on every pod
# start. Keys the user added (theme, tool toggles, extra provider keys) are
# preserved. Lets ops update the cluster default and propagate to existing pods
# on next restart, while still letting users customise non-managed bits in the
# dashboard without losing their work.
#
# Runs under the agent image's venv (PyYAML available, guaranteed cached on the
# node). Target ownership comes from the MERGE_UID/MERGE_GID env vars so this
# file stays static/cluster-wide (no per-user Jinja2 templating).
#
# hermes-webui (nesquena) removed 2026-12-08, see git history.
import copy
import json
import os
import re
from typing import IO, Any

try:
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    _yaml = YAML(typ="safe", pure=True)
    _yaml.default_flow_style = False
    _yaml.sort_base_mapping_type_on_output = False  # type: ignore[assignment, unused-ignore]

    def yaml_load(stream: IO[str]) -> Any:
        return _yaml.load(stream)

    def yaml_dump(data: Any, stream: IO[str]) -> None:
        _yaml.dump(data, stream)

except ModuleNotFoundError:  # hermes-agent images before v0.21.6 ship PyYAML, v0.21.6 only ruamel.yaml
    import yaml
    from yaml import YAMLError  # type: ignore[assignment, unused-ignore]

    def yaml_load(stream: IO[str]) -> Any:
        return yaml.safe_load(stream)

    def yaml_dump(data: Any, stream: IO[str]) -> None:
        yaml.safe_dump(data, stream, sort_keys=False)


UID, GID = int(os.environ["MERGE_UID"]), int(os.environ["MERGE_GID"])


def deep_override(user: dict[str, Any], ops: dict[str, Any]) -> None:
    for k, v in ops.items():
        if isinstance(v, dict) and isinstance(user.get(k), dict):
            deep_override(user[k], v)
        else:
            user[k] = v


# .env — KEY=VALUE merge (ops wins for managed keys, others kept)
def parse_env(p: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not os.path.exists(p):
        return out
    for line in open(p):
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v
    return out


# config.yaml — strategic merge
ops = yaml_load(open("/seed-config/config.yaml")) or {}
try:
    user = yaml_load(open("/opt/data/config.yaml")) or {}
except FileNotFoundError:
    user = {}
# >>> config-extra
# checksum/merge skips the marked blocks: they act only on a config-extra-paths header or state file.
_EXTRA_STATE = "/opt/data/.config_extra_paths.json"
_EXTRA_HEADER = "# config-extra-paths: "
_seed_head = open("/seed-config/config.yaml").readline()
_extra_paths = json.loads(_seed_head[len(_EXTRA_HEADER) :]) if _seed_head.startswith(_EXTRA_HEADER) else []
try:
    _extra_previous = json.loads(open(_EXTRA_STATE).read())
except (FileNotFoundError, json.JSONDecodeError):
    _extra_previous = []
_extra_stale = [p for p in _extra_previous if p not in _extra_paths]


def prune_stale(cfg: dict[str, Any], keep: dict[str, Any]) -> None:
    for path in _extra_stale:
        nodes: list[Any] = [cfg]
        kept: list[Any] = [keep]
        for key in path:
            nodes.append(nodes[-1].get(key) if isinstance(nodes[-1], dict) else None)
            kept.append(kept[-1].get(key) if isinstance(kept[-1], dict) else None)
        for depth in range(len(path), 0, -1):
            parent, key = nodes[depth - 1], path[depth - 1]
            if kept[depth] is not None or not isinstance(parent, dict) or key not in parent:
                break
            if depth < len(path) and parent[key] != {}:
                break
            del parent[key]


prune_stale(user, ops)
# <<< config-extra
# custom_providers is a LIST, so deep_override would blunt-replace it (losing any
# provider the user added via `hermes model`). Capture the user's list first and
# merge BY NAME after: our ops-managed entries win, user-added ones are kept.
_user_cps_raw = user.get("custom_providers")
_user_cps = _user_cps_raw if isinstance(_user_cps_raw, list) else []
_user_plugins_raw = user.get("plugins")
_user_disabled_raw = _user_plugins_raw.get("disabled") if isinstance(_user_plugins_raw, dict) else None
_user_disabled = [d for d in _user_disabled_raw if isinstance(d, str)] if isinstance(_user_disabled_raw, list) else []
deep_override(user, ops)
# hermes_config.yaml.j2 selects the plugin through web.extract_backend; plugins.enabled is the user's list and only gains or loses it.
_CRAWL4AI_PLUGIN = "dgxarley-crawl4ai"
_ops_web_raw = ops.get("web")
_crawl4ai_on = isinstance(_ops_web_raw, dict) and _ops_web_raw.get("extract_backend") == _CRAWL4AI_PLUGIN
_user_web = user.get("web")
if not _crawl4ai_on and isinstance(_user_web, dict) and str(_user_web.get("extract_backend")).endswith("-crawl4ai"):
    del _user_web["extract_backend"]
    _user_web.pop("crawl4ai_url", None)
_plugins = user.get("plugins")
_enabled = _plugins.get("enabled") if isinstance(_plugins, dict) else None
_enabled = _enabled if isinstance(_enabled, list) else []
# Earlier names of the plugin end in -crawl4ai too; Hermes' own catalog entry is plain "crawl4ai".
_renamed = [p for p in _enabled if isinstance(p, str) and p.endswith("-crawl4ai") and p != _CRAWL4AI_PLUGIN]
if _renamed and isinstance(_plugins, dict):
    _enabled = _plugins["enabled"] = [p for p in _enabled if p not in _renamed]
if _crawl4ai_on and _CRAWL4AI_PLUGIN not in _enabled:
    if not isinstance(_plugins, dict):
        _plugins = user["plugins"] = {}
    _plugins["enabled"] = [*_enabled, _CRAWL4AI_PLUGIN]
elif not _crawl4ai_on and _CRAWL4AI_PLUGIN in _enabled and isinstance(_plugins, dict):
    _plugins["enabled"] = [p for p in _enabled if p != _CRAWL4AI_PLUGIN]
_ops_plugins_raw = ops.get("plugins")
_ops_disabled = _ops_plugins_raw.get("disabled") if isinstance(_ops_plugins_raw, dict) else None
if isinstance(_ops_disabled, list):
    user["plugins"]["disabled"] = list(dict.fromkeys(_ops_disabled + _user_disabled))
    _still_enabled = user["plugins"].get("enabled")
    if isinstance(_still_enabled, list):
        user["plugins"]["enabled"] = [p for p in _still_enabled if p not in _ops_disabled]
_ops_cps = ops.get("custom_providers") if isinstance(ops.get("custom_providers"), list) else []
if _ops_cps:
    _ops_names = {cp.get("name") for cp in _ops_cps if isinstance(cp, dict)}
    user["custom_providers"] = list(_ops_cps) + [
        cp for cp in _user_cps if isinstance(cp, dict) and cp.get("name") not in _ops_names
    ]
# Patch the LiteLLM virtual key from the (Secret-backed) .env into
# model.api_key so Hermes' custom-provider resolver picks it up as
# cfg_api_key (#1760). REQUIRED: Hermes host-gates OPENAI_API_KEY to
# openai.com/azure (GHSA / #28660), so the env fallback never
# authenticates against our litellm.* base_url. Kept out of the
# ConfigMap (secret-free); injected here at startup only.
ops_env = parse_env("/seed-secret/.env")
_openai_key = (ops_env.get("OPENAI_API_KEY") or "").strip()
if _openai_key:
    user.setdefault("model", {})["api_key"] = _openai_key
    # Same patch for the auxiliary vision model (image tasks) — ONLY when the
    # seed config actually declares auxiliary.vision (custom provider → our
    # litellm base_url). Hermes host-gates OPENAI_API_KEY to openai.com/azure,
    # so the aux vision client also needs cfg_api_key set explicitly. Guarded so
    # we never invent an auxiliary block when no vision model is configured.
    if isinstance(user.get("auxiliary"), dict) and isinstance(user["auxiliary"].get("vision"), dict):
        user["auxiliary"]["vision"]["api_key"] = _openai_key
# Custom providers — inject each entry's inline api_key (config-var, NOT key_env,
# per the deployment design) from the Secret-backed .env so keys stay out of the
# non-secret ConfigMap. Generic + provider-agnostic: the key for entry <name> is
# read from CUSTOM_PROVIDER_<NAME>_API_KEY, where <NAME> is name.upper() with every
# non-alphanumeric char replaced by "_" (MUST match hermes_env.j2's sanitizer).
# Entries that carry their own key_env (or already have an api_key) are left alone.
for _cp in user.get("custom_providers") or []:
    if not isinstance(_cp, dict) or _cp.get("key_env") or _cp.get("api_key"):
        continue
    _cp_san = re.sub(r"[^A-Z0-9]", "_", str(_cp.get("name", "")).upper())
    _cp_key = (ops_env.get(f"CUSTOM_PROVIDER_{_cp_san}_API_KEY") or "").strip()
    if _cp_key:
        _cp["api_key"] = _cp_key
with open("/opt/data/config.yaml", "w") as f:
    yaml_dump(user, f)
os.chown("/opt/data/config.yaml", UID, GID)
os.chmod("/opt/data/config.yaml", 0o600)
user_env = parse_env("/opt/data/.env")
user_env.update(ops_env)
with open("/opt/data/.env", "w") as f:
    for k, v in user_env.items():
        f.write(f"{k}={v}\n")
os.chown("/opt/data/.env", UID, GID)
os.chmod("/opt/data/.env", 0o600)

# nous.guest false only stops new guests; the web UI shows "Sign in" while an anonymous providers.nous entry exists.
_ops_nous = ops.get("nous")
if isinstance(_ops_nous, dict) and _ops_nous.get("guest") is False:
    _homes = ["/opt/data"]
    if os.path.isdir("/opt/data/profiles"):
        _homes += [os.path.join("/opt/data/profiles", d) for d in sorted(os.listdir("/opt/data/profiles"))]
    for _home in _homes:
        _auth_path = os.path.join(_home, "auth.json")
        try:
            _auth = json.loads(open(_auth_path).read())
        except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
            continue
        _providers = _auth.get("providers") if isinstance(_auth, dict) else None
        if not isinstance(_providers, dict):
            continue
        _nous = _providers.get("nous")
        if not isinstance(_nous, dict) or _nous.get("auth_method") != "anonymous":
            continue
        del _providers["nous"]
        _pool = _auth.get("credential_pool")
        if isinstance(_pool, dict):
            _pool.pop("nous", None)
        if _auth.get("active_provider") == "nous":
            _auth["active_provider"] = None
        _st = os.stat(_auth_path)
        with open(_auth_path, "w") as f:
            json.dump(_auth, f, indent=2)
        os.chown(_auth_path, _st.st_uid, _st.st_gid)
        os.chmod(_auth_path, 0o600)
    _shared_path = "/opt/data/shared/nous_auth.json"
    try:
        _shared = json.loads(open(_shared_path).read())
    except (FileNotFoundError, json.JSONDecodeError):
        _shared = None
    if isinstance(_shared, dict) and _shared.get("auth_method") == "anonymous":
        os.unlink(_shared_path)

# --- Named profiles: seed /opt/data/profiles/<name>/{config.yaml,.env,SOUL.md} ---
# Each profile is its own HERMES_HOME; Hermes' list_profiles()/dashboard switcher
# discover them by scanning this dir (no registry). A profile's config is the
# DEFAULT profile's final config (deep-copied) deep-merged with the per-profile
# overrides from profiles.json, with model.api_key RE-injected from the Secret .env.
# So a "custom"-provider profile's main model talks DIRECT to its own endpoint (own
# key) while the inherited auxiliary.vision stays on LiteLLM (separate api_key field
# — no conflict). Same ops-wins / user-edits-preserved semantics as the default profile.
try:
    _profiles_spec = json.loads(open("/seed-config/profiles.json").read()) or []
except (FileNotFoundError, json.JSONDecodeError):
    _profiles_spec = []
try:
    _profiles_secrets = json.loads(open("/seed-secret/profiles-secrets.json").read()) or {}
except (FileNotFoundError, json.JSONDecodeError):
    _profiles_secrets = {}
if _profiles_spec:
    os.makedirs("/opt/data/profiles", exist_ok=True)
    os.chown("/opt/data/profiles", UID, GID)
for _p in _profiles_spec:
    _name = str(_p.get("name") or "").strip()
    if not _name:
        continue
    _pdir = os.path.join("/opt/data/profiles", _name)
    os.makedirs(_pdir, exist_ok=True)
    # .env — inherit the default profile's .env, then add this profile's own secrets
    _penv = dict(user_env)
    _penv.update(_profiles_secrets.get(_name, {}))
    # config.yaml — default config (deep copy) + profile overrides
    _pops = copy.deepcopy(user)
    _pmodel = _pops.setdefault("model", {})
    if _p.get("model_kind") == "custom":
        _pmodel["provider"] = "custom"
        if _p.get("base_url"):
            _pmodel["base_url"] = _p["base_url"]
        if _p.get("model_default"):
            _pmodel["default"] = _p["model_default"]
        else:
            _pmodel.pop("default", None)
    elif _p.get("model_default"):
        _pmodel["default"] = _p["model_default"]
    if _p.get("terminal_cwd"):
        _pops.setdefault("terminal", {})["cwd"] = _p["terminal_cwd"]
    try:
        _puser = yaml_load(open(os.path.join(_pdir, "config.yaml"))) or {}
    except (FileNotFoundError, YAMLError):
        _puser = {}
    # >>> config-extra
    prune_stale(_puser, _pops)
    # <<< config-extra
    deep_override(_puser, _pops)
    # Re-inject this profile's model.api_key (overrides the inherited default's key)
    _mkey = _penv.get(_p.get("model_api_key_env") or "", "").strip()
    if _mkey:
        _puser.setdefault("model", {})["api_key"] = _mkey
    with open(os.path.join(_pdir, "config.yaml"), "w") as f:
        yaml_dump(_puser, f)
    with open(os.path.join(_pdir, ".env"), "w") as f:
        for _k, _v in _penv.items():
            f.write(f"{_k}={_v}\n")
    # SOUL.md — seed only when absent (never clobber a personality the user edited)
    _soul = str(_p.get("soul") or "").strip()
    _soul_path = os.path.join(_pdir, "SOUL.md")
    if _soul and not os.path.exists(_soul_path):
        with open(_soul_path, "w") as f:
            f.write(_soul + "\n")
    # ownership + perms (whole profile subtree to the runtime uid/gid)
    for _root, _dirs, _files in os.walk(_pdir):
        os.chown(_root, UID, GID)
        for _fn in _files:
            os.chown(os.path.join(_root, _fn), UID, GID)
    os.chmod(os.path.join(_pdir, "config.yaml"), 0o600)
    os.chmod(os.path.join(_pdir, ".env"), 0o600)
# >>> config-extra
if _extra_paths:
    with open(_EXTRA_STATE, "w") as f:
        json.dump(_extra_paths, f)
    os.chown(_EXTRA_STATE, UID, GID)
elif os.path.exists(_EXTRA_STATE):
    os.unlink(_EXTRA_STATE)
# <<< config-extra
