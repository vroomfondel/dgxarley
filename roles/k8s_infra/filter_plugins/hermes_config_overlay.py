"""Filter deep-merging free config keys over the rendered Hermes config.yaml."""

import json
from collections.abc import Callable
from typing import Any

import yaml

# hermes_merge_config.py reads this first line to delete keys that were dropped from the overlays.
PATHS_HEADER = "# config-extra-paths: "


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def _leaf_paths(tree: dict[str, Any], prefix: tuple[str, ...] = ()) -> list[list[str]]:
    paths: list[list[str]] = []
    for key, value in tree.items():
        if isinstance(value, dict):
            paths += _leaf_paths(value, (*prefix, key))
        else:
            paths.append([*prefix, key])
    return paths


def hermes_config_overlay(rendered: str, *overlays: dict[str, Any] | None) -> str:
    """Return ``rendered`` with ``overlays`` merged over it in order, unchanged when all are empty."""
    extra: dict[str, Any] = {}
    for overlay in overlays:
        if not overlay:
            continue
        if not isinstance(overlay, dict):
            raise TypeError(f"hermes config extras must be a dict, got {type(overlay).__name__}")
        _merge(extra, json.loads(json.dumps(overlay)))
    if not extra:
        return rendered
    config = yaml.safe_load(rendered) or {}
    paths = json.dumps(sorted(_leaf_paths(extra)))
    _merge(config, extra)
    body = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=4096)
    return f"{PATHS_HEADER}{paths}\n{body}"


class FilterModule:
    """Ansible filter plugin entry point."""

    def filters(self) -> dict[str, Callable[..., Any]]:
        return {"hermes_config_overlay": hermes_config_overlay}
