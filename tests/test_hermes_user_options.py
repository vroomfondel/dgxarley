"""Rendering of the per-user Hermes options node_selector, tolerations and skills_sources."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from jinja2 import Environment

TEMPLATES = Path(__file__).resolve().parents[1] / "roles" / "k8s_infra" / "templates" / "hermes"


def _env() -> Environment:
    env = Environment(trim_blocks=True, keep_trailing_newline=True)
    env.filters["to_json"] = json.dumps
    return env


def _placement(item: dict[str, Any]) -> str:
    text = (TEMPLATES / "hermes_agent_deployment.yaml.j2").read_text()
    start = text.index("{% if item.node_selector")
    end = text.index("      securityContext:", start)
    return _env().from_string(text[start:end]).render(item=item)


def test_placement_defaults_to_the_master() -> None:
    assert _placement({}) == "      nodeSelector:\n        node-role: k3smaster\n"


def test_placement_overrides() -> None:
    item = {"node_selector": {"kubernetes.io/hostname": "n1"}, "tolerations": [{"operator": "Exists"}]}
    assert yaml.safe_load(_placement(item)) == {
        "nodeSelector": item["node_selector"],
        "tolerations": item["tolerations"],
    }


@pytest.mark.parametrize(
    ("selection", "expected"),
    [(None, ["a", "b"]), (["b"], ["b"])],
)
def test_skills_sources_limits_the_sources(selection: list[str] | None, expected: list[str]) -> None:
    item: dict[str, Any] = {"username": "u", "uid": 1, "gid": 1}
    if selection is not None:
        item["skills_sources"] = selection
    sources = [{"type": "files", "name": n} for n in ("a", "b")]
    out = (
        _env()
        .from_string((TEMPLATES / "hermes_skills_spec.json.j2").read_text())
        .render(
            item=item,
            _hermes_skill_srcs=sources,
            _hermes_skill_offered={"a": ["x"], "b": ["y"]},
            hermes_skill_roles={},
            hermes_skills_timeout=300,
        )
    )
    assert [s["name"] for s in json.loads(out)["spec"]["sources"]] == expected
