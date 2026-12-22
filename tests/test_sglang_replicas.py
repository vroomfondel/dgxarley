"""Renders the k8s_dgx role defaults to check how `replicas` expands SGLang instances and LiteLLM deployments."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
ROLE = REPO / "roles" / "k8s_dgx"

BIENENELFE = "pdchristian/Bienenelfe-1.1-NVFP4"
QWEN4 = "RadixArk/Qwen4-35B-A3B-NVFP4"
FLAGS = {"enable_vision_model": False, "enable_embedding_model": False}

INSTANCE_VARS = {
    "_inst_key": "{{ _inst_item.key }}",
    "inst": "{{ _sglang_instance_defaults | combine(_inst_item.value) }}",
    "_sglang_active_model": "{{ inst.model }}",
    "_sglang_active_nnodes": "{{ inst.nodes | length }}",
    "_sglang_active_sriov_key": "{{ inst.sriov_key }}",
    "_sglang_active_qsfp_ip_offset": "{{ inst.qsfp_ip_offset }}",
    "_sglang_active_tp": "{{ inst.tp_size | default('') }}",
}
INSTANCE_OUT = {
    "prefix": "{{ inst.prefix }}",
    "nodes": "{{ inst.nodes }}",
    "tp": "{{ sglang_tp | int }}",
    "pp": "{{ sglang_pp | int }}",
    "ips": "{{ _sglang_qsfp_ips if inst.nodes | length > 1 else [] }}",
    "external": "{{ inst.external_enabled }}",
}


def _render(tmp_path: Path, **overrides: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    venv = REPO / ".venv" / "bin" / "ansible-playbook"
    exe = str(venv) if venv.exists() else shutil.which("ansible-playbook")
    if exe is None:
        pytest.skip("ansible-playbook not available")
    role = tmp_path / "roles" / "r"
    (role / "tasks").mkdir(parents=True)
    (role / "defaults").symlink_to(ROLE / "defaults")
    out = tmp_path / "out.json"
    tasks: list[dict[str, Any]] = [
        {
            "ansible.builtin.set_fact": {"_seen": "{{ (_seen | default([])) + [_row] }}"},
            "vars": {**INSTANCE_VARS, "_row": INSTANCE_OUT},
            "loop": "{{ _sglang_instances_effective | dict2items }}",
            "loop_control": {"loop_var": "_inst_item"},
        },
        {
            "ansible.builtin.copy": {
                "dest": str(out),
                "content": "{{ {'instances': _seen, 'litellm': _litellm_apis} | to_json }}",
            },
            "vars": {
                "_litellm_apis": "{%- set o = [] -%}{%- for e in litellm_model_list -%}"
                "{%- set _ = o.append({'name': e.model_name, 'api': e.litellm_params.api_base}) -%}"
                "{%- endfor -%}{{ o }}"
            },
        },
    ]
    (role / "tasks" / "main.yml").write_text(json.dumps(tasks))
    inventory = tmp_path / "hosts.yml"
    inventory.write_text(json.dumps({"all": {"hosts": {"localhost": {"ansible_connection": "local"}}}}))
    (tmp_path / "group_vars").mkdir()
    (tmp_path / "group_vars" / "all").symlink_to(REPO / "group_vars" / "all" / "main")
    profiles = "{{ (lookup('file', p) | from_yaml)._model_profile }}"
    play = [
        {
            "hosts": "localhost",
            "gather_facts": False,
            "pre_tasks": [
                {
                    "ansible.builtin.set_fact": {
                        "sglang_model_profiles": "{{ (sglang_model_profiles | default({})) | combine("
                        + profiles.strip("{} ")
                        + ") }}"
                    },
                    "loop": [str(p) for p in sorted((ROLE / "model_profiles").glob("*.yml"))],
                    "loop_control": {"loop_var": "p"},
                }
            ],
            "roles": ["r"],
        }
    ]
    playbook = tmp_path / "play.yml"
    playbook.write_text(json.dumps(play))
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({**FLAGS, "qsfp_sriov_enabled": True, **overrides}))
    cfg = tmp_path / "ansible.cfg"
    cfg.write_text("[defaults]\n")
    result = subprocess.run(
        [exe, "-i", str(inventory), str(playbook), "-e", f"@{extra}"],
        cwd=tmp_path,
        env={**os.environ, "ANSIBLE_CONFIG": str(cfg), "ANSIBLE_NOCOLOR": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(out.read_text())
    return data["instances"], data["litellm"]


def _apis(litellm: list[dict[str, Any]], model: str) -> list[str]:
    return [e["api"].split("//")[1].split(".")[0] for e in litellm if e["name"] == model]


def test_profile_replicas_expand_default_instance(tmp_path: Path) -> None:
    instances, litellm = _render(tmp_path, sglang_model=BIENENELFE)
    assert [(i["prefix"], i["nodes"], int(i["tp"]), int(i["pp"])) for i in instances] == [
        ("sglang", [1], 1, 1),
        ("sglang-r2", [3], 1, 1),
    ]
    assert [i["external"] for i in instances] == [True, False]
    assert _apis(litellm, BIENENELFE) == ["sglang", "sglang-r2"]


def test_without_replicas_nothing_changes(tmp_path: Path) -> None:
    instances, litellm = _render(tmp_path, sglang_model=QWEN4)
    assert [(i["prefix"], i["nodes"]) for i in instances] == [("sglang", [1, 2, 3, 4])]
    assert _apis(litellm, QWEN4) == ["sglang"]


def test_multi_node_replicas_use_disjoint_qsfp_ips(tmp_path: Path) -> None:
    instances, _ = _render(tmp_path, sglang_model=QWEN4, _sglang_default_instance={"replicas": 2, "tp_size": 2})
    assert [(i["prefix"], i["nodes"], int(i["pp"])) for i in instances] == [
        ("sglang", [1, 2], 1),
        ("sglang-r2", [3, 4], 1),
    ]
    assert len(instances[0]["ips"]) == len(instances[1]["ips"]) == 2
    assert not set(instances[0]["ips"]) & set(instances[1]["ips"])


def test_extra_instance_inherits_profile_replicas(tmp_path: Path) -> None:
    extra = {"elfe": {"model": BIENENELFE, "litellm": True, "external_enabled": False}}
    instances, litellm = _render(tmp_path, sglang_model=QWEN4, sglang_extra_instances=extra)
    assert [i["prefix"] for i in instances] == ["sglang", "sglang-elfe", "sglang-elfe-r2"]
    assert _apis(litellm, BIENENELFE) == ["sglang-elfe", "sglang-elfe-r2"]


def test_instance_nodes_override_profile_replicas(tmp_path: Path) -> None:
    extra = {"elfe": {"model": BIENENELFE, "nodes": [2], "litellm": True}}
    instances, _ = _render(tmp_path, sglang_model=QWEN4, sglang_extra_instances=extra)
    assert [(i["prefix"], i["nodes"]) for i in instances][1:] == [("sglang-elfe", [2])]
