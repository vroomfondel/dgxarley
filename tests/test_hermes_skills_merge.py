"""The init-skills merge script skips a failing source and keeps its installed skills, unless the source is required."""

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1] / "roles" / "k8s_infra" / "templates" / "hermes" / "hermes_skills_merge.py.j2"
)


def _skill(root: Path, name: str) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "SKILL.md").write_text(name)


def _run(tmp_path: Path, required: bool) -> subprocess.CompletedProcess[str]:
    code = SCRIPT.read_text().replace("{% raw %}", "").replace("{% endraw %}", "")
    for const, name in (("STAGE", "stage"), ("PENDING", "pending"), ("SRC", "src"), ("FAILED", "failed")):
        start = code.index(f'\n{const} = "') + 1
        code = code[:start] + f"{const} = {str(tmp_path / name)!r}" + code[code.index("\n", start) :]
    (tmp_path / "failed").mkdir()
    (tmp_path / "failed" / "bad").write_text("command exited with status 1\n")
    _skill(tmp_path / "work", "new")
    home = tmp_path / "home" / "skills"
    _skill(home, "from-bad")
    _skill(home, "dropped")
    (home / ".ops-skills").write_text("dropped\nfrom-bad\n")
    (home / ".ops-skills-sources").write_text("dropped\tgood\nfrom-bad\tbad\n")
    common = {"type": "command", "base": None, "skills": None, "roles_file": "", "timeout": 30}
    spec = {
        "role": "",
        "role_names": [],
        "role_in_map": False,
        "uid": os.getuid(),
        "gid": os.getgid(),
        "profiles": [],
        "sources": [
            {**common, "name": "bad", "skills_dir": str(tmp_path / "gone"), "required": required},
            {**common, "name": "good", "skills_dir": str(tmp_path / "work"), "required": False},
        ],
    }
    env = {**os.environ, "SKILLS_SPEC": json.dumps(spec), "HERMES_HOME": str(tmp_path / "home")}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)


def test_failing_source_is_skipped(tmp_path: Path) -> None:
    result = _run(tmp_path, required=False)
    home = tmp_path / "home" / "skills"
    assert result.returncode == 0, result.stderr
    assert "WARNING: source bad failed: command exited with status 1" in result.stderr
    assert sorted(p.name for p in home.iterdir() if p.is_dir()) == ["from-bad", "new"]
    assert (home / ".ops-skills").read_text() == "from-bad\nnew\n"
    assert "\tbad\t" in (home / ".ops-skills-failed").read_text()


def test_required_source_blocks(tmp_path: Path) -> None:
    result = _run(tmp_path, required=True)
    assert result.returncode == 1
    assert "required source bad failed" in result.stderr
    assert (tmp_path / "home" / "skills" / "dropped").is_dir()
