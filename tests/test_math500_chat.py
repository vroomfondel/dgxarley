"""Tests for dgxarley.integration.math500_chat."""

import json
from pathlib import Path

import pytest

from dgxarley.integration.math500_chat import is_equiv, last_boxed, strip_string, summarize, to_float


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so \\boxed{42}", "42"),
        ("first \\boxed{1} then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
        ("\\fbox{x^{2}}", "x^{2}"),
        ("no box here", None),
        ("\\boxed{unbalanced", None),
    ],
)
def test_last_boxed(text: str, expected: str | None) -> None:
    assert last_boxed(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\\dfrac{1}{2}", "\\frac{1}{2}"),
        ("\\frac12", "\\frac{1}{2}"),
        ("3/4", "\\frac{3}{4}"),
        ("0.5", "\\frac{1}{2}"),
        ("\\left( 1, 2 \\right)", "(1,2)"),
        ("90^\\circ", "90"),
        ("x = 5", "5"),
        ("\\text{east}", "east"),
        ("\\sqrt2", "\\sqrt{2}"),
        ("50\\%", "50"),
        (".25", "0.25"),
    ],
)
def test_strip_string(text: str, expected: str) -> None:
    assert strip_string(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("\\frac{1}{4}", 0.25), ("-\\frac{3}{2}", -1.5), ("1,000", 1000.0), ("\\frac{1}{0}", None), ("x", None)],
)
def test_to_float(text: str, expected: float | None) -> None:
    assert to_float(text) == expected


@pytest.mark.parametrize(
    ("pred", "gt", "expected"),
    [
        ("\\dfrac{1}{2}", "\\frac{1}{2}", True),
        ("0.25", "\\frac{1}{4}", True),
        ("x = 7", "7", True),
        ("8", "7", False),
        (None, "7", False),
    ],
)
def test_is_equiv(pred: str | None, gt: str, expected: bool) -> None:
    assert is_equiv(pred, gt) is expected


def test_summarize_counts_status_and_levels(tmp_path: Path) -> None:
    rows = [
        {"id": 0, "level": 1, "gt": "1", "pred": "1", "status": "correct", "start": 0.0, "end": 2.0, "latency": 2.0},
        {"id": 1, "level": 1, "gt": "2", "pred": "3", "status": "wrong", "start": 0.0, "end": 4.0, "latency": 4.0},
        {"id": 2, "level": 5, "gt": "4", "status": "truncated", "start": 1.0, "end": 6.0, "latency": 5.0},
    ]
    for row in rows:
        row["completion_tokens"] = 100
    path = tmp_path / "run.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    rep = summarize(str(path))
    assert rep["n"] == 3
    assert rep["status"] == {"correct": 1, "wrong": 1, "truncated": 1}
    assert rep["by_level"] == {"1": "1/2", "5": "0/1"}
    assert rep["completion_tokens"] == 300
    assert [f["id"] for f in rep["failures"]] == [1, 2]
