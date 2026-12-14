"""Stage 6 submission pack verification."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_expanded_dataset_sizes_and_test_pairs():
    expanded = ROOT / "dataset" / "expanded"
    assert len(list((expanded / "categories").glob("*.json"))) == 5
    assert len(list((expanded / "merchants").glob("*.json"))) == 50
    assert len(list((expanded / "customers").glob("*.json"))) == 200
    assert len(list((expanded / "triggers").glob("*.json"))) == 100

    pairs = json.loads((expanded / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]
    assert len(pairs) == 30


def test_submission_jsonl_has_exact_format_and_ids():
    lines = [
        json.loads(line)
        for line in (ROOT / "submission.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 30

    required = {"test_id", "body", "cta", "send_as", "suppression_key", "rationale"}
    assert [line["test_id"] for line in lines] == [f"T{i:02d}" for i in range(1, 31)]
    for line in lines:
        assert set(line) == required
        assert line["body"].strip()
        assert line["cta"] in {"open_ended", "binary_yes_no", "multi_choice_slot", "none"}
        assert line["send_as"] in {"vera", "merchant_on_behalf"}
        assert line["suppression_key"]
        assert line["rationale"].strip()


def test_submission_artifacts_exist_and_readme_is_present():
    assert (ROOT / "bot.py").is_file()
    assert (ROOT / "README.md").is_file()
    assert (ROOT / "dataset" / "expanded" / "test_pairs.json").is_file()


def test_requirements_are_server_dependencies_only():
    lines = {
        line.strip().lower()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert lines == {"fastapi>=0.115.0", "uvicorn>=0.30.0", "pydantic>=2.0.0"}
