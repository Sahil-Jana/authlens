import json
import sys

import pytest

from authlens.config import REPO_ROOT
from authlens.llm.client import LLMClient

sys.path.insert(0, str(REPO_ROOT / "app"))
engine = pytest.importorskip("engine")


def fake_client(tmp_path, answer: dict) -> LLMClient:
    def transport(model, system, user, params):
        return {
            "text": json.dumps(answer),
            "input_tokens": 100,
            "output_tokens": 50,
            "finish_reason": "STOP",
        }

    settings = engine.make_settings("not-a-key", tmp_path)
    return LLMClient("gemini", settings, cache_dir=tmp_path, transport=transport, sleep=lambda s: 0)


@pytest.fixture(scope="module")
def lookup():
    return engine.Lookup()


def test_code_note_validates_and_describes(tmp_path, lookup):
    note = "Patient has type 2 diabetes mellitus and a fractured right femur."
    findings = [
        {"type": "dx", "mention": "diabetes", "evidence": "type 2 diabetes mellitus",
         "icd10_code": "E11.9", "confidence": "high"},
        {"type": "dx", "mention": "made up", "evidence": "fractured", "icd10_code": "Z99.999",
         "confidence": "low"},
    ]  # fmt: skip
    result = engine.code_note(fake_client(tmp_path, {"findings": findings}), note, lookup)
    assert [c["code"] for c in result["codes"]] == ["E11.9"]
    assert "diabetes" in result["codes"][0]["description"].lower()
    assert [d["code"] for d in result["dropped"]] == ["Z99.999"]
    assert result["input_tokens"] == 100


def test_parse_criteria_sections():
    inc, exc = engine.parse_criteria(
        "Inclusion criteria:\n1. Age 18+\n2) Diagnosis X\nExclusion criteria:\n- Pregnant\n"
    )
    assert inc == ["Age 18+", "Diagnosis X"]
    assert exc == ["Pregnant"]


def test_check_criteria_rule_and_review_flag(tmp_path):
    answer = {
        "criteria": [
            {"id": 1, "kind": "inclusion", "verdict": "met", "evidence": "age 40", "reason": "x"},
            {"id": 2, "kind": "inclusion", "verdict": "insufficient_evidence",
             "evidence": None, "reason": "y"},
        ],
        "overall": "eligible",
        "overall_reason": "z",
    }  # fmt: skip
    result = engine.check_criteria(fake_client(tmp_path, answer), "age 40", "1. a\n2. b")
    assert result["decision"] == "eligible"
    assert result["needs_review"] is True
    assert "Denied" not in engine.decision_text(result)


def test_highlight_escapes_and_marks():
    html = engine.highlight("a <b> fever today", [("fever", "R50.9")])
    assert "&lt;b&gt;" in html
    assert "<mark" in html


def test_daily_quota():
    quota = engine.Quota(daily_limit=2)
    assert [quota.take_daily() for _ in range(3)] == [True, True, False]
