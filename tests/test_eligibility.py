"""M3b eligibility: prompt, parsing, decision rules, sampling, metrics. The LLM is mocked."""

import json

from authlens.config import get_settings
from authlens.eval.eligibility_metrics import (
    bootstrap_accuracy_ci,
    evaluate_decisions,
    evidence_stats,
    exact_match,
    fuzzy_match,
    scores,
)
from authlens.llm.client import LLMClient
from authlens.matching.eligibility import (
    cap_criteria,
    decide,
    judge_pair,
    parse_judgment,
    stratified_sample,
)
from authlens.matching.eligibility_stats import decisions
from authlens.matching.prompts import eligibility_prompt


def answer(verdicts, overall="eligible"):
    """verdicts: list of (verdict, evidence) for criteria 1..N."""
    return json.dumps(
        {
            "criteria": [
                {"id": i, "kind": "inclusion", "verdict": v, "evidence": e, "reason": "r"}
                for i, (v, e) in enumerate(verdicts, start=1)
            ],
            "overall": overall,
            "overall_reason": "because",
        }
    )


def fake_client(tmp_path, texts):
    """A client whose transport returns the given texts in turn and counts calls."""
    calls = []

    def transport(model, system, user, params):
        calls.append(user)
        text = texts[min(len(calls), len(texts)) - 1]
        return {"text": text, "input_tokens": 10, "output_tokens": 5, "finish_reason": "STOP"}

    client = LLMClient(
        "gemini", get_settings(), cache_dir=tmp_path, transport=transport, sleep=lambda s: None
    )
    client.limiter.wait = lambda tokens: None
    return client, calls


def test_prompt_numbers_criteria_and_states_rules():
    system, user = eligibility_prompt("A 40 year old man.", ["Age >= 18", "Male"], ["Pregnant"])
    assert "1. [inclusion] Age >= 18" in user and "3. [exclusion] Pregnant" in user
    assert (
        "insufficient_evidence" in system and "verbatim" in system.lower()
    ) or "character" in system


def test_parse_judgment_validates_and_takes_kind_from_numbering():
    text = answer([("met", "a"), ("not_met", None), ("bogus", None)])
    j = parse_judgment(text, n_inclusion=1, n_total=4)
    assert [c["id"] for c in j["criteria"]] == [1, 2]  # bogus verdict dropped
    assert [c["kind"] for c in j["criteria"]] == ["inclusion", "exclusion"]
    assert j["missing"] == 2
    assert parse_judgment("not json", 1, 2) is None
    assert parse_judgment('{"criteria": [], "overall": "maybe"}', 1, 2) is None


def test_decision_rules():
    def crit(*verdicts):
        return [{"id": i, "verdict": v} for i, v in enumerate(verdicts, start=1)]

    # 2 inclusion + 1 exclusion
    ok = crit("met", "met", "not_met")
    assert decide(ok, 2, 3, strict=False) == decide(ok, 2, 3, strict=True) == "eligible"
    assert decide(crit("not_met", "met", "not_met"), 2, 3, strict=False) == "excluded"
    assert decide(crit("met", "met", "met"), 2, 3, strict=False) == "excluded"
    unknown_inc = crit("met", "insufficient_evidence", "not_met")
    assert decide(unknown_inc, 2, 3, strict=False) == "eligible"
    assert decide(unknown_inc, 2, 3, strict=True) == "excluded"
    unknown_exc = crit("met", "met", "insufficient_evidence")
    assert decide(unknown_exc, 2, 3, strict=True) == "eligible"  # only inclusion is strict
    assert decide(crit("met", "met"), 2, 3, strict=True) == "eligible"  # skipped exclusion
    assert decide(crit("met"), 2, 3, strict=True) == "excluded"  # skipped inclusion = insufficient


def test_decisions_from_one_output_and_unparsed_pair():
    judgment = parse_judgment(
        answer([("met", "q"), ("insufficient_evidence", None)], "excluded"), 2, 2
    )
    row = {"judgment": judgment, "n_inclusion": 2, "n_exclusion": 0}
    assert decisions(row) == {
        "D0_always_eligible": "eligible",
        "D1_model_overall": "excluded",
        "D2_rule": "eligible",
        "D3_strict_rule": "excluded",
    }
    assert set(decisions({"judgment": None, "n_inclusion": 1, "n_exclusion": 1}).values()) == {
        "eligible"
    }


def test_judge_pair_retries_once_then_uses_cache(tmp_path):
    good = answer([("met", "x")])
    client, calls = fake_client(tmp_path, ["garbage", good])
    first = judge_pair(client, "patient x", ["Age"], [])
    assert first["parse_retries"] == 1 and first["judgment"]["overall"] == "eligible"
    assert first["input_tokens"] == 20 and len(calls) == 2
    judge_pair(client, "patient x", ["Age"], [])
    assert len(calls) == 2  # both attempts cached


def test_cap_criteria_keeps_document_order():
    inc, exc, cut = cap_criteria([str(i) for i in range(20)], [str(i) for i in range(10)])
    assert (len(inc), len(exc), cut) == (20, 5, True)
    assert cap_criteria(["a"], ["b"]) == (["a"], ["b"], False)


def test_stratified_sample_balanced_spread_and_seeded():
    qrels = [
        {"topic_id": str(t), "nct_id": f"N{t}_{i}_{lab}", "label": lab}
        for t in range(10)
        for i in range(5)
        for lab in (1, 2)
    ]
    usable = {q["nct_id"] for q in qrels if q["nct_id"] != "N0_0_1"}
    a = stratified_sample(qrels, usable, per_class=20, seed=42)
    assert a == stratified_sample(qrels, usable, per_class=20, seed=42)
    assert sum(p["label"] == 2 for p in a) == sum(p["label"] == 1 for p in a) == 20
    for label in (1, 2):  # 20 pairs over 10 topics: two per topic when spread evenly
        counts = [
            sum(p["topic_id"] == str(t) and p["label"] == label for p in a) for t in range(10)
        ]
        assert max(counts) == 2 and min(counts) == 2
    assert all(p["nct_id"] in usable for p in a)


def test_scores_and_confusion():
    gold = ["excluded", "excluded", "eligible", "eligible"]
    pred = ["excluded", "eligible", "excluded", "eligible"]
    s = scores(gold, pred)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 1, 1)
    assert s["accuracy"] == 0.5 and s["balanced_accuracy"] == 0.5 and s["f1"] == 0.5
    always = scores(gold, ["eligible"] * 4)
    assert always["recall"] == 0 and always["f1"] == 0 and always["balanced_accuracy"] == 0.5
    low, high = bootstrap_accuracy_ci(gold, pred)
    assert 0 <= low <= 0.5 <= high <= 1
    assert evaluate_decisions(gold, pred)["n"] == 4


def test_evidence_matching():
    patient = "He is a 57-year-old man with  abdominal pain,\nand vomiting."
    assert exact_match("abdominal pain, and vomiting", patient)
    assert not exact_match("Abdominal pain and vomiting", patient)
    assert fuzzy_match("abdominal pain and vomiting", patient)
    assert fuzzy_match("57 year old man with abdominal pain", patient)
    assert not fuzzy_match("history of myocardial infarction", patient)
    stats = evidence_stats([("abdominal pain", patient), (None, patient), ("chest pain", patient)])
    assert stats["quotes"] == 2 and stats["exact"] == 1 and stats["fuzzy"] == 1
