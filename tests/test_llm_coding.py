"""LLM client, prompt, post-processing and report helpers. No real API calls."""

import json

import pytest

from authlens.config import get_settings
from authlens.eval.llm_report import fn_cause, fp_cause, paired_bootstrap
from authlens.extraction.llm_coding import code_document, reliability
from authlens.extraction.postprocess import (
    CodeLists,
    align_granularity,
    check_evidence,
    normalise_format,
    parse_findings,
    process,
)
from authlens.extraction.prompts import EXAMPLES, coding_prompt
from authlens.llm.client import LLMClient, LLMError, QuotaExhausted, RateLimiter

LISTS = CodeLists(
    cms={"dx": {"R50.9", "S02.0XXA", "R40.2410"}, "px": {"BW03ZZZ"}},
    codiesp={"dx": {"R50.9", "S02.0XXA", "S02.0XX", "R40.2410", "R40.241"}, "px": {"BW03"}},
)


def finding(code, kind="dx", evidence="fever", confidence="high"):
    return {
        "type": kind,
        "mention": evidence,
        "evidence": evidence,
        "icd10_code": code,
        "confidence": confidence,
    }


class ApiError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def fake_client(tmp_path, answers):
    """A client whose API returns or raises the given answers in turn."""
    calls = []

    def transport(model, system, user, params):
        calls.append(user)
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return {"text": answer, "input_tokens": 10, "output_tokens": 5, "finish_reason": "stop"}

    client = LLMClient(
        "gemini", get_settings(), cache_dir=tmp_path, transport=transport, sleep=lambda s: None
    )
    return client, calls


def test_cache_makes_reruns_free_and_identical(tmp_path):
    client, calls = fake_client(tmp_path, ['{"findings": []}'])
    first = client.complete("system", "user")
    second = client.complete("system", "user")
    assert len(calls) == 1
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert first.text == second.text
    log = [json.loads(line) for line in client.log_path.read_text("utf-8").splitlines()]
    assert [row["cache_hit"] for row in log] == [False, True]


def test_transient_errors_are_retried(tmp_path):
    errors = [ApiError(429, "requests per minute"), ApiError(503, "overloaded")]
    client, calls = fake_client(tmp_path, [*errors, "{}"])
    assert client.complete("s", "u").text == "{}"
    assert len(calls) == 3


@pytest.mark.parametrize(
    "message",
    ["on requests per day (RPD): Limit 100", "quotaId: GenerateRequestsPerDayPerProject"],
)
def test_daily_quota_stops_at_once(tmp_path, message):
    client, calls = fake_client(tmp_path, [ApiError(429, message)])
    with pytest.raises(QuotaExhausted):
        client.complete("s", "u")
    assert len(calls) == 1


def test_bad_request_is_not_retried(tmp_path):
    client, calls = fake_client(tmp_path, [ApiError(400, "bad schema")])
    with pytest.raises(LLMError):
        client.complete("s", "u")
    assert len(calls) == 1


def test_rate_limiter_spaces_requests_and_tokens():
    now, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(rpm=30, tpm=1000, clock=lambda: now[0], sleep=sleep)
    limiter.wait(600)
    limiter.record(600)
    limiter.wait(600)  # 2 s for the request rate, then until the first 600 tokens expire
    assert slept == [2.0, 58.0]


def test_code_format_and_granularity():
    assert normalise_format(" r509 ", "dx") == "R50.9"
    assert normalise_format("bw03.zzz", "px") == "BW03ZZZ"
    official = LISTS.codiesp["dx"]
    assert align_granularity("S02.0XXA", official) == "S02.0XX"
    assert align_granularity("R40.2410", official) == "R40.2410"  # a digit is not an encounter


def test_process_drops_invalid_and_orders_ties():
    findings = [
        finding("S020XXA", evidence="skull  FRACTURE"),
        finding("Z99.999"),
        finding("R509", confidence="medium"),
        finding("BW03", kind="px", evidence="not in the note"),
        finding("", kind="dx"),
    ]
    done = process(findings, "Skull fracture and fever.", LISTS)
    assert list(done.scores["dx"]) == ["S02.0XX", "R50.9"]
    assert done.scores["dx"]["S02.0XX"] > 0.89 > done.scores["dx"]["R50.9"]
    assert list(done.scores["px"]) == ["BW03"]
    assert list(done.unaligned_dx) == ["S02.0XXA", "R50.9"]
    counts = done.counts
    assert (counts["dx_invalid"], counts["remapped"], counts["malformed"]) == (1, 1, 1)
    assert (counts["codiesp_only"], counts["evidence_exact"]) == (1, 3)


def test_evidence_matching():
    note = "Patient had a  severe\nheadache for two days."
    assert check_evidence("Severe headache", note) == (True, True)
    assert check_evidence("severe headaches for two", note) == (False, True)
    assert check_evidence("chest pain", note) == (False, False)
    assert check_evidence("", note) == (False, False)


def test_parse_findings():
    assert parse_findings('```json\n{"findings": []}\n```') == []
    assert parse_findings("not json") is None
    assert parse_findings('{"other": 1}') is None


def test_parse_failure_is_retried_once_then_empty(tmp_path):
    client, calls = fake_client(tmp_path, ["oops", "oops again"])
    doc = code_document(client, "fever", "en", LISTS)
    assert len(calls) == 2
    assert doc["scores"] == {"dx": {}, "px": {}}
    assert doc["counts"]["parse_failures"] == 1
    assert reliability([doc])["parse_failures"] == 1


def test_prompt_differs_only_in_stated_language():
    system_en, user_en = coding_prompt("note", "en")
    system_es, user_es = coding_prompt("note", "es")
    assert system_en == system_es
    assert "English" in user_en and "Spanish" in user_es
    for _, _, text, rows in EXAMPLES:
        assert all(evidence in text for _, _, evidence, _ in rows)


def test_examples_come_from_train_with_gold_codes():
    from authlens.data.codiesp import load_codiesp, processed_root

    if not (processed_root() / "train.jsonl").exists():
        pytest.skip("CodiEsp not downloaded")
    train = {r["doc_id"]: r for r in load_codiesp("train")}
    for doc_id, _, _, rows in EXAMPLES:
        record = train[doc_id]
        assert all(code in record[f"{kind}_codes"] for kind, _, _, code in rows)


def test_paired_bootstrap():
    same = paired_bootstrap([0.5] * 20, [0.5] * 20)
    assert same["difference"] == 0 and same["p_value"] == 1.0
    better = paired_bootstrap([0.9, 0.8] * 10, [0.1, 0.2] * 10)
    assert better["ci"][0] > 0 and better["p_value"] < 0.01


def test_error_causes():
    assert fn_cause("R50.9", "dx", gold={"R50.9"}, pred=set()) == "missed symptom/sign"
    assert fn_cause("I10", "dx", gold={"I10"}, pred=set()) == "not found"
    assert fn_cause("E11", "dx", gold={"E11"}, pred={"E11.9"}) == "predicted too specific"
    assert fn_cause("E11.9", "dx", gold={"E11.9"}, pred={"E11"}) == "predicted too general"
    assert fp_cause("E11.65", "dx", gold={"E11.9"}, pred={"E11.65"}) == "sibling code"
    assert fp_cause("R50.9", "dx", gold=set(), pred={"R50.9"}, negated=True) == "negated in note"
    assert fp_cause("K29.0", "dx", gold={"K92.0"}, pred={"K29.0"}) == "same chapter, other category"
    assert fp_cause("R50.9", "dx", gold={"I10"}, pred={"R50.9"}) == "no related gold code"
