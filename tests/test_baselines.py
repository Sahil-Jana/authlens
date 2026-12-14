"""Baseline and ICD-10 parser tests on tiny synthetic data."""

from collections import Counter

import pandas as pd

from authlens.data.icd10 import coverage, parse_order_file
from authlens.extraction.baselines import (
    DictionaryMatcher,
    dictionary_baseline,
    frequency_baseline,
    tfidf_baseline,
)


def records(n: int, prefix: str = "t") -> list[dict]:
    """Alternating kidney and lung notes, each with its own code."""
    kinds = [("renal kidney stone", "N20.0"), ("lung cough pneumonia", "J18.9")]
    return [
        {"doc_id": f"{prefix}{i}", "text_en": kinds[i % 2][0], "dx_codes": [kinds[i % 2][1]]}
        for i in range(n)
    ]


def test_parse_order_file(tmp_path):
    line = "{:05d} {:<7} {} {:<60} {}\n"
    path = tmp_path / "order.txt"
    path.write_text(
        line.format(1, "A00", 0, "Cholera", "Cholera")
        + line.format(2, "A000", 1, "Cholera short", "Cholera due to Vibrio cholerae"),
        encoding="utf-8",
    )
    table = parse_order_file(path, "cm")
    assert table.code.tolist() == ["A00", "A00.0"]
    assert table.billable.tolist() == [False, True]
    assert table.description[1] == "Cholera due to Vibrio cholerae"
    assert parse_order_file(path, "pcs").code.tolist() == ["A00", "A000"]


def test_coverage_exact_and_prefix():
    gold = Counter({"BW03": 2, "0TT00ZZ": 1})
    listed = {"BW03ZZZ", "0TT00ZZ"}
    assert coverage(gold, listed)["occurrences_found"] == 1
    assert coverage(gold, listed, prefix=4)["missing"] == []


def test_frequency_baseline_picks_top_k():
    output = frequency_baseline(records(20), records(2, "d"), "dx")
    assert output.params["k"] == 2
    assert output.pred["d0"] == {"N20.0", "J18.9"}


def test_tfidf_baseline_learns_the_toy_task():
    output = tfidf_baseline(records(20), records(2, "d"), "dx", c_values=(10.0,))
    assert output.pred == {"d0": {"N20.0"}, "d1": {"J18.9"}}


def test_dictionary_matching_finds_unseen_codes():
    table = pd.DataFrame(
        {
            "code": ["N20.0", "J18.9", "R50.9", "R50.8"],
            "description": [
                "Calculus of kidney",
                "Pneumonia, unspecified organism",
                "Fever, unspecified",
                "Other fever",
            ],
        }
    )
    matcher = DictionaryMatcher(table)
    found = matcher.candidates("Fever today.\nThe kidney had a calculus.")
    # Both fever codes match fully; the "unspecified" one is ranked first.
    assert [code for code, _ in found] == ["N20.0", "R50.9", "R50.8"]
    # Terms spread over different lines do not add up.
    assert dict(matcher.candidates("calculus\nkidney"))["N20.0"] == 0.5

    train = [{"doc_id": "t", "text_en": "calculus of the kidney", "dx_codes": ["N20.0"]}]
    docs = [{"doc_id": "d", "text_en": "Fever."}]
    assert dictionary_baseline(train, docs, "dx", table).pred["d"] == {"R50.9"}
