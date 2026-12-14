"""TREC Clinical Trials tests.

Parser and loader tests use tiny synthetic inputs and always run. Tests on the real processed
files skip when data/processed/trec_ct is absent (as in CI).
"""

import zipfile

import pyarrow.parquet as pq
import pytest

from authlens.data.codiesp import TestSetAccessError
from authlens.data.trec_ct import (
    LABELS,
    YEARS,
    iter_trials,
    load_trec,
    missing_from_corpus,
    parse_age,
    processed_root,
    split_criteria,
    write_trials,
)

names = ["trials.parquet", *(f"topics_{y}.jsonl" for y in YEARS)]
names += [f"qrels_{y}.tsv" for y in YEARS]
has_data = all((processed_root() / name).exists() for name in names)
needs_data = pytest.mark.skipif(not has_data, reason="data/processed/trec_ct is absent")

CRITERIA = """
        Inclusion Criteria:

          -  Age over 18 years with a
             wrapped line

          -  Signed consent

        Exclusion Criteria:

          1. Pregnancy
          2. Exclusion of other causes was not possible
"""

XML = f"""<clinical_study>
  <id_info><nct_id>NCT00000001</nct_id></id_info>
  <brief_title>Short</brief_title>
  <official_title>A long title</official_title>
  <brief_summary><textblock>
     Two
     lines.
  </textblock></brief_summary>
  <condition>Asthma</condition>
  <condition>COPD</condition>
  <eligibility>
    <criteria><textblock>{CRITERIA}</textblock></criteria>
    <gender>All</gender>
    <minimum_age>6 Months</minimum_age>
    <maximum_age>N/A</maximum_age>
  </eligibility>
</clinical_study>"""


def test_split_criteria():
    inclusion, exclusion, status = split_criteria(CRITERIA)
    assert status == "ok"
    assert inclusion == ["Age over 18 years with a wrapped line", "Signed consent"]
    assert exclusion == ["Pregnancy", "Exclusion of other causes was not possible"]


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("", "empty"),
        ("Adults with asthma.", "no_heading"),
        ("Inclusion and Exclusion Criteria:\n\n - x", "no_heading"),
        ("Inclusion Criteria:\n\n - x", "inclusion_only"),
        ("Exclusion Criteria:\n\n - x", "exclusion_only"),
        ("INCLUSION: adults\n\nEXCLUSION: children", "ok"),
        ("\u0130nclusion Criteria: adults\n\nExclusion Criteria: children", "ok"),
        ("Inclusion\n\n- a\n\nExclusion Criteria.\n\n- b", "ok"),
        ("Inclusion Criteria:\n\n- meets all\n  exclusion criteria.", "inclusion_only"),
        ("Key Inclusion Criteria\n\n- a\n\nKey Exclusion Criteria for Part 1:\n\n- b", "ok"),
    ],
)
def test_split_status(text, status):
    assert split_criteria(text)[2] == status


@pytest.mark.parametrize(
    ("text", "years"),
    [("18 Years", 18.0), ("1 Year", 1.0), ("6 Months", 0.5), ("N/A", None), (None, None)],
)
def test_parse_age(text, years):
    assert parse_age(text) == years


def test_trials_stream_from_zip_to_parquet(tmp_path):
    archive = tmp_path / "part.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("a/NCT00000001.xml", XML)
        bundle.writestr("a/NCT00000002.xml", XML.replace("NCT00000001", "NCT00000002"))
    out = tmp_path / "trials.parquet"
    assert write_trials(iter_trials([archive]), out, batch_size=1) == {"ok": 2}
    first = pq.read_table(out).to_pylist()[0]
    assert first["title"] == "A long title"
    assert first["brief_summary"] == "Two lines."
    assert first["conditions"] == ["Asthma", "COPD"]
    assert (first["gender"], first["min_age"], first["max_age"]) == ("All", 0.5, None)


def test_2022_needs_the_flag(tmp_path):
    with pytest.raises(TestSetAccessError):
        load_trec(2022, processed_dir=tmp_path)
    with pytest.raises(ValueError, match="Unknown year"):
        load_trec(2023, processed_dir=tmp_path)


def test_missing_from_corpus():
    qrels = [{"topic_id": "1", "nct_id": "A"}, {"topic_id": "1", "nct_id": "B"}]
    assert missing_from_corpus(qrels, {"A"}) == [("1", "B")]


@needs_data
@pytest.mark.parametrize("year", YEARS)
def test_real_labels(year):
    data = load_trec(year, allow_test=True)
    assert {q["label"] for q in data["qrels"]} <= set(LABELS)
    assert {q["topic_id"] for q in data["qrels"]} <= {t["topic_id"] for t in data["topics"]}


@needs_data
@pytest.mark.parametrize("year", YEARS)
def test_real_qrels_are_in_corpus(year):
    table = pq.read_table(processed_root() / "trials.parquet", columns=["nct_id"])
    qrels = load_trec(year, allow_test=True)["qrels"]
    missing = missing_from_corpus(qrels, set(table["nct_id"].to_pylist()))
    assert not missing, f"{len(missing)} judged trials missing, e.g. {missing[:5]}"
