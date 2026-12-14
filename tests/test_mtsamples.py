"""MTSamples tests.

Cleaning runs on a tiny synthetic frame and the committed app/demo_notes.jsonl is always
checked. Tests on the processed files skip when they are absent (as in CI).
"""

import pandas as pd
import pytest

from authlens.data.mtsamples import (
    APP_DEMO_PATH,
    DEMO_GROUPS,
    MAX_WORDS,
    MIN_WORDS,
    clean,
    demo_group,
    processed_root,
    read_jsonl,
    select_demo,
    word_count,
)

NOTES = processed_root() / "notes.jsonl"


def assert_no_empty_or_duplicate_texts(records):
    texts = [r["text"] for r in records]
    assert all(t.strip() for t in texts)
    assert len(set(texts)) == len(texts)


def test_clean():
    frame = pd.DataFrame(
        {
            "medical_specialty": [" Surgery", " Orthopedic", " Surgery", " Radiology"],
            "sample_name": ["a", "b", "c", "d"],
            "description": ["x", None, "y", "z"],
            "transcription": [" knee repair ", "knee repair", None, "   "],
        }
    )
    records, counts = clean(frame)
    assert list(counts.values()) == [4, 2, 1]
    assert records[0]["text"] == "knee repair"
    assert records[0]["specialties"] == ["Surgery", "Orthopedic"]
    assert demo_group(records[0]) == "orthopedics"


def test_select_demo_limits_and_seed():
    lengths = [MIN_WORDS - 1, MIN_WORDS, MAX_WORDS, MAX_WORDS + 1]
    records = [
        {"note_id": str(i), "specialties": ["Surgery"], "text": "w " * n}
        for i, n in enumerate(lengths)
    ]
    assert [r["note_id"] for r in select_demo(records, seed=1)] == ["1", "2"]
    assert select_demo(records, seed=1, per_group=1) == select_demo(records, seed=1, per_group=1)


def test_committed_demo_set():
    demo = read_jsonl(APP_DEMO_PATH)
    assert len(demo) == 30
    assert {demo_group(r) for r in demo} == set(DEMO_GROUPS)
    assert all(MIN_WORDS <= word_count(r["text"]) <= MAX_WORDS for r in demo)
    assert_no_empty_or_duplicate_texts(demo)


@pytest.mark.skipif(not NOTES.exists(), reason="data/processed/mtsamples is absent")
def test_real_notes():
    notes = read_jsonl(NOTES)
    assert_no_empty_or_duplicate_texts(notes)
    by_id = {r["note_id"]: r for r in notes}
    assert all(by_id[r["note_id"]] == r for r in read_jsonl(APP_DEMO_PATH))
