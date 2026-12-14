"""Metric tests on tiny hand-made examples with known answers."""

import numpy as np
import pytest

from authlens.eval.coding_metrics import bootstrap_f1, chapter_of, evaluate, ranked

# d1: 1 hit (A00), 1 false positive (C00), 1 miss (B00). d2: 1 hit (B00).
GOLD = {"d1": {"A00", "B00"}, "d2": {"B00"}}
PRED = {"d1": {"a00": 0.9, "c00": 0.8}, "d2": {"b00": 0.7}}


def test_micro_macro_and_map():
    result = evaluate(GOLD, PRED, {"A00", "B00"})
    assert (result["precision"], result["recall"]) == pytest.approx((2 / 3, 2 / 3))
    assert result["f1"] == pytest.approx(2 / 3)
    # Codes in gold: A00 (F1 1), B00 (1 hit, 1 miss: F1 2/3). C00 is not in gold.
    assert result["macro_f1"] == pytest.approx((1 + 2 / 3) / 2)
    # AP(d1) = 1/2, AP(d2) = 1.
    assert result["map"] == pytest.approx(0.75)


def test_map_uses_rank_order():
    gold = {"d": {"B"}}
    assert evaluate(gold, {"d": {"A": 0.9, "B": 0.1}}, set())["map"] == pytest.approx(0.5)
    assert evaluate(gold, {"d": {"A": 0.1, "B": 0.9}}, set())["map"] == pytest.approx(1.0)
    ranking = {"d": {"B": 1.0, "A": 0.5}}
    result = evaluate(gold, {"d": set()}, set(), ranking=ranking)
    assert (result["map"], result["f1"]) == (1.0, 0.0)


def test_map_denominators():
    # "none" has no gold codes: it counts as 0 in the official average when it has predictions.
    gold = {"d": {"A"}, "none": set()}
    result = evaluate(gold, {"d": {"A"}, "none": {"B"}}, set())
    assert (result["map"], result["map_gold_docs"]) == (0.5, 1.0)
    # A gold document without predictions is left out of the official average only.
    gold = {"d": {"A"}, "e": {"A"}}
    result = evaluate(gold, {"d": {"A"}}, set())
    assert (result["map"], result["map_gold_docs"]) == (1.0, 0.5)


def test_seen_unseen_split():
    result = evaluate(GOLD, PRED, {"A00"})
    assert result["seen"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "gold": 1, "predicted": 1}
    assert result["unseen"]["gold"] == 2
    assert result["unseen"]["recall"] == pytest.approx(0.5)
    assert result["unseen"]["precision"] == pytest.approx(0.5)


def test_errors_and_chapters():
    result = evaluate(GOLD, PRED, set())
    assert result["errors"] == {"false_negatives": [("B00", 1)], "false_positives": [("C00", 1)]}
    infectious = result["chapters"]["01 Infectious and parasitic"]
    assert (infectious["gold"], infectious["recall"]) == (3, pytest.approx(2 / 3))
    assert result["chapters"]["02 Neoplasms"]["gold"] == 0


def test_px_truncation():
    gold = {"d": {"BW03", "0TT00ZZ"}}
    result = evaluate(gold, {"d": {"BW03ZZZ", "0TT00ZZ"}}, set(), code_type="px")
    assert result["f1"] == pytest.approx(0.5)
    assert result["trunc4"]["f1"] == pytest.approx(1.0)
    assert result["trunc4"]["map"] == pytest.approx(1.0)
    assert "chapters" not in result


def test_truncation_merges_codes_keeping_the_best_score():
    gold = {"d": {"0TT0"}}
    ranking = {"d": {"0TT00ZZ": 0.1, "BW03ZZZ": 0.5, "0TT04ZZ": 0.9}}
    result = evaluate(gold, ranking, set(), code_type="px")
    assert result["trunc4"]["map"] == pytest.approx(1.0)


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    counts = np.array([(1, 0, 0), (0, 1, 1), (2, 1, 0), (0, 0, 1)])
    low, high = bootstrap_f1(counts, 1000, seed=1)
    assert (low, high) == bootstrap_f1(counts, 1000, seed=1)
    assert 0 <= low <= 0.6 <= high <= 1
    assert bootstrap_f1(np.array([(1, 0, 0)] * 3), 100, seed=1) == (1.0, 1.0)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        evaluate(GOLD, {"other": {"A00"}}, set())
    with pytest.raises(ValueError):
        evaluate(GOLD, PRED, set(), code_type="xx")


@pytest.mark.parametrize(
    ("code", "chapter"),
    [("D49.0", "02"), ("D50", "03"), ("H59.0", "07"), ("H60", "08"), ("T88.7", "19")],
)
def test_chapter_boundaries(code, chapter):
    assert chapter_of(code).startswith(chapter)


def test_ties_are_ranked_by_code():
    assert ranked({"B": 1.0, "A": 1.0, "C": 2.0}) == ["C", "A", "B"]
