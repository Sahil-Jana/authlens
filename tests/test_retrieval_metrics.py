import math

from authlens.eval.retrieval_metrics import (
    bootstrap_ci,
    judged_at_k,
    ndcg_at_k,
    paired_tests,
    per_topic_metrics,
    precision_at_k,
    recall_at_k,
)

QRELS = {"a": 2, "b": 1, "c": 0, "d": 2}
RANK = ["c", "a", "x", "b"]  # c not relevant, a eligible, x unjudged, b excluded


def test_ndcg_hand_computed():
    dcg = 0 + 2 / math.log2(3) + 0 + 1 / math.log2(5)
    idcg = 2 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(RANK, QRELS, 10), dcg / idcg)


def test_precision_recall_judged():
    assert precision_at_k(RANK, QRELS, 4, 2) == 0.25
    assert precision_at_k(RANK, QRELS, 4, 1) == 0.5
    assert recall_at_k(RANK, QRELS, 100) == 0.5  # a of {a, d}
    assert recall_at_k(RANK, {"a": 1}, 100) is None
    assert judged_at_k(RANK, QRELS, 4) == 0.75


def test_perfect_ranking_and_missing_run():
    assert ndcg_at_k(["a", "d", "b", "c"], QRELS) == 1.0
    assert per_topic_metrics({}, {"t": QRELS})["t"]["ndcg@10"] == 0.0


def test_bootstrap_and_paired():
    lo, hi = bootstrap_ci([0.2, 0.4, 0.6], n_boot=500)
    assert 0.2 <= lo <= 0.4 <= hi <= 0.6
    res = paired_tests([0.1] * 20, [0.3] * 20, n_boot=500)
    assert math.isclose(res["mean_diff"], 0.2) and res["p_value"] < 0.01
