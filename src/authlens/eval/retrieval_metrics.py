"""TREC Clinical Trials retrieval metrics.

`run` maps topic_id to a ranked list of nct_ids (best first). `qrels` maps topic_id to
{nct_id: label} with label 2 = eligible, 1 = excluded, 0 = not relevant. Unjudged trials count
as not relevant. Topics with no judgments are skipped; topics with no eligible trial are
skipped for Recall only.

NDCG uses linear gains (gain = label) and a log2(rank + 1) discount; the ideal ranking is built
from all judged trials of the topic.
"""

import math

import numpy as np

ELIGIBLE, EXCLUDED = 2, 1


def _gain(qrels_topic: dict[str, int], nct_id: str) -> int:
    return qrels_topic.get(nct_id, 0)


def ndcg_at_k(ranking: list[str], qrels_topic: dict[str, int], k: int = 10) -> float:
    dcg = sum(_gain(qrels_topic, n) / math.log2(i + 2) for i, n in enumerate(ranking[:k]))
    ideal = sorted(qrels_topic.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(
    ranking: list[str], qrels_topic: dict[str, int], k: int = 10, min_label: int = ELIGIBLE
) -> float:
    """Share of the top k with label >= min_label (2: eligible only; 1: eligible + excluded)."""
    return sum(_gain(qrels_topic, n) >= min_label for n in ranking[:k]) / k


def recall_at_k(ranking: list[str], qrels_topic: dict[str, int], k: int = 100) -> float | None:
    """Eligible trials in the top k over all eligible trials; None if there are none."""
    eligible = {n for n, g in qrels_topic.items() if g == ELIGIBLE}
    if not eligible:
        return None
    return len(eligible & set(ranking[:k])) / len(eligible)


def judged_at_k(ranking: list[str], qrels_topic: dict[str, int], k: int = 10) -> float:
    return sum(n in qrels_topic for n in ranking[:k]) / k


def per_topic_metrics(
    run: dict[str, list[str]], qrels: dict[str, dict[str, int]]
) -> dict[str, dict[str, float | None]]:
    out = {}
    for topic, judged in qrels.items():
        if not judged:
            continue
        ranking = run.get(topic, [])
        out[topic] = {
            "ndcg@10": ndcg_at_k(ranking, judged),
            "p@10_eligible": precision_at_k(ranking, judged, 10, ELIGIBLE),
            "p@10_elig+excl": precision_at_k(ranking, judged, 10, EXCLUDED),
            "recall@100": recall_at_k(ranking, judged, 100),
            "judged@10": judged_at_k(ranking, judged),
        }
    return out


def mean_metrics(per_topic: dict[str, dict[str, float | None]]) -> dict[str, float]:
    names = next(iter(per_topic.values())).keys()
    return {
        n: float(np.mean([m[n] for m in per_topic.values() if m[n] is not None])) for n in names
    }


def bootstrap_ci(
    values: list[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over topics."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_tests(
    a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42
) -> dict[str, float]:
    """b - a on the same topics: mean difference, paired-bootstrap CI, sign-flip p-value."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    flips = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
    perm = (flips * diff).mean(axis=1)
    p = (np.sum(np.abs(perm) >= abs(diff.mean()) - 1e-12) + 1) / (n_boot + 1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "p_value": float(p),
    }
