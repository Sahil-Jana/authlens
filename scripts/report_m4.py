"""M4 stats: base vs fine-tuned vs Gemini D2 on the 200-pair 2022 subset, paired bootstrap, cost.

python scripts/report_m4.py   # reads reports/m4/, data/interim/m4/; writes reports/m4/stats.json
"""

import csv
import json
from pathlib import Path

import numpy as np

from authlens.config import get_settings

SEED, N_BOOT = 42, 10000
PRICE_IN, PRICE_OUT = (
    0.30,
    2.50,
)  # USD per 1M tokens, Gemini flash-lite paid tier (reports/m5_serving.md)
T4_PER_HOUR = 0.35  # USD, assumed on-demand cloud T4 price


def read_preds(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["topic_id"], r["nct_id"]): r for r in csv.DictReader(f)}


def scores(y, p):
    tp, fp = ((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum()
    fn, tn = ((p == 0) & (y == 1)).sum(), ((p == 0) & (y == 0)).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    bal = (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2
    return {"accuracy": float((tp + tn) / len(y)), "balanced_accuracy": float(bal), "f1": float(f1)}


def auc(y, s):
    ranks = np.argsort(np.argsort(s)) + 1.0
    n1, n0 = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(y, p, rng):
    idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    return {
        k: [float(np.percentile([scores(y[i], p[i])[k] for i in idx], q)) for q in (2.5, 97.5)]
        for k in ("accuracy", "balanced_accuracy", "f1")
    }


def main() -> None:
    d = get_settings().paths.data_interim / "m4" / "gemini_subset200.json"
    gem = {
        (r["topic_id"], r["nct_id"]): r for r in json.loads(d.read_text(encoding="utf-8"))["rows"]
    }
    base = read_preds("reports/m4/predictions_subset200_base_zeroshot.csv")
    ft = read_preds("reports/m4/predictions_subset200_finetuned.csv")
    keys = sorted(gem)
    assert set(keys) == set(base) == set(ft) and len(keys) == 200
    y = np.array([gem[k]["gold"] == "excluded" for k in keys], dtype=int)
    preds = {
        "base_zeroshot": np.array([base[k]["pred"] == "excluded" for k in keys], dtype=int),
        "finetuned": np.array([ft[k]["pred"] == "excluded" for k in keys], dtype=int),
        "gemini_d2": np.array([gem[k]["pred_d2"] == "excluded" for k in keys], dtype=int),
    }
    out = {"subset200": {}}
    for name, p in preds.items():
        rng = np.random.default_rng(SEED)
        out["subset200"][name] = {
            **scores(y, p),
            "ci95": ci(y, p, rng),
            "predicted_excluded": float(p.mean()),
        }
    out["subset200"]["finetuned"]["auc"] = auc(
        y, np.array([float(ft[k]["p_excluded"]) for k in keys])
    )
    # paired bootstrap, fine-tuned minus Gemini
    rng = np.random.default_rng(SEED)
    for a, b in (("finetuned", "gemini_d2"), ("finetuned", "base_zeroshot")):
        diffs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            diffs.append(
                scores(y[i], preds[a][i])["accuracy"] - scores(y[i], preds[b][i])["accuracy"]
            )
        diffs = np.array(diffs)
        out[f"paired_{a}_minus_{b}"] = {
            "acc_diff": float(scores(y, preds[a])["accuracy"] - scores(y, preds[b])["accuracy"]),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))),
        }
    # full test: AUC and majority baseline
    full = list(read_preds("reports/m4/predictions_test_2022_finetuned.csv").values())
    yf = np.array([r["gold"] == "excluded" for r in full], dtype=int)
    full_scores = np.array([float(r["p_excluded"]) for r in full])
    out["full_test"] = {
        "n": len(full),
        "excluded_share": float(yf.mean()),
        "auc": auc(yf, full_scores),
    }
    # cost per 1,000 pairs
    rows = list(gem.values())
    tin = sum(r["input_tokens"] for r in rows) / len(rows)
    tout = sum(r["output_tokens"] for r in rows) / len(rows)
    m = json.loads(Path("reports/m4/metrics.json").read_text(encoding="utf-8"))
    per_hr = m["test_batched_pairs_per_sec"] * 3600
    out["cost_per_1000"] = {
        "gemini_usd": 1000 * (tin * PRICE_IN + tout * PRICE_OUT) / 1e6,
        "gemini_tokens_in_out_per_pair": [tin, tout],
        "gemini_latency_s_mean": sum(r["latency"] for r in rows) / len(rows),
        "t4_usd_batched": 1000 / per_hr * T4_PER_HOUR,
        "t4_usd_batch1": 1000
        / (3600 / (m["latency_ms_per_pair_batch1"]["mean"] / 1000))
        * T4_PER_HOUR,
        "t4_assumed_usd_per_hour": T4_PER_HOUR,
        "train_cost_usd_at_t4_price": m["train_seconds"] / 3600 * T4_PER_HOUR,
    }
    path = "reports/m4/stats.json"
    Path(path).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
