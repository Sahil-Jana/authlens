"""Score the M3a runs on TREC 2021 and write reports/m3a_retrieval.md."""

import json
from collections import defaultdict

import pyarrow.compute as pc
import pyarrow.parquet as pq

from authlens.config import REPO_ROOT
from authlens.data.trec_ct import load_trec
from authlens.eval.retrieval_metrics import (
    bootstrap_ci,
    mean_metrics,
    paired_tests,
    per_topic_metrics,
)
from authlens.retrieval.bm25 import trials_path

PRED = REPO_ROOT / "reports" / "predictions"
NAMES = {"R0": "R0 BM25", "R1": "R1 BM25 → MiniLM (general)", "R2": "R2 BM25 → MedCPT (biomedical)"}


def main():
    data = load_trec(2021)
    qrels = defaultdict(dict)
    for q in data["qrels"]:
        qrels[q["topic_id"]][q["nct_id"]] = q["label"]
    runs, per, secs = {}, {}, {}
    for key in NAMES:
        path = PRED / f"m3a_{key}_trec2021.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        runs[key] = {t: [n for n, _ in r] for t, r in raw["ranking"].items()}
        per[key] = per_topic_metrics(runs[key], qrels)
        secs[key] = raw["sec_per_query"]
    topics = sorted(per["R0"], key=int)
    lines = [
        "# M3a: BM25 + cross-encoder reranking (TREC CT 2021, dev)",
        "",
        f"{len(topics)} topics; full 375k-trial corpus; rerank = BM25 top-50, ranks 51-100 keep "
        "BM25 order. Unjudged trials count as not relevant.",
        "",
        "| Setup | NDCG@10 [95% CI] | P@10 eligible | P@10 elig+excl | Recall@100 | "
        "judged@10 | s/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in per:
        m = mean_metrics(per[key])
        lo, hi = bootstrap_ci([per[key][t]["ndcg@10"] for t in topics])
        lines.append(
            f"| {NAMES[key]} | {m['ndcg@10']:.3f} [{lo:.3f}, {hi:.3f}] | {m['p@10_eligible']:.3f} "
            f"| {m['p@10_elig+excl']:.3f} | {m['recall@100']:.3f} | {m['judged@10']:.1%} "
            f"| {secs[key]:.2f} |"
        )
    lines += ["", "## Significance (per-topic NDCG@10, paired)", ""]
    lines += ["| Comparison | mean diff | 95% CI | p (sign-flip) |", "|---|---|---|---|"]
    for key in ("R1", "R2"):
        if key in per:
            r = paired_tests(
                [per["R0"][t]["ndcg@10"] for t in topics], [per[key][t]["ndcg@10"] for t in topics]
            )
            lines.append(
                f"| {key} vs R0 | {r['mean_diff']:+.3f} "
                f"| [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
                f"| {r['p_value']:.4f} |"
            )
    best = "R2" if "R2" in per else ("R1" if "R1" in per else None)
    if best:
        delta = {t: per[best][t]["ndcg@10"] - per["R0"][t]["ndcg@10"] for t in topics}
        ranked = sorted(delta, key=delta.get)
        picks = [("helped", t) for t in ranked[::-1][:2]] + [("hurt", ranked[0])]
        topic_text = {t["topic_id"]: t["text"] for t in data["topics"]}
        top_ids = {n for _, t in picks for n in runs[best][t][:3]}
        titles = {
            r["nct_id"]: r["title"]
            for r in pq.read_table(
                trials_path(), columns=["nct_id", "title"], filters=pc.field("nct_id").isin(top_ids)
            ).to_pylist()
        }
        lines += ["", f"## Examples ({best} vs R0)", ""]
        for kind, t in picks:
            lines.append(
                f"- **Topic {t} ({kind}, ΔNDCG@10 {delta[t]:+.3f}; R0 "
                f"{per['R0'][t]['ndcg@10']:.2f} → {per[best][t]['ndcg@10']:.2f}).** "
                f'Topic: "{" ".join(topic_text[t].split())[:150]}…" '
                f"Top reranked: {'; '.join(titles.get(n, n)[:70] for n in runs[best][t][:3])}. "
                "EXPLANATION_TODO"
            )
    (REPO_ROOT / "reports" / "m3a_retrieval.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
