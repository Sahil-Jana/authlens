"""M3a retrieval on TREC CT 2021 (dev only; 2022 is never loaded).

  python scripts/run_retrieval.py bm25                   # build index if missing, R0 run
  python scripts/run_retrieval.py rerank R1 [--topics 5] # rerank BM25 top-50
  python scripts/run_retrieval.py rerank R2 [--topics 5]
Timing-only runs (--topics N) write nothing but the time estimate.
"""

import argparse
import json
import logging
import time

import pyarrow.compute as pc
import pyarrow.parquet as pq

from authlens.config import REPO_ROOT
from authlens.data.trec_ct import load_trec
from authlens.retrieval.bm25 import Bm25Index, build_index, index_dir, trials_path

YEAR, TOP_K, RERANK_K = 2021, 100, 50
PRED = REPO_ROOT / "reports" / "predictions"
RERANK_COLS = ["nct_id", "title", "conditions", "brief_summary", "raw_criteria_text"]


def run_path(name: str):
    return PRED / f"m3a_{name}_trec2021.json"


def cmd_bm25():
    stats_path = index_dir() / "build_stats.json"
    if not (index_dir() / "nct_ids.json").exists():
        stats = build_index()
        print("index built:", stats)
    else:
        stats = json.loads(stats_path.read_text())
        print("index exists:", stats)
    index = Bm25Index()
    topics = load_trec(YEAR)["topics"]
    run, times = {}, []
    for t in topics:
        start = time.perf_counter()
        run[t["topic_id"]] = index.search(t["text"], TOP_K)
        times.append(time.perf_counter() - start)
    PRED.mkdir(parents=True, exist_ok=True)
    out = {"ranking": run, "sec_per_query": sum(times) / len(times), "index": stats}
    run_path("R0").write_text(json.dumps(out), encoding="utf-8")
    print(f"R0 written: {len(run)} topics, {out['sec_per_query']:.3f}s/query")


def trial_texts(ids: set[str]) -> dict[str, str]:
    from authlens.retrieval.rerank import rerank_text

    table = pq.read_table(trials_path(), columns=RERANK_COLS, filters=pc.field("nct_id").isin(ids))
    return {r["nct_id"]: rerank_text(r) for r in table.to_pylist()}


def cmd_rerank(which: str, n_topics: int | None):
    from authlens.retrieval.rerank import RERANKERS, CrossEncoder

    r0 = json.loads(run_path("R0").read_text())["ranking"]
    topics = load_trec(YEAR)["topics"]
    if n_topics:
        topics = topics[:n_topics]
    texts = trial_texts({n for t in topics for n, _ in r0[t["topic_id"]][:RERANK_K]})
    model = CrossEncoder(RERANKERS[which])
    run, times = {}, []
    for t in topics:
        top = [n for n, _ in r0[t["topic_id"]]]
        start = time.perf_counter()
        scores = model.score(t["text"], [texts[n] for n in top[:RERANK_K]])
        times.append(time.perf_counter() - start)
        order = sorted(range(RERANK_K), key=lambda i: -scores[i])
        run[t["topic_id"]] = [(top[i], scores[i]) for i in order] + [
            (n, float("-inf")) for n in top[RERANK_K:]
        ]
        logging.info("%s topic %s %.1fs", which, t["topic_id"], times[-1])
    per_q = sum(times) / len(times)
    if n_topics:
        print(
            f"{which}: {per_q:.1f}s/topic over {len(times)} topics; "
            f"estimated full ({len(load_trec(YEAR)['topics'])} topics): "
            f"{per_q * len(load_trec(YEAR)['topics']) / 60:.1f} min"
        )
        return
    bm25_t = json.loads(run_path("R0").read_text())["sec_per_query"]
    out = {"ranking": run, "sec_per_query": per_q + bm25_t, "rerank_sec_per_query": per_q}
    # -inf is not valid JSON; the tail keeps BM25 order, so store ids only for it.
    out["ranking"] = {
        k: [(n, s if s != float("-inf") else None) for n, s in v] for k, v in run.items()
    }
    run_path(which).write_text(json.dumps(out), encoding="utf-8")
    print(f"{which} written: {per_q:.1f}s/topic rerank")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["bm25", "rerank"])
    p.add_argument("which", nargs="?", choices=["R1", "R2"])
    p.add_argument("--topics", type=int)
    a = p.parse_args()
    cmd_bm25() if a.cmd == "bm25" else cmd_rerank(a.which, a.topics)
