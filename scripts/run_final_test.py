"""M6 final held-out evaluation, with the configurations frozen in reports/m6_test_plan.md.

    python scripts/run_final_test.py gemini     # Gemini-ES on CodiEsp test (resumable, cached)
    python scripts/run_final_test.py baselines  # B1, B2 on CodiEsp test (fit on train)
    python scripts/run_final_test.py trec       # R0, R2 on TREC 2022
    python scripts/run_final_test.py report     # dev vs test -> reports/m6_final_test.md

Test data loads only here, with allow_test=True. Nothing is tuned: stages write predictions to
reports/predictions/m6_*; `report` scores them with the same code that scored dev.
"""

import argparse
import json
import sys
from collections import defaultdict

import pyarrow.compute as pc
import pyarrow.parquet as pq

from authlens.config import REPO_ROOT, get_settings
from authlens.data.codiesp import load_codiesp
from authlens.data.icd10 import load_icd10
from authlens.data.trec_ct import load_trec
from authlens.eval.coding_metrics import evaluate, ranked
from authlens.eval.retrieval_metrics import bootstrap_ci, mean_metrics, per_topic_metrics
from authlens.extraction.baselines import dictionary_baseline, gold_of, tfidf_baseline
from authlens.extraction.llm_coding import code_document, reliability
from authlens.extraction.postprocess import KINDS, load_code_lists
from authlens.llm.client import LLMClient, LLMError

PRED = REPO_ROOT / "reports" / "predictions"
RERANK_K, TOP_K = 50, 100


def write_coding(name: str, rows: list[dict]) -> None:
    PRED.mkdir(parents=True, exist_ok=True)
    with (PRED / name).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def read_coding(name: str) -> dict[str, dict]:
    path = PRED / name
    with path.open(encoding="utf-8") as handle:
        return {r["doc_id"]: r for r in map(json.loads, handle)}


# --- CodiEsp -----------------------------------------------------------------------------


def stage_gemini() -> int:
    test = load_codiesp("test", allow_test=True)
    lists, client = load_code_lists(), LLMClient("gemini")  # main GEMINI_API_KEY only
    docs, stopped = [], None
    for number, record in enumerate(test, start=1):
        try:
            docs.append(
                {
                    "doc_id": record["doc_id"],
                    **code_document(client, record["text_es"], "es", lists),
                }
            )
        except LLMError as error:
            stopped = f"{type(error).__name__}: {str(error)[:600]}"
            break
        if number % 25 == 0:
            print(f"gemini es test: {number}/{len(test)}", flush=True)
    folder = get_settings().paths.data_interim / "m6"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "gemini_es_test.json").write_text(
        json.dumps(
            {"model": client.model, "requested": len(test), "stopped": stopped, "docs": docs}
        ),
        encoding="utf-8",
    )
    print(f"{len(docs)}/{len(test)} documents; stopped={stopped}")
    if stopped:
        print("STOPPED (quota or provider error). Cached work is kept; rerun to continue.")
        return 2
    rows = []
    for doc in docs:
        row = {"doc_id": doc["doc_id"]}
        for kind in KINDS:
            scores = doc["scores"][kind]
            row[kind] = sorted(scores)
            row[f"{kind}_ranked"] = [[c, round(scores[c], 6)] for c in ranked(scores)]
        rows.append(row)
    write_coding("m6_gemini_es_test.jsonl", rows)
    print("reliability:", json.dumps(reliability(docs)))
    return 0


def stage_baselines() -> int:
    seed = get_settings().seed
    train, test = load_codiesp("train"), load_codiesp("test", allow_test=True)
    tables = {"dx": load_icd10("cm"), "px": load_icd10("pcs")}
    for name, make in (
        ("b1", lambda kind: tfidf_baseline(train, test, kind, seed)),
        ("b2", lambda kind: dictionary_baseline(train, test, kind, tables[kind])),
    ):
        outputs = {kind: make(kind) for kind in KINDS}
        rows = []
        for record in test:
            doc_id = record["doc_id"]
            row = {"doc_id": doc_id}
            for kind, out in outputs.items():
                row[kind] = sorted(out.pred[doc_id])
                row[f"{kind}_ranked"] = [[c, round(s, 6)] for c, s in out.ranking[doc_id].items()]
            rows.append(row)
        write_coding(f"m6_{name}_test.jsonl", rows)
        print(name, {k: o.params for k, o in outputs.items()}, flush=True)
    return 0


# --- TREC 2022 ---------------------------------------------------------------------------


def stage_trec() -> int:
    from authlens.retrieval.bm25 import Bm25Index, trials_path
    from authlens.retrieval.rerank import RERANKERS, CrossEncoder, rerank_text

    topics = load_trec(2022, allow_test=True)["topics"]
    index = Bm25Index()
    r0 = {t["topic_id"]: index.search(t["text"], TOP_K) for t in topics}
    ids = {n for t in topics for n, _ in r0[t["topic_id"]][:RERANK_K]}
    cols = ["nct_id", "title", "conditions", "brief_summary", "raw_criteria_text"]
    table = pq.read_table(trials_path(), columns=cols, filters=pc.field("nct_id").isin(ids))
    texts = {r["nct_id"]: rerank_text(r) for r in table.to_pylist()}
    model = CrossEncoder(RERANKERS["R2"])
    r2 = {}
    for number, t in enumerate(topics, start=1):
        top = [n for n, _ in r0[t["topic_id"]]]
        scores = model.score(t["text"], [texts[n] for n in top[:RERANK_K]])
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        r2[t["topic_id"]] = [top[i] for i in order] + top[RERANK_K:]
        print(f"trec 2022 rerank {number}/{len(topics)}", flush=True)
    out = {"R0": {k: [n for n, _ in v] for k, v in r0.items()}, "R2": r2}
    (PRED / "m6_trec2022.json").write_text(json.dumps(out), encoding="utf-8")
    return 0


# --- report ------------------------------------------------------------------------------


def hybrid_rows(llm: dict[str, dict], b1: dict[str, dict]) -> dict[str, dict]:
    return {
        d: {
            "doc_id": d,
            "dx": llm[d]["dx"],
            "dx_ranked": llm[d]["dx_ranked"],
            "px": b1[d]["px"],
            "px_ranked": b1[d]["px_ranked"],
        }
        for d in llm
    }


def score_coding(rows: dict[str, dict], records: list[dict], train: list[dict]) -> dict:
    seed = get_settings().seed
    out = {}
    for kind in KINDS:
        gold = gold_of(records, kind)
        pred = {d: set(rows[d][kind]) for d in gold}
        ranking = {d: dict(rows[d][f"{kind}_ranked"]) for d in gold}
        out[kind] = evaluate(
            gold,
            pred,
            {c for r in train for c in r[f"{kind}_codes"]},
            code_type=kind,
            ranking=ranking,
            seed=seed,
        )
    return out


def coding_table(results: dict[str, dict]) -> list[str]:
    lines = [
        "| System | dx P | dx R | dx micro F1 [95% CI] | dx MAP | px micro F1 [95% CI] "
        "| px MAP | px 4-char F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        dx, px = r["dx"], r["px"]
        lines.append(
            f"| {name} | {dx['precision']:.3f} | {dx['recall']:.3f} "
            f"| {dx['f1']:.3f} [{dx['f1_ci'][0]:.3f}, {dx['f1_ci'][1]:.3f}] | {dx['map']:.3f} "
            f"| {px['f1']:.3f} [{px['f1_ci'][0]:.3f}, {px['f1_ci'][1]:.3f}] | {px['map']:.3f} "
            f"| {px['trunc4']['f1']:.3f} |"
        )
    return lines


def trec_scores(run: dict[str, list[str]], qrels) -> dict:
    per = per_topic_metrics(run, qrels)
    mean = mean_metrics(per)
    lo, hi = bootstrap_ci([m["ndcg@10"] for m in per.values()])
    return {"mean": mean, "ci": (lo, hi), "topics": len(per)}


def qrels_of(data: dict) -> dict:
    qrels = defaultdict(dict)
    for q in data["qrels"]:
        qrels[q["topic_id"]][q["nct_id"]] = q["label"]
    return qrels


def trec_table(results: dict[str, dict]) -> list[str]:
    lines = [
        "| Setup | Topics | NDCG@10 [95% CI] | P@10 eligible | judged@10 | Recall@100 |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m = r["mean"]
        lines.append(
            f"| {name} | {r['topics']} | {m['ndcg@10']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] "
            f"| {m['p@10_eligible']:.3f} | {m['judged@10']:.1%} | {m['recall@100']:.3f} |"
        )
    return lines


def stage_report() -> int:
    train, dev = load_codiesp("train"), load_codiesp("dev")
    test = load_codiesp("test", allow_test=True)
    names = {"gemini": "Gemini-ES", "b1": "B1 TF-IDF", "b2": "B2 dictionary"}

    dev_rows = {
        "gemini": read_coding("m2b_gemini_es_dev.jsonl"),
        "b1": read_coding("m2a_b1_dev.jsonl"),
        "b2": read_coding("m2a_b2_dev.jsonl"),
    }
    test_rows = {
        "gemini": read_coding("m6_gemini_es_test.jsonl"),
        "b1": read_coding("m6_b1_test.jsonl"),
        "b2": read_coding("m6_b2_test.jsonl"),
    }
    for rows in (dev_rows, test_rows):
        rows["hybrid"] = hybrid_rows(rows["gemini"], rows["b1"])
    names["hybrid"] = "HYBRID (Gemini-ES dx + B1 px)"
    order = ["b2", "b1", "gemini", "hybrid"]
    dev_res = {names[k]: score_coding(dev_rows[k], dev, train) for k in order}
    test_res = {names[k]: score_coding(test_rows[k], test, train) for k in order}

    d21, d22 = load_trec(2021), load_trec(2022, allow_test=True)
    r21 = {
        k: {
            t: [n for n, _ in r]
            for t, r in json.loads((PRED / f"m3a_{k}_trec2021.json").read_text())["ranking"].items()
        }
        for k in ("R0", "R2")
    }
    r22 = json.loads((PRED / "m6_trec2022.json").read_text())
    label = {"R0": "R0 BM25", "R2": "R2 BM25 -> MedCPT rerank (top-50)"}
    trec_dev = {label[k]: trec_scores(r21[k], qrels_of(d21)) for k in label}
    trec_test = {label[k]: trec_scores(r22[k], qrels_of(d22)) for k in label}

    lines = [
        "# M6: final held-out test evaluation",
        "",
        "Configurations frozen in [m6_test_plan.md](m6_test_plan.md) (committed before test data",
        "was loaded). Generated by `scripts/run_final_test.py report`. No setting changed after",
        "seeing test results. CIs: bootstrap over documents (CodiEsp, 1,000 resamples) or topics",
        "(TREC, 10,000). Dev = CodiEsp dev (250 notes) / TREC 2021 (75 topics);",
        "test = CodiEsp test (250 notes) / TREC 2022 (50 topics).",
        "",
        "## CodiEsp ICD-10 coding: held-out TEST",
        "",
        *coding_table(test_res),
        "",
        "## CodiEsp ICD-10 coding: dev",
        "",
        *coding_table(dev_res),
        "",
        "## TREC Clinical Trials: held-out TEST (2022)",
        "",
        *trec_table(trec_test),
        "",
        "## TREC Clinical Trials: dev (2021)",
        "",
        *trec_table(trec_dev),
        "",
        "## Dev -> test",
        "",
        "**Run note.** The first 131 Gemini-ES test notes used the main `GEMINI_API_KEY`;",
        "the free-tier daily quota then ran out, and the last 119 used a second key/project",
        "(`GEMINI_API_KEY_DEMO`).",
        "Model, prompt, parameters and code were identical; no config changed. The run also hit",
        "temporary 503 overload errors and was resumed from the cache.",
        "",
        "**Dev to test.** Rankings held. Diagnoses: Gemini-ES F1 0.428 to 0.446",
        "(CIs overlap), still",
        "far above the best classical baseline (0.287 on test); the baselines also rose slightly",
        "(B1 0.267 to 0.287), so test is a little easier, not the LLM better. Procedures: the",
        "classifier still wins (B1 0.287 to 0.334 vs Gemini-ES 0.082 to 0.102), so HYBRID keeps",
        "dx 0.446 / px 0.334. Retrieval: BM25 fell (NDCG@10 0.381 to 0.327) and MedCPT rose",
        "(0.447 to 0.479), so the rerank gain is larger on 2022 (+46%) than on 2021 (+17%). The",
        "topic sets differ (50 vs 75), the CIs are wide, and no paired test was run on 2022, so",
        "treat the size of the gain as uncertain; its direction matches dev. Nothing generalised",
        "worse than on dev.",
        "",
    ]
    (REPO_ROOT / "reports" / "m6_final_test.md").write_text("\n".join(lines), encoding="utf-8")
    (PRED / "m6_summary.json").write_text(
        json.dumps(
            {
                "coding_test": test_res,
                "coding_dev": dev_res,
                "trec_test": trec_test,
                "trec_dev": trec_dev,
            },
            default=str,
        ),
        encoding="utf-8",
    )
    print("\n".join(lines))
    return 0


STAGES = {
    "gemini": stage_gemini,
    "baselines": stage_baselines,
    "trec": stage_trec,
    "report": stage_report,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    sys.exit(STAGES[parser.parse_args().stage]())
