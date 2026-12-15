"""Write reports/m2b_llm.md from the saved runs in data/interim/m2b/ and the M2a predictions.

Run scripts/run_llm_coding.py first. No LLM is called and the test split is not loaded.
"""

import json
import sys
from collections import Counter

from authlens.config import REPO_ROOT, get_settings
from authlens.data.codiesp import load_codiesp
from authlens.data.icd10 import load_icd10
from authlens.eval.coding_metrics import chapter_of, evaluate
from authlens.eval.llm_report import (
    doc_f1,
    fn_cause,
    fp_cause,
    negated_in_note,
    paired_bootstrap,
)
from authlens.extraction.baselines import gold_of
from authlens.extraction.llm_coding import reliability, runs_dir
from authlens.extraction.postprocess import KINDS

PROVIDERS = ("gemini", "groq")
LANGS = ("en", "es")
SAMPLE = 100  # size of the dev subset for the provider whose quota cannot cover all of dev
BASELINES = {"b1": "B1 TF-IDF + LogReg", "b2": "B2 dictionary"}
TASKS = {"dx": "Diagnoses (ICD-10-CM)", "px": "Procedures (ICD-10-PCS)"}
# Hand-written reasons for the EN/ES disagreement examples, by (provider, doc_id).
REASONS: dict[tuple[str, str], str] = {}


def load_runs() -> dict[str, dict]:
    runs = {}
    for provider in PROVIDERS:
        for lang in LANGS:
            path = runs_dir() / f"{provider}_{lang}.json"
            if not path.exists():
                path = runs_dir() / f"{provider}_{lang}_s{SAMPLE}.json"
            if path.exists():
                runs[f"{provider} {lang}"] = json.loads(path.read_text(encoding="utf-8"))
    return runs


def load_baseline(name: str) -> dict[str, dict]:
    path = REPO_ROOT / "reports" / "predictions" / f"m2a_{name}_dev.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {
        r["doc_id"]: {
            "scores": {kind: dict(r[f"{kind}_ranked"]) for kind in KINDS},
            "pred": {kind: set(r[kind]) for kind in KINDS},
        }
        for r in rows
    }


class Data:
    def __init__(self):
        self.train, self.dev = load_codiesp("train"), load_codiesp("dev")
        self.records = {r["doc_id"]: r for r in self.dev}
        self.gold = {kind: gold_of(self.dev, kind) for kind in KINDS}
        self.seen = {k: {c for r in self.train for c in r[f"{k}_codes"]} for k in KINDS}

    def evaluate(self, kind: str, pred: dict, ranking: dict) -> dict:
        gold = {d: self.gold[kind][d] for d in pred}
        return evaluate(
            gold, pred, self.seen[kind], code_type=kind, ranking=ranking, seed=get_settings().seed
        )


def predictions(run: dict, kind: str) -> dict[str, set[str]]:
    return {d["doc_id"]: set(d["scores"][kind]) for d in run["docs"]}


def metric_row(label: str, kind: str, m: dict) -> str:
    low, high = m["f1_ci"]
    row = (
        f"| {label} | {m['n_docs']} | {m['precision']:.3f} | {m['recall']:.3f} "
        f"| {m['f1']:.3f} [{low:.3f}, {high:.3f}] | {m['macro_f1']:.3f} | {m['map']:.3f} "
        f"| {m['seen']['recall']:.3f} | {m['unseen']['recall']:.3f} |"
    )
    if kind == "px":
        low, high = m["trunc4"]["f1_ci"]
        row += f" {m['trunc4']['f1']:.3f} [{low:.3f}, {high:.3f}] |"
    return row


def table_head(kind: str) -> list[str]:
    head = "| Run | Docs | P | R | micro F1 [95% CI] | macro F1 | MAP | Seen R | Unseen R |"
    if kind == "px":
        head += " 4-char F1 [95% CI] |"
    return [head, "|" + "---|" * (head.count("|") - 1)]


def main_tables(data: Data, runs: dict, baselines: dict) -> tuple[list[str], dict]:
    lines, results = ["## Main results", ""], {}
    complete = {n: r for n, r in runs.items() if len(r["docs"]) == len(data.dev)}
    for kind, title in TASKS.items():
        lines += [f"### {title}", "", *table_head(kind)]
        for name, run in complete.items():
            pred = predictions(run, kind)
            ranking = {d["doc_id"]: d["scores"][kind] for d in run["docs"]}
            results[name, kind] = data.evaluate(kind, pred, ranking)
            lines.append(metric_row(name, kind, results[name, kind]))
        for key, label in BASELINES.items():
            docs = baselines[key]
            results[key, kind] = data.evaluate(
                kind,
                {d: v["pred"][kind] for d, v in docs.items()},
                {d: v["scores"][kind] for d, v in docs.items()},
            )
            lines.append(metric_row(label, kind, results[key, kind]))
        lines.append("")

    lines += subset_tables(data, runs, baselines)
    return lines, results


def subset_tables(data: Data, runs: dict, baselines: dict) -> list[str]:
    """Every run and baseline scored on the documents of each run that does not cover dev."""
    lines = []
    for name, run in runs.items():
        ids = [d["doc_id"] for d in run["docs"]]
        if not ids or len(ids) == len(data.dev):
            continue
        sample = f"random {run['sample']}-doc dev subset (seed {get_settings().seed})"
        lines += [f"## Same documents as {name}", ""]
        lines += [f"{name} covers {len(ids)} of the {sample}. All rows use these documents.", ""]
        for kind, title in TASKS.items():
            lines += [f"### {title}", "", *table_head(kind)]
            for other, full in runs.items():
                docs = {d["doc_id"]: d["scores"][kind] for d in full["docs"]}
                if set(ids) <= set(docs):
                    ranking = {d: docs[d] for d in ids}
                    pred = {d: set(v) for d, v in ranking.items()}
                    result = data.evaluate(kind, pred, ranking)
                    lines.append(metric_row(other, kind, result))
            for key, label in BASELINES.items():
                docs = baselines[key]
                pred = {d: docs[d]["pred"][kind] for d in ids}
                ranking = {d: docs[d]["scores"][kind] for d in ids}
                lines.append(metric_row(label, kind, data.evaluate(kind, pred, ranking)))
            lines.append("")
    return lines


def reliability_table(data: Data, runs: dict) -> list[str]:
    rows = {name: reliability(run["docs"]) for name, run in runs.items() if run["docs"]}
    lines = ["## Reliability", "", "| Measure | " + " | ".join(rows) + " |"]
    lines.append("|---|" + "---|" * len(rows))

    def add(label, value):
        lines.append(f"| {label} | " + " | ".join(value(n, r) for n, r in rows.items()) + " |")

    add("Documents", lambda n, r: f"{len(runs[n]['docs'])}")
    add("Parse failures (after 1 retry)", lambda n, r: f"{r['parse_failures']}")
    add("Parse retries", lambda n, r: f"{r['parse_retries']}")
    add("Truncated answers", lambda n, r: f"{r['truncated']}")
    add("Findings returned", lambda n, r: f"{r['findings']}")
    add("Invalid codes, dropped", lambda n, r: f"{r['invalid']} ({r['invalid_rate']:.1%})")
    add("Invalid rate dx / px", lambda n, r: f"{r['dx_invalid_rate']:.1%} / "
        f"{r['px_invalid_rate']:.1%}")  # fmt: skip
    add("Kept: in CodiEsp list, not CMS", lambda n, r: f"{r['codiesp_only']}")
    add("dx remapped (7th character)", lambda n, r: f"{r['remapped']}")

    def alignment(name, _):
        docs = runs[name]["docs"]
        plain = {d["doc_id"]: d["unaligned_dx"] for d in docs}
        aligned = predictions(runs[name], "dx")
        before = data.evaluate("dx", {d: set(v) for d, v in plain.items()}, plain)["f1"]
        after = data.evaluate("dx", aligned, {d["doc_id"]: d["scores"]["dx"] for d in docs})["f1"]
        return f"{before:.3f} → {after:.3f}"

    add("dx F1 without → with remap", alignment)
    add("Evidence exact / fuzzy (≥0.9)", lambda n, r: f"{r['evidence_exact']:.1%} / "
        f"{r['evidence_fuzzy']:.1%}")  # fmt: skip
    add("Latency p50 / p95 (s)", lambda n, r: f"{r['latency_p50']:.1f} / {r['latency_p95']:.1f}")
    add("Tokens per note in / out", lambda n, r: f"{r['input_tokens']:.0f} / "
        f"{r['output_tokens']:.0f}")  # fmt: skip
    return [*lines, ""]


def language_section(data: Data, runs: dict) -> list[str]:
    lines = [
        "## EN vs ES",
        "",
        "Paired bootstrap (10,000 resamples) over the documents both runs have, on per-document",
        "F1. Positive means Spanish is better.",
        "",
        "| Provider | Task | Docs | mean F1 EN | mean F1 ES | ES - EN [95% CI] | p |",
        "|---|---|---|---|---|---|---|",
    ]
    examples = []
    for provider in PROVIDERS:
        if f"{provider} en" not in runs or f"{provider} es" not in runs:
            lines.append(f"| {provider} | - | - | - | - | not run in both languages | - |")
            continue
        en, es = runs[f"{provider} en"], runs[f"{provider} es"]
        per_doc = {}
        for kind in KINDS:
            first, second = predictions(es, kind), predictions(en, kind)
            pairs = []
            for doc_id in sorted(set(first) & set(second)):
                gold = data.gold[kind][doc_id]
                a, b = doc_f1(gold, first[doc_id]), doc_f1(gold, second[doc_id])
                if a is None and b is None:
                    continue
                pairs.append((1.0 if a is None else a, 1.0 if b is None else b))
            es_f1, en_f1 = zip(*pairs, strict=True)
            test = paired_bootstrap(es_f1, en_f1)
            low, high = test["ci"]
            lines.append(
                f"| {provider} | {kind} | {test['n']} | {sum(en_f1) / len(en_f1):.3f} "
                f"| {sum(es_f1) / len(es_f1):.3f} | {test['difference']:+.3f} "
                f"[{low:+.3f}, {high:+.3f}] | {test['p_value']:.3f} |"
            )
        first, second = predictions(es, "dx"), predictions(en, "dx")
        first_px, second_px = predictions(es, "px"), predictions(en, "px")
        for doc_id in set(first) & set(second):
            gold = data.gold["dx"][doc_id] | data.gold["px"][doc_id]
            found_es = first[doc_id] | first_px[doc_id]
            found_en = second[doc_id] | second_px[doc_id]
            es_score, en_score = doc_f1(gold, found_es) or 0, doc_f1(gold, found_en) or 0
            per_doc[doc_id] = (es_score - en_score, es_score, en_score, gold, found_es, found_en)
        top = sorted(per_doc, key=lambda d: (-abs(per_doc[d][0]), d))[:3]
        examples += [(provider, d, per_doc[d]) for d in top]

    lines += ["", "### Largest disagreements (dx and px codes together)", ""]
    for provider, doc_id, (_, es_score, en_score, gold, found_es, found_en) in examples:
        only_es = ", ".join(sorted((found_es - found_en) & gold)) or "none"
        only_en = ", ".join(sorted((found_en - found_es) & gold)) or "none"
        lines.append(
            f"- **{provider}, {doc_id}**: F1 ES {es_score:.2f}, EN {en_score:.2f}. Correct only "
            f"in ES: {only_es}. Correct only in EN: {only_en}. "
            f"{REASONS.get((provider, doc_id), '')}".rstrip()
        )
    return [*lines, ""]


def error_analysis(data: Data, run: dict, kind: str) -> list[str]:
    """Top-15 missed and wrong codes of one run, with the most common cause of each."""
    table = load_icd10("cm" if kind == "dx" else "pcs")
    described = dict(zip(table.code, table.description, strict=True))
    missed, wrong = Counter(), Counter()
    causes: dict[tuple[str, str], Counter] = {}
    totals = {"false_negatives": Counter(), "false_positives": Counter()}
    for doc in run["docs"]:
        record = data.records[doc["doc_id"]]
        gold, pred = data.gold[kind][doc["doc_id"]], set(doc["scores"][kind])
        note = record[f"text_{run['lang']}"]
        for code in gold - pred:
            cause = fn_cause(code, kind, gold, pred)
            missed[code] += 1
            causes.setdefault(("fn", code), Counter())[cause] += 1
            totals["false_negatives"][cause] += 1
        for code in pred - gold:
            quotes = [
                str(f.get("evidence") or "")
                for f in doc["findings"]
                if f["type"] == kind and f["icd10_code"] == code
            ]
            negated = any(negated_in_note(q, note) for q in quotes)
            # Gold spans are Spanish, so shared text can only be checked on Spanish runs.
            other_chapter = run["lang"] == "es" and kind == "dx" and any(
                q.casefold() == s["text"].casefold() and chapter_of(s["code"]) != chapter_of(code)
                for q in quotes
                for s in record["spans"]
                if s["type"] == "dx"
            )  # fmt: skip
            cause = fp_cause(code, kind, gold, pred, negated, other_chapter)
            wrong[code] += 1
            causes.setdefault(("fp", code), Counter())[cause] += 1
            totals["false_positives"][cause] += 1

    lines = [f"### {TASKS[kind]}", ""]
    for key, title, counter, prefix in (
        ("false_negatives", "Missed", missed, "fn"),
        ("false_positives", "Wrongly predicted", wrong, "fp"),
    ):
        total = sum(totals[key].values())
        shares = ", ".join(f"{c} {n / total:.0%}" for c, n in totals[key].most_common())
        lines += [f"**{title}**, all {total} errors by cause: {shares}.", ""]
        lines += ["| Code | Docs | Description | Main cause |", "|---|---|---|---|"]
        for code, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:15]:
            cause, hits = causes[prefix, code].most_common(1)[0]
            text = described.get(code, "(no CMS entry)")
            lines.append(f"| {code} | {count} | {text} | {cause} ({hits}/{count}) |")
        lines.append("")
    return lines


def main() -> int:
    data = Data()
    runs = load_runs()
    if not runs:
        print("No full runs found. Run scripts/run_llm_coding.py first.")
        return 1
    baselines = {name: load_baseline(name) for name in BASELINES}
    models = sorted({f"{r['provider']}: `{r['model']}`" for r in runs.values()})
    prompt = next(iter(runs.values()))["prompt"]
    report = [
        "# M2b: prompted LLM coding baseline on CodiEsp dev",
        "",
        "Generated by `python scripts/report_llm.py`; do not edit by hand. Dev only; the test",
        f"split is not loaded. Prompt `{prompt}`, temperature 0. Models: {'; '.join(models)}.",
        "Invalid codes (in neither the CMS FY2018 nor the official CodiEsp list) are dropped.",
        "",
    ]
    status = [f"{n}: {len(r['docs'])}/{len(data.dev)}" for n, r in runs.items()]
    report += [f"Documents done per run: {', '.join(status)}.", ""]
    tables, results = main_tables(data, runs, baselines)
    report += tables + reliability_table(data, runs) + language_section(data, runs)

    complete = [n for n, r in runs.items() if len(r["docs"]) == len(data.dev)]
    if complete:
        best = max(complete, key=lambda n: results[n, "dx"]["f1"])
        report += [f"## Errors of the best run by dx F1: {best}", ""]
        for kind in KINDS:
            report += error_analysis(data, runs[best], kind)

    path = REPO_ROOT / "reports" / "m2b_llm.md"
    path.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    for name in complete:
        for kind in KINDS:
            m = results[name, kind]
            print(f"{name} {kind}: F1 {m['f1']:.3f} MAP {m['map']:.3f}")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
