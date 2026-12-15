"""Run the prompted-LLM coding baseline over CodiEsp dev and summarise the run."""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from authlens.config import REPO_ROOT, get_settings
from authlens.data.codiesp import load_codiesp
from authlens.eval.coding_metrics import evaluate, ranked
from authlens.extraction.baselines import gold_of
from authlens.extraction.postprocess import (
    KINDS,
    CodeLists,
    load_code_lists,
    parse_findings,
    process,
)
from authlens.extraction.prompts import CODING_SCHEMA, CODING_V1, coding_prompt
from authlens.llm.client import LLMClient, LLMError


def runs_dir() -> Path:
    return get_settings().paths.data_interim / "m2b"


def code_document(client: LLMClient, note: str, lang: str, lists: CodeLists) -> dict:
    """One note -> scored codes and counts. An unparsable answer is retried once."""
    system, user = coding_prompt(note, lang)
    calls, findings = [], None
    for attempt in (0, 1):
        response = client.complete(system, user, CODING_SCHEMA, attempt=attempt)
        calls.append(response)
        findings = parse_findings(response.text)
        if findings is not None:
            break
    done = process(findings or [], note, lists)
    done.counts["parse_retries"] += len(calls) - 1
    done.counts["parse_failures"] += findings is None
    return {
        "scores": done.scores,
        "unaligned_dx": done.unaligned_dx,
        "findings": done.findings,
        "counts": dict(done.counts),
        "latency": sum(c.latency for c in calls),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "truncated": any(c.finish_reason.lower() in ("length", "max_tokens") for c in calls),
    }


def evaluate_run(docs: list[dict], dev: list[dict], train: list[dict]) -> dict:
    """evaluate() for dx and px over the documents that were processed."""
    ids = {d["doc_id"] for d in docs}
    records = [r for r in dev if r["doc_id"] in ids]
    results = {}
    for kind in KINDS:
        ranking = {d["doc_id"]: d["scores"][kind] for d in docs}
        results[kind] = evaluate(
            gold_of(records, kind),
            {doc_id: set(scores) for doc_id, scores in ranking.items()},
            {c for r in train for c in r[f"{kind}_codes"]},
            code_type=kind,
            ranking=ranking,
            seed=get_settings().seed,
        )
    return results


def sample_records(records: list[dict], n: int, seed: int) -> list[dict]:
    """A fixed random subset, kept in the original order."""
    picked = set(random.Random(seed).sample(sorted(r["doc_id"] for r in records), n))
    return [r for r in records if r["doc_id"] in picked]


def save_predictions(run: dict) -> None:
    """Codes and scores only: no note text goes into the repository."""
    name = f"m2b_{run['provider']}_{run['lang']}_dev{run['sample'] or ''}.jsonl"
    path = REPO_ROOT / "reports" / "predictions" / name
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for doc in run["docs"]:
            row = {"doc_id": doc["doc_id"]}
            for kind in KINDS:
                scores = doc["scores"][kind]
                row[kind] = sorted(scores)
                row[f"{kind}_ranked"] = [[c, round(scores[c], 6)] for c in ranked(scores)]
            handle.write(json.dumps(row) + "\n")


def run_coding(
    provider: str,
    lang: str,
    limit: int | None = None,
    client: LLMClient | None = None,
    sample: int | None = None,
) -> dict:
    train, dev = load_codiesp("train"), load_codiesp("dev")
    lists = load_code_lists()
    client = client or LLMClient(provider)
    wanted = sample_records(dev, sample, get_settings().seed) if sample else dev
    wanted = wanted[:limit] if limit else wanted
    docs, stopped = [], None
    for number, record in enumerate(wanted, start=1):
        try:
            doc = code_document(client, record[f"text_{lang}"], lang, lists)
        except LLMError as error:
            stopped = f"{type(error).__name__}: {str(error)[:600]}"
            break
        docs.append({"doc_id": record["doc_id"], **doc})
        if number % 10 == 0:
            print(f"{provider} {lang}: {number}/{len(wanted)}", flush=True)
    run = {
        "provider": provider,
        "model": client.model,
        "lang": lang,
        "prompt": CODING_V1,
        "requested": len(wanted),
        "sample": sample,
        "stopped": stopped,
        "docs": docs,
    }
    if docs:
        run["metrics"] = evaluate_run(docs, dev, train)
    folder = runs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{provider}_{lang}" + (f"_s{sample}" if sample else "")
    name += f"_n{limit}" if limit and limit < len(dev) else ""
    (folder / f"{name}.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    if len(docs) == (sample or len(dev)):
        save_predictions(run)
    return run


def reliability(docs: list[dict]) -> dict:
    counts = Counter()
    for doc in docs:
        counts.update(doc["counts"])
    codes = counts["dx_codes"] + counts["px_codes"]
    scored = counts["findings"] - counts["malformed"]
    latency = [d["latency"] for d in docs] or [0.0]
    invalid = counts["dx_invalid"] + counts["px_invalid"]
    return {
        "parse_failures": counts["parse_failures"],
        "parse_retries": counts["parse_retries"],
        "truncated": sum(d["truncated"] for d in docs),
        "findings": counts["findings"],
        "malformed": counts["malformed"],
        "invalid": invalid,
        "invalid_rate": invalid / max(codes, 1),
        "dx_invalid_rate": counts["dx_invalid"] / max(counts["dx_codes"], 1),
        "px_invalid_rate": counts["px_invalid"] / max(counts["px_codes"], 1),
        "codiesp_only": counts["codiesp_only"],
        "remapped": counts["remapped"],
        "evidence_exact": counts["evidence_exact"] / max(scored, 1),
        "evidence_fuzzy": counts["evidence_fuzzy"] / max(scored, 1),
        "latency_p50": float(np.percentile(latency, 50)),
        "latency_p95": float(np.percentile(latency, 95)),
        "input_tokens": sum(d["input_tokens"] for d in docs) / max(len(docs), 1),
        "output_tokens": sum(d["output_tokens"] for d in docs) / max(len(docs), 1),
    }


def summary_lines(run: dict) -> list[str]:
    docs = run["docs"]
    head = f"{run['provider']} ({run['model']}) {run['lang']}: {len(docs)}/{run['requested']} docs"
    lines = [head]
    if run["stopped"]:
        lines.append("STOPPED. Done work is cached; run the same command later to continue.")
        lines.append(run["stopped"])
    if not docs:
        return lines
    r = reliability(docs)
    lines.append(
        f"parse failures {r['parse_failures']}/{len(docs)} (retries {r['parse_retries']}, "
        f"truncated {r['truncated']}), invalid codes {r['invalid_rate']:.1%}, "
        f"remapped {r['remapped']}, evidence {r['evidence_exact']:.1%} exact / "
        f"{r['evidence_fuzzy']:.1%} fuzzy"
    )
    lines.append(
        f"latency p50 {r['latency_p50']:.1f}s p95 {r['latency_p95']:.1f}s, tokens/note "
        f"{r['input_tokens']:.0f} in + {r['output_tokens']:.0f} out"
    )
    for kind, m in run["metrics"].items():
        lines.append(
            f"{kind}: P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} "
            f"MAP {m['map']:.3f}"
        )
    return lines
