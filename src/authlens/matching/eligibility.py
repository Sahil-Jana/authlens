"""M3b: judge each criterion of a trial against a patient, then aggregate. TREC 2021 only.

One LLM call per patient-trial pair. The decisions D1-D3 are all computed from the same output:
  D1 the model's own "overall"
  D2 excluded if any inclusion is not_met or any exclusion is met (insufficient = passing)
  D3 as D2, but insufficient_evidence on an inclusion criterion also excludes (strict)
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from authlens.config import get_settings
from authlens.data.trec_ct import load_trec
from authlens.llm.client import LLMClient, LLMError
from authlens.matching.prompts import (
    ELIGIBILITY_SCHEMA,
    ELIGIBILITY_V1,
    VERDICTS,
    eligibility_prompt,
)

YEAR = 2021  # dev only; 2022 is never loaded here
MAX_CRITERIA = 25
LABELS = {2: "eligible", 1: "excluded"}


def pairs_path() -> Path:
    return get_settings().paths.data_processed / "trec_ct" / "m3b_pairs.tsv"


def run_path() -> Path:
    return get_settings().paths.data_interim / "m3b" / "gemini.json"


def stratified_sample(
    qrels: list[dict], usable: set[str], per_class: int = 60, seed: int = 42
) -> list[dict]:
    """per_class pairs for each label (2 and 1), spread round-robin over topics.

    Each round visits the topics in a seeded random order and takes one random pair per topic
    that still has some, so as many topics as possible are covered. The result is shuffled
    (seeded) so that any prefix, e.g. a 10-pair pilot, mixes both classes.
    """
    rng = random.Random(seed)
    chosen = []
    for label in (2, 1):
        by_topic = defaultdict(list)
        for q in qrels:
            if q["label"] == label and q["nct_id"] in usable:
                by_topic[q["topic_id"]].append(q["nct_id"])
        pools = {t: sorted(v) for t, v in sorted(by_topic.items())}
        for pool in pools.values():
            rng.shuffle(pool)
        picked = []
        while len(picked) < per_class and any(pools.values()):
            topics = [t for t in pools if pools[t]]
            rng.shuffle(topics)
            for topic in topics:
                if len(picked) == per_class:
                    break
                picked.append({"topic_id": topic, "nct_id": pools[topic].pop(), "label": label})
        chosen += picked
    rng.shuffle(chosen)
    return chosen


def load_trials(nct_ids: set[str], path: Path | None = None) -> dict[str, dict]:
    path = path or get_settings().paths.data_processed / "trec_ct" / "trials.parquet"
    columns = ["nct_id", "inclusion_criteria", "exclusion_criteria", "split_status"]
    table = pq.read_table(path, columns=columns, filters=pc.field("nct_id").isin(sorted(nct_ids)))
    return {r["nct_id"]: r for r in table.to_pylist()}


def usable_trial_ids(path: Path | None = None) -> set[str]:
    path = path or get_settings().paths.data_processed / "trec_ct" / "trials.parquet"
    table = pq.read_table(path, columns=["nct_id", "split_status"])
    ok = pc.equal(table["split_status"], "ok")
    return set(table["nct_id"].filter(ok).to_pylist())


def make_sample() -> list[dict]:
    data = load_trec(YEAR)
    sample = stratified_sample(data["qrels"], usable_trial_ids(), 60, get_settings().seed)
    out = pairs_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["topic_id", "nct_id", "label"])
        writer.writerows([s["topic_id"], s["nct_id"], s["label"]] for s in sample)
    return sample


def load_sample() -> list[dict]:
    with pairs_path().open(encoding="utf-8", newline="") as handle:
        return [
            {"topic_id": r["topic_id"], "nct_id": r["nct_id"], "label": int(r["label"])}
            for r in csv.DictReader(handle, delimiter="\t")
        ]


def cap_criteria(inclusion: list[str], exclusion: list[str], cap: int = MAX_CRITERIA):
    """First `cap` criteria in document order (inclusion, then exclusion) -> (inc, exc, cut)."""
    total = len(inclusion) + len(exclusion)
    inc = inclusion[:cap]
    exc = exclusion[: max(cap - len(inc), 0)]
    return inc, exc, total > cap


def parse_judgment(text: str, n_inclusion: int, n_total: int) -> dict | None:
    """Validated judgment, or None if the answer is not usable JSON of the right shape.

    Kind comes from our own numbering (the model's `kind` is ignored); criteria the model
    skipped are returned as missing; unknown or duplicate ids are dropped.
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("overall") not in ("eligible", "excluded"):
        return None
    if not isinstance(data.get("criteria"), list):
        return None
    seen = {}
    for item in data["criteria"]:
        if not isinstance(item, dict):
            continue
        cid = item.get("id")
        if not isinstance(cid, int) or not 1 <= cid <= n_total or cid in seen:
            continue
        if item.get("verdict") not in VERDICTS:
            continue
        evidence = item.get("evidence")
        seen[cid] = {
            "id": cid,
            "kind": "inclusion" if cid <= n_inclusion else "exclusion",
            "verdict": item["verdict"],
            "evidence": evidence if isinstance(evidence, str) and evidence.strip() else None,
            "reason": str(item.get("reason") or ""),
        }
    criteria = [seen[i] for i in sorted(seen)]
    return {
        "criteria": criteria,
        "missing": n_total - len(criteria),
        "overall": data["overall"],
        "overall_reason": str(data.get("overall_reason") or ""),
    }


def decide(criteria: list[dict], n_inclusion: int, n_total: int, strict: bool) -> str:
    """D2 (strict=False) / D3 (strict=True). Criteria the model skipped count as insufficient."""
    verdicts = {c["id"]: c["verdict"] for c in criteria}
    for cid in range(1, n_total + 1):
        verdict = verdicts.get(cid, "insufficient_evidence")
        if cid <= n_inclusion:
            if verdict == "not_met" or (strict and verdict == "insufficient_evidence"):
                return "excluded"
        elif verdict == "met":
            return "excluded"
    return "eligible"


def judge_pair(client: LLMClient, patient: str, inclusion: list[str], exclusion: list[str]):
    """One pair -> parsed judgment (or None) plus usage. An unparsable answer is retried once."""
    system, user = eligibility_prompt(patient, inclusion, exclusion)
    n_inc, n_total = len(inclusion), len(inclusion) + len(exclusion)
    calls, judgment = [], None
    for attempt in (0, 1):
        response = client.complete(system, user, ELIGIBILITY_SCHEMA, attempt=attempt)
        calls.append(response)
        judgment = parse_judgment(response.text, n_inc, n_total)
        if judgment is not None:
            break
    return {
        "judgment": judgment,
        "parse_retries": len(calls) - 1,
        "latency": sum(c.latency for c in calls),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "truncated": any(c.finish_reason.lower() in ("length", "max_tokens") for c in calls),
    }


def run_eligibility(limit: int | None = None, client: LLMClient | None = None) -> dict:
    """Judge the first `limit` sample pairs (all if None); results saved to data/interim/m3b/."""
    client = client or LLMClient("gemini")
    sample = load_sample()
    topics = {t["topic_id"]: t["text"] for t in load_trec(YEAR)["topics"]}
    trials = load_trials({s["nct_id"] for s in sample})
    wanted = sample[:limit] if limit else sample
    rows, stopped = [], None
    for number, pair in enumerate(wanted, start=1):
        trial = trials[pair["nct_id"]]
        inc, exc, cut = cap_criteria(trial["inclusion_criteria"], trial["exclusion_criteria"])
        try:
            result = judge_pair(client, topics[pair["topic_id"]], inc, exc)
        except LLMError as error:
            stopped = f"{type(error).__name__}: {str(error)[:600]}"
            break
        rows.append(
            {
                **pair,
                "gold": LABELS[pair["label"]],
                "n_inclusion": len(inc),
                "n_exclusion": len(exc),
                "n_original": len(trial["inclusion_criteria"]) + len(trial["exclusion_criteria"]),
                "truncated_criteria": cut,
                **result,
            }
        )
        if number % 10 == 0:
            print(f"{number}/{len(wanted)}", flush=True)
    run = {
        "model": client.model,
        "prompt": ELIGIBILITY_V1,
        "requested": len(wanted),
        "stopped": stopped,
        "rows": rows,
    }
    path = run_path() if not limit else run_path().with_name(f"gemini_n{limit}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    return run
