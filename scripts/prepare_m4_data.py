"""M4 data: eligible/excluded pairs for QLoRA fine-tuning (train 2021, test 2022).

    python scripts/prepare_m4_data.py            # writes data/processed/m4/*.jsonl
    python scripts/prepare_m4_data.py --upload   # also (re)uploads the PRIVATE Kaggle dataset

Labels: qrels 2 -> eligible, 1 -> excluded (0 = not relevant is dropped). 2022 is loaded
with allow_test=True; it is used only for the final base / fine-tuned / Gemini comparison.
Text is cut with character budgets (the notebook also truncates at 768 tokens).
"""

import argparse
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from authlens.config import get_settings
from authlens.data.trec_ct import load_trec

SEED = 42
MAX_TRAIN = 6000
VAL_TOPIC_FRACTION = 0.10
SUBSET_PER_CLASS = 100
LABELS = {2: "eligible", 1: "excluded"}
BUDGET = {"patient": 900, "inclusion": 850, "exclusion": 850}  # characters
DATASET_SLUG = "authlens-m4-eligibility"


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # prefer a line / word boundary
    for sep in ("\n", " "):
        pos = cut.rfind(sep)
        if pos > limit * 0.7:
            cut = cut[:pos]
            break
    return cut.rstrip() + " [...]"


def bullets(items: list[str]) -> str:
    return "\n".join("- " + " ".join(i.split()) for i in items)


def build_text(patient: str, trial: dict) -> str:
    """Patient + inclusion + exclusion. Trials whose split failed use the raw criteria text."""
    if trial["split_status"] == "ok" or trial["inclusion_criteria"] or trial["exclusion_criteria"]:
        inc, exc = bullets(trial["inclusion_criteria"]), bullets(trial["exclusion_criteria"])
        parts = [
            f"Patient: {clip(patient, BUDGET['patient'])}",
            f"Inclusion criteria:\n{clip(inc, BUDGET['inclusion']) or '(none)'}",
            f"Exclusion criteria:\n{clip(exc, BUDGET['exclusion']) or '(none)'}",
        ]
    else:
        raw = clip(trial["raw_criteria_text"] or "", BUDGET["inclusion"] + BUDGET["exclusion"])
        parts = [f"Patient: {clip(patient, BUDGET['patient'])}", f"Trial criteria:\n{raw}"]
    return "\n\n".join(parts)


def load_pairs(year: int) -> list[dict]:
    data = load_trec(year, allow_test=(year == 2022))
    topics = {t["topic_id"]: t["text"] for t in data["topics"]}
    pairs = [q for q in data["qrels"] if q["label"] in LABELS and q["topic_id"] in topics]
    wanted = {q["nct_id"] for q in pairs}
    path = get_settings().paths.data_processed / "trec_ct" / "trials.parquet"
    cols = [
        "nct_id",
        "inclusion_criteria",
        "exclusion_criteria",
        "raw_criteria_text",
        "split_status",
    ]
    trials = {
        r["nct_id"]: r
        for r in pq.read_table(path, columns=cols).to_pylist()
        if r["nct_id"] in wanted
    }
    rows = []
    for q in pairs:
        trial = trials.get(q["nct_id"])
        if trial is None:
            continue
        rows.append(
            {
                "year": year,
                "topic_id": q["topic_id"],
                "nct_id": q["nct_id"],
                "label": LABELS[q["label"]],
                "split_status": trial["split_status"],
                "text": build_text(topics[q["topic_id"]], trial),
            }
        )
    return rows


def balanced(rows: list[dict], per_class: int, rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["topic_id"], r["nct_id"])):
        by[r["label"]].append(r)
    out = []
    for label in sorted(by):
        pool = by[label][:]
        rng.shuffle(pool)
        out += pool[:per_class]
    rng.shuffle(out)
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    rng = random.Random(SEED)
    out = get_settings().paths.data_processed / "m4"

    train_all = load_pairs(2021)
    train_sub = balanced(train_all, MAX_TRAIN // 2, rng)
    topics = sorted({r["topic_id"] for r in train_sub})
    rng.shuffle(topics)
    val_topics = set(topics[: max(1, round(len(topics) * VAL_TOPIC_FRACTION))])
    train = [r for r in train_sub if r["topic_id"] not in val_topics]
    val = [r for r in train_sub if r["topic_id"] in val_topics]
    test = load_pairs(2022)
    subset = balanced(test, SUBSET_PER_CLASS, random.Random(SEED))
    subset_ids = {(r["topic_id"], r["nct_id"]) for r in subset}
    for r in test:
        r["in_subset200"] = (r["topic_id"], r["nct_id"]) in subset_ids
    write(out / "train.jsonl", train)
    write(out / "val.jsonl", val)
    write(out / "test_2022.jsonl", test)
    write(out / "subset200_2022.jsonl", subset)
    (out / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "authlens M4 eligibility pairs",
                "id": f"shiljana/{DATASET_SLUG}",
                "licenses": [{"name": "other"}],
            }
        ),
        encoding="utf-8",
    )
    for name, rows in [("train", train), ("val", val), ("test_2022", test), ("subset200", subset)]:
        n_exc = sum(r["label"] == "excluded" for r in rows)
        n_topics = len({r["topic_id"] for r in rows})
        print(f"{name}: {len(rows)} pairs, {n_exc} excluded, {n_topics} topics")
    print(f"val topics: {sorted(val_topics)}")

    if args.upload:
        # first time: create; afterwards: new version
        cmd = ["kaggle", "datasets", "create", "-p", str(out)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 and "already" in (res.stdout + res.stderr).lower():
            cmd = ["kaggle", "datasets", "version", "-p", str(out), "-m", "update"]
            res = subprocess.run(cmd, capture_output=True, text=True)
        print((res.stdout + res.stderr).strip())
        if res.returncode != 0:
            raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
