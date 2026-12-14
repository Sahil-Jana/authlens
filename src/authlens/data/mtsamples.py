"""MTSamples medical transcriptions, used only as inputs for the public demo.

The notes have no gold labels. They are never used for training or evaluation.
"""

import json
import random
import shutil
from pathlib import Path

import pandas as pd

from authlens.config import REPO_ROOT, get_settings

CSV_NAME = "mtsamples.csv"
APP_DEMO_PATH = REPO_ROOT / "app" / "demo_notes.jsonl"

MIN_WORDS, MAX_WORDS = 150, 1200
NOTES_PER_GROUP = 5
# Specialties relevant to prior authorization. A note listed under several of them counts
# for the first group here, so the broad "Surgery" label comes last.
DEMO_GROUPS = {
    "oncology/hematology": ("Hematology - Oncology",),
    "neurology": ("Neurology", "Neurosurgery"),
    "cardiology": ("Cardiovascular / Pulmonary",),
    "orthopedics": ("Orthopedic",),
    "radiology": ("Radiology",),
    "surgery": ("Surgery",),
}


def raw_root() -> Path:
    return get_settings().paths.data_raw / "mtsamples"


def processed_root() -> Path:
    return get_settings().paths.data_processed / "mtsamples"


def word_count(text: str) -> int:
    return len(text.split())


def clean(frame: pd.DataFrame) -> tuple[list[dict], dict[str, int]]:
    """Strip, drop empty transcriptions and merge duplicates.

    Returns one record per unique transcription, plus the row count after each step. The
    first row of a duplicate group gives the id, name and description; `specialties` lists
    every specialty the transcription appears under.
    """
    counts = {"raw rows": len(frame)}
    columns = ["medical_specialty", "sample_name", "description", "transcription"]
    frame = frame[columns].fillna("").apply(lambda column: column.str.strip())
    frame = frame[frame["transcription"] != ""]
    counts["non-empty transcription"] = len(frame)

    records: dict[str, dict] = {}
    for row in frame.itertuples():
        record = records.setdefault(
            row.transcription,
            {
                "note_id": f"mts-{row.Index:04d}",
                "specialty": row.medical_specialty,
                "specialties": [],
                "sample_name": row.sample_name,
                "description": row.description,
                "text": row.transcription,
            },
        )
        if row.medical_specialty not in record["specialties"]:
            record["specialties"].append(row.medical_specialty)
    counts["unique transcription"] = len(records)
    return list(records.values()), counts


def demo_group(record: dict) -> str | None:
    for group, specialties in DEMO_GROUPS.items():
        if set(specialties) & set(record["specialties"]):
            return group
    return None


def select_demo(records: list[dict], seed: int, per_group: int = NOTES_PER_GROUP) -> list[dict]:
    """Sample `per_group` notes of MIN_WORDS..MAX_WORDS words from each demo group."""
    rng = random.Random(seed)
    eligible = [r for r in records if MIN_WORDS <= word_count(r["text"]) <= MAX_WORDS]
    chosen = []
    for group in DEMO_GROUPS:
        pool = sorted((r for r in eligible if demo_group(r) == group), key=lambda r: r["note_id"])
        chosen += rng.sample(pool, min(per_group, len(pool)))
    return sorted(chosen, key=lambda r: r["note_id"])


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_raw() -> pd.DataFrame:
    return pd.read_csv(raw_root() / CSV_NAME, dtype=str, encoding="utf-8")


def prepare() -> tuple[dict[str, int], list[dict]]:
    """Write notes.jsonl, demo_notes.jsonl and the committed copy in app/."""
    records, counts = clean(read_raw())
    demo = select_demo(records, get_settings().seed)
    out = processed_root()
    write_jsonl(records, out / "notes.jsonl")
    write_jsonl(demo, out / "demo_notes.jsonl")
    APP_DEMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "demo_notes.jsonl", APP_DEMO_PATH)
    return counts, demo
