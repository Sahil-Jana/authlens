"""Short EDA for MTSamples: a Markdown report."""

from collections import Counter

import numpy as np

from authlens.config import REPO_ROOT
from authlens.data.eda_codiesp import _table
from authlens.data.mtsamples import (
    MAX_WORDS,
    MIN_WORDS,
    clean,
    demo_group,
    processed_root,
    read_jsonl,
    read_raw,
    word_count,
)

REPORT_PATH = REPO_ROOT / "reports" / "m1_mtsamples_eda.md"


def _length_row(name: str, records: list[dict]) -> list:
    words = np.asarray([word_count(r["text"]) for r in records])
    return [
        name,
        len(words),
        words.min(),
        f"{words.mean():.0f}",
        f"{np.median(words):.0f}",
        f"{np.percentile(words, 95):.0f}",
        words.max(),
    ]


def build_report() -> str:
    records, counts = clean(read_raw())
    demo = read_jsonl(processed_root() / "demo_notes.jsonl")
    empty = counts["raw rows"] - counts["non-empty transcription"]
    duplicates = counts["non-empty transcription"] - counts["unique transcription"]
    multi = sum(len(r["specialties"]) > 1 for r in records)
    specialties = Counter(s for r in records for s in r["specialties"])
    demo_mix = Counter(map(demo_group, demo))

    report = "\n\n".join(
        [
            "# M1c: MTSamples EDA",
            "Demo inputs only: no gold labels, never used for training or evaluation.",
            "## Rows",
            _table(["step", "rows"], [[step, rows] for step, rows in counts.items()]),
            f"Removed: {empty} empty, {duplicates} duplicates (exact match after stripping). "
            f"{multi} unique notes are listed under more than one specialty.",
            "## Top 15 specialties",
            "Unique notes per specialty; a note counts under each of its specialties.",
            _table(["specialty", "notes"], [list(item) for item in specialties.most_common(15)]),
            "## Note length (words)",
            _table(
                ["set", "notes", "min", "mean", "median", "p95", "max"],
                [_length_row("all unique", records), _length_row("demo", demo)],
            ),
            "## Demo set",
            f"Seeded sample of notes with {MIN_WORDS} to {MAX_WORDS} words.",
            _table(["group", "notes"], [list(item) for item in sorted(demo_mix.items())]),
        ]
    )
    REPORT_PATH.write_text(report + "\n", encoding="utf-8", newline="\n")
    return report
