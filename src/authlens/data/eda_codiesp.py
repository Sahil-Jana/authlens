"""Exploratory data analysis for CodiEsp: a Markdown report plus PNG figures.

The test split is read only for aggregate statistics and leakage checks; no test text is
sampled for reading.
"""

import os
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from authlens.config import REPO_ROOT, get_settings
from authlens.data.codiesp import SPLITS, is_valid_code, load_codiesp
from authlens.data.leakage_codiesp import find_leakage, render_leakage

REPORT_PATH = REPO_ROOT / "reports" / "m1_codiesp_eda.md"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"

# First three slots of a colour-blind-checked categorical palette.
SPLIT_COLORS = {"train": "#257de0", "dev": "#f47230", "test": "#00b894"}
TYPE_COLORS = {"dx": "#257de0", "px": "#f47230"}
TYPE_NAMES = {"dx": "diagnoses (dx)", "px": "procedures (px)"}

# Spanish function words and common clinical words that are not also English words or
# abbreviations. Words like "de", "en", "no", "se" or "sin" are left out on purpose.
SPANISH_WORDS = frozenset(
    [
        *("el", "la", "los", "las", "del", "con", "que", "una", "por", "para", "como", "pero"),
        *("sus", "este", "esta", "estos", "estas", "fue", "fueron", "estaba", "presentaba"),
        *("sobre", "entre", "desde", "hasta", "tras", "muy", "también", "paciente", "años"),
    ]
)
SPANISH_CHARS = re.compile("[áéíóúüñ¿¡]", re.IGNORECASE)
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def likely_spanish_tokens(text: str) -> list[str]:
    found = []
    for token in WORD.findall(text):
        if len(token) > 1 and token.isupper():  # abbreviations such as LA or LOS
            continue
        if token.lower() in SPANISH_WORDS or SPANISH_CHARS.search(token):
            found.append(token.lower())
    return found


def doc_frequency(records: list[dict], code_type: str) -> Counter:
    """Number of documents each code is assigned to."""
    return Counter(code for r in records for code in r[f"{code_type}_codes"])


def unseen_stats(train: list[dict], other: list[dict], code_type: str) -> dict:
    """How much of `other`'s gold codes never appear in train."""
    seen = set(doc_frequency(train, code_type))
    freq = doc_frequency(other, code_type)
    unseen = set(freq) - seen
    occurrences = sum(freq.values())
    unseen_occurrences = sum(freq[code] for code in unseen)
    return {
        "occurrences": occurrences,
        "unseen_occurrences": unseen_occurrences,
        "occurrence_pct": 100 * unseen_occurrences / occurrences if occurrences else 0.0,
        "unique": len(freq),
        "unseen_unique": len(unseen),
        "unique_pct": 100 * len(unseen) / len(freq) if freq else 0.0,
    }


def _summary(values: list[int]) -> str:
    array = np.asarray(values)
    return (
        f"{array.mean():.1f} | {np.median(array):.1f} | "
        f"{np.percentile(array, 95):.1f} | {array.max()}"
    )


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _axes(columns: int, title: str):
    fig, axes = plt.subplots(1, columns, figsize=(5.5 * columns, 4), squeeze=False)
    fig.suptitle(title, color="#191919")
    for ax in axes[0]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#cccccc")
        ax.tick_params(colors="#666666")
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes[0]


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)


def _split_histogram(ax, records: dict, value, xlabel: str) -> None:
    values = {split: [value(r) for r in records[split]] for split in SPLITS}
    largest = max(max(v) for v in values.values())
    if largest <= 100:  # small integer counts: bins of whole width, centred on the integers
        width = -(-(largest + 1) // 20)
        bins = np.arange(-0.5, largest + width, width)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        bins = np.linspace(0, largest, 31)
    for split in SPLITS:
        weights = np.full(len(values[split]), 100 / len(values[split]))
        ax.hist(
            values[split],
            bins=bins,
            weights=weights,
            histtype="step",
            linewidth=2,
            color=SPLIT_COLORS[split],
            label=split,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("% of documents")
    ax.legend(frameon=False)


def make_figures(records: dict[str, list[dict]], unseen: dict, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = _axes(2, "Note length")
    for ax, lang, name in zip(axes, ("en", "es"), ("English", "Spanish"), strict=True):
        _split_histogram(
            ax, records, lambda r, k=lang: len(r[f"text_{k}"].split()), f"{name} words"
        )
    _save(fig, figures_dir / "m1_note_length.png")

    fig, axes = _axes(2, "Codes per document")
    for ax, code_type in zip(axes, ("dx", "px"), strict=True):
        _split_histogram(
            ax, records, lambda r, k=code_type: len(r[f"{k}_codes"]), TYPE_NAMES[code_type]
        )
    _save(fig, figures_dir / "m1_codes_per_doc.png")

    fig, axes = _axes(1, "Long tail: code frequency in train")
    ax = axes[0]
    for code_type in ("dx", "px"):
        frequencies = sorted(doc_frequency(records["train"], code_type).values(), reverse=True)
        ax.loglog(
            range(1, len(frequencies) + 1),
            frequencies,
            linewidth=2,
            color=TYPE_COLORS[code_type],
            label=TYPE_NAMES[code_type],
        )
    ax.set_xlabel("code rank (log)")
    ax.set_ylabel("documents with the code (log)")
    ax.legend(frameon=False)
    _save(fig, figures_dir / "m1_long_tail.png")

    fig, axes = _axes(2, "Gold codes that never appear in train")
    positions = np.arange(2)
    for ax, (key, title) in zip(
        axes,
        (("occurrence_pct", "% of code occurrences"), ("unique_pct", "% of unique codes")),
        strict=True,
    ):
        for shift, code_type in ((-0.2, "dx"), (0.2, "px")):
            heights = [unseen[split, code_type][key] for split in ("dev", "test")]
            bars = ax.bar(
                positions + shift,
                heights,
                width=0.38,
                color=TYPE_COLORS[code_type],
                label=TYPE_NAMES[code_type],
            )
            ax.bar_label(bars, fmt="%.1f%%", color="#191919", padding=2)
        ax.set_xticks(positions, ["dev", "test"])
        ax.set_title(title, color="#191919", fontsize=10)
        ax.set_ylim(0, 100)
        ax.legend(frameon=False)
    _save(fig, figures_dir / "m1_unseen_codes.png")

    letters, shares = chapter_shares(records)
    fig, ax = plt.subplots(figsize=(8, 9))
    positions = np.arange(len(letters))
    for index, split in enumerate(SPLITS):
        ax.barh(
            positions + (index - 1) * 0.27,
            [shares[split][letter] for letter in letters],
            height=0.25,
            color=SPLIT_COLORS[split],
            label=split,
        )
    ax.set_yticks(positions, letters)
    ax.invert_yaxis()
    ax.set_xlabel("% of dx code occurrences")
    ax.set_title("Diagnoses by ICD-10-CM chapter letter", color="#191919")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    _save(fig, figures_dir / "m1_dx_chapters.png")


def code_format_rows(records: dict[str, list[dict]]) -> list[list]:
    rows = []
    for split in SPLITS:
        for code_type in ("dx", "px"):
            codes = [c for r in records[split] for c in r[f"{code_type}_codes"]]
            bad = [c for c in codes if not is_valid_code(c, code_type)]
            lengths = ", ".join(str(n) for n in sorted({len(c) for c in bad})) or "-"
            share = f"{100 * len(bad) / len(codes):.1f}%"
            rows.append([split, code_type, len(codes), len(bad), share, lengths])
    return rows


def chapter_shares(records: dict[str, list[dict]]) -> tuple[list[str], dict]:
    counts = {
        split: Counter(code[0] for r in records[split] for code in r["dx_codes"])
        for split in SPLITS
    }
    letters = sorted(set().union(*counts.values()))
    shares = {
        split: {
            letter: 100 * counts[split][letter] / sum(counts[split].values()) for letter in letters
        }
        for split in SPLITS
    }
    return letters, shares


def _sample_cell(text: str) -> str:
    return " ".join(text[:600].split()).replace("|", "\\|")


def build_report(
    records: dict[str, list[dict]],
    report_path: Path = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
    seed: int = 42,
) -> str:
    train = records["train"]
    unseen = {
        (split, code_type): unseen_stats(train, records[split], code_type)
        for split in ("dev", "test")
        for code_type in ("dx", "px")
    }
    make_figures(records, unseen, figures_dir)
    figure_dir = Path(os.path.relpath(figures_dir, report_path.parent)).as_posix()

    def figure(name: str, alt: str) -> str:
        return f"![{alt}]({figure_dir}/{name}.png)"

    parts = [
        "# M1a: CodiEsp exploratory data analysis",
        "Generated by `python scripts/eda_codiesp.py`; do not edit by hand. Source: "
        "[CodiEsp v1.4](https://zenodo.org/records/3837305) (CC-BY 4.0; Miranda-Escalada, "
        "Gonzalez-Agirre, Krallinger). Official splits. The test split is used here only for "
        "aggregate statistics and leakage checks.",
        "## Documents",
        _table(
            ["Split", "Documents", "Span annotations", "Discontinuous", "Docs with no px code"],
            [
                [
                    split,
                    len(records[split]),
                    sum(len(r["spans"]) for r in records[split]),
                    sum(len(s["fragments"]) > 1 for r in records[split] for s in r["spans"]),
                    sum(not r["px_codes"] for r in records[split]),
                ]
                for split in SPLITS
            ],
        ),
        "Span offsets refer to the **Spanish** text (`text_es`). The English text is a machine "
        "translation and has no offsets.",
        "## Code format",
        "Codes are uppercased with whitespace removed and the dot kept. Those that do not match "
        "the full ICD-10-CM or 7-character ICD-10-PCS format are kept unchanged and listed in "
        "`data/processed/codiesp/nonconforming_codes.tsv`.",
        _table(
            ["Split", "Type", "Occurrences", "Non-conforming", "%", "Their lengths"],
            code_format_rows(records),
        ),
        "## Note length (words)",
        _table(
            ["Split", "Text", "Mean", "Median", "p95", "Max"],
            [
                [split, lang, *_summary(lengths).split(" | ")]
                for split in SPLITS
                for lang in ("en", "es")
                for lengths in [[len(r[f"text_{lang}"].split()) for r in records[split]]]
            ],
        ),
        figure("m1_note_length", "Note length histograms"),
        "## Codes per document",
        _table(
            ["Split", "Type", "Mean", "Median", "p95", "Max", "Unique codes in split"],
            [
                [
                    split,
                    code_type,
                    *_summary([len(r[f"{code_type}_codes"]) for r in records[split]]).split(" | "),
                    len(doc_frequency(records[split], code_type)),
                ]
                for split in SPLITS
                for code_type in ("dx", "px")
            ],
        ),
        figure("m1_codes_per_doc", "Codes per document"),
    ]

    once_rows = []
    for code_type in ("dx", "px"):
        freq = doc_frequency(train, code_type)
        once = sum(count == 1 for count in freq.values())
        top10 = sum(count for _, count in freq.most_common(10))
        once_rows.append(
            [
                code_type,
                len(freq),
                once,
                f"{100 * once / len(freq):.1f}%",
                f"{100 * top10 / sum(freq.values()):.1f}%",
            ]
        )
    parts += [
        "## Long tail (train)",
        "A code counts as seen once if it is assigned to exactly one train document.",
        _table(
            [
                "Type",
                "Unique codes",
                "Seen once",
                "% seen once",
                "Share of occurrences in top 10 codes",
            ],
            once_rows,
        ),
        figure("m1_long_tail", "Rank-frequency plot on train"),
        "## Unseen codes (never in train)",
        "An occurrence is one code assigned to one document.",
        _table(
            [
                "Split",
                "Type",
                "Unseen occurrences",
                "% of occurrences",
                "Unseen unique codes",
                "% of unique codes",
            ],
            [
                [
                    split,
                    code_type,
                    f"{s['unseen_occurrences']} / {s['occurrences']}",
                    f"**{s['occurrence_pct']:.1f}%**",
                    f"{s['unseen_unique']} / {s['unique']}",
                    f"**{s['unique_pct']:.1f}%**",
                ]
                for (split, code_type), s in unseen.items()
            ],
        ),
        f"A model that can only predict codes it saw in train cannot reach more than "
        f"{100 - unseen['dev', 'dx']['occurrence_pct']:.1f}% recall on dev diagnoses, or "
        f"{100 - unseen['dev', 'px']['occurrence_pct']:.1f}% on dev procedures.",
        figure("m1_unseen_codes", "Unseen code rates"),
    ]

    letters, shares = chapter_shares(records)
    parts += [
        "## Diagnoses by ICD-10-CM chapter (first letter)",
        "% of dx code occurrences. A first letter is only an approximation of a chapter: C and "
        "part of D are neoplasms, the rest of D is blood disorders, and H covers eye and ear.",
        _table(
            ["Letter", *SPLITS],
            [[letter, *(f"{shares[s][letter]:.1f}" for s in SPLITS)] for letter in letters],
        ),
        figure("m1_dx_chapters", "Diagnoses by chapter letter"),
    ]

    translation_rows = []
    for split in SPLITS:
        hits = [likely_spanish_tokens(r["text_en"]) for r in records[split]]
        total_words = sum(len(WORD.findall(r["text_en"])) for r in records[split])
        total_hits = sum(map(len, hits))
        translation_rows.append(
            [
                split,
                total_hits,
                f"{1000 * total_hits / total_words:.2f}",
                f"{100 * sum(bool(h) for h in hits) / len(hits):.1f}%",
            ]
        )
    common = Counter(t for r in train for t in likely_spanish_tokens(r["text_en"])).most_common(15)
    parts += [
        "## Translation quality",
        "Heuristic: a token in `text_en` counts as likely untranslated if it is on a short "
        "Spanish word list or has a Spanish accent, ñ, ¿ or ¡. All-caps tokens are skipped. It "
        "also flags accented proper names, and misses Spanish words without accents that are "
        "not on the list, so read it as a rough indicator.",
        _table(["Split", "Flagged tokens", "Per 1,000 words", "Docs with any"], translation_rows),
        "Most frequent flagged tokens in train: "
        + (", ".join(f"{token} ({count})" for token, count in common) or "none"),
        "### Three random train documents (first 600 characters)",
        _table(
            ["doc_id", "Spanish (original)", "English (machine translation)"],
            [
                [r["doc_id"], _sample_cell(r["text_es"]), _sample_cell(r["text_en"])]
                for r in random.Random(seed).sample(train, 3)
            ],
        ),
        "## Leakage checks",
        render_leakage(find_leakage(records)),
    ]

    report = "\n\n".join(parts) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8", newline="\n")
    return report


def run() -> Path:
    records = {split: load_codiesp(split, allow_test=True) for split in SPLITS}
    build_report(records, seed=get_settings().seed)
    return REPORT_PATH
