"""EDA for TREC Clinical Trials 2021/2022: a Markdown report plus PNG figures.

2022 is read only for aggregate statistics and the topic-overlap check; no 2022 topic text is
printed or written to the report.
"""

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from authlens.config import REPO_ROOT
from authlens.data.eda_codiesp import FIGURES_DIR, _axes, _save, _table
from authlens.data.trec_ct import (
    LABELS,
    YEARS,
    load_trec,
    missing_from_corpus,
    processed_root,
)

REPORT_PATH = REPO_ROOT / "reports" / "m1_trec_eda.md"
NEAR_DUPLICATE_THRESHOLD = 0.9
YEAR_COLORS = {2021: "#257de0", 2022: "#f47230"}
LABEL_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}
LABEL_NAMES = {0: "0 not relevant", 1: "1 excluded", 2: "2 eligible"}
STATUS_NAMES = {
    "ok": "clean: both lists non-empty",
    "inclusion_only": "only an inclusion list",
    "exclusion_only": "only an exclusion list",
    "no_heading": "text but no recognised heading",
    "empty": "no eligibility text",
}


def topic_overlap(first: list[dict], second: list[dict]) -> dict:
    """Exact (case and whitespace ignored) and TF-IDF near-duplicate topics across two sets."""

    def normalised(topic):
        return " ".join(topic["text"].lower().split())

    seen = {normalised(t): t["topic_id"] for t in first}
    exact = [(seen[normalised(t)], t["topic_id"]) for t in second if normalised(t) in seen]
    matrix = TfidfVectorizer().fit_transform(t["text"] for t in [*first, *second])
    # Rows are L2-normalised, so the dot product is the cosine similarity.
    similarity = (matrix[: len(first)] @ matrix[len(first) :].T).toarray()
    near = [
        (first[i]["topic_id"], second[j]["topic_id"], float(similarity[i, j]))
        for i, j in zip(*(similarity > NEAR_DUPLICATE_THRESHOLD).nonzero(), strict=True)
    ]
    return {"exact": exact, "near": near, "max_similarity": float(similarity.max())}


def scan_trials(path: Path) -> dict:
    """One batched pass over trials.parquet, keeping only ids and lengths in memory."""
    ids, statuses = [], []
    counts = {"inclusion": [], "exclusion": []}
    words = {"inclusion": [], "exclusion": []}
    columns = ["nct_id", "split_status", "inclusion_criteria", "exclusion_criteria"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=5000, columns=columns):
        data = batch.to_pydict()
        ids += data["nct_id"]
        statuses += data["split_status"]
        for kind in counts:
            for criteria in data[f"{kind}_criteria"]:
                counts[kind].append(len(criteria))
                words[kind] += [len(c.split()) for c in criteria]
    return {"ids": ids, "statuses": statuses, "counts": counts, "words": words}


def _stats(values: list[int]) -> list:
    a = np.asarray(values)
    return [
        a.min(),
        f"{a.mean():.1f}",
        f"{np.median(a):.0f}",
        f"{np.percentile(a, 95):.0f}",
        a.max(),
    ]


STAT_HEADER = ["Min", "Mean", "Median", "p95", "Max"]


def label_counts_per_topic(data: dict) -> dict[str, Counter]:
    counts = {t["topic_id"]: Counter() for t in data["topics"]}
    for q in data["qrels"]:
        counts[q["topic_id"]][q["label"]] += 1
    return counts


def make_figures(years: dict, per_topic: dict, trials: dict, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = _axes(2, "Topics")
    for year in YEARS:
        for ax, values in zip(
            axes,
            (
                [len(t["text"].split()) for t in years[year]["topics"]],
                [sum(c.values()) for c in per_topic[year].values()],
            ),
            strict=True,
        ):
            ax.hist(
                values,
                bins=15,
                histtype="step",
                linewidth=2,
                color=YEAR_COLORS[year],
                label=str(year),
            )
    axes[0].set_xlabel("topic length (words)")
    axes[1].set_xlabel("judged trials per topic")
    for ax in axes:
        ax.set_ylabel("topics")
        ax.legend(frameon=False)
    _save(fig, figures_dir / "m1_trec_topics.png")

    fig, axes = _axes(2, "Labels per topic (sorted by eligible count)")
    for ax, year in zip(axes, YEARS, strict=True):
        ordered = sorted(per_topic[year].values(), key=lambda c: -c[2])
        bottom = np.zeros(len(ordered))
        for label in reversed(LABELS):
            heights = np.array([c[label] for c in ordered])
            ax.bar(
                range(len(ordered)),
                heights,
                bottom=bottom,
                width=0.85,
                color=LABEL_COLORS[label],
                label=LABEL_NAMES[label],
            )
            bottom += heights
        ax.set_title(str(year), color="#191919", fontsize=10)
        ax.set_xlabel("topic")
        ax.set_ylabel("judged trials")
        ax.set_ylim(0, bottom.max() * 1.3)  # room for the legend above the bars
        ax.legend(frameon=False, ncols=3, loc="upper center", fontsize=8)
    _save(fig, figures_dir / "m1_trec_labels.png")

    fig, axes = _axes(2, "Criteria in the corpus (clipped at the right edge)")
    for ax, key, clip, xlabel in (
        (axes[0], "counts", 40, "criteria per trial"),
        (axes[1], "words", 80, "words per criterion"),
    ):
        for kind, color in (("inclusion", "#257de0"), ("exclusion", "#f47230")):
            ax.hist(
                np.minimum(trials[key][kind], clip),
                bins=np.arange(clip + 2) - 0.5,
                histtype="step",
                linewidth=2,
                color=color,
                label=kind,
            )
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False)
    _save(fig, figures_dir / "m1_trec_criteria.png")


def build_report(
    processed_dir: Path | None = None,
    report_path: Path = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Write the report and return the headline numbers."""
    folder = processed_dir or processed_root()
    years = {y: load_trec(y, allow_test=True, processed_dir=folder) for y in YEARS}
    trials = scan_trials(folder / "trials.parquet")
    corpus = set(trials["ids"])
    per_topic = {y: label_counts_per_topic(years[y]) for y in YEARS}
    overlap = topic_overlap(years[2021]["topics"], years[2022]["topics"])
    make_figures(years, per_topic, trials, figures_dir)
    figure_dir = Path(os.path.relpath(figures_dir, report_path.parent)).as_posix()

    def figure(name: str, alt: str) -> str:
        return f"![{alt}]({figure_dir}/{name}.png)"

    total = len(corpus)
    statuses = Counter(trials["statuses"])
    status_of = dict(zip(trials["ids"], trials["statuses"], strict=True))

    label_rows, missing_rows, zero_rows, judged_split_rows = [], [], [], []
    summary = {
        "trials": total,
        "split_failure_pct": 100 * (total - statuses["ok"]) / total,
        "statuses": dict(statuses),
        "overlap": overlap,
        "years": {},
    }
    for year in YEARS:
        qrels = years[year]["qrels"]
        labels = Counter(q["label"] for q in qrels)
        missing = missing_from_corpus(qrels, corpus)
        zero = [t for t, c in per_topic[year].items() if not c[2]]
        judged = {q["nct_id"] for q in qrels} & corpus
        failed = sum(status_of[i] != "ok" for i in judged)
        label_rows.append(
            [
                year,
                *(f"{labels[x]} ({100 * labels[x] / len(qrels):.1f}%)" for x in LABELS),
                len(qrels),
            ]
        )
        missing_rows.append(
            [
                year,
                len(qrels),
                len(missing),
                f"{100 * len(missing) / len(qrels):.2f}%",
                len({trial for _, trial in missing}),
            ]
        )
        zero_rows.append([year, len(zero), ", ".join(zero) or "-"])
        judged_split_rows.append([year, len(judged), failed, f"{100 * failed / len(judged):.1f}%"])
        summary["years"][year] = {
            "topics": len(years[year]["topics"]),
            "qrels": len(qrels),
            "labels": {x: labels[x] for x in LABELS},
            "missing": len(missing),
            "zero_eligible": len(zero),
        }

    parts = [
        "# M1b: TREC Clinical Trials 2021/2022 exploratory data analysis",
        "Generated by `python scripts/eda_trec.py`; do not edit by hand. Both years use the "
        "ClinicalTrials.gov snapshot of 2021-04-27. 2021 is the development year; 2022 is held "
        "out and used here only for aggregate statistics and the overlap check.",
        "## Topics",
        _table(
            ["Year", "Topics", *(f"{h} words" for h in STAT_HEADER)],
            [
                [
                    y,
                    len(years[y]["topics"]),
                    *_stats([len(t["text"].split()) for t in years[y]["topics"]]),
                ]
                for y in YEARS
            ],
        ),
        "## Judged trials per topic",
        _table(
            ["Year", *STAT_HEADER],
            [[y, *_stats([sum(c.values()) for c in per_topic[y].values()])] for y in YEARS],
        ),
        figure("m1_trec_topics", "Topic length and judged trials per topic"),
        "## Labels",
        _table(["Year", *(LABEL_NAMES[x] for x in LABELS), "Total"], label_rows),
        "Per topic (number of judged trials with each label):",
        _table(
            ["Year", "Label", *STAT_HEADER],
            [
                [y, LABEL_NAMES[x], *_stats([c[x] for c in per_topic[y].values()])]
                for y in YEARS
                for x in LABELS
            ],
        ),
        "Topics with zero eligible trials:",
        _table(["Year", "Count", "Topic ids"], zero_rows),
        figure("m1_trec_labels", "Label counts for each topic"),
        "## Judged trials missing from the corpus",
        _table(
            ["Year", "Judgements", "Missing", "% missing", "Unique trials missing"], missing_rows
        ),
        "## Inclusion/exclusion split",
        f"{total} trials. A split is clean when both lists are non-empty; everything else counts "
        f"as a failure: **{summary['split_failure_pct']:.1f}%**. Some of these trials really do "
        "state only one kind of criterion, so this is an upper bound on parser errors. The full "
        "text is always kept in `raw_criteria_text`.",
        _table(
            ["Outcome", "Trials", "%"],
            [
                [STATUS_NAMES[s], statuses[s], f"{100 * statuses[s] / total:.1f}%"]
                for s in STATUS_NAMES
            ],
        ),
        "Among judged trials (unique per year):",
        _table(["Year", "Judged trials", "Not clean", "%"], judged_split_rows),
        "## Criteria counts and lengths",
        "Over all trials, including those without a clean split.",
        _table(
            ["List", "Measure", *STAT_HEADER],
            [
                [kind, name, *_stats(trials[key][kind])]
                for kind in ("inclusion", "exclusion")
                for key, name in (("counts", "criteria per trial"), ("words", "words each"))
            ],
        ),
        figure("m1_trec_criteria", "Criteria per trial and words per criterion"),
        "## Topic overlap between 2021 and 2022",
        f"- Exact duplicates (case and whitespace ignored): {len(overlap['exact'])}",
        f"- TF-IDF cosine > {NEAR_DUPLICATE_THRESHOLD}: {len(overlap['near'])}",
        f"- Highest cosine of any pair: {overlap['max_similarity']:.3f}",
    ]
    parts += [f"- 2021 `{a}` / 2022 `{b}`: {s:.3f}" for a, b, s in overlap["near"]]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    return summary
