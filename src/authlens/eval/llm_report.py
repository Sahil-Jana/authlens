"""Comparisons for the LLM report: paired bootstrap between runs and causes of code errors."""

import re

import numpy as np

from authlens.eval.coding_metrics import chapter_of

# A negation cue earlier in the same sentence as the quoted evidence (English or Spanish).
NEGATION = re.compile(
    r"\b(no|not|without|negative|ruled out|absence|denied|denies|sin|ni|nunca|negativ\w+|"
    r"descart\w+|ausencia|niega)\b",
    re.IGNORECASE,
)


def doc_f1(gold: set, pred: set) -> float | None:
    """F1 of one document; None if there is nothing to find and nothing was predicted."""
    if not gold and not pred:
        return None
    return 2 * len(gold & pred) / (len(gold) + len(pred))


def paired_bootstrap(first, second, n_resamples: int = 10000, seed: int = 42) -> dict:
    """Mean per-document difference first - second, 95% interval and two-sided p-value."""
    difference = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(difference), size=(n_resamples, len(difference)))
    means = difference[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    tail = min((means <= 0).mean(), (means >= 0).mean())
    return {
        "difference": float(difference.mean()),
        "ci": (float(low), float(high)),
        "p_value": float(min(1.0, 2 * tail)),
        "n": len(difference),
    }


def negated_in_note(evidence: str, note: str) -> bool:
    note = " ".join(note.split()).casefold()
    evidence = " ".join(evidence.split()).casefold()
    at = note.find(evidence) if evidence else -1
    if at < 0:
        return False
    sentence_start = max(note.rfind(mark, 0, at) for mark in ".;:") + 1
    return bool(NEGATION.search(note[sentence_start : at + len(evidence)]))


def _bare(code: str) -> str:
    return code.replace(".", "")


def _relation(code: str, others: set[str], kind: str) -> str | None:
    """How `code` relates to the closest of `others`, or None."""
    mine = _bare(code)
    other = [_bare(c) for c in others]
    if any(mine.startswith(c) and mine != c for c in other):
        return "longer"
    if any(c.startswith(mine) and mine != c for c in other):
        return "shorter"
    if any(c[:3] == mine[:3] for c in other):
        return "sibling"
    if kind == "dx" and any(chapter_of(c) == chapter_of(code) for c in others):
        return "chapter"
    if kind == "px" and any(c[:2] == mine[:2] for c in other):
        return "chapter"
    return None


def fn_cause(code: str, kind: str, gold: set[str], pred: set[str]) -> str:
    """Why a gold code was missed, judged by the wrong predictions in the same document."""
    relation = _relation(code, pred - gold, kind)
    causes = {
        "longer": "predicted too general",  # the gold code extends a predicted one
        "shorter": "predicted too specific",
        "sibling": "sibling code",
        "chapter": "same chapter, other category",
    }
    if relation:
        return causes[relation]
    return "missed symptom/sign" if kind == "dx" and code.startswith("R") else "not found"


def fp_cause(
    code: str,
    kind: str,
    gold: set[str],
    pred: set[str],
    negated: bool = False,
    wrong_chapter: bool = False,
) -> str:
    """Why a predicted code is wrong, judged by the missed gold codes in the same document."""
    relation = _relation(code, gold - pred, kind)
    if relation in ("longer", "shorter"):
        return "too specific" if relation == "longer" else "too general"
    if relation == "sibling":
        return "sibling code"
    if negated:
        return "negated in note"
    if wrong_chapter:
        return "wrong chapter (same text as gold)"
    if relation == "chapter":
        return "same chapter, other category"
    return "no related gold code"
