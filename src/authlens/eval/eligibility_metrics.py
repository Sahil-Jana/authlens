"""Metrics for patient-trial eligibility decisions. Positive class = "excluded".

Labels are "eligible" / "excluded" strings. Also: evidence-quote matching against the patient
text (exact after whitespace normalisation, and fuzzy).
"""

import re
from difflib import SequenceMatcher

import numpy as np

CLASSES = ("eligible", "excluded")
FUZZY_THRESHOLD = 0.85


def confusion(gold: list[str], pred: list[str]) -> dict[str, int]:
    """Counts with 'excluded' as positive: tp, fp, fn, tn."""
    pairs = list(zip(gold, pred, strict=True))
    return {
        "tp": sum(g == "excluded" and p == "excluded" for g, p in pairs),
        "fp": sum(g == "eligible" and p == "excluded" for g, p in pairs),
        "fn": sum(g == "excluded" and p == "eligible" for g, p in pairs),
        "tn": sum(g == "eligible" and p == "eligible" for g, p in pairs),
    }


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def accuracy(gold: list[str], pred: list[str]) -> float:
    return _ratio(sum(g == p for g, p in zip(gold, pred, strict=True)), len(gold))


def scores(gold: list[str], pred: list[str]) -> dict[str, float]:
    c = confusion(gold, pred)
    precision, recall = _ratio(c["tp"], c["tp"] + c["fp"]), _ratio(c["tp"], c["tp"] + c["fn"])
    specificity = _ratio(c["tn"], c["tn"] + c["fp"])
    return {
        "accuracy": accuracy(gold, pred),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        **c,
    }


def bootstrap_accuracy_ci(
    gold: list[str], pred: list[str], n: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """95% percentile bootstrap CI of accuracy over pairs."""
    hits = np.array([g == p for g, p in zip(gold, pred, strict=True)], dtype=float)
    rng = np.random.default_rng(seed)
    means = hits[rng.integers(0, len(hits), size=(n, len(hits)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def evaluate_decisions(gold: list[str], pred: list[str], seed: int = 42) -> dict:
    out = scores(gold, pred)
    out["accuracy_ci"] = bootstrap_accuracy_ci(gold, pred, seed=seed)
    out["n"] = len(gold)
    return out


# --- evidence faithfulness ----------------------------------------------------------------


def _squash(text: str) -> str:
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def exact_match(quote: str, patient: str) -> bool:
    """The quote appears verbatim (whitespace differences ignored)."""
    return _squash(quote) in _squash(patient)


def fuzzy_match(quote: str, patient: str, threshold: float = FUZZY_THRESHOLD) -> bool:
    """Case, punctuation and small wording differences ignored: some window of the patient
    tokens (same length as the quote) matches the quote tokens with ratio >= threshold."""
    q, p = _tokens(quote), _tokens(patient)
    if not q:
        return False
    if len(q) >= len(p):
        return SequenceMatcher(None, q, p, autojunk=False).ratio() >= threshold
    size = len(q)
    for start in range(len(p) - size + 1):
        if SequenceMatcher(None, q, p[start : start + size], autojunk=False).ratio() >= threshold:
            return True
    return False


def evidence_stats(items: list[tuple[str | None, str]]) -> dict[str, float | int]:
    """items = (quote or None, patient text). Rates are over non-null quotes."""
    quotes = [(q, p) for q, p in items if q and q.strip()]
    exact = sum(exact_match(q, p) for q, p in quotes)
    fuzzy = sum(exact_match(q, p) or fuzzy_match(q, p) for q, p in quotes)
    return {
        "quotes": len(quotes),
        "exact": exact,
        "fuzzy": fuzzy,
        "exact_rate": _ratio(exact, len(quotes)),
        "fuzzy_rate": _ratio(fuzzy, len(quotes)),
    }
