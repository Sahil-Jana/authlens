"""Metrics for multi-label ICD-10 coding, computed for one code type (dx or px) at a time.

`gold` maps doc_id to a set of codes. `pred` maps doc_id to either a set of codes or a dict
code -> score. Documents absent from `pred` count as "nothing predicted".

Precision/recall/F1 use the predicted set. MAP uses `ranking` if given (same format as `pred`,
usually a longer scored list), else `pred`. Codes are ranked by descending score, ties by code;
a set has no scores, so it is ranked alphabetically. Codes are compared case-insensitively.

"map" follows the official CodiEsp script: the average runs over documents with a non-empty
ranking, and a document with no gold codes scores 0. "map_gold_docs" averages over documents
that have gold codes instead, so it does not depend on which documents got predictions.
"""

from collections import Counter

import numpy as np

# ICD-10-CM chapters by first three characters (FY2018).
CHAPTERS = (
    ("A00", "B99", "01 Infectious and parasitic"),
    ("C00", "D49", "02 Neoplasms"),
    ("D50", "D89", "03 Blood and immune"),
    ("E00", "E89", "04 Endocrine, nutritional, metabolic"),
    ("F01", "F99", "05 Mental and behavioural"),
    ("G00", "G99", "06 Nervous system"),
    ("H00", "H59", "07 Eye and adnexa"),
    ("H60", "H95", "08 Ear and mastoid"),
    ("I00", "I99", "09 Circulatory"),
    ("J00", "J99", "10 Respiratory"),
    ("K00", "K95", "11 Digestive"),
    ("L00", "L99", "12 Skin"),
    ("M00", "M99", "13 Musculoskeletal"),
    ("N00", "N99", "14 Genitourinary"),
    ("O00", "O9A", "15 Pregnancy and childbirth"),
    ("P00", "P96", "16 Perinatal"),
    ("Q00", "Q99", "17 Congenital"),
    ("R00", "R99", "18 Symptoms and signs"),
    ("S00", "T88", "19 Injury and poisoning"),
    ("V00", "Y99", "20 External causes"),
    ("Z00", "Z99", "21 Health status factors"),
    ("U00", "U85", "22 Special purposes"),
)


def chapter_of(code: str) -> str:
    head = code[:3].upper()
    return next((name for low, high, name in CHAPTERS if low <= head <= high), "unknown")


def ranked(codes) -> list[str]:
    """Order a set, or a code -> score dict, best first."""
    if isinstance(codes, dict):
        return sorted(codes, key=lambda c: (-codes[c], c))
    return sorted(codes)


def _upper(mapping: dict, length: int | None = None) -> dict:
    """Uppercase (and optionally truncate) codes. Merged codes keep their best score."""
    result = {}
    for doc_id, codes in mapping.items():
        if isinstance(codes, dict):
            scores: dict[str, float] = {}
            for code, score in codes.items():
                key = code.upper()[:length]
                scores[key] = max(score, scores.get(key, score))
            result[doc_id] = scores
        else:
            result[doc_id] = {code.upper()[:length] for code in codes}
    return result


def prf(tp: float, fp: float, fn: float) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _doc_counts(gold: dict, pred: dict, keep=lambda code: True) -> np.ndarray:
    """One row (tp, fp, fn) per gold document, over the codes that pass `keep`."""
    rows = []
    for doc_id in sorted(gold):
        truth = {c for c in gold[doc_id] if keep(c)}
        found = {c for c in pred.get(doc_id, ()) if keep(c)}
        rows.append((len(truth & found), len(found - truth), len(truth - found)))
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def bootstrap_f1(counts: np.ndarray, n_resamples: int, seed: int) -> tuple[float, float]:
    """95% percentile interval of micro F1, resampling documents with replacement."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    tp, fp, fn = counts[picks].sum(axis=1).T
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(n_resamples), where=denominator > 0)
    low, high = np.percentile(f1, [2.5, 97.5])
    return float(low), float(high)


def mean_average_precision(gold: dict, ranking: dict, docs: str = "ranked") -> float:
    """Mean over documents with a ranking (official) or, with docs="gold", with gold codes."""
    precisions = []
    for doc_id, truth in gold.items():
        if not (truth if docs == "gold" else ranking.get(doc_id)):
            continue
        hits, total = 0, 0.0
        for rank, code in enumerate(ranked(ranking.get(doc_id, ())), start=1):
            if code in truth:
                hits += 1
                total += hits / rank
        precisions.append(total / len(truth) if truth else 0.0)
    return float(np.mean(precisions)) if precisions else 0.0


def _per_code(gold: dict, pred: dict) -> tuple[Counter, Counter, Counter]:
    tp, fp, fn = Counter(), Counter(), Counter()
    for doc_id, truth in gold.items():
        found = set(pred.get(doc_id, ()))
        tp.update(truth & found)
        fp.update(found - truth)
        fn.update(truth - found)
    return tp, fp, fn


def _core(gold: dict, pred: dict, ranking: dict, n_resamples: int, seed: int) -> dict:
    counts = _doc_counts(gold, pred)
    tp, fp, fn = _per_code(gold, pred)
    codes = set().union(*gold.values()) if gold else set()
    macro = [prf(tp[c], fp[c], fn[c])["f1"] for c in codes]
    return {
        **prf(*counts.sum(axis=0).tolist()),
        "f1_ci": bootstrap_f1(counts, n_resamples, seed),
        "macro_f1": float(np.mean(macro)) if macro else 0.0,
        "map": mean_average_precision(gold, ranking),
        "map_gold_docs": mean_average_precision(gold, ranking, docs="gold"),
    }


def evaluate(
    gold: dict,
    pred: dict,
    train_codes: set[str],
    *,
    code_type: str = "dx",
    ranking: dict | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
    top_errors: int = 15,
) -> dict:
    """All metrics for one code type. `code_type` is "dx" or "px"."""
    if code_type not in ("dx", "px"):
        raise ValueError(f"code_type must be 'dx' or 'px', got {code_type!r}")
    if not gold:
        raise ValueError("gold is empty")
    unknown = set(pred) - set(gold)
    unknown |= set(ranking or {}) - set(gold)
    if unknown:
        raise ValueError(f"Predictions for documents not in gold: {sorted(unknown)[:3]}")

    ranking = pred if ranking is None else ranking
    gold_u, pred_u, ranking_u = _upper(gold), _upper(pred), _upper(ranking)
    seen = {code.upper() for code in train_codes}

    result = _core(gold_u, pred_u, ranking_u, n_resamples, seed)
    result["n_docs"] = len(gold_u)

    for name, keep in (("seen", seen.__contains__), ("unseen", lambda c: c not in seen)):
        counts = _doc_counts(gold_u, pred_u, keep)
        tp, fp, fn = counts.sum(axis=0).tolist()
        result[name] = {**prf(tp, fp, fn), "gold": tp + fn, "predicted": tp + fp}

    tp, fp, fn = _per_code(gold_u, pred_u)
    result["errors"] = {
        "false_negatives": sorted(fn.items(), key=lambda kv: (-kv[1], kv[0]))[:top_errors],
        "false_positives": sorted(fp.items(), key=lambda kv: (-kv[1], kv[0]))[:top_errors],
    }

    if code_type == "dx":
        chapters: dict[str, list[int]] = {}
        for index, counter in enumerate((tp, fp, fn)):
            for code, count in counter.items():
                chapters.setdefault(chapter_of(code), [0, 0, 0])[index] += count
        result["chapters"] = {
            name: {**prf(*values), "gold": values[0] + values[2]}
            for name, values in sorted(chapters.items())
        }
    else:
        result["trunc4"] = _core(
            _upper(gold_u, 4), _upper(pred_u, 4), _upper(ranking_u, 4), n_resamples, seed
        )
    return result
