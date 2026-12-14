"""Non-LLM baselines for ICD-10 coding. All fitting and tuning uses train records only.

Each baseline scores one code type ("dx" or "px") and returns, per document, a ranked dict
code -> score (at most RANK_DEPTH codes) and the predicted set.
"""

import heapq
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

RANK_DEPTH = 100  # length of the ranked list used for MAP


@dataclass
class Output:
    pred: dict[str, set[str]]
    ranking: dict[str, dict[str, float]]
    params: dict


def gold_of(records: list[dict], kind: str) -> dict[str, set[str]]:
    return {r["doc_id"]: set(r[f"{kind}_codes"]) for r in records}


def micro_f1(gold: list[set], pred: list[set]) -> float:
    tp = sum(len(g & p) for g, p in zip(gold, pred, strict=True))
    size = sum(map(len, gold)) + sum(map(len, pred))
    return 2 * tp / size if size else 0.0


def _folds(n: int, seed: int):
    return KFold(n_splits=5, shuffle=True, random_state=seed).split(range(n))


# --- B0: most frequent train codes ------------------------------------------------------


def _by_frequency(records: list[dict], kind: str) -> list[tuple[str, int]]:
    counts = Counter(c for r in records for c in r[f"{kind}_codes"])
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def frequency_baseline(train: list[dict], docs: list[dict], kind: str, seed: int = 42) -> Output:
    """Predict the k most frequent train codes; k is chosen by 5-fold CV on train."""
    grid = range(1, 51)
    totals = Counter()
    for fit, held in _folds(len(train), seed):
        order = [c for c, _ in _by_frequency([train[i] for i in fit], kind)]
        gold = [set(train[i][f"{kind}_codes"]) for i in held]
        for k in grid:
            totals[k] += micro_f1(gold, [set(order[:k])] * len(gold))
    k = max(grid, key=lambda k: (totals[k], -k))

    top = _by_frequency(train, kind)[:RANK_DEPTH]
    scores = {code: count / len(train) for code, count in top}
    return Output(
        pred={d["doc_id"]: {code for code, _ in top[:k]} for d in docs},
        ranking={d["doc_id"]: dict(scores) for d in docs},
        params={"k": k},
    )


# --- B1: TF-IDF + one-vs-rest logistic regression ---------------------------------------


def _fit_predict(train: list[dict], docs: list[dict], kind: str, c_values) -> tuple[list, dict]:
    """Probabilities (docs x codes) for every C, over codes with at least 2 train docs."""
    counts = Counter(c for r in train for c in r[f"{kind}_codes"])
    codes = sorted(c for c, n in counts.items() if 2 <= n < len(train))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vectorizer.fit_transform(r["text_en"] for r in train)
    x_docs = vectorizer.transform(d["text_en"] for d in docs)
    gold = [set(r[f"{kind}_codes"]) for r in train]
    probabilities = {c: np.zeros((len(docs), len(codes))) for c in c_values}
    for column, code in enumerate(codes):
        y = np.array([code in g for g in gold])
        for c in c_values:
            model = LogisticRegression(C=c, solver="liblinear").fit(x_train, y)
            probabilities[c][:, column] = model.predict_proba(x_docs)[:, 1]
    return codes, probabilities


def _decide(codes: list[str], probabilities: np.ndarray, rule: tuple) -> list[set[str]]:
    name, value = rule
    if name == "threshold":
        return [{codes[j] for j in np.flatnonzero(row >= value)} for row in probabilities]
    return [{codes[j] for j in np.argsort(-row, kind="stable")[:value]} for row in probabilities]


def tfidf_baseline(
    train: list[dict],
    docs: list[dict],
    kind: str,
    seed: int = 42,
    c_values=(10.0, 100.0, 1000.0),
) -> Output:
    """C and the decision rule (threshold or top-k) are chosen by 5-fold CV on train."""
    rules = [("threshold", round(t, 4)) for t in np.geomspace(0.001, 0.5, 60).tolist()]
    rules += [("top_k", k) for k in range(1, 31)]
    totals = Counter()
    for fit, held in _folds(len(train), seed):
        held_records = [train[i] for i in held]
        codes, probabilities = _fit_predict([train[i] for i in fit], held_records, kind, c_values)
        gold = [set(r[f"{kind}_codes"]) for r in held_records]
        for c in c_values:
            for rule in rules:
                totals[c, rule] += micro_f1(gold, _decide(codes, probabilities[c], rule))
    best_c, best_rule = max(totals, key=totals.__getitem__)

    codes, probabilities = _fit_predict(train, docs, kind, [best_c])
    matrix = probabilities[best_c]
    ranking = {
        doc["doc_id"]: {codes[j]: float(row[j]) for j in np.argsort(-row)[:RANK_DEPTH]}
        for doc, row in zip(docs, matrix, strict=True)
    }
    decided = _decide(codes, matrix, best_rule)
    return Output(
        pred={d["doc_id"]: p for d, p in zip(docs, decided, strict=True)},
        ranking=ranking,
        params={"C": best_c, best_rule[0]: best_rule[1], "cv_micro_f1": totals[best_c, best_rule]
                / 5, "n_labels": len(codes)},
    )  # fmt: skip


# --- B2: dictionary matching ------------------------------------------------------------

# Function words, plus ICD boilerplate that clinical notes do not contain. Negations such as
# "without" and "not" are kept because they change the meaning of a description.
_STOPWORD_TEXT = (
    "a an and are as at be by for from has in into is it its of on or the this to was were with "
    "nos nec unspecified specified other elsewhere classified"
)
STOPWORDS = frozenset(_STOPWORD_TEXT.split())
MIN_COVERAGE = 0.5  # candidates below this are never ranked or predicted


def terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


class DictionaryMatcher:
    """Score a code by the largest share of its description terms found in one note line."""

    def __init__(self, table):
        self.codes = table["code"].tolist()
        described = [terms(d) for d in table["description"]]
        self.unspecified = ["unspecified" in d.lower() for d in table["description"]]
        self.vocabulary = {t: i for i, t in enumerate(sorted(set().union(*described)))}
        self.sizes = np.array([len(d) for d in described])
        self.matrix = self._matrix(described)

    def _matrix(self, term_sets: list[set[str]]) -> sparse.csr_matrix:
        rows, columns = [], []
        for row, found in enumerate(term_sets):
            for term in found:
                if term in self.vocabulary:
                    rows.append(row)
                    columns.append(self.vocabulary[term])
        shape = (len(term_sets), len(self.vocabulary))
        return sparse.csr_matrix((np.ones(len(rows), np.int32), (rows, columns)), shape=shape)

    def candidates(self, text: str) -> list[tuple[str, float]]:
        """(code, coverage) with coverage >= MIN_COVERAGE, best first, at most RANK_DEPTH.

        Ties go to descriptions with more matched terms, then to "unspecified" codes, then
        to the lower code.
        """
        lines = [terms(line) for line in text.splitlines()]
        matched = (self._matrix([t for t in lines if t]) @ self.matrix.T).tocsc()
        best = matched.max(axis=0).toarray().ravel()
        coverage = np.divide(best, self.sizes, out=np.zeros(len(best)), where=self.sizes > 0)
        keep = np.flatnonzero(coverage >= MIN_COVERAGE)
        top = heapq.nsmallest(
            RANK_DEPTH,
            keep.tolist(),
            key=lambda i: (-coverage[i], -best[i], not self.unspecified[i], self.codes[i]),
        )
        return [(self.codes[i], float(coverage[i])) for i in top]


def dictionary_baseline(train: list[dict], docs: list[dict], kind: str, table) -> Output:
    """Minimum coverage and maximum codes per document are chosen on train."""
    matcher = DictionaryMatcher(table)

    def select(found, threshold, limit):
        return {code for code, coverage in found[:limit] if coverage >= threshold}

    on_train = [matcher.candidates(r["text_en"]) for r in train]
    gold = [set(r[f"{kind}_codes"]) for r in train]
    grid = [
        (t, limit)
        for t in (0.5, 0.6, 0.66, 0.75, 0.8, 0.9, 1.0)
        for limit in (1, 2, 3, 5, 8, 10, 15, 20, 30, 50)
    ]
    scores = {g: micro_f1(gold, [select(found, *g) for found in on_train]) for g in grid}
    threshold, limit = max(grid, key=scores.__getitem__)

    pred, ranking = {}, {}
    for doc in docs:
        found = matcher.candidates(doc["text_en"])
        pred[doc["doc_id"]] = select(found, threshold, limit)
        # Scores encode the list order, so ties are ranked as above and not by code.
        ranking[doc["doc_id"]] = {code: 1 / rank for rank, (code, _) in enumerate(found, start=1)}
    best = scores[threshold, limit]
    params = {"min_coverage": threshold, "max_codes": limit, "train_micro_f1": best}
    return Output(pred=pred, ranking=ranking, params=params)
