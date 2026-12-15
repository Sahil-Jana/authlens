"""Turn raw model output into scored ICD-10 codes, counting every correction and drop.

A code is valid if it is in the CMS FY2018 list or in the official CodiEsp list (the CodiEsp
gold uses some shortened codes, e.g. 4-character PCS codes, that CMS does not list).

Granularity: CodiEsp gold omits the encounter letter that ICD-10-CM puts in the 7th position
(S02.0XXA is annotated S02.0XX; no code in train has one). Such codes are shortened when the
shortened form is in the official list. The official list holds both forms, so "is the full
code listed?" cannot decide this. A digit in the 7th position (coma scale, fetus number) is
used by the gold and is kept. Procedure codes are never shortened.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from authlens.config import get_settings
from authlens.data.icd10 import add_dot, load_icd10

SCORES = {"high": 0.9, "medium": 0.6, "low": 0.3}
TIE_STEP = 1e-6  # earlier findings win ties
FUZZY_THRESHOLD = 0.9
KINDS = ("dx", "px")


@dataclass
class CodeLists:
    cms: dict[str, set[str]]
    codiesp: dict[str, set[str]]


def official_list_path(kind: str) -> Path:
    letter = {"dx": "D", "px": "P"}[kind]
    return get_settings().paths.data_raw / "codiesp_codes" / f"codiesp-{letter}_codes.tsv"


def load_code_lists() -> CodeLists:
    official = {}
    for kind in KINDS:
        path = official_list_path(kind)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python scripts/download_codiesp.py")
        lines = path.read_text(encoding="utf-8").splitlines()
        official[kind] = {line.split("\t")[0].strip().upper() for line in lines if line.strip()}
    cms = {"dx": set(load_icd10("cm").code), "px": set(load_icd10("pcs").code)}
    return CodeLists(cms=cms, codiesp=official)


def normalise_format(code: str, kind: str) -> str:
    """Uppercase, no spaces; diagnoses get their dot after the third character."""
    bare = re.sub(r"[\s.\-]", "", code).upper()
    return add_dot(bare) if kind == "dx" else bare


def align_granularity(code: str, official: set[str]) -> str:
    bare = code.replace(".", "")
    if len(bare) == 7 and bare[-1].isalpha() and code[:-1] in official:
        return code[:-1]
    return code


def parse_findings(text: str) -> list[dict] | None:
    """The findings list, or None if the output is not the expected JSON."""
    text = re.sub(r"^\s*```(?:json)?|```\s*$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    findings = data.get("findings") if isinstance(data, dict) else None
    if not isinstance(findings, list):
        return None
    return [f for f in findings if isinstance(f, dict)]


def _squash(text: str) -> str:
    return " ".join(text.split()).casefold()


def fuzzy_ratio(quote: str, note: str) -> float:
    """Best similarity between the quote and a note window of the same length."""
    matcher = SequenceMatcher(None, note, quote, autojunk=False)
    best = 0.0
    for block in matcher.get_matching_blocks():
        start = max(block.a - block.b, 0)
        window = note[start : start + len(quote)]
        best = max(best, SequenceMatcher(None, window, quote, autojunk=False).ratio())
    return best


def check_evidence(quote: str, note: str) -> tuple[bool, bool]:
    """(exact, fuzzy), ignoring case and whitespace. An exact match is also a fuzzy match."""
    quote, note = _squash(quote), _squash(note)
    if not quote:
        return False, False
    if quote in note:
        return True, True
    return False, fuzzy_ratio(quote, note) >= FUZZY_THRESHOLD


@dataclass
class Processed:
    scores: dict[str, dict[str, float]]  # kind -> code -> score
    unaligned_dx: dict[str, float] = field(default_factory=dict)  # before 7th-char alignment
    findings: list[dict] = field(default_factory=list)  # kept findings, with final codes
    counts: Counter = field(default_factory=Counter)


def _keep_best(scores: dict[str, float], code: str, score: float) -> None:
    scores[code] = max(score, scores.get(code, score))


def process(findings: list[dict], note: str, lists: CodeLists) -> Processed:
    result = Processed(scores={kind: {} for kind in KINDS})
    counts = result.counts
    for position, finding in enumerate(findings):
        counts["findings"] += 1
        kind, raw = finding.get("type"), finding.get("icd10_code")
        if kind not in KINDS or not isinstance(raw, str) or not raw.strip():
            counts["malformed"] += 1
            continue
        exact, fuzzy = check_evidence(str(finding.get("evidence") or ""), note)
        counts["evidence_exact"] += exact
        counts["evidence_fuzzy"] += fuzzy

        code = normalise_format(raw, kind)
        counts[f"{kind}_codes"] += 1
        counts["reformatted"] += code != raw.strip()
        if code not in lists.cms[kind]:
            if code not in lists.codiesp[kind]:
                counts[f"{kind}_invalid"] += 1
                continue
            counts["codiesp_only"] += 1

        score = SCORES.get(finding.get("confidence"), SCORES["low"]) - position * TIE_STEP
        if kind == "dx":
            _keep_best(result.unaligned_dx, code, score)
            aligned = align_granularity(code, lists.codiesp[kind])
            counts["remapped"] += aligned != code
            code = aligned
        counts["duplicates"] += code in result.scores[kind]
        _keep_best(result.scores[kind], code, score)
        result.findings.append({**finding, "icd10_code": code})
    return result
