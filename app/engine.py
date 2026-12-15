"""Demo engine: runs the authlens CODING_V1 and ELIGIBILITY_V1 pipelines for the demo app.

Self-contained apart from the installed `authlens` package: code lists come from the bundled
icd10.json.gz, not from the data/ folder, and settings are built here, not read from YAML.
"""

import gzip
import html
import json
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import SecretStr

from authlens.config import Models, Paths, ProviderLimits, Settings
from authlens.extraction.postprocess import (
    SCORES,
    CodeLists,
    check_evidence,
    normalise_format,
    parse_findings,
    process,
)
from authlens.extraction.prompts import CODING_SCHEMA, CODING_V1, coding_prompt
from authlens.llm.client import LLMClient, LLMResponse
from authlens.matching.eligibility import cap_criteria, decide, judge_pair
from authlens.matching.prompts import ELIGIBILITY_V1

HERE = Path(__file__).resolve().parent
MAX_CHARS = 8000
SESSION_LIMIT = 5
DAILY_LIMIT = 300  # all sessions together, to protect the demo key
MODEL = "gemini-3.5-flash-lite"
KEY_NAME = "GEMINI_API_KEY"


def make_settings(key: str, cache_dir: Path) -> Settings:
    """Same limits as configs/default.yaml for Gemini."""
    folder = cache_dir.resolve()
    return Settings(
        seed=42,
        paths=Paths(data_raw=folder, data_interim=folder, data_processed=folder, cache=folder),
        models=Models(gemini=MODEL, groq="unused"),
        llm={
            "gemini": ProviderLimits(
                rpm=12, tpm=250000, max_output_tokens=8192, thinking_level="minimal"
            )
        },
        api_keys={KEY_NAME: SecretStr(key)},
    )


def make_client(key: str, cache_dir: Path | None = None) -> LLMClient:
    cache_dir = cache_dir or Path(tempfile.gettempdir()) / "authlens_demo_cache"
    return LLMClient("gemini", make_settings(key, cache_dir), cache_dir=cache_dir)


class Lookup:
    """ICD-10 descriptions and the code lists used for validation."""

    def __init__(self, path: Path = HERE / "icd10.json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        self.cms = data["cms"]
        self.extra = data["extra"]
        self.lists = CodeLists(
            cms={k: set(v) for k, v in self.cms.items()},
            codiesp={k: set(v) for k, v in data["official"].items()},
        )

    def describe(self, kind: str, code: str) -> str:
        """Official title; a shortened code (no encounter letter) shows its 'A' form's title."""
        for candidate in (code, code + "A"):
            for table in (self.cms[kind], self.extra[kind]):
                if candidate in table:
                    return table[candidate]
        return "(official CodiEsp code, no CMS title)"


def _usage(calls: list[LLMResponse]) -> dict:
    return {
        "latency": round(sum(c.latency for c in calls), 3),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
    }


def code_note(client: LLMClient, note: str, lookup: Lookup) -> dict:
    """CODING_V1 on one note: kept codes with descriptions, and the codes that were removed."""
    system, user = coding_prompt(note, "en")
    calls, findings = [], None
    for attempt in (0, 1):  # an unparsable answer is retried once, as in the evaluation
        response = client.complete(system, user, CODING_SCHEMA, attempt=attempt)
        calls.append(response)
        findings = parse_findings(response.text)
        if findings is not None:
            break
    findings = findings or []
    done = process(findings, note, lookup.lists)
    rows = []
    for item in done.findings:
        kind, code = item["type"], item["icd10_code"]
        exact, fuzzy = check_evidence(str(item.get("evidence") or ""), note)
        rows.append(
            {
                "type": kind,
                "code": code,
                "description": lookup.describe(kind, code),
                "confidence": item.get("confidence", "low"),
                "mention": item.get("mention", ""),
                "evidence": str(item.get("evidence") or ""),
                "evidence_found": bool(exact or fuzzy),
            }
        )
    dropped = []
    for item in findings:
        kind, raw = item.get("type"), item.get("icd10_code")
        if kind not in ("dx", "px") or not isinstance(raw, str) or not raw.strip():
            continue
        code = normalise_format(raw, kind)
        if code not in lookup.lists.cms[kind] and code not in lookup.lists.codiesp[kind]:
            dropped.append(
                {"type": kind, "code": raw.strip(), "mention": str(item.get("mention") or "")}
            )
    return {
        "prompt": CODING_V1,
        "model": client.model,
        "codes": rows,
        "dropped": dropped,
        "truncated": any(c.finish_reason.lower() in ("length", "max_tokens") for c in calls),
        **_usage(calls),
    }


def parse_criteria(text: str) -> tuple[list[str], list[str]]:
    """Numbered/bulleted lines -> (inclusion, exclusion). A heading line containing
    'exclusion' (or 'exclude') switches to exclusion criteria; 'inclusion' switches back."""
    inclusion, exclusion, target = [], [], "inclusion"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        stripped = re.sub(r"^(?:\d+[.)]|[-*•])\s*", "", line)
        if line.endswith(":") and len(line) < 60:
            low = line.lower()
            if "exclu" in low:
                target = "exclusion"
            elif "inclu" in low or "criteria" in low or "require" in low:
                target = "inclusion"
            continue
        (exclusion if target == "exclusion" else inclusion).append(stripped)
    return inclusion, exclusion


def check_criteria(client: LLMClient, note: str, criteria_text: str) -> dict:
    """ELIGIBILITY_V1 on one note, then the D2 rule."""
    inclusion, exclusion = parse_criteria(criteria_text)
    inc, exc, cut = cap_criteria(inclusion, exclusion)
    if not inc and not exc:
        raise ValueError("No criteria found. Put one criterion per line.")
    result = judge_pair(client, note, inc, exc)
    judgment = result["judgment"]
    n_inc, n_total = len(inc), len(inc) + len(exc)
    criteria, answered = [], {}
    if judgment:
        answered = {c["id"]: c for c in judgment["criteria"]}
    texts = inc + exc
    for cid in range(1, n_total + 1):
        item = answered.get(cid)
        criteria.append(
            {
                "id": cid,
                "kind": "inclusion" if cid <= n_inc else "exclusion",
                "text": texts[cid - 1],
                "verdict": item["verdict"] if item else "insufficient_evidence",
                "evidence": item["evidence"] if item else None,
                "reason": item["reason"]
                if item
                else "The model gave no answer for this criterion.",
            }
        )
    decision = decide(criteria, n_inc, n_total, strict=False)
    usage = {k: result[k] for k in ("latency", "input_tokens", "output_tokens")}
    return {
        "prompt": ELIGIBILITY_V1,
        "model": client.model,
        "criteria": criteria,
        "decision": decision,  # "eligible" | "excluded" (rule D2)
        "needs_review": any(c["verdict"] == "insufficient_evidence" for c in criteria),
        "capped": cut,
        "parse_failed": judgment is None,
        **usage,
    }


# ---------- rendering ----------

VERDICT_LABEL = {
    "met": "✅ met",
    "not_met": "❌ not met",
    "insufficient_evidence": "❓ insufficient evidence",
}
CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2}


def coding_table(result: dict) -> list[list[str]]:
    rows = sorted(
        result["codes"], key=lambda r: (r["type"], CONFIDENCE_ORDER.get(r["confidence"], 3))
    )
    return [
        [
            r["type"],
            r["code"],
            r["description"],
            f"{r['confidence']} ({SCORES.get(r['confidence'], 0.3):.1f})",
            r["evidence"] + ("" if r["evidence_found"] else "  ⚠ not found in note"),
        ]
        for r in rows
    ]


def dropped_text(result: dict) -> str:
    if not result["dropped"]:
        return "No invalid codes: every code the model suggested exists in ICD-10."
    lines = [
        f"- `{d['code']}` ({d['type']}) for “{d['mention']}”: "
        "model suggested a code that doesn't exist — removed"
        for d in result["dropped"]
    ]
    return "\n".join(lines)


def highlight(note: str, quotes: list[tuple[str, str]]) -> str:
    """HTML of the note with each (quote, label) found in it marked. Whitespace-insensitive,
    case-insensitive; quotes that are not found verbatim are skipped."""
    spans = []
    for quote, label in quotes:
        words = quote.split()
        if not words:
            continue
        found = re.search(r"\s+".join(re.escape(w) for w in words), note, re.IGNORECASE)
        if found:
            spans.append((found.start(), found.end(), label))
    spans.sort()
    merged: list[list] = []
    for start, end, label in spans:
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] += ", " + label
        else:
            merged.append([start, end, label])
    out, pos = [], 0
    for start, end, label in merged:
        out.append(html.escape(note[pos:start]))
        out.append(
            f'<mark title="{html.escape(label)}" style="background:#fde68a;color:#111;'
            f'padding:0 2px;border-radius:3px">{html.escape(note[start:end])}</mark>'
            f'<sup style="color:#92400e"> {html.escape(label)}</sup>'
        )
        pos = end
    out.append(html.escape(note[pos:]))
    body = "".join(out).replace("\n", "<br>")
    return (
        '<div style="white-space:normal;line-height:1.6;max-height:420px;overflow:auto;'
        f'padding:8px;border:1px solid #8884;border-radius:6px">{body}</div>'
    )


def decision_text(result: dict) -> str:
    if result["parse_failed"]:
        return "⚠ The model's answer could not be read. Route to reviewer."
    if result["decision"] == "excluded":
        head = "### 🔶 Likely not met — route to reviewer"
        why = "At least one required criterion is not met, or an exclusion criterion applies."
    else:
        head = "### 🟢 No criterion failed (rule D2)"
        why = "No required criterion is contradicted and no exclusion applies."
    review = (
        "\n\n**⚑ Needs human review:** at least one criterion has insufficient "
        "evidence in the note."
        if result["needs_review"]
        else ""
    )
    cap = "\n\nOnly the first 25 criteria were checked." if result["capped"] else ""
    return f"{head}\n\n{why}{review}{cap}"


def criteria_table(result: dict) -> list[list[str]]:
    return [
        [
            str(c["id"]),
            c["kind"],
            c["text"],
            VERDICT_LABEL[c["verdict"]],
            c["evidence"] or "",
            c["reason"],
        ]
        for c in result["criteria"]
    ]


# ---------- live-call limits ----------


@dataclass
class Quota:
    """Session limit (counted by the caller's state) plus a global daily cap."""

    daily_limit: int = DAILY_LIMIT

    def __post_init__(self):
        self._lock = threading.Lock()
        self._day, self._used = date.today(), 0

    def take_daily(self) -> bool:
        with self._lock:
            if date.today() != self._day:
                self._day, self._used = date.today(), 0
            if self._used >= self.daily_limit:
                return False
            self._used += 1
            return True
