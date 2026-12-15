"""Versioned prompt for criterion-level eligibility judgment. Changing the text changes the cache
key, so add a new version instead of editing ELIGIBILITY_V1."""

ELIGIBILITY_V1 = "eligibility-v1"

VERDICTS = ("met", "not_met", "insufficient_evidence")

ELIGIBILITY_SCHEMA = {
    "type": "object",
    "properties": {
        "criteria": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "kind": {"type": "string", "enum": ["inclusion", "exclusion"]},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "evidence": {"type": ["string", "null"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "kind", "verdict", "evidence", "reason"],
            },
        },
        "overall": {"type": "string", "enum": ["eligible", "excluded"]},
        "overall_reason": {"type": "string"},
    },
    "required": ["criteria", "overall", "overall_reason"],
}

_INSTRUCTIONS = """\
You check whether a patient is eligible for a clinical trial, one criterion at a time.
You get a patient description and numbered inclusion and exclusion criteria.

For EVERY criterion, in order, give:
- id: the criterion number; kind: "inclusion" or "exclusion" as listed.
- verdict, about whether the CRITERION STATEMENT is true for this patient:
  "met" = the patient text shows the statement is true (an exclusion criterion that is met
  means the patient is excluded); "not_met" = the patient text shows it is false;
  "insufficient_evidence" = the patient text does not say enough to decide.
- evidence: an EXACT quote copied verbatim from the patient text that supports the verdict, or
  null if there is no supporting text (always null for insufficient_evidence).
- reason: at most 15 words.

Rules:
- Judge only from the patient text. Do not use outside knowledge about the patient.
- If the text does not mention the item, use "insufficient_evidence". Do not guess.
- Evidence must be copied character for character from the patient text. Never paraphrase.
- Judge each criterion on its own, then decide overall.

overall: "eligible" if the patient could enroll (no inclusion criterion is not_met and no
exclusion criterion is met), otherwise "excluded". overall_reason: at most 25 words.

Answer with JSON only."""


def eligibility_prompt(patient: str, inclusion: list[str], exclusion: list[str]) -> tuple[str, str]:
    """(system, user) for ELIGIBILITY_V1. Criteria are numbered 1..N, inclusion first."""
    lines = [f"{n}. [inclusion] {text}" for n, text in enumerate(inclusion, start=1)]
    lines += [
        f"{n}. [exclusion] {text}" for n, text in enumerate(exclusion, start=len(inclusion) + 1)
    ]
    user = f"<patient>\n{patient.strip()}\n</patient>\n\n<criteria>\n" + "\n".join(lines)
    return _INSTRUCTIONS, user + "\n</criteria>"
