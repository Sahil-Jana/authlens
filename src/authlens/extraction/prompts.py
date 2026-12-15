"""Versioned prompts. Changing any text here changes the cache key, so add a new version.

The two examples are excerpts of CodiEsp *train* documents (CC BY 4.0) with their gold codes.
"""

import json

CODING_V1 = "coding-v1"
LANGUAGES = {"en": "English (machine-translated from Spanish)", "es": "Spanish"}

_FIELDS = ("type", "mention", "evidence", "icd10_code", "confidence")

CODING_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["dx", "px"]},
                    "mention": {"type": "string"},
                    "evidence": {"type": "string"},
                    "icd10_code": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": list(_FIELDS),
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}

# (train doc_id, language, note excerpt, (type, mention, evidence, code) rows)
EXAMPLES = (
    (
        "S1130-05582017000300150-3",
        "en",
        "Radiolucent lesion in branch and part of right mandibular body, involving condyle and "
        "coronoid process in a 9-year-old male patient.\n"
        "Biopsy result, mandibular ameloblastoma.\n"
        "Control radiography two years after surgical procedure, where spontaneous "
        "hemimandibular bone regeneration is observed",
        (
            ("dx", "mandibular ameloblastoma", "mandibular ameloblastoma", "D16.5"),
            ("px", "mandibular radiography", "Control radiography", "BN06ZZZ"),
        ),
    ),
    (
        "S0212-16112014000200032-3",
        "es",
        "Varón de 73 años diagnosticado de carcinoma epidermoide infiltrante de orofaringe G1.\n"
        "Presentó disfagia secundaria a la radioterapia tanto a sólidos como a líquidos. "
        "Recibió nutrición enteral a través de SNG durante dos años, y finalmente se programó "
        "la realización de GEP.\n"
        "Se produjo sangrado al dilatar una estenosis en porción esofágica superior",
        (
            (
                "dx",
                "carcinoma de orofaringe",
                "carcinoma epidermoide infiltrante de orofaringe",
                "C10.9",
            ),
            ("dx", "disfagia", "disfagia", "R13.10"),
            ("dx", "efecto de la radioterapia", "secundaria a la radioterapia", "Y84.2"),
            ("dx", "estenosis esofágica", "estenosis en porción esofágica superior", "K22.2"),
            ("px", "nutrición enteral por SNG", "nutrición enteral a través de SNG", "3E0G76Z"),
            ("px", "gastrostomía endoscópica", "la realización de GEP", "0DH63UZ"),
        ),
    ),
)

_INSTRUCTIONS = """You are a clinical coder. Read the clinical case note and list every diagnosis \
and procedure it supports, each with its ICD-10 code.

Return JSON: {"findings": [...]}. Each finding has:
- "type": "dx" (diagnosis, symptom, sign, external cause, health status) or "px" (procedure)
- "mention": the finding, in the words of the note
- "evidence": an EXACT quote copied character for character from the note, as short as possible; \
do not translate, correct or paraphrase it
- "icd10_code": one code. ICD-10-CM (with the dot, e.g. R59.0) for dx; ICD-10-PCS (7 characters, \
e.g. BW03ZZZ) for px
- "confidence": "high", "medium" or "low"

Rules:
- Code what the note supports. Be exhaustive: include symptoms and signs (R codes, e.g. pain, \
fever, enlarged lymph nodes), comorbidities, habits such as smoking or alcohol use, and \
imaging, biopsies, surgery and drug administration as procedures.
- Do not code negated or ruled-out findings, or family history unless clearly relevant.
- List each code once, most certain and most important first."""


def _answer(rows) -> str:
    items = [dict(zip(_FIELDS, (*row, "high"), strict=True)) for row in rows]
    return json.dumps({"findings": items}, ensure_ascii=False)


def coding_prompt(note: str, lang: str) -> tuple[str, str]:
    """(system, user) for CODING_V1. Only the stated note language differs between en and es."""
    if lang not in LANGUAGES:
        raise ValueError(f"Unknown language {lang!r}; expected one of {tuple(LANGUAGES)}")
    parts = [_INSTRUCTIONS]
    for number, (_, example_lang, text, rows) in enumerate(EXAMPLES, start=1):
        name = LANGUAGES[example_lang].split(" (")[0]
        parts.append(
            f"Example {number} (note in {name}):\n<note>\n{text}\n</note>\n{_answer(rows)}"
        )
    user = f"The note is written in {LANGUAGES[lang]}.\n<note>\n{note.strip()}\n</note>"
    return "\n\n".join(parts), user
