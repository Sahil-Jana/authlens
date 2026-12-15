"""authlens demo: ICD-10 coding and criteria check. Gradio app for Hugging Face Spaces."""

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import gradio as gr

import engine

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/Sahil-Jana/authlens"

NOTES = {
    n["note_id"]: n
    for n in (json.loads(x) for x in (HERE / "demo_notes.jsonl").read_text("utf-8").splitlines())
}
EXAMPLES = {e["id"]: e for e in json.loads((HERE / "criteria_examples.json").read_text("utf-8"))}
CODING = json.loads((HERE / "precomputed" / "coding.json").read_text("utf-8"))
CRITERIA = json.loads((HERE / "precomputed" / "criteria.json").read_text("utf-8"))
QUOTA = engine.Quota()

BANNER = """
<div style="border:2px solid #b45309;background:#fef3c7;color:#451a03;padding:12px 16px;
border-radius:8px;line-height:1.5">
<b>⚠ Research demo — not for clinical use.</b> Outputs are unvalidated model suggestions.
<b>Do not paste real patient data</b>: custom text is sent to Google's Gemini API (free tier).<br>
<small>Data credits: demo notes are from the MTSamples collection of sample transcriptions.
Codes and titles: CMS ICD-10-CM / ICD-10-PCS FY2018 (US government, public domain).
Criteria examples are illustrative and written for this demo.</small>
</div>
"""
FOOTER = f"Source code, evaluation and decisions: [{REPO_URL}]({REPO_URL})"
LIMIT_MESSAGE = (
    f"You have used your {engine.SESSION_LIMIT} live calls for this session. "
    "The demo notes and built-in examples still work instantly; for more, "
    f"run the code yourself from the [GitHub repo]({REPO_URL})."
)
BUSY_MESSAGE = (
    "The demo's live-call budget for today is used up. Try the demo notes, or come back tomorrow."
)
CUSTOM = "(custom text)"


@lru_cache(maxsize=1)
def lookup() -> engine.Lookup:
    return engine.Lookup()


@lru_cache(maxsize=1)
def client():
    key = os.environ.get(engine.KEY_NAME, "").strip()
    if not key:
        raise RuntimeError("no key")
    return engine.make_client(key)


def live_gate(used: int, text: str) -> str | None:
    """A message if a live call is not allowed, else None (and the daily budget is taken)."""
    if not text.strip():
        return "Please enter some text first."
    if len(text) > engine.MAX_CHARS:
        return f"Text is too long for the demo ({len(text):,} of {engine.MAX_CHARS:,} characters)."
    if used >= engine.SESSION_LIMIT:
        return LIMIT_MESSAGE
    if not QUOTA.take_daily():
        return BUSY_MESSAGE
    return None


def run_live(function, *args):
    try:
        start = time.perf_counter()
        result = function(client(), *args)
        return result, time.perf_counter() - start, None
    except Exception:  # shown as a friendly message; details stay out of the page
        return None, 0.0, "The live call failed (model busy or quota). Please try again later."


def tokens(result: dict) -> str:
    return f"{result['input_tokens']:,} in / {result['output_tokens']:,} out tokens"


# ---------- tab 1 ----------


def pick_note(label: str):
    note_id = label.split(" · ")[0]
    return NOTES[note_id]["text"] if note_id in NOTES else ""


def note_label(note: dict) -> str:
    return f"{note['note_id']} · {note['specialty']} · {note['sample_name']}"


def run_coding(label: str, text: str, used: int):
    note_id = label.split(" · ")[0]
    precomputed = note_id in NOTES and NOTES[note_id]["text"].strip() == text.strip()
    if precomputed:
        result = CODING[note_id]
        status = (
            f"Precomputed result for {note_id} (instant, no API call). "
            f"Original model latency: **{result['latency']:.1f} s**, {tokens(result)}."
        )
    else:
        blocked = live_gate(used, text)
        if blocked:
            return blocked, [], "", "", used
        result, seconds, error = run_live(lambda c, t: engine.code_note(c, t, lookup()), text)
        if error:
            return error, [], "", "", used + 1
        used += 1
        status = (
            f"Live call ({used}/{engine.SESSION_LIMIT} this session). "
            f"Latency: **{seconds:.1f} s**, {tokens(result)}."
        )
    quotes = [(c["evidence"], f"{c['code']}") for c in result["codes"] if c["evidence_found"]]
    return (
        status,
        engine.coding_table(result),
        engine.dropped_text(result),
        engine.highlight(text, quotes),
        used,
    )


# ---------- tab 2 ----------


def pick_example(choice: str):
    example = next((e for e in EXAMPLES.values() if e["title"] == choice), None)
    if not example:
        return "", "", ""
    return NOTES[example["note_id"]]["text"], example["criteria"], example["label"]


def run_criteria(choice: str, note: str, criteria: str, used: int):
    example = next((e for e in EXAMPLES.values() if e["title"] == choice), None)
    precomputed = (
        example
        and NOTES[example["note_id"]]["text"].strip() == note.strip()
        and example["criteria"].strip() == criteria.strip()
    )
    if precomputed:
        result = CRITERIA[example["id"]]
        status = (
            f"Precomputed result (instant, no API call). {example['label']} "
            f"Original model latency: **{result['latency']:.1f} s**, {tokens(result)}."
        )
    else:
        blocked = live_gate(used, note) or ("" if criteria.strip() else "Please enter criteria.")
        if blocked:
            return blocked, "", [], used
        result, seconds, error = run_live(engine.check_criteria, note, criteria)
        if error:
            return error, "", [], used + 1
        used += 1
        status = (
            f"Live call ({used}/{engine.SESSION_LIMIT} this session). "
            f"Latency: **{seconds:.1f} s**, {tokens(result)}."
        )
    return status, engine.decision_text(result), engine.criteria_table(result), used


# ---------- layout ----------

note_choices = [note_label(n) for n in NOTES.values()]
example_choices = [e["title"] for e in EXAMPLES.values()]

with gr.Blocks(title="authlens — clinical document intelligence") as demo:
    gr.Markdown("# authlens\nICD-10 coding and criteria checking for clinical notes.")
    gr.HTML(BANNER)
    used = gr.State(0)
    with gr.Tabs():
        with gr.Tab("Clinical coding"):
            gr.Markdown(
                "Pick a demo note (instant) or paste your own text (live call, "
                f"{engine.SESSION_LIMIT} per session). Gemini proposes ICD-10 codes with evidence; "
                "codes that do not exist are removed."
            )
            note_pick = gr.Dropdown([CUSTOM, *note_choices], value=CUSTOM, label="Demo note")
            note_text = gr.Textbox(label="Note text", lines=10, max_lines=18)
            code_button = gr.Button("Extract codes", variant="primary")
            code_status = gr.Markdown()
            code_table = gr.Dataframe(
                headers=["type", "code", "official description", "confidence", "evidence quote"],
                wrap=True,
                interactive=False,
                label="Codes",
            )
            code_dropped = gr.Markdown()
            gr.Markdown("**Note with evidence highlighted**")
            code_html = gr.HTML()
            note_pick.change(pick_note, note_pick, note_text)
            code_button.click(
                run_coding,
                [note_pick, note_text, used],
                [code_status, code_table, code_dropped, code_html, used],
            )
        with gr.Tab("Criteria check"):
            gr.Markdown(
                "Check a note against a numbered criteria list, one criterion at a time. "
                "Put exclusion criteria under a line ending in “Exclusion criteria:”. "
                "The tool never denies: a failed criterion is routed to a human reviewer."
            )
            ex_pick = gr.Dropdown(
                [CUSTOM, *example_choices], value=CUSTOM, label="Built-in example"
            )
            ex_label = gr.Markdown()
            crit_note = gr.Textbox(label="Note text", lines=8, max_lines=16)
            crit_text = gr.Textbox(label="Criteria (one per line)", lines=8)
            crit_button = gr.Button("Check criteria", variant="primary")
            crit_status = gr.Markdown()
            crit_decision = gr.Markdown()
            crit_table = gr.Dataframe(
                headers=["#", "kind", "criterion", "verdict", "evidence quote", "reason"],
                wrap=True,
                interactive=False,
                label="Per-criterion verdicts",
            )
            ex_pick.change(pick_example, ex_pick, [crit_note, crit_text, ex_label])
            crit_button.click(
                run_criteria,
                [ex_pick, crit_note, crit_text, used],
                [crit_status, crit_decision, crit_table, used],
            )
    gr.Markdown(FOOTER)

if __name__ == "__main__":
    demo.launch()
