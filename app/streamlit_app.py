"""authlens demo: ICD-10 coding and criteria check. Streamlit app (Community Cloud)."""

import json
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st

import engine

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/Sahil-Jana/authlens"
CUSTOM = "(custom text)"
CODING_COLUMNS = ["type", "code", "official description", "confidence", "evidence quote"]
CRITERIA_COLUMNS = ["#", "kind", "criterion", "verdict", "evidence quote", "reason"]

NOTES = {
    n["note_id"]: n
    for n in (json.loads(x) for x in (HERE / "demo_notes.jsonl").read_text("utf-8").splitlines())
}
EXAMPLES = {e["title"]: e for e in json.loads((HERE / "criteria_examples.json").read_text("utf-8"))}
CODING = json.loads((HERE / "precomputed" / "coding.json").read_text("utf-8"))
CRITERIA = json.loads((HERE / "precomputed" / "criteria.json").read_text("utf-8"))
NOTE_CHOICES = {
    f"{n['note_id']} · {n['specialty']} · {n['sample_name']}": k for k, n in NOTES.items()
}

BANNER = """
<div style="border:2px solid #b45309;background:#fef3c7;color:#451a03;padding:12px 16px;
border-radius:8px;line-height:1.5">
<b>⚠ Research demo — not for clinical use.</b> Outputs are unvalidated model suggestions.
<b>Do not paste real patient data</b>: custom text is sent to Google's Gemini API.<br>
<small>Data credits: demo notes are from the MTSamples collection of sample transcriptions.
Codes and titles: CMS ICD-10-CM / ICD-10-PCS FY2018 (US government, public domain).
Criteria examples are illustrative and written for this demo.</small>
</div>
"""
LIMIT_MESSAGE = (
    f"You have used your {engine.SESSION_LIMIT} live calls for this session. The demo notes and "
    f"built-in examples still work instantly; for more, run the code from the "
    f"[GitHub repo]({REPO_URL})."
)
BUSY_MESSAGE = (
    "The demo's live-call budget for today is used up. Try the demo notes, or come back tomorrow."
)


@st.cache_resource
def lookup() -> engine.Lookup:
    return engine.Lookup()


@st.cache_resource
def quota() -> engine.Quota:
    return engine.Quota()


@lru_cache(maxsize=1)
def client():
    try:
        key = str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception as error:  # missing secrets file or key
        raise RuntimeError("no key") from error
    return engine.make_client(key)


def live_gate(text: str) -> str | None:
    """A message if a live call is not allowed, else None (and the budgets are charged)."""
    if not text.strip():
        return "Please enter some text first."
    if len(text) > engine.MAX_CHARS:
        return f"Text is too long for the demo ({len(text):,} of {engine.MAX_CHARS:,} characters)."
    if st.session_state.used >= engine.SESSION_LIMIT:
        return LIMIT_MESSAGE
    if not quota().take_daily():
        return BUSY_MESSAGE
    return None


def run_live(function, *args):
    st.session_state.used += 1
    try:
        start = time.perf_counter()
        result = function(client(), *args)
        return result, time.perf_counter() - start
    except Exception:  # details stay out of the page
        st.error("The live call failed (model busy or quota). Please try again later.")
        return None, 0.0


def tokens(result: dict) -> str:
    return f"{result['input_tokens']:,} in / {result['output_tokens']:,} out tokens"


def live_status(seconds: float, result: dict) -> str:
    return (
        f"Live call ({st.session_state.used}/{engine.SESSION_LIMIT} this session). "
        f"Latency: **{seconds:.1f} s**, {tokens(result)}."
    )


def fill_note():
    note_id = NOTE_CHOICES.get(st.session_state.note_pick)
    st.session_state.note_text = NOTES[note_id]["text"] if note_id else ""


def fill_example():
    example = EXAMPLES.get(st.session_state.ex_pick)
    st.session_state.crit_note = NOTES[example["note_id"]]["text"] if example else ""
    st.session_state.crit_text = example["criteria"] if example else ""


def coding_tab():
    st.markdown(
        f"Pick a demo note (instant) or paste your own text (live call, {engine.SESSION_LIMIT} per "
        "session). Gemini proposes ICD-10 codes with evidence; codes that do not exist are removed."
    )
    st.selectbox("Demo note", [CUSTOM, *NOTE_CHOICES], key="note_pick", on_change=fill_note)
    text = st.text_area("Note text", key="note_text", height=240)
    if st.button("Extract codes", type="primary", key="code_go"):
        run_coding(text)
    show_coding(st.session_state.get("code_out"))


def run_coding(text: str):
    note_id = NOTE_CHOICES.get(st.session_state.note_pick)
    if note_id and NOTES[note_id]["text"].strip() == text.strip():
        result = CODING[note_id]
        status = (
            f"Precomputed result for {note_id} (instant, no API call). "
            f"Original model latency: **{result['latency']:.1f} s**, {tokens(result)}."
        )
    else:
        blocked = live_gate(text)
        if blocked:
            st.session_state.code_out = {"warning": blocked}
            return
        with st.spinner("Calling Gemini…"):
            result, seconds = run_live(lambda c, t: engine.code_note(c, t, lookup()), text)
        if result is None:
            st.session_state.code_out = None
            return
        status = live_status(seconds, result)
    st.session_state.code_out = {"result": result, "status": status, "text": text}


def show_coding(out: dict | None):
    if not out:
        return
    if "warning" in out:
        st.warning(out["warning"])
        return
    result = out["result"]
    st.info(out["status"])
    st.dataframe(
        pd.DataFrame(engine.coding_table(result), columns=CODING_COLUMNS),
        hide_index=True,
        width="stretch",
    )
    st.markdown(engine.dropped_text(result))
    st.markdown("**Note with evidence highlighted**")
    quotes = [(c["evidence"], c["code"]) for c in result["codes"] if c["evidence_found"]]
    st.markdown(engine.highlight(out["text"], quotes), unsafe_allow_html=True)


def criteria_tab():
    st.markdown(
        "Check a note against a numbered criteria list, one criterion at a time. Put exclusion "
        "criteria under a line ending in “Exclusion criteria:”. The tool never denies: a failed "
        "criterion is routed to a human reviewer."
    )
    st.selectbox("Built-in example", [CUSTOM, *EXAMPLES], key="ex_pick", on_change=fill_example)
    example = EXAMPLES.get(st.session_state.ex_pick)
    if example:
        st.caption(example["label"])
    note = st.text_area("Note text", key="crit_note", height=200)
    criteria = st.text_area("Criteria (one per line)", key="crit_text", height=200)
    if st.button("Check criteria", type="primary", key="crit_go"):
        run_criteria(example, note, criteria)
    show_criteria(st.session_state.get("crit_out"))


def run_criteria(example: dict | None, note: str, criteria: str):
    same = (
        example
        and NOTES[example["note_id"]]["text"].strip() == note.strip()
        and example["criteria"].strip() == criteria.strip()
    )
    if same:
        result = CRITERIA[example["id"]]
        status = (
            "Precomputed result (instant, no API call). "
            f"Original model latency: **{result['latency']:.1f} s**, {tokens(result)}."
        )
    else:
        blocked = live_gate(note) or (None if criteria.strip() else "Please enter criteria.")
        if blocked:
            st.session_state.crit_out = {"warning": blocked}
            return
        with st.spinner("Calling Gemini…"):
            result, seconds = run_live(engine.check_criteria, note, criteria)
        if result is None:
            st.session_state.crit_out = None
            return
        status = live_status(seconds, result)
    st.session_state.crit_out = {"result": result, "status": status}


def show_criteria(out: dict | None):
    if not out:
        return
    if "warning" in out:
        st.warning(out["warning"])
        return
    st.info(out["status"])
    st.markdown(engine.decision_text(out["result"]))
    st.dataframe(
        pd.DataFrame(engine.criteria_table(out["result"]), columns=CRITERIA_COLUMNS),
        hide_index=True,
        width="stretch",
    )


def main():
    st.set_page_config(page_title="authlens — clinical document intelligence", layout="wide")
    st.session_state.setdefault("used", 0)
    st.title("authlens")
    st.caption("ICD-10 coding and criteria checking for clinical notes.")
    st.markdown(BANNER, unsafe_allow_html=True)
    tab_coding, tab_criteria = st.tabs(["Clinical coding", "Criteria check"])
    with tab_coding:
        coding_tab()
    with tab_criteria:
        criteria_tab()
    st.divider()
    st.markdown(f"Source code, evaluation and decisions: [{REPO_URL}]({REPO_URL})")


main()
