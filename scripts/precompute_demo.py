"""Precompute demo outputs: app/precomputed/{coding,criteria}.json from the 30 demo notes.

Uses GEMINI_API_KEY_DEMO from .env (or the environment). Calls are cached under cache/demo, so
a rerun costs nothing. Never prints the key.
"""

import json
import os
import sys

from dotenv import dotenv_values

from authlens.config import REPO_ROOT
from authlens.llm.client import LLMError

sys.path.insert(0, str(REPO_ROOT / "app"))
import engine

APP = REPO_ROOT / "app"


def demo_key() -> str:
    key = os.environ.get("GEMINI_API_KEY_DEMO") or dotenv_values(REPO_ROOT / ".env").get(
        "GEMINI_API_KEY_DEMO"
    )
    if not key or not key.strip():
        sys.exit("GEMINI_API_KEY_DEMO is not set (environment or .env).")
    return key.strip()


def main() -> None:
    client = engine.make_client(demo_key(), REPO_ROOT / "cache" / "demo")
    lookup = engine.Lookup()
    notes = [
        json.loads(line) for line in (APP / "demo_notes.jsonl").read_text("utf-8").splitlines()
    ]
    out = APP / "precomputed"
    out.mkdir(exist_ok=True)
    only = set(sys.argv[1:])  # criteria example ids to redo; empty = everything
    coding = {}
    if only:
        coding = json.loads((out / "coding.json").read_text("utf-8"))
    for number, note in enumerate([] if only else notes, start=1):
        try:
            coding[note["note_id"]] = engine.code_note(client, note["text"], lookup)
        except LLMError as error:
            sys.exit(f"stopped at note {number}: {str(error)[:300]}")
        print(f"coding {number}/{len(notes)}", flush=True)
    if not only:
        (out / "coding.json").write_text(json.dumps(coding, ensure_ascii=False), encoding="utf-8")

    by_id = {n["note_id"]: n for n in notes}
    criteria = json.loads((out / "criteria.json").read_text("utf-8")) if only else {}
    for example in json.loads((APP / "criteria_examples.json").read_text("utf-8")):
        if only and example["id"] not in only:
            continue
        text = by_id[example["note_id"]]["text"]
        criteria[example["id"]] = engine.check_criteria(client, text, example["criteria"])
        print("criteria", example["id"], flush=True)
    (out / "criteria.json").write_text(json.dumps(criteria, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
