"""M4: prompted Gemini (ELIGIBILITY_V1 + D2 rule) on the fixed balanced 200-pair 2022 subset.

    python scripts/prepare_m4_data.py        # first, writes the subset
    python scripts/run_gemini_m4.py          # cached and resumable; exit code 2 = stopped early

2022 is loaded with allow_test=True: this is the final comparison against the fine-tuned model.
Trials whose criteria split failed are passed as ONE inclusion criterion holding the raw text.
Writes data/interim/m4/gemini_subset200.json (rows + usage).
"""

import json
import sys
import time

import pyarrow.compute as pc
import pyarrow.parquet as pq

from authlens.config import get_settings
from authlens.data.trec_ct import load_trec
from authlens.llm.client import LLMClient, LLMError
from authlens.matching.eligibility import cap_criteria, decide, judge_pair
from authlens.matching.prompts import ELIGIBILITY_V1


def main() -> int:
    settings = get_settings()
    out = settings.paths.data_interim / "m4" / "gemini_subset200.json"
    pairs_file = settings.paths.data_processed / "m4" / "subset200_2022.jsonl"
    pairs = [json.loads(line) for line in pairs_file.read_text(encoding="utf-8").splitlines()]
    topics = {t["topic_id"]: t["text"] for t in load_trec(2022, allow_test=True)["topics"]}
    ids = sorted({p["nct_id"] for p in pairs})
    path = settings.paths.data_processed / "trec_ct" / "trials.parquet"
    cols = ["nct_id", "inclusion_criteria", "exclusion_criteria", "raw_criteria_text"]
    trials = {
        r["nct_id"]: r
        for r in pq.read_table(path, columns=cols, filters=pc.field("nct_id").isin(ids)).to_pylist()
    }
    client = LLMClient("gemini")
    rows, stopped, t0 = [], None, time.time()
    for number, pair in enumerate(pairs, start=1):
        trial = trials[pair["nct_id"]]
        inc, exc = list(trial["inclusion_criteria"]), list(trial["exclusion_criteria"])
        fallback = not inc and not exc
        if fallback:
            inc = [trial["raw_criteria_text"] or ""]
        inc, exc, cut = cap_criteria(inc, exc)
        try:
            result = judge_pair(client, topics[pair["topic_id"]], inc, exc)
        except LLMError as error:
            stopped = f"{type(error).__name__}: {str(error)[:600]}"
            break
        j = result["judgment"]
        n_total = len(inc) + len(exc)
        d2 = decide(j["criteria"], len(inc), n_total, strict=False) if j else "eligible"
        rows.append(
            {
                "topic_id": pair["topic_id"],
                "nct_id": pair["nct_id"],
                "gold": pair["label"],
                "pred_d2": d2,
                "pred_overall": j["overall"] if j else None,
                "unparsed": j is None,
                "raw_text_fallback": fallback,
                "truncated_criteria": cut,
                **{
                    k: result[k]
                    for k in ("latency", "input_tokens", "output_tokens", "parse_retries")
                },
            }
        )
        if number % 20 == 0:
            acc = sum(r["pred_d2"] == r["gold"] for r in rows) / len(rows)
            print(f"{number}/{len(pairs)} acc so far {acc:.3f}", flush=True)
    run = {"model": client.model, "prompt": ELIGIBILITY_V1, "rule": "D2", "stopped": stopped,
           "n": len(rows), "wall_seconds": time.time() - t0, "rows": rows}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run), encoding="utf-8")
    if rows:
        acc = sum(r["pred_d2"] == r["gold"] for r in rows) / len(rows)
        print(f"done {len(rows)}/{len(pairs)} pairs, D2 accuracy {acc:.3f}")
    if stopped:
        print("STOPPED:", stopped)
    return 2 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
