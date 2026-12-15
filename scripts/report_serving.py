"""M5: latency p50/p95 and paid-tier cost per note from the precomputed demo outputs."""

import json

import numpy as np

from authlens.config import REPO_ROOT

# Google's Gemini API pricing page (aistudio.google.com/docs/pricing), Gemini 3.5 Flash-Lite,
# paid tier, standard, USD per 1M tokens. Output includes thinking tokens.
PRICE_IN, PRICE_OUT = 0.30, 2.50
CHECKED = "2026-12-15"


def cost(row: dict) -> float:
    return (row["input_tokens"] * PRICE_IN + row["output_tokens"] * PRICE_OUT) / 1e6


def main() -> None:
    pre = REPO_ROOT / "app" / "precomputed"
    coding = list(json.loads((pre / "coding.json").read_text("utf-8")).values())
    criteria = list(json.loads((pre / "criteria.json").read_text("utf-8")).values())
    lat = [r["latency"] for r in coding]
    p50, p95 = np.percentile(lat, [50, 95])
    c = [cost(r) for r in coding]
    n_in = np.mean([r["input_tokens"] for r in coding])
    n_out = np.mean([r["output_tokens"] for r in coding])
    k = [cost(r) for r in criteria]
    text = f"""# M5: serving the demo

Streamlit app on Streamlit Community Cloud (Hugging Face Spaces was dropped: free Gradio Spaces need PRO). Demo notes and 3 criteria examples are
precomputed (`app/precomputed/`); only pasted text calls Gemini live.

## Latency (coding, 30 precomputed demo notes, gemini-3.5-flash-lite)

Model call latency (original API call, includes up to one retry), seconds.

| p50 | p95 | min | max |
|-----|-----|-----|-----|
| {p50:.2f} | {p95:.2f} | {min(lat):.2f} | {max(lat):.2f} |

Criteria check (3 examples): {min(r["latency"] for r in criteria):.1f}-{max(r["latency"] for r in criteria):.1f} s.
Precomputed notes are served instantly (no API call).

## Cost per note on the paid tier

Price (Google Gemini API pricing page, checked {CHECKED}): ${PRICE_IN:.2f} per 1M input tokens,
${PRICE_OUT:.2f} per 1M output tokens (output includes thinking tokens). Standard tier, no batch
or caching discount. Our logged `output_tokens` already include thinking tokens.
Caveat: the page was read through a summarising fetch (the Flash-Lite table was not quoted
verbatim); the figures match four independent price aggregators.

| Task | Avg input tokens | Avg output tokens | Cost per note |
|------|------------------|-------------------|---------------|
| Coding (30 notes) | {n_in:,.0f} | {n_out:,.0f} | **${np.mean(c):.5f}** (max ${max(c):.5f}) |
| Criteria check (3 examples) | {np.mean([r["input_tokens"] for r in criteria]):,.0f} | {np.mean([r["output_tokens"] for r in criteria]):,.0f} | ${np.mean(k):.5f} |

About ${np.mean(c) * 1000:.2f} per 1,000 notes for coding. Batch pricing would halve it.

## Demo behaviour

- {sum(len(r["dropped"]) for r in coding)} of the model's suggested codes over the 30 notes did not exist and were removed
  ({sum(len(r["dropped"]) for r in coding) / sum(len(r["codes"]) + len(r["dropped"]) for r in coding):.1%} of suggestions).
- Live calls: 5 per session, plus a global cap of 300 per day on the demo key.
"""
    (REPO_ROOT / "reports" / "m5_serving.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"p50 {p50:.2f} p95 {p95:.2f} cost {np.mean(c):.5f}")


if __name__ == "__main__":
    main()
