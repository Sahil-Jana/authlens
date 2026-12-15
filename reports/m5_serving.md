# M5: serving the demo

Streamlit app on Streamlit Community Cloud (Hugging Face Spaces was dropped: free Gradio Spaces need PRO). Demo notes and 3 criteria examples are
precomputed (`app/precomputed/`); only pasted text calls Gemini live.

## Latency (coding, 30 precomputed demo notes, gemini-3.5-flash-lite)

Model call latency (original API call, includes up to one retry), seconds.

| p50 | p95 | min | max |
|-----|-----|-----|-----|
| 2.82 | 5.06 | 1.69 | 8.22 |

Criteria check (3 examples): 2.2-7.5 s.
Precomputed notes are served instantly (no API call).

## Cost per note on the paid tier

Price (Google Gemini API pricing page, checked 2026-12-15): $0.30 per 1M input tokens,
$2.50 per 1M output tokens (output includes thinking tokens). Standard tier, no batch
or caching discount. Our logged `output_tokens` already include thinking tokens.
Caveat: the page was read through a summarising fetch (the Flash-Lite table was not quoted
verbatim); the figures match four independent price aggregators.

| Task | Avg input tokens | Avg output tokens | Cost per note |
|------|------------------|-------------------|---------------|
| Coding (30 notes) | 1,585 | 484 | **$0.00169** (max $0.00394) |
| Criteria check (3 examples) | 1,299 | 462 | $0.00155 |

About $1.69 per 1,000 notes for coding. Batch pricing would halve it.

## Demo behaviour

- 38 of the model's suggested codes over the 30 notes did not exist and were removed
  (14.8% of suggestions).
- Live calls: 5 per session, plus a global cap of 300 per day on the demo key.
