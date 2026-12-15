# M6: frozen test plan

Written and committed **before** any held-out data (CodiEsp test, TREC 2022) is loaded. Every
configuration below was chosen on dev (CodiEsp dev, TREC 2021). No change after seeing test.

## CodiEsp test (250 documents, run once)

| Name | Configuration (as on dev) |
|---|---|
| Gemini-ES | `gemini-3.5-flash-lite`, prompt `coding-v1`, Spanish text, temperature 0, invalid-code filter and dx 7th-character remap (`postprocess.py`). Main `GEMINI_API_KEY` only. Stops cleanly on quota; finished work is cached. |
| B1 | TF-IDF (1-2 grams) + one-vs-rest logistic regression; C and decision rule chosen by 5-fold CV on **train** (same procedure as dev). Fit on train only. |
| B2 | Dictionary match on ICD-10 descriptions, fit on train only. |
| HYBRID | Gemini-ES diagnoses + B1 procedures. Reason (dev): LLM wins dx (F1 0.428 vs 0.267), B1 wins px (0.287 vs 0.082). |

Metrics (same code as dev): micro P/R/F1 with 95% bootstrap CI over documents (1,000 resamples),
MAP (official definition), and for procedures the 4-character F1.

## TREC CT 2022 (no LLM)

| Name | Configuration |
|---|---|
| R0 | BM25 (bm25s) over the 375k-trial corpus, top 100. |
| R2 | R0 top-50 reranked with `ncbi/MedCPT-Cross-Encoder`; ranks 51-100 keep BM25 order. |

Metrics: NDCG@10 with 95% bootstrap CI over topics, P@10 (eligible), judged@10. Same code as 2021.
R1 (general MiniLM) is not run on test; it was rejected on dev.

## Dev side of the comparison

HYBRID on dev is computed from existing dev predictions (`m2b_gemini_es_dev` dx +
`m2a_b1_dev` px); no new LLM calls. The dev numbers for the other rows are the existing ones.

## Out of scope for the test run

Eligibility judgment (M3b) was only evaluated on 120 TREC 2021 pairs and is not rerun on 2022.
