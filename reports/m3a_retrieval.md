# M3a: BM25 + cross-encoder reranking (TREC CT 2021, dev)

75 topics; full 375k-trial corpus; rerank = BM25 top-50, ranks 51-100 keep BM25 order. Unjudged trials count as not relevant. Recall@100 is identical across setups because reranking only reorders the same top-100 set (the ceiling is BM25 recall).

| Setup | NDCG@10 [95% CI] | P@10 eligible | P@10 elig+excl | Recall@100 | judged@10 | s/query |
|---|---|---|---|---|---|---|
| R0 BM25 | 0.381 [0.322, 0.441] | 0.221 | 0.493 | 0.178 | 76.4% | 0.01 |
| R1 BM25 → MiniLM (general) | 0.329 [0.284, 0.375] | 0.185 | 0.451 | 0.178 | 68.5% | 4.40 |
| R2 BM25 → MedCPT (biomedical) | 0.447 [0.386, 0.508] | 0.267 | 0.567 | 0.178 | 74.7% | 25.43 |

## Significance (per-topic NDCG@10, paired)

| Comparison | mean diff | 95% CI | p (sign-flip) |
|---|---|---|---|
| R1 vs R0 | -0.052 | [-0.092, -0.010] | 0.0168 |
| R2 vs R0 | +0.066 | [+0.028, +0.106] | 0.0014 |

## Examples (R2 vs R0)

- **Topic 13 (helped, ΔNDCG@10 +0.583; R0 0.20 → 0.78).** Topic: "62 yo male with hx of CVA, neurogenic bladder with indwelling suprapubic catheter with multiple prior admissions for UTIs, altered mental status, and …" Top reranked: A Retrospective Observational Study to Assess the Clinical Management ; A Randomized Double Blinded Study of Probiotic Bladder Instillation fo; Bacterial Interference for Prevention of Catheter-Associated UTI. Explanation (inferred from titles, not verified against criteria): MedCPT matched the core problem (catheter-associated UTI) where BM25 was pulled by other terms in the long note.
- **Topic 21 (helped, ΔNDCG@10 +0.564; R0 0.00 → 0.56).** Topic: "The patient is a 57-year-old man with abdominal pain and vomiting. The pain started gradually about 20 hours ago in the epigastric and periumbilical r…" Top reranked: Changes in High Sensitive C Reactive Protien With Different Treatment ; A Case-CrossovEr Study deSign to Inform Tailored Interventions to Prev; The Evaluation of Pro/Antioxidative Profile and Diagnostic Parameters . Explanation (inferred): no clear topical match in the top titles; the gain is eligible-label luck among generic abdominal/inflammation trials, so treat as weak evidence.
- **Topic 25 (hurt, ΔNDCG@10 -0.388; R0 0.50 → 0.11).** Topic: "The patient is a 42 year-old postmenopausal woman who had a screening sonogram which revealed an abnormality in the right breast. She had no palpable …" Top reranked: Selective Use of Observation After Lumpectomy and Sentinel Lymph Node ; Phase III Study of Doxorubicin/Cyclophosphamide (AC) Followed by Ixabe; A Phase II Study of the Feasibility and Efficacy of Breast Conserving . Explanation (inferred): MedCPT favoured breast-cancer surgery/chemo trials that match the diagnosis but not this patient's screening-stage, so they were not eligible.
