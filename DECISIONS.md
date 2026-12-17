# Decision log

One entry per decision, in the order made. Format: date, title, then context / choice / why / revisit.

## 2026-12-14 - M0: hosted free-tier LLMs, Python 3.11

- **Context:** The laptop has 8 GB RAM and no GPU; LLM work must cost nothing and be rerunnable.
- **Choice:** Gemini + Groq free tiers (local Ollama rejected), every LLM call cached on disk; Python pinned to 3.11.
- **Why:** Too little RAM for local models. Caching makes reruns free and reproducible. 3.11 keeps laptop, CI, Kaggle and Docker the same.
- **Revisit if:** We handle real patient data (PHI must never go to free tiers), or Kaggle leaves 3.11.

## 2026-12-14 - M1a: official CodiEsp split, test locked

- **Context:** CodiEsp v1.4 has 500/250/250 cases. On dev, 18% of diagnosis and 23% of procedure codes (by occurrence) never appear in train.
- **Choice:** Official split. Develop on dev; test loads only with `allow_test=True`.
- **Why:** Comparable with published results, no tuning on test. Unseen codes mean we need the full ICD-10 code list, not only train codes.
- **Revisit if:** Leakage matters: no shared ids or near duplicates (>0.9), but some source articles span splits (15 train/dev, 21 train/test, 4 dev/test).

## 2026-12-14 - M1b: TREC 2021 is dev, 2022 is held out

- **Choice:** All tuning on 2021; 2022 loads only with `allow_test=True`.
- **Why:** The later year is an unseen test set over the same corpus; no topic overlap (max cosine 0.34).
- **Watch:** 2022 has fewer eligible labels (11% vs 16%), so thresholds tuned on 2021 may not transfer.

## 2026-12-14 - M1c: MTSamples is demo-only

- **Choice:** Use MTSamples only as demo inputs, never for training or evaluation.
- **Why:** It has no labels, so it cannot measure accuracy; keeping it out of training keeps the demo honest.

## 2026-12-14 - M2a: non-LLM coding baselines

- **Choice:** Frequency (floor), TF-IDF + logistic regression (supervised, seen codes only), dictionary match (can predict unseen codes).
- **Tuning:** 5-fold CV on train (B2 has no fitted model, so plain train); choosing on dev would inflate dev scores.
- **CIs:** 95% bootstrap over documents; dev has only 250, so small F1 gaps may be noise.

## 2026-12-15 - M2b: prompted LLM coding baseline

- **Choice:** Prompt `coding-v1` at temperature 0; invalid codes (not in CMS or CodiEsp lists) dropped; dx 7th character remapped. Gemini on full dev in EN and ES; Groq EN on a fixed 100-doc subset (daily token quota).
- **Result:** Gemini beats B1/B2 on dx (F1 0.40-0.43 vs 0.27) and predicts unseen codes, but loses on px (0.08-0.09 vs B1 0.287). Groq gpt-oss-20b is much weaker (dx 0.174; 31% invalid codes).
- **Language:** Spanish helps dx slightly (+0.024, p=0.010), not px (n.s.); one model tested.
- **Revisit if:** px stays this weak; try a retrieval-constrained candidate list.

## 2026-12-15 - M3a: BM25 on full corpus, rerank top-50

- **Choice:** BM25 (bm25s) over all 375k trials, then cross-encoder rerank of the top-50.
- **Why:** Embedding 375k trials on an 8 GB CPU laptop is slow; the BM25 index builds in 43 s (266 MB). Retrieve-then-rerank is the standard design.
- **Result:** MedCPT lifts NDCG@10 0.381 to 0.447 (p=0.001); general MiniLM hurts (0.329). Recall@100 stays 0.178, so BM25 recall caps the pipeline.

## 2026-12-15 - M3b: criterion-level verdicts + deterministic aggregation

- **Choice:** The LLM judges each criterion (met / not_met / insufficient_evidence, with a verbatim quote); a fixed rule (D2) decides. D2 is the default policy.
- **Why:** The model's own "overall" (D1) excluded 34 pairs where no criterion failed (it penalised missing info); the rule is auditable and each denial points at a quote.
- **Trade-off:** D2 acc 0.675 (recall 0.667) vs D3 0.642 (recall 0.967, 41 false denials). With 93% of pairs having an insufficient criterion, D3 means "request documentation", not denial.
- **Caveat:** n=120, CIs overlap; some errors look like questionable gold labels.

## 2026-12-15 - M5: Streamlit demo, precomputed outputs

- **Choice:** Streamlit Community Cloud (no Docker, no FastAPI). HF Spaces was tried first: the Hub refused a free Gradio Space (402, needs PRO). Demo notes and 3 criteria examples are precomputed; pasted text calls Gemini live (5 per session, 300 per day, separate demo key).
- **Why:** Instant, free to browse, and the key cannot be drained. The app installs `authlens` from GitHub and bundles a compact CMS ICD-10 file.
- **UI rule:** never "Denied": a failed criterion shows "Likely not met, route to reviewer"; any insufficient_evidence criterion shows "Needs human review".
- **Revisit if:** the demo key often hits its quota, or someone needs a real API.

## 2026-12-15 - M6: frozen test plan, hybrid coding, one-shot test run

- **Choice:** Test configs written down and committed before test data was loaded ([m6_test_plan.md](reports/m6_test_plan.md)). HYBRID = Gemini-ES diagnoses + B1 procedures, chosen on dev from per-task winners. Test run once, main key only.
- **Why:** Prevents tuning on test; the hybrid follows directly from the dev result that the LLM wins dx and the classifier wins px.
- **Incident:** The Gemini test run hit repeated 503 "high demand" errors (not quota). The free-tier daily quota then ended the run at 131/250; the last 119 notes used a second key/project (same model and prompt, no config change), resumed from cache.
- **Not done:** Eligibility judgment was not rerun on 2022 (dev-only study, 120 pairs).

## 2026-12-17 - M4: QLoRA eligibility fine-tune did not beat prompting

- **Choice:** Qwen3-1.7B (Apache-2.0), 4-bit QLoRA sequence classifier on 2021 pairs (val by topic), tested once on 2022 against prompted Gemini D2 on a balanced 200-pair subset. Training ran on Kaggle (T4, 52 min).
- **Result:** fine-tuned 0.510 vs Gemini 0.660 on the subset (paired diff -0.150, p<0.001); full 2022 test 0.567, equal to always-eligible (0.565), AUC 0.61. Validation loss ended above a constant predictor. The base model prompted was also near chance.
- **Why it still matters:** self-hosted is about 200x cheaper per pair ($0.01 vs $2.18 per 1,000) and 12x faster (168 ms vs 2 s), but it gives no per-criterion evidence and is not accurate enough to use.
- **Decision:** keep prompted Gemini D2 as the eligibility method. No retuning on 2022. **Revisit if:** more data/epochs, a larger model, or distilling Gemini's criterion verdicts is tried (on 2021 dev only).
