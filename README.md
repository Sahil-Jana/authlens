# authlens: clinical document intelligence for prior authorization

Turns clinical notes into **validated ICD-10 codes with evidence**, and matches patients to **trial eligibility criteria** with a quote for every verdict. Uncertain cases go to a human reviewer; nothing is auto-denied.

**Live demo: https://applens.streamlit.app/** (research demo, not for clinical use; do not paste real patient data)

## What it does

1. **ICD-10 coding** (CodiEsp, Spanish clinical cases): an LLM proposes diagnosis/procedure codes with a supporting quote; every code is checked against the official code lists and every quote against the note.
2. **Criteria matching** (TREC Clinical Trials 2021/2022): find candidate trials for a patient, then judge each eligibility criterion (met / not met / insufficient evidence) with a verbatim quote, and combine verdicts with a deterministic rule.

```mermaid
flowchart LR
  subgraph A[Coding]
    N[Clinical note] --> E[LLM extraction]
    E --> V[Code validation<br/>official code lists + quote check]
    V --> C[ICD-10 codes + evidence]
  end
  subgraph B[Criteria matching]
    P[Patient text] --> BM[BM25 over 375k trials]
    BM --> RR[MedCPT rerank, top-50]
    RR --> J[Criterion-level LLM judgment<br/>+ verbatim quote]
    J --> R{Decision rule}
    R -->|all criteria met| OK[Approve]
    R -->|failed or insufficient evidence| H[Route to human reviewer]
  end
```

## Headline results

All tuning was done on dev; test numbers come from one run of configurations frozen beforehand ([plan](reports/m6_test_plan.md), [full report](reports/m6_final_test.md)). 95% CIs in brackets.

**Held-out TEST** (CodiEsp test, 250 notes; TREC 2022, 50 topics)

| System | Dx micro F1 [95% CI] | Px micro F1 [95% CI] | TREC 2022 NDCG@10 [95% CI] |
|---|---|---|---|
| Dictionary baseline | 0.274 [0.258, 0.289] | 0.022 [0.012, 0.034] | |
| TF-IDF classifier baseline | 0.287 [0.269, 0.303] | **0.334** [0.301, 0.364] | |
| BM25 baseline | | | 0.327 [0.253, 0.401] |
| Gemini-ES (LLM) | **0.446** [0.425, 0.466] | 0.102 [0.082, 0.124] | |
| BM25 + MedCPT rerank | | | **0.479** [0.397, 0.562] |
| **HYBRID** (LLM dx + classifier px) | **0.446** | **0.334** | |

**Dev** (CodiEsp dev, TREC 2021)

| System | Dx micro F1 | Px micro F1 | NDCG@10 |
|---|---|---|---|
| TF-IDF classifier baseline | 0.267 | 0.287 | |
| Gemini-ES (LLM) | 0.428 [0.401, 0.452] | 0.082 | |
| HYBRID | 0.428 | 0.287 | |
| BM25 baseline | | | 0.381 [0.322, 0.441] |
| BM25 + MedCPT rerank | | | 0.447 [0.386, 0.508] |
| Eligibility (120 pairs), rule D2 accuracy | 0.675 [0.592, 0.758] vs 0.500 always-eligible | | |

Test results mirror dev: same ordering everywhere, nothing generalised worse. The last 119 LLM test notes used a second API key after the free-tier daily quota ran out (identical model and prompt; see the [report](reports/m6_final_test.md)).

## Five findings

1. **LLM beats classical baselines on diagnoses.** It reads the note and can predict codes never seen in training; F1 0.45 vs 0.29 on held-out test (0.43 vs 0.27 on dev). It also drops 16% of its own suggestions because they are not real codes, so validation is not optional.
2. **Classical wins on procedures, so we use a hybrid.** A TF-IDF classifier gets procedure F1 0.33 on test (0.29 dev); the LLM gets 0.10 (0.08). The final system takes diagnoses from the LLM and procedures from the classifier.
3. **Spanish originals beat machine-translated English** for diagnosis coding (F1 0.428 vs 0.402, p=0.01 on 250 notes). Translation noise costs accuracy.
4. **A biomedical reranker helps; a general one hurts.** Reranking BM25's top-50 with MedCPT lifts NDCG@10 by 17% on dev (0.381 to 0.447, p=0.001; 0.327 to 0.479 on held-out 2022). A general-purpose MiniLM reranker is worse than no rerank (0.329).
5. **The decision rule is a trade-off, and missing evidence is common.** Letting `insufficient_evidence` pass gives accuracy 0.675; failing on it catches almost every excluded patient (recall 0.97) but wrongly blocks 41 eligible ones. 93% of pairs have at least one insufficient-evidence criterion, so those cases mean "request documentation / human review", never denial.

## Cost and latency

Gemini flash-lite coding, paid-tier pricing: **about $1.69 per 1,000 notes** (1,585 input + 484 output tokens/note); latency **p50 2.8 s, p95 5.1 s** per note. Details: [reports/m5_serving.md](reports/m5_serving.md). Production design at 10k notes/day: [docs/system_design.md](docs/system_design.md).

## Limitations

- CodiEsp is Spanish text with English machine translations; translation noise affects the English runs and the classical baselines.
- TREC patient descriptions are short, so many criteria cannot be judged (hence the insufficient-evidence rate).
- TREC relevance labels are pooled judgments: unjudged trials count as not relevant (23% of top-10 on 2022 are unjudged for BM25), which understates systems that retrieve unjudged but good trials.
- The eligibility study is small (120 pairs) and uses TREC 2021 only; CIs overlap and some "errors" look like questionable gold labels.
- Free-tier models (Gemini flash-lite, Groq gpt-oss-20b) were used. They are rate-limited, occasionally overloaded (we hit 503 errors on the final run), and not acceptable for real PHI.
- Research demo; no clinical validation.

## Fine-tuning

A Qwen3-1.7B QLoRA classifier (trained on Kaggle, T4, 52 min) was compared with prompted Gemini on TREC CT 2022 eligible/excluded pairs. It did not learn the task: 0.567 accuracy on all 6,975 pairs (always-eligible gets 0.565) and 0.510 vs Gemini's 0.660 on a balanced 200-pair subset (paired p<0.001). It is about 200x cheaper per pair ($0.01 vs $2.18 per 1,000) and 12x faster (168 ms vs 2 s), and can run on-prem, but gives no evidence quotes. Details: [reports/m4_finetune.md](reports/m4_finetune.md).

## Next steps

- Retry the eligibility fine-tune with more data/epochs or distilled Gemini criterion verdicts (see Fine-tuning), and a LoRA model for procedure coding.
- LLM query rewriting for the trial retriever: BM25 recall@100 is only 0.18 on both years and caps the whole pipeline.

## Reproduce

```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env        # add GEMINI_API_KEY (and GROQ_API_KEY for the Groq run)
python scripts/download_codiesp.py; python scripts/prepare_codiesp.py; python scripts/download_icd10.py
python scripts/download_trec.py;    python scripts/prepare_trec.py
python scripts/run_baselines.py                           # B0-B2 on dev
python scripts/run_llm_coding.py --provider gemini --lang es   # LLM coding on dev
python scripts/run_retrieval.py bm25; python scripts/run_retrieval.py rerank R2
python scripts/run_eligibility.py                         # criterion-level judgment
python scripts/run_final_test.py gemini|baselines|trec|report   # held-out test (once)
pytest; ruff check .
streamlit run app/streamlit_app.py
```

LLM calls are cached on disk, so reruns are free. Tests that need data skip when it is absent. Results: [RESULTS.md](RESULTS.md); decisions: [DECISIONS.md](DECISIONS.md).

## Data credits and licenses

- **CodiEsp** v1.4, Miranda-Escalada et al., CLEF eHealth 2020, [CC-BY 4.0](https://zenodo.org/records/3837305).
- **TREC Clinical Trials 2021/2022** topics and relevance judgments from NIST/TREC; trial records from ClinicalTrials.gov (public). Check TREC's terms before redistributing.
- **ICD-10-CM/PCS FY2018** code lists from CMS (free to use).
- **MTSamples** via Kaggle (listed CC0), demo inputs only, never for training or evaluation.
- **MedCPT** cross-encoder (NCBI) and `ms-marco-MiniLM` (sentence-transformers) for reranking.

Dataset details and prep commands: [docs/data.md](docs/data.md).

## Repo layout

```
src/authlens/  data/ extraction/ retrieval/ matching/ eval/ llm/ serving/   the package
app/           Streamlit demo (precomputed outputs for demo notes)
scripts/       command-line entry points (download, prepare, run, report)
configs/       default.yaml
reports/       one markdown report per milestone, predictions/, figures/
docs/          system_design.md, data.md
tests/         pytest
RESULTS.md  DECISIONS.md
```
