# Results

Rows marked **TEST (held-out)** come from the one-shot M6 run (configs frozen in reports/m6_test_plan.md). All other rows are dev.

| ID | Milestone | Task | Setup | Split | Metric | Value | Notes |
|----|-----------|------|-------|-------|--------|-------|-------|
| M2a-B0-dx | M2a | ICD-10 dx coding | B0 frequency | CodiEsp dev | micro F1 / MAP | 0.123 / 0.083 | trained on train; official MAP definition |
| M2a-B0-px | M2a | ICD-10 px coding | B0 frequency | CodiEsp dev | micro F1 / MAP | 0.109 / 0.118 | trained on train; official MAP definition |
| M2a-B1-dx | M2a | ICD-10 dx coding | B1 TF-IDF + LogReg | CodiEsp dev | micro F1 / MAP | 0.267 / 0.204 | trained on train; official MAP definition |
| M2a-B1-px | M2a | ICD-10 px coding | B1 TF-IDF + LogReg | CodiEsp dev | micro F1 / MAP | 0.287 / 0.286 | trained on train; official MAP definition |
| M2a-B2-dx | M2a | ICD-10 dx coding | B2 dictionary | CodiEsp dev | micro F1 / MAP | 0.275 / 0.160 | trained on train; official MAP definition |
| M2a-B2-px | M2a | ICD-10 px coding | B2 dictionary | CodiEsp dev | micro F1 / MAP | 0.021 / 0.017 | trained on train; official MAP definition |
| M3a-R0 | M3a | Trial retrieval | R0 BM25 (375k corpus) | TREC CT 2021 | NDCG@10 / P@10 elig | 0.381 / 0.221 | CI [0.322, 0.441]; Recall@100 0.178; judged@10 76% |
| M3a-R1 | M3a | Trial retrieval | R1 BM25 top-50 → MiniLM | TREC CT 2021 | NDCG@10 / P@10 elig | 0.329 / 0.185 | CI [0.284, 0.375]; worse than R0 (p=0.017) |
| M3a-R2 | M3a | Trial retrieval | R2 BM25 top-50 → MedCPT | TREC CT 2021 | NDCG@10 / P@10 elig | 0.447 / 0.267 | CI [0.386, 0.508]; better than R0 (p=0.001); 25 s/query CPU |
| M2b-gemini-en-dx | M2b | ICD-10 dx coding | Gemini flash-lite, EN, prompt coding-v1 | CodiEsp dev | micro F1 / MAP | 0.402 / 0.247 | 250 docs; 0 parse failures; 16.4% invalid codes dropped |
| M2b-gemini-en-px | M2b | ICD-10 px coding | Gemini flash-lite, EN | CodiEsp dev | micro F1 / MAP | 0.089 / 0.068 | below B1 (0.287) |
| M2b-gemini-es-dx | M2b | ICD-10 dx coding | Gemini flash-lite, ES | CodiEsp dev | micro F1 / MAP | 0.428 / 0.271 | ES-EN per-doc F1 +0.024, p=0.010 |
| M2b-gemini-es-px | M2b | ICD-10 px coding | Gemini flash-lite, ES | CodiEsp dev | micro F1 / MAP | 0.082 / 0.059 | ES-EN -0.020, p=0.100 (n.s.) |
| M2b-groq-en-dx | M2b | ICD-10 dx coding | Groq gpt-oss-20b, EN | CodiEsp dev, 100-doc subset | micro F1 / MAP | 0.174 / 0.080 | 31% invalid codes; Gemini EN on same docs 0.401 |
| M2b-groq-en-px | M2b | ICD-10 px coding | Groq gpt-oss-20b, EN | CodiEsp dev, 100-doc subset | micro F1 / MAP | 0.009 / 0.005 | 61% invalid px codes |
| M3b-base | M3b | Eligibility (excluded vs eligible) | Always predict eligible | TREC CT 2021, 120 pairs | accuracy / bal. acc | 0.500 / 0.500 | CI [0.408, 0.592]; 60 eligible + 60 excluded |
| M3b-D1 | M3b | Eligibility | Gemini flash-lite, eligibility-v1, model's own overall | TREC CT 2021, 120 pairs | accuracy / F1 (excl) | 0.658 / 0.732 | CI [0.575, 0.742]; recall 0.933, precision 0.602 |
| M3b-D2 | M3b | Eligibility | Same outputs, rule: insufficient_evidence passes | TREC CT 2021, 120 pairs | accuracy / F1 (excl) | 0.675 / 0.672 | CI [0.592, 0.758]; recall 0.667, precision 0.678 |
| M3b-D3 | M3b | Eligibility | Same outputs, strict: insufficient inclusion fails | TREC CT 2021, 120 pairs | accuracy / F1 (excl) | 0.642 / 0.730 | CI [0.558, 0.725]; recall 0.967, precision 0.586 |
| M3b-evidence | M3b | Evidence faithfulness | eligibility-v1 | TREC CT 2021, 120 pairs | quotes exact / fuzzy | 96.8% / 98.5% | 475 quotes; 0 parse failures; 49.1% of criteria and 93.3% of pairs have insufficient_evidence |
| M5-latency | M5 | Serving | Gemini flash-lite coding, 30 demo notes | MTSamples demo | latency p50 / p95 | 2.82 s / 5.06 s | original API call; demo notes served precomputed |
| M5-cost | M5 | Serving | Same, paid tier ($0.30 in / $2.50 out per 1M tokens) | MTSamples demo | cost per note | $0.00169 | avg 1,585 in / 484 out tokens; see reports/m5_serving.md |
| M6-test-B2-dx | M6 | ICD-10 dx coding | B2 dictionary | **CodiEsp TEST (held-out)** | micro F1 / MAP | 0.274 / 0.157 | CI [0.258, 0.289]; fit on train |
| M6-test-B2-px | M6 | ICD-10 px coding | B2 dictionary | **CodiEsp TEST (held-out)** | micro F1 / MAP | 0.022 / 0.012 | CI [0.012, 0.034]; 4-char F1 0.049 |
| M6-test-B1-dx | M6 | ICD-10 dx coding | B1 TF-IDF + LogReg | **CodiEsp TEST (held-out)** | micro F1 / MAP | 0.287 / 0.243 | CI [0.269, 0.303] |
| M6-test-B1-px | M6 | ICD-10 px coding | B1 TF-IDF + LogReg | **CodiEsp TEST (held-out)** | micro F1 / MAP | 0.334 / 0.297 | CI [0.301, 0.364]; 4-char F1 0.354 |
| M6-test-gemini-es-dx | M6 | ICD-10 dx coding | Gemini flash-lite, ES, coding-v1 | **CodiEsp TEST (held-out)** | micro F1 / MAP | 0.446 / 0.285 | CI [0.425, 0.466]; last 119 notes via a second API key, same config |
| M6-test-gemini-es-px | M6 | ICD-10 px coding | Gemini flash-lite, ES | **CodiEsp TEST (held-out)** | micro F1 / MAP | 0.102 / 0.075 | CI [0.082, 0.124]; 4-char F1 0.217 |
| M6-test-hybrid | M6 | ICD-10 coding | HYBRID: Gemini-ES dx + B1 px | **CodiEsp TEST (held-out)** | dx F1 / px F1 | 0.446 / 0.334 | dev (computed from existing predictions): 0.428 / 0.287 |
| M6-test-R0 | M6 | Trial retrieval | R0 BM25 | **TREC CT 2022 TEST (held-out)** | NDCG@10 / P@10 elig | 0.327 / 0.222 | CI [0.253, 0.401]; judged@10 77.4%; Recall@100 0.184 |
| M6-test-R2 | M6 | Trial retrieval | R2 BM25 top-50 -> MedCPT | **TREC CT 2022 TEST (held-out)** | NDCG@10 / P@10 elig | 0.479 / 0.352 | CI [0.397, 0.562]; judged@10 84.4%; no paired test run |
| M4-base-zs | M4 | Eligibility (excluded vs eligible) | Qwen3-1.7B base, prompted (no fine-tuning) | **TREC CT 2022 TEST**, balanced 200 pairs | accuracy / F1 (excl) | 0.490 / 0.019 | CI [0.420, 0.560]; answers "eligible" 98% of the time |
| M4-ft-200 | M4 | Eligibility | Qwen3-1.7B + QLoRA (4-bit, 1 epoch), T4 | **TREC CT 2022 TEST**, balanced 200 pairs | accuracy / F1 (excl) | 0.510 / 0.533 | CI [0.440, 0.580]; vs base p=0.75 |
| M4-gemini-200 | M4 | Eligibility | Gemini flash-lite, eligibility-v1, D2 | **TREC CT 2022 TEST**, balanced 200 pairs | accuracy / F1 (excl) | 0.660 / 0.673 | CI [0.595, 0.725]; fine-tuned minus Gemini -0.150 [-0.235, -0.065], p<0.001 |
| M4-ft-full | M4 | Eligibility | Qwen3-1.7B + QLoRA | **TREC CT 2022 TEST**, 6,975 pairs | accuracy / bal. acc | 0.567 / 0.576 | CI [0.555, 0.579] pairs, [0.525, 0.612] topics; always-eligible = 0.565; AUC 0.611 |
| M4-cost | M4 | Cost / latency | Gemini API vs self-hosted T4 | 200-pair subset / full test | USD per 1,000 pairs; ms per pair | $2.18 vs $0.010; 2,000 vs 168 | T4 assumed $0.35/h at full utilisation; training 51.9 min |
