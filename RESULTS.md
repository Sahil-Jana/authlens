# Results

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
