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
