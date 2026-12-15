# Running authlens as a production prior-auth service (~10k notes/day)

This is a design sketch, not something we built. The research code covers the model steps
(coding, retrieval, criterion judgment); everything around them below is what a real service needs.
Measured numbers come from [RESULTS.md](../RESULTS.md) and [reports/m5_serving.md](../reports/m5_serving.md).

## 1. Shape of the load

10k notes/day is about 0.12 notes/s on average; assume a 5x peak (business hours), so ~1 note/s.
At a measured p50 of 2.8 s per coding call (p95 5.1 s), that is only ~3-6 concurrent LLM calls.
The hard parts are not throughput; they are privacy, correctness and auditability.

## 2. Pipeline

```
FHIR / fax / PDF -> ingest -> de-identify -> queue -> workers -> store -> reviewer UI / payer API
                                                |        |
                                          model router   policy index (versioned)
```

**Ingestion.** Accept FHIR `DocumentReference` / `Bundle` (structured problem lists help as hints)
and PDFs/faxes. Scanned pages go through OCR (a managed service or Tesseract) with a per-page
confidence; low-confidence pages are flagged, not silently trusted. Normalise to plain text plus a
page/offset map so every quote can be traced back to the source page. Store the original, immutable.

**Async queue + workers.** Requests return a job id. A queue (SQS/Pub-Sub/Redis streams) feeds
stateless workers; each stage is idempotent and keyed by `hash(note, model, prompt, policy version)`.
Retries use exponential backoff with jitter and a dead-letter queue. Urgent (expedited) requests get
a separate high-priority queue with a tighter SLA.

**Caching.** The same key above gives a response cache (we already cache every LLM call on disk).
Re-submitted notes and addenda that do not change a section cost nothing. Cache is encrypted and has
a retention limit, because cached responses can contain PHI.

**Model routing.** Our evaluation says to route by task, not use one model for everything:

| Task | Route | Why (dev and test results) |
|---|---|---|
| Diagnosis codes | LLM + code-list validation | F1 0.43 vs 0.27 for the best classical baseline |
| Procedure codes | TF-IDF/logistic classifier trained on in-house coded notes | LLM F1 0.08 vs 0.29 |
| Trial/policy retrieval | BM25 -> biomedical cross-encoder | NDCG@10 +17% over BM25 |
| Criterion judgment | LLM, one verdict + verbatim quote per criterion | auditable; rule makes the decision |

Cheap-first escalation: run the classifier first, call the LLM only for notes or sections where it
is uncertain, once we have enough data to calibrate that threshold. Batch pricing (about half) for
non-urgent work.

**Payer-policy retrieval.** Each payer policy (medical-necessity criteria) is chunked into
criteria and indexed (BM25 + embeddings) in a **versioned** index: `policy_id@effective_date`.
A request pins the version in force on the date of service, and the decision record stores that
version, so any decision can be replayed. A policy update builds a new index and rolls out behind a
shadow run that compares decisions old vs new before cutover.

**Decision rule.** Per-criterion verdicts (met / not met / insufficient evidence) go through a
deterministic, versioned rule. Output is one of: *auto-approve*, *needs human review*,
*likely not met, route to reviewer*. Never auto-deny (section 4).

## 3. PHI / HIPAA

- **No free tiers, no consumer endpoints.** Our research setup used free API tiers on public or
  synthetic data only. Production must use a model under a **BAA** (e.g. a cloud provider's
  HIPAA-eligible endpoint with zero data retention and no training on inputs), or a self-hosted open
  model inside our VPC. A small fine-tuned open model is the planned fallback (see README next steps).
- **De-identify before anything leaves the trust boundary** where the task allows it (names, dates,
  MRNs, contact details); keep a reversible token map in a separate encrypted store.
- **Encryption:** TLS in transit, KMS-managed keys at rest, per-tenant keys for the stores that hold notes.
- **Access control:** least-privilege roles, SSO + MFA for reviewers, tenant isolation, no PHI in logs
  or error messages (log note ids and hashes only), short retention with legal-hold override.
- **Audit log:** append-only record of who/what accessed each note, which model, prompt and policy
  version produced each output, and every reviewer action. Needed for appeals and regulators.
- Compliance work (risk assessment, BAAs with every subprocessor, penetration test) precedes any real traffic.

## 4. Human in the loop

- **Never auto-deny.** A failed criterion produces "likely not met, route to reviewer"; only a
  licensed reviewer can deny. This matches our demo's UI rule.
- **Auto-approve only clear cases:** every required criterion met, each with an exact quote found
  in the note, no `insufficient_evidence`, code confidence above threshold. In our dev sample 93% of
  patient-trial pairs had at least one insufficient-evidence criterion, so expect the auto-approve
  share to start small and grow as intake gets more complete. The rest become requests for documentation.
- **Reviewer UI:** note on one side with highlighted evidence quotes, criteria table with verdicts,
  suggested codes with descriptions, one-click accept/edit/reject, and a required reason on override.
- Reviewer edits are stored as labelled data for retraining and for measuring the model.

## 5. Monitoring

| Signal | Why | Alert on |
|---|---|---|
| Latency p50/p95, queue depth, age of oldest job | SLA, expedited requests | p95 > 15 s; oldest job > SLA |
| Cost per note, tokens per note | budget; catches prompt bloat | > 1.5x trailing mean |
| Invalid-code rate (code not in the code list) | hallucination proxy; 16% on dev, so it is a baseline, not zero | step change vs baseline |
| Quote-mismatch rate (quote not found in note) | evidence faithfulness; 97-98% matched on dev | drop below 95% |
| `insufficient_evidence` rate | intake quality or prompt/model drift | sudden shift |
| Reviewer override rate (by code, by payer) | the real accuracy signal | rising trend |
| Code-distribution drift (weekly top codes vs reference) | new specialty, new code set (ICD-10 updates each October) | divergence above threshold |
| Provider error and quota rate | outage detection | > 2% |

A weekly sample of reviewed notes is scored against reviewer-final codes to track F1 in production.

## 6. Failure modes and fallbacks

| Failure | Detect | Fallback |
|---|---|---|
| Hallucinated code | not in the versioned CMS/payer code list | drop it (we do), count it, never show it |
| Quote does not match the note | exact then fuzzy match fails | mark the verdict `insufficient_evidence`; route to reviewer |
| Malformed model JSON | schema validation; one retry (0 parse failures across all dev runs) | second model, then manual queue |
| **LLM provider overload (503), hit in practice** | HTTP 503 "high demand" / 429; our final test run stopped twice at 17/250 and 79/250 notes | Retry with exponential backoff and jitter (we do 6 tries); jobs stay in the queue and resume (our disk cache kept all finished work); after N failures or a latency budget, fail over to a secondary BAA-covered model or the self-hosted model; keep a circuit breaker so a sick provider is not hammered; expedited requests skip the wait and go to the secondary immediately |
| Provider outage / quota | error rate, timeouts, daily-quota message | same fallback chain; daily quota is a capacity alarm, not a retry case |
| Long notes beyond context | token count before call | section-wise chunking, merge codes, keep page offsets |
| OCR garbage | low OCR confidence, few dictionary words | flag for manual transcription, do not guess |
| Policy missing or version unknown | lookup fails | route to a reviewer, never apply a default policy |
| Prompt/model change regressing quality | nightly eval on a frozen gold set | block rollout; keep the previous version pinned |

## 7. Daily cost estimate

Measured on the paid tier ($0.30 / 1M input, $2.50 / 1M output tokens): **$0.00169 per note** for
coding (1,585 input + 484 output tokens), and $0.00155 per criteria check.

| Item | Volume/day | Cost/day |
|---|---|---|
| Diagnosis coding, all notes | 10,000 | $16.9 |
| Criterion judgment, assume 1 policy check per note (~$0.0016) | 10,000 | $15.5 |
| Procedure classifier (CPU) | 10,000 | ~$0 marginal |
| **Model API total** | | **~$32/day (~$1,000/month)** |

Batch pricing would roughly halve this. Infrastructure (queue, storage, workers, OCR, observability,
HIPAA-grade hosting) will exceed the model spend, so plan around a few hundred to a few thousand
dollars a month, mostly independent of note volume. Real notes are longer than our test notes, so
re-measure tokens per note on real data before committing to a budget. If a note needs several policy
checks, criterion judgment scales linearly with that number.
