# M3b: criterion-level eligibility judgment (TREC CT 2021, dev)

Model `gemini-3.5-flash-lite`, prompt `eligibility-v1`, temperature 0, one call per pair. 120 pairs (60 eligible, 60 excluded) over 71 topics, seed 42, sample in `data/processed/trec_ct/m3b_pairs.tsv`. Only trials whose inclusion/exclusion split succeeded; at most 25 criteria per trial (**10 pairs were truncated**, inclusion criteria first, so their exclusion criteria may be cut). D1-D3 and the baseline come from the same 120 outputs. Positive class = *excluded*. 2022 was not loaded.

## Results

| Decision | Accuracy [95% CI] | Balanced acc | Precision (excl) | Recall (excl) | F1 (excl) | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: always eligible | 0.500 [0.408, 0.592] | 0.500 | 0.000 | 0.000 | 0.000 | 0 | 0 | 60 | 60 |
| D1 model's own overall | 0.658 [0.575, 0.742] | 0.658 | 0.602 | 0.933 | 0.732 | 56 | 37 | 4 | 23 |
| D2 rule (insufficient passes) | 0.675 [0.592, 0.758] | 0.675 | 0.678 | 0.667 | 0.672 | 40 | 19 | 20 | 41 |
| D3 strict (insufficient inclusion fails) | 0.642 [0.558, 0.725] | 0.642 | 0.586 | 0.967 | 0.730 | 58 | 41 | 2 | 19 |

The CIs overlap heavily (n=120): D1, D2 and D3 are not separable on accuracy; they differ in *which* error they make. D1 said excluded on 34 pairs where the criterion verdicts contain nothing that fails (it counted missing information against the patient). D2 accuracy on the 10 truncated pairs: 8/10.

## Evidence and insufficient-evidence stats

| Measure | Value |
|---|---|
| Parse failures / retries | 0 / 0 |
| Criteria judged | 1333 (1 skipped by the model) |
| Non-null evidence quotes | 475 |
| Quotes found exactly in patient text | 460 (96.8%) |
| Quotes found exactly or fuzzily (token window ratio >= 0.85) | 468 (98.5%) |
| Criteria judged insufficient_evidence | 49.1% |
| Pairs with >= 1 insufficient criterion | 112 / 120 (93.3%) |
| Tokens per pair (in / out) | 810 / 704 |
| Latency per pair (mean / p95) | 2.6 s / 5.0 s |

Faithful quotes do not mean correct verdicts: a verbatim quote can still be the wrong support (see the FEV1 case below).

## Eight wrong predictions (D2 wrong on all)

| Topic / trial | Gold | D1 / D2 / D3 | Cause |
|---|---|---|---|
| 21 / NCT04393909 | eligible | excl/excl/excl | Missed structure: inclusion list is a menu of diagnoses (any one qualifies); the model marked each absent one not_met, so D2 excludes a patient with matching abdominal pain. |
| 28 / NCT04088942 | excluded | excl/elig/excl | Wrong evidence: quotes FEV1/FVC = 60% to rule out 'FEV1 < 50%'. Different measures; should be insufficient_evidence. Why gold says excluded is not visible in the text. |
| 67 / NCT04624568 | excluded | excl/elig/excl | Missed criterion: 'was offered conization' judged not_met for 'undergoing conization is excluded'; the offer arguably makes the patient a conization candidate. |
| 11 / NCT00537095 | eligible | excl/excl/excl | Overreach: 'XRT 19 sessions' has no date, yet the exclusion 'radiation within 4 weeks' was marked met. Should be insufficient_evidence. |
| 40 / NCT03859895 | excluded | excl/elig/excl | Insufficient evidence everywhere (trial-specific items such as consent/study enrolment); D2 treats that as passing. D1 and D3 catch it, for the wrong reason. |
| 23 / NCT04179461 | eligible | excl/excl/excl | Gold questionable: doubled oral steroids in the past week meets 'systemic steroids within 6 weeks', so the model's exclusion is textually correct. |
| 6 / NCT01307449 | eligible | excl/excl/excl | Age rule: trial wants ages 25-40 or 60-89; the patient is 55. Model is right; gold label looks questionable (relevance judged on condition, not on every criterion). |
| 47 / NCT01872884 | eligible | excl/excl/excl | Gold questionable: NIHSS 7 is below the trial's threshold (>= 10 right / >= 14 left). Model applied the numbers correctly. |

Pattern: three of eight look like questionable gold labels (the 2021 judgments rate relevance to the patient's condition, and 'eligible' trials often fail a hard criterion such as age or a score threshold), two are wrong or overreaching verdicts, one is the criteria-list structure being lost by the splitter, one a missed nuance, and one is trial-specific requirements that no patient text can satisfy.

## D2 vs D3: the prior-authorization trade-off

Each policy trades one error for the other. **D2** (insufficient evidence passes) approves
unless the record contradicts a criterion: it makes the fewest false denials of the three
(19 of 60 eligible cases), but it approves 20 of 60 cases that should have been
excluded, because missing documentation is read as "fine". In prior auth that is wrongly
*approving* a request the policy would reject.
**D3** (insufficient evidence on an inclusion criterion fails) catches almost all excluded cases
(recall 97%) but wrongly flags 41 of 60 eligible cases. In a real workflow those
should not be hard denials: a pair with an unresolved criterion would go to
"request more documentation" or human review. 93% of pairs have at least one such
criterion here, so a D3-style gate would send nearly everything to review; the useful
design is three-way (approve / deny / needs documentation),
denying only on explicit `not_met` / `met` evidence (D2's rule) and routing
the insufficient cases, rather than choosing between D2 and D3. Either way a
reviewer sees the quoted evidence next to each verdict.
