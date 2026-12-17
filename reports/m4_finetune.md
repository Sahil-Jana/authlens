# M4: QLoRA fine-tune vs prompted Gemini (eligible vs excluded)

**Result: the fine-tune did not learn the task.** On the full 2022 test set it reaches 0.567 accuracy,
which is the "always eligible" rate (0.565). Prompted Gemini with the D2 rule is 15 points better on the
same 200 pairs (paired p < 0.001). This is a negative result, reported as measured.

## Setup

- **Model:** Qwen3-1.7B (Apache-2.0), 4-bit NF4 QLoRA (r=16, alpha=32, all 7 projections, 17.4M trainable
  incl. the 2-way `score` head), `AutoModelForSequenceClassification`, 1 epoch, lr 2e-4 cosine, effective batch 16, seed 42, max 768 tokens (median 414, p95 606; 0% truncated).
- **Data:** train/val = TREC CT 2021 qrels labels 2 (eligible) / 1 (excluded), 6,000 balanced pairs sampled
  (seed 42), 436 held out as validation by topic (8 topics; 32% excluded). Test = all 6,975 eligible/excluded
  pairs of 2022 (43.5% excluded); the 200-pair subset is balanced (100/100, seed 42, 44 topics).
- **Base reference:** a classification head on a base model is random, so the base model was **prompted** instead
  (next-token logits "eligible" vs "excluded", thinking off), not given a head.
- **Gemini:** `gemini-3.5-flash-lite`, ELIGIBILITY_V1 criterion-level prompt, rule D2 (the M3b default), same 200 pairs; 3 pairs with failed criteria split were given the raw criteria text as one inclusion criterion.
- **Hardware:** Kaggle Tesla T4, torch 2.11, transformers 5.27.1. Notebook: `notebooks/m4_qlora_eligibility.py` (kernel `shiljana/m4-qlora-eligibility`, v3). No errors in the log. 2022 was never used to choose anything: one run, no retuning.

## Did it learn? (validation, 2021 held-out topics, n=436)

| Step | Val loss | Val accuracy | Balanced acc. | F1 (excl) |
|-----:|---------:|-------------:|--------------:|----------:|
| 100 | 0.827 | 0.456 | 0.567 | 0.511 |
| 200 | 0.782 | 0.404 | 0.539 | 0.500 |
| 300 | 0.712 | 0.564 | 0.615 | 0.530 |
| 348 (end) | 0.684 | 0.580 | 0.614 | 0.522 |

Loss fell and accuracy rose, but the end state is weak: a constant predictor at the validation prior has loss
0.629 and accuracy 0.680, so the model is **worse than a constant** on validation. (Logged training loss, 5.2 to 2.4, is far above ln 2 = 0.69; we did not investigate whether this is a logging scale issue or a calibration problem of the fresh head.)

## Main table: same 200 pairs from TREC CT 2022 (100 eligible / 100 excluded)

95% CIs: bootstrap over pairs, 10,000 resamples, seed 42.

| System | Accuracy [95% CI] | Balanced acc. | F1 (excluded) | Predicts "excluded" |
|---|---|---|---|---|
| Base Qwen3-1.7B, prompted (no fine-tuning) | 0.490 [0.420, 0.560] | 0.490 | 0.019 | 2% |
| Qwen3-1.7B + QLoRA (fine-tuned) | 0.510 [0.440, 0.580] | 0.510 | 0.533 | 55% |
| Gemini flash-lite, D2 rule | **0.660 [0.595, 0.725]** | 0.660 | 0.673 | 54% |

Paired bootstrap (accuracy, same pairs): fine-tuned minus Gemini = **-0.150 [-0.235, -0.065], p < 0.001**;
fine-tuned minus base = +0.020 [-0.085, +0.125], p = 0.75 (not distinguishable). The base prompt is degenerate (answers "eligible" 98% of the time); the fine-tune moved the predictions to a balanced split but not toward the right pairs (AUC 0.52 on the subset).

## Fine-tuned model on the full 2022 test (6,975 pairs)

| Metric | Value | 95% CI (pairs) | 95% CI (topics, 50) |
|---|---|---|---|
| Accuracy | 0.567 | [0.555, 0.579] | [0.525, 0.612] |
| Balanced accuracy | 0.576 | [0.565, 0.588] | [0.543, 0.612] |
| F1 (excluded) | 0.565 | [0.552, 0.579] | [0.484, 0.640] |

"Always eligible" scores 0.565 accuracy on this set, so accuracy alone shows no gain; ranking quality is
weak (AUC 0.611 for P(excluded)). Pair-level CIs are too narrow because pairs of one topic are correlated; the topic-level CI is the honest one.

## Cost and latency

| | Gemini flash-lite (API, D2) | Qwen3-1.7B QLoRA (self-hosted T4) |
|---|---|---|
| Latency per pair | 2.0 s mean (original API call) | 168 ms mean, 157 ms median, 207 ms p95 (batch 1) |
| Throughput | rate-limited (free tier 12 req/min) | 9.8 pairs/s batched (6,975 pairs in 11.9 min) |
| Cost per 1,000 pairs | **$2.18** (786 in + 778 out tokens/pair at $0.30 / $2.50 per 1M) | **$0.010** batched, $0.016 batch 1 |
| One-off | none | training 51.9 min on a T4 (about $0.30 at the assumed price; free on Kaggle) |

Assumptions: Gemini price from `reports/m5_serving.md` (standard tier, no batch discount; our output
tokens include thinking). T4 price assumed **$0.35/hour** on demand and 100% utilisation; real cost
is higher at low utilisation, and operating a GPU is not free. Model-size and GPU choices were not explored.

## What the fine-tuned model gives up and gains

It gives up what made the Gemini pipeline usable for prior authorization: there is no criterion-level
verdict and no verbatim evidence quote, so a denial cannot be audited, and here it also gives up
accuracy, since it did not learn the task. What it gains is operational: about 12x lower latency, about 200x lower
marginal cost per pair, and the ability to run on-prem so patient text never leaves the hospital, which the free API tier cannot offer. Those gains only matter once accuracy is competitive, and at 0.57 it is not.

## Why it may have failed (hypotheses, not tested)

Eligibility needs per-criterion reasoning over a short patient note, which a 1.7B classifier trained
for one epoch on about 5,500 noisy pooled-judgment labels may not pick up from a single pooled label; the 768-token
input cut long criteria lists. Next ideas: more data (use all 2021 pairs, about 11k), 2-3 epochs, distil
Gemini's criterion verdicts as extra supervision, or a larger model. None were tried.

Files: `reports/m4/` (metrics.json, training_log.json, predictions, stats.json), `scripts/report_m4.py`.
