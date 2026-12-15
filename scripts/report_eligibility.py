"""Write reports/m3b_eligibility.md and reports/predictions/m3b_eligibility.jsonl from the saved
M3b run (data/interim/m3b/gemini.json). No LLM calls; TREC 2021 only."""

import json

from authlens.config import REPO_ROOT
from authlens.data.trec_ct import load_trec
from authlens.matching.eligibility import run_path
from authlens.matching.eligibility_stats import DECISIONS, decisions, stats

# (topic_id, nct_id): (what the gold label says, what went wrong). Checked by hand against the
# patient text and criteria; D2 is wrong on every one of these.
CAUSES = {
    ("21", "NCT04393909"): (
        "eligible",
        "Missed structure: inclusion list is a menu of diagnoses (any one qualifies); the model "
        "marked each absent one not_met, so D2 excludes a patient with matching abdominal pain.",
    ),
    ("28", "NCT04088942"): (
        "excluded",
        "Wrong evidence: quotes FEV1/FVC = 60% to rule out 'FEV1 < 50%'. Different measures; "
        "should be insufficient_evidence. Why gold says excluded is not visible in the text.",
    ),
    ("67", "NCT04624568"): (
        "excluded",
        "Missed criterion: 'was offered conization' judged not_met for 'undergoing conization "
        "is excluded'; the offer arguably makes the patient a conization candidate.",
    ),
    ("11", "NCT00537095"): (
        "eligible",
        "Overreach: 'XRT 19 sessions' has no date, yet the exclusion 'radiation within 4 weeks' "
        "was marked met. Should be insufficient_evidence.",
    ),
    ("40", "NCT03859895"): (
        "excluded",
        "Insufficient evidence everywhere (trial-specific items such as consent/study "
        "enrolment); D2 treats that as passing. D1 and D3 catch it, for the wrong reason.",
    ),
    ("23", "NCT04179461"): (
        "eligible",
        "Gold questionable: doubled oral steroids in the past week meets 'systemic steroids "
        "within 6 weeks', so the model's exclusion is textually correct.",
    ),
    ("6", "NCT01307449"): (
        "eligible",
        "Age rule: trial wants ages 25-40 or 60-89; the patient is 55. Model is right; gold "
        "label looks questionable (relevance judged on condition, not on every criterion).",
    ),
    ("47", "NCT01872884"): (
        "eligible",
        "Gold questionable: NIHSS 7 is below the trial's threshold (>= 10 right / >= 14 left). "
        "Model applied the numbers correctly.",
    ),
}

PROSE = """\
## D2 vs D3: the prior-authorization trade-off

Each policy trades one error for the other. **D2** (insufficient evidence passes) approves
unless the record contradicts a criterion: it makes the fewest false denials of the three
({d2_fp} of 60 eligible cases), but it approves {d2_fn} of 60 cases that should have been
excluded, because missing documentation is read as "fine". In prior auth that is wrongly
*approving* a request the policy would reject.
**D3** (insufficient evidence on an inclusion criterion fails) catches almost all excluded cases
(recall {d3_rec:.0%}) but wrongly flags {d3_fp} of 60 eligible cases. In a real workflow those
should not be hard denials: a pair with an unresolved criterion would go to
"request more documentation" or human review. {any_ins:.0%} of pairs have at least one such
criterion here, so a D3-style gate would send nearly everything to review; the useful
design is three-way (approve / deny / needs documentation),
denying only on explicit `not_met` / `met` evidence (D2's rule) and routing
the insufficient cases, rather than choosing between D2 and D3. Either way a
reviewer sees the quoted evidence next to each verdict.
"""


def table(s: dict) -> list[str]:
    names = {
        "D0_always_eligible": "Baseline: always eligible",
        "D1_model_overall": "D1 model's own overall",
        "D2_rule": "D2 rule (insufficient passes)",
        "D3_strict_rule": "D3 strict (insufficient inclusion fails)",
    }
    out = [
        "| Decision | Accuracy [95% CI] | Balanced acc | Precision (excl) | Recall (excl) | "
        "F1 (excl) | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in DECISIONS:
        m = s["metrics"][key]
        lo, hi = m["accuracy_ci"]
        out.append(
            f"| {names[key]} | {m['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{m['balanced_accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |"
        )
    return out


def main() -> None:
    run = json.loads(run_path().read_text(encoding="utf-8"))
    rows = run["rows"]
    patients = {t["topic_id"]: t["text"] for t in load_trec(2021)["topics"]}
    s = stats(rows, patients)
    ev, m = s["evidence"], s["metrics"]
    decided = [decisions(r) for r in rows]
    d1_only = sum(
        d["D1_model_overall"] == "excluded" and d["D2_rule"] == "eligible" for d in decided
    )
    capped = [d["D2_rule"] == r["gold"] for r, d in zip(rows, decided, strict=True)
              if r["truncated_criteria"]]  # fmt: skip
    pred_dir = REPO_ROOT / "reports" / "predictions"
    with (pred_dir / "m3b_eligibility.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for r, d in zip(rows, decided, strict=True):
            keep = {k: r[k] for k in ("topic_id", "nct_id", "gold", "truncated_criteria")}
            handle.write(json.dumps({**keep, **d, "judgment": r["judgment"]}) + "\n")

    lines = [
        "# M3b: criterion-level eligibility judgment (TREC CT 2021, dev)",
        "",
        f"Model `{run['model']}`, prompt `{run['prompt']}`, temperature 0, one call per pair. "
        "120 pairs (60 eligible, 60 excluded) over "
        f"{len({r['topic_id'] for r in rows})} topics, seed 42, "
        "sample in `data/processed/trec_ct/m3b_pairs.tsv`. Only trials whose inclusion/exclusion "
        f"split succeeded; at most 25 criteria per trial (**{s['pairs_truncated']} pairs were "
        "truncated**, inclusion criteria first, so their exclusion criteria may be cut). "
        "D1-D3 and the baseline come from the same 120 outputs. Positive class = *excluded*. "
        "2022 was not loaded.",
        "",
        "## Results",
        "",
        *table(s),
        "",
        f"The CIs overlap heavily (n=120): D1, D2 and D3 are not separable on accuracy; they "
        f"differ in *which* error they make. D1 said excluded on {d1_only} pairs where the "
        "criterion verdicts contain nothing that fails (it counted missing information against "
        f"the patient). D2 accuracy on the {len(capped)} truncated pairs: "
        f"{sum(capped)}/{len(capped)}.",
        "",
        "## Evidence and insufficient-evidence stats",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Parse failures / retries | {s['parse_failures']} / {s['parse_retries']} |",
        f"| Criteria judged | {s['criteria']} ({s['missing_criteria']} skipped by the model) |",
        f"| Non-null evidence quotes | {ev['quotes']} |",
        f"| Quotes found exactly in patient text | {ev['exact']} ({ev['exact_rate']:.1%}) |",
        f"| Quotes found exactly or fuzzily (token window ratio >= 0.85) | {ev['fuzzy']} "
        f"({ev['fuzzy_rate']:.1%}) |",
        f"| Criteria judged insufficient_evidence | {s['insufficient_rate']:.1%} |",
        f"| Pairs with >= 1 insufficient criterion | {s['pairs_with_insufficient']} / "
        f"{s['n'] - s['parse_failures']} ({s['pairs_with_insufficient_rate']:.1%}) |",
        f"| Tokens per pair (in / out) | {s['input_tokens_mean']:.0f} / "
        f"{s['output_tokens_mean']:.0f} |",
        f"| Latency per pair (mean / p95) | {s['latency_mean']:.1f} s / {s['latency_p95']:.1f} s |",
        "",
        "Faithful quotes do not mean correct verdicts: a verbatim quote can still be the wrong "
        "support (see the FEV1 case below).",
        "",
        "## Eight wrong predictions (D2 wrong on all)",
        "",
        "| Topic / trial | Gold | D1 / D2 / D3 | Cause |",
        "|---|---|---|---|",
    ]
    by_key = {(r["topic_id"], r["nct_id"]): d for r, d in zip(rows, decided, strict=True)}
    for key, (gold, cause) in CAUSES.items():
        d = by_key[key]
        short = "/".join(d[k][:4] for k in ("D1_model_overall", "D2_rule", "D3_strict_rule"))
        lines.append(f"| {key[0]} / {key[1]} | {gold} | {short} | {cause} |")
    lines += [
        "",
        "Pattern: three of eight look like questionable gold labels (the 2021 judgments rate "
        "relevance to the patient's condition, and 'eligible' trials often fail a hard criterion "
        "such as age or a score threshold), two are wrong or overreaching verdicts, one is "
        "the criteria-list structure being lost by the splitter, one a missed nuance, and one "
        "is trial-specific requirements that no patient text can satisfy.",
        "",
        PROSE.format(
            d2_fn=m["D2_rule"]["fn"],
            d2_fp=m["D2_rule"]["fp"],
            d3_rec=m["D3_strict_rule"]["recall"],
            d3_fp=m["D3_strict_rule"]["fp"],
            any_ins=s["pairs_with_insufficient_rate"],
        ),
    ]
    (REPO_ROOT / "reports" / "m3b_eligibility.md").write_text("\n".join(lines), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
