"""Aggregate statistics over M3b rows: decisions D0-D3, evidence faithfulness, usage."""

import numpy as np

from authlens.eval.eligibility_metrics import evaluate_decisions, evidence_stats
from authlens.matching.eligibility import decide

DECISIONS = ("D0_always_eligible", "D1_model_overall", "D2_rule", "D3_strict_rule")


def decisions(row: dict) -> dict[str, str]:
    """All decisions of one pair, from the single stored output. An unparsable pair counts as
    'eligible' in D1-D3 (nothing was found that excludes it)."""
    out = {"D0_always_eligible": "eligible"}
    judgment = row["judgment"]
    if judgment is None:
        return {**out, "D1_model_overall": "eligible", "D2_rule": "eligible",
                "D3_strict_rule": "eligible"}  # fmt: skip
    n_inc, n_total = row["n_inclusion"], row["n_inclusion"] + row["n_exclusion"]
    c = judgment["criteria"]
    return {
        **out,
        "D1_model_overall": judgment["overall"],
        "D2_rule": decide(c, n_inc, n_total, strict=False),
        "D3_strict_rule": decide(c, n_inc, n_total, strict=True),
    }


def evidence_items(rows: list[dict], patients: dict[str, str]) -> list[tuple[str | None, str]]:
    return [
        (c["evidence"], patients[r["topic_id"]])
        for r in rows
        if r["judgment"]
        for c in r["judgment"]["criteria"]
    ]


def stats(rows: list[dict], patients: dict[str, str], seed: int = 42) -> dict:
    gold = [r["gold"] for r in rows]
    decided = [decisions(r) for r in rows]
    metrics = {d: evaluate_decisions(gold, [x[d] for x in decided], seed) for d in DECISIONS}
    parsed = [r for r in rows if r["judgment"]]
    crit = [c for r in parsed for c in r["judgment"]["criteria"]]
    insufficient = sum(c["verdict"] == "insufficient_evidence" for c in crit)
    any_insufficient = sum(
        any(c["verdict"] == "insufficient_evidence" for c in r["judgment"]["criteria"])
        or r["judgment"]["missing"] > 0
        for r in parsed
    )
    return {
        "n": len(rows),
        "metrics": metrics,
        "parse_failures": len(rows) - len(parsed),
        "parse_retries": sum(r["parse_retries"] for r in rows),
        "truncated_output": sum(r["truncated"] for r in rows),
        "pairs_truncated": sum(r["truncated_criteria"] for r in rows),
        "missing_criteria": sum(r["judgment"]["missing"] for r in parsed),
        "criteria": len(crit),
        "insufficient_rate": insufficient / len(crit) if crit else 0.0,
        "pairs_with_insufficient": any_insufficient,
        "pairs_with_insufficient_rate": any_insufficient / len(parsed) if parsed else 0.0,
        "evidence": evidence_stats(evidence_items(rows, patients)),
        "input_tokens_mean": float(np.mean([r["input_tokens"] for r in rows])),
        "output_tokens_mean": float(np.mean([r["output_tokens"] for r in rows])),
        "latency_mean": float(np.mean([r["latency"] for r in rows])),
        "latency_p95": float(np.percentile([r["latency"] for r in rows], 95)),
    }


def summary_lines(rows: list[dict], patients: dict[str, str] | None = None) -> list[str]:
    if patients is None:
        from authlens.data.trec_ct import load_trec

        patients = {t["topic_id"]: t["text"] for t in load_trec(2021)["topics"]}
    s = stats(rows, patients)
    ev = s["evidence"]
    lines = [
        f"pairs={s['n']} parse_failures={s['parse_failures']} retries={s['parse_retries']} "
        f"output_truncated={s['truncated_output']} pairs_criteria_capped={s['pairs_truncated']} "
        f"missing_criteria={s['missing_criteria']}",
        f"evidence quotes={ev['quotes']} exact={ev['exact_rate']:.1%} fuzzy={ev['fuzzy_rate']:.1%}",
        f"insufficient: {s['insufficient_rate']:.1%} of criteria; "
        f"{s['pairs_with_insufficient_rate']:.1%} of pairs",
        f"tokens/pair in={s['input_tokens_mean']:.0f} out={s['output_tokens_mean']:.0f}; "
        f"latency mean={s['latency_mean']:.1f}s p95={s['latency_p95']:.1f}s",
    ]
    for name, m in s["metrics"].items():
        lines.append(
            f"{name}: acc={m['accuracy']:.3f} bal={m['balanced_accuracy']:.3f} "
            f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"
        )
    return lines
