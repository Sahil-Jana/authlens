"""M3b criterion-level eligibility judgment on TREC CT 2021 (dev only; 2022 is never loaded).

    python scripts/run_eligibility.py sample          # write data/processed/trec_ct/m3b_pairs.tsv
    python scripts/run_eligibility.py run --limit 10  # pilot (first 10 pairs of the sample)
    python scripts/run_eligibility.py run             # all 120 pairs (cached, resumable)
Exit code 2 means the run stopped early (quota).
"""

import argparse
import sys

from authlens.matching.eligibility import make_sample, run_eligibility
from authlens.matching.eligibility_stats import summary_lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    run = sub.add_parser("run")
    run.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.cmd == "sample":
        sample = make_sample()
        print(f"{len(sample)} pairs, {len({s['topic_id'] for s in sample})} topics")
        return 0
    result = run_eligibility(args.limit)
    print("\n".join(summary_lines(result["rows"])))
    if result["stopped"]:
        print("STOPPED:", result["stopped"])
    return 2 if result["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
