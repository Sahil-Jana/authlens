"""Code CodiEsp dev notes with an LLM, post-process, and evaluate. The test split is not loaded.

    python scripts/run_llm_coding.py --provider gemini --lang en --limit 20

Responses are cached, so an interrupted run (e.g. daily quota) continues where it stopped.
Per-document results go to data/interim/m2b/; a complete run also writes its predictions to
reports/predictions/. Exit code 2 means the run stopped early.
"""

import argparse
import sys

from authlens.extraction.llm_coding import run_coding, summary_lines
from authlens.llm.client import PROVIDERS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=PROVIDERS, required=True)
    parser.add_argument("--lang", choices=("en", "es"), required=True)
    parser.add_argument("--limit", type=int, help="first N dev documents only")
    parser.add_argument("--sample", type=int, help="fixed random subset of dev (config seed)")
    args = parser.parse_args()
    run = run_coding(args.provider, args.lang, args.limit, sample=args.sample)
    print("\n".join(summary_lines(run)))
    return 2 if run["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
