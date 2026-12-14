# authlens

## Goal
Prior-auth clinical document intelligence: ICD-10 coding on CodiEsp, and criteria matching on
TREC Clinical Trials 2021/2022.

## Layout
- `src/authlens/` package: `data/`, `extraction/`, `retrieval/`, `matching/`, `eval/`, `serving/`
- `scripts/` command-line entry points (download, prepare, EDA, leakage)
- `configs/default.yaml` settings; `.env` API keys
- `data/` raw, processed (gitignored); `cache/` LLM cache (gitignored)
- `reports/` EDA and figures; `DECISIONS.md` decision log; `tests/` pytest

## Rules
- All tuning (prompts, ablations, thresholds) on the dev split: CodiEsp dev, TREC 2021.
- Test/held-out data (CodiEsp test, TREC 2022) only behind `allow_test=True`-style flags.
- Cache all LLM calls.
- Never commit data or `.env`.
- No co-author lines in commits.
- Keep chat output short; put details in files.

## Tests
In PowerShell, from the repo root:

    .\.venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    ruff check .; ruff format --check .
    pytest

Tests that need data skip when it is absent.
