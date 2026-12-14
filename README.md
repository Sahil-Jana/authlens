# authlens

Clinical Document Intelligence for Prior Authorization.

## Overview

Two tasks:

1. **ICD-10 extraction and coding** on CodiEsp.
2. **Criteria matching** on TREC Clinical Trials 2021/2022.

## Datasets

| Dataset | Used for | License |
|---|---|---|
| CodiEsp | ICD-10 extraction and coding | to verify in M1 |
| TREC Clinical Trials 2021/2022 | Criteria matching | to verify in M1 |
| MTSamples | Clinical text samples | to verify in M1 |

## Results

See [RESULTS.md](RESULTS.md).

## Architecture

Coming in M6.

## Setup

Requires Python 3.11. In PowerShell, from the repo root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
python scripts/check_env.py
```

API keys go in `.env`, which is gitignored. Tests and CI run without any keys.

## Repo layout

```
src/authlens/     installable package
  config.py       YAML config + .env, typed settings
  data/           dataset loading and preparation
  extraction/     ICD-10 extraction and coding
  retrieval/      candidate retrieval
  matching/       criteria matching
  eval/           evaluation
  serving/        serving layer
configs/          YAML configuration
data/             raw, interim, processed (gitignored)
cache/            LLM response cache (gitignored)
scripts/          command-line utilities
notebooks/        exploration
reports/figures/  generated figures
tests/            pytest suite
```

Design decisions are logged in [DECISIONS.md](DECISIONS.md).
