# authlens

Clinical Document Intelligence for Prior Authorization.

## Overview

Two tasks:

1. **ICD-10 extraction and coding** on CodiEsp.
2. **Criteria matching** on TREC Clinical Trials 2021/2022.

## Datasets

| Dataset | Used for | License |
|---|---|---|
| CodiEsp | ICD-10 extraction and coding | CC-BY 4.0 |
| TREC Clinical Trials 2021/2022 | Criteria matching | to verify in M1 |
| MTSamples | Public demo inputs only | CC0: Public Domain (as listed on Kaggle) |

### CodiEsp

- **Record:** [zenodo.org/records/3837305](https://zenodo.org/records/3837305), "CodiEsp corpus: gold
  standard Spanish clinical cases coded in ICD10 (CIE10) - eHealth CLEF2020"
- **Version:** 1.4 (2020-05-21), DOI
  [10.5281/zenodo.3837305](https://doi.org/10.5281/zenodo.3837305)
- **License:** CC-BY 4.0
- **Files:** `codiesp.zip` (11,239,591 bytes, md5 `0642277ab2e7234f7053316b57c5e28c`)
- **Authors:** A. Miranda-Escalada, A. Gonzalez-Agirre, M. Krallinger. Cite: *Overview of automatic
  clinical coding: annotations, guidelines, and solutions for non-English clinical cases at CodiEsp
  track of CLEF eHealth 2020*, CLEF Working Notes, 2020.
- **Download:** `python scripts/download_codiesp.py` (saved to `data/raw/codiesp/`, not committed).
- **Prepare:** `python scripts/prepare_codiesp.py` writes `data/processed/codiesp/{train,dev,test}.jsonl`;
  then `python scripts/eda_codiesp.py` writes the report. `load_codiesp("test")` is locked unless
  `allow_test=True`.
- **Reports:** [exploratory data analysis](reports/m1_codiesp_eda.md) (quotes short snippets of the
  corpus).

### ICD-10 code lists

- **Source:** CMS [ICD-10 files](https://www.cms.gov/medicare/coding-billing/icd-10-codes):
  `2018-ICD-10-Code-Descriptions.zip` (ICD-10-CM) and `2018-ICD-10-PCS-Order-File.zip`
  (ICD-10-PCS), free to download.
- **Release:** **FY2018** (discharges 2017-10-01 to 2018-09-30), because CodiEsp's valid-code lists
  use the 2018 version of CIE-10.
- **Run:** `python scripts/download_icd10.py` writes `data/processed/icd10/{cm,pcs}.parquet`.
- **Report:** [coverage of CodiEsp gold codes](reports/m2a_icd10_coverage.md).

### TREC Clinical Trials 2021/2022

- **Source:** [trec-cds.org](http://www.trec-cds.org/) (corpus, topics) and NIST (qrels), mostly
  through [ir_datasets](https://ir-datasets.com/clinicaltrials.html). Download: 1.8 GB.
- **Run:** `python scripts/download_trec.py`, `python scripts/prepare_trec.py`, then
  `python scripts/eda_trec.py`. `load_trec(2022)` is locked unless `allow_test=True`.
- **Report:** [exploratory data analysis](reports/m1_trec_eda.md).

### MTSamples

- **Source:** Kaggle
  [tboyle10/medicaltranscriptions](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions),
  scraped from [mtsamples.com](https://www.mtsamples.com).
- **License:** Kaggle shows "CC0: Public Domain", set by the uploader. mtsamples.com itself says
  sample reports may be printed, shared or linked for educational purposes, with credit to the
  site, and that names and dates were changed or removed.
- **Use:** inputs for the public demo only, never for training or evaluation.
  [app/demo_notes.jsonl](app/demo_notes.jsonl) holds 30 of the sample reports.
- **Run:** `python scripts/download_mtsamples.py`, `python scripts/prepare_mtsamples.py`, then
  `python scripts/eda_mtsamples.py`.
- **Report:** [exploratory data analysis](reports/m1_mtsamples_eda.md).

## Results

See [RESULTS.md](RESULTS.md).

ICD-10 coding baselines: `python scripts/run_baselines.py`
([report](reports/m2a_baselines.md),
[check against the official CodiEsp scripts](reports/m2a_official_check.md)).

## Architecture

Coming in M6.

## Setup

Requires Python 3.11 or newer (CI runs 3.11). In PowerShell, from the repo root:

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

## Live demo

Research demo (Streamlit Community Cloud): **URL to be added after deploy** (not for clinical use; do not paste real patient data).
Code is in [app/](app/) (`streamlit run app/streamlit_app.py`); outputs for the demo notes are precomputed. Latency and cost: [reports/m5_serving.md](reports/m5_serving.md).

### Screenshots

_Screenshots to be added: Clinical coding tab, Criteria check tab._
