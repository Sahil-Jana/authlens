# authlens demo app (Streamlit)

Research demo, not for clinical use. Do not paste real patient data.

- `streamlit_app.py`: entry file (two tabs: clinical coding, criteria check)
- `engine.py`: runs the authlens pipelines and renders results
- `precomputed/`: stored outputs for the 30 demo notes and 3 criteria examples
- `icd10.json.gz`: compact CMS ICD-10 FY2018 lookup
- `requirements.txt`: Streamlit plus `authlens` from GitHub

Local run (from the repo root, with `.streamlit/secrets.toml` (repo root) containing
`GEMINI_API_KEY = "..."` for live calls; the file is gitignored):

    streamlit run app/streamlit_app.py
