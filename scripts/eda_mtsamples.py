"""Write reports/m1_mtsamples_eda.md (run prepare_mtsamples.py first)."""

from authlens.data.eda_mtsamples import REPORT_PATH, build_report

if __name__ == "__main__":
    print(build_report())
    print(f"Written: {REPORT_PATH}")
