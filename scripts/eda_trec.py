"""Write reports/m1_trec_eda.md and its figures."""

from authlens.data.eda_trec import REPORT_PATH, build_report

if __name__ == "__main__":
    print(build_report())
    print(f"Written: {REPORT_PATH}")
