"""Write reports/m1_codiesp_eda.md and its figures."""

from authlens.data.eda_codiesp import run

if __name__ == "__main__":
    print(f"Written: {run()}")
