"""Print the cross-split leakage checks. The same section is embedded in the EDA report."""

import sys

from authlens.data.codiesp import SPLITS, load_codiesp
from authlens.data.leakage_codiesp import find_leakage, render_leakage

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    records = {split: load_codiesp(split, allow_test=True) for split in SPLITS}
    print(render_leakage(find_leakage(records)))
