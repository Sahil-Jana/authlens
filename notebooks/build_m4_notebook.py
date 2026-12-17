"""Build the .ipynb from m4_qlora_eligibility.py (cells split on '# %%').

    python notebooks/build_m4_notebook.py [--smoke] [--out DIR]
Writes DIR/m4_qlora_eligibility.ipynb plus kernel-metadata.json (default DIR = notebooks/).
"""

import argparse
import json
from pathlib import Path

import nbformat

HERE = Path(__file__).parent
KERNEL_ID = "shiljana/m4-qlora-eligibility"
DATASET = "shiljana/authlens-m4-eligibility"


def build(smoke: bool, out: Path) -> Path:
    src = (HERE / "m4_qlora_eligibility.py").read_text(encoding="utf-8")
    if smoke:
        assert "SMOKE = False" in src
        src = src.replace("SMOKE = False", "SMOKE = True", 1)
    cells = []
    for chunk in src.split("# %%")[1:]:
        chunk = chunk.lstrip(" ")
        if chunk.startswith("[markdown]"):
            body = chunk.split("\n", 1)[1]
            text = "\n".join(
                line[2:] if line.startswith("# ") else line.lstrip("#")
                for line in body.splitlines()
            )
            cells.append(nbformat.v4.new_markdown_cell(text.strip()))
        else:
            cells.append(nbformat.v4.new_code_cell(chunk.strip("\n")))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "m4_qlora_eligibility.ipynb"
    nbformat.write(nb, path)
    (out / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": KERNEL_ID,
                "title": "m4-qlora-eligibility",
                "code_file": path.name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_internet": "true",
                "dataset_sources": [DATASET],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    print(build(args.smoke, args.out))
