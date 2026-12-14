"""Download MTSamples (Kaggle tboyle10/medicaltranscriptions) into data/raw/mtsamples/.

The dataset is public, so kagglehub needs no Kaggle account. Idempotent. If the download
fails, the manual steps are printed.
"""

import json
import shutil
import sys
import urllib.request
from pathlib import Path

from authlens.data.mtsamples import CSV_NAME, raw_root

DATASET = "tboyle10/medicaltranscriptions"
PAGE_URL = f"https://www.kaggle.com/datasets/{DATASET}"
API_URL = f"https://www.kaggle.com/api/v1/datasets/view/{DATASET}"


def print_license() -> None:
    request = urllib.request.Request(API_URL, headers={"User-Agent": "authlens"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            print(f"License (as shown on Kaggle): {json.load(response)['licenseName']}")
    except (OSError, KeyError, ValueError) as error:
        print(f"Could not read the license ({error}). See {PAGE_URL}")


def manual_steps(target: Path) -> str:
    return (
        "Download it by hand:\n"
        f"  1. Open {PAGE_URL} and sign in (free account).\n"
        "  2. Click Download and unzip the file.\n"
        f"  3. Put {CSV_NAME} at {target}"
    )


def main() -> int:
    target = raw_root() / CSV_NAME
    print_license()
    if target.exists():
        print(f"Already present: {target} (skipping download)")
        return 0
    try:
        import kagglehub

        source = Path(kagglehub.dataset_download(DATASET)) / CSV_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    except Exception as error:  # kagglehub raises several unrelated types
        print(f"ERROR: download failed: {error}\n{manual_steps(target)}")
        return 1
    print(f"Saved to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
