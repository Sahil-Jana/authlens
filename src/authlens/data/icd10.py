"""CMS ICD-10-CM and ICD-10-PCS code lists (fiscal year 2018): parse, load, coverage.

The CMS "order files" are fixed width: order number (columns 1-5), code (7-13), a flag that is
1 for a valid (billable) code and 0 for a header (15), short title (17-76), long title (78-).
"""

from collections import Counter
from pathlib import Path

import pandas as pd

from authlens.config import get_settings

RELEASE = "FY2018"
SYSTEMS = {"cm": "dx", "pcs": "px"}


def raw_root() -> Path:
    return get_settings().paths.data_raw / "icd10"


def processed_root() -> Path:
    return get_settings().paths.data_processed / "icd10"


def add_dot(code: str) -> str:
    """ICD-10-CM display form: a dot after the third character."""
    return f"{code[:3]}.{code[3:]}" if len(code) > 3 else code


def parse_order_file(path: Path, system: str) -> pd.DataFrame:
    """Return columns code, description, billable. CM codes get their dot; PCS codes do not."""
    rows = []
    with path.open(encoding="utf-8-sig", errors="strict") as handle:
        for line in handle:
            if not line.strip():
                continue
            code = line[6:13].strip().upper()
            description = line[77:].strip()
            flag = line[14]
            if not code or not description or flag not in "01":
                raise ValueError(f"{path.name}: unexpected line {line.rstrip()!r}")
            rows.append((add_dot(code) if system == "cm" else code, description, flag == "1"))
    return pd.DataFrame(rows, columns=["code", "description", "billable"])


def load_icd10(system: str, processed_dir: Path | None = None) -> pd.DataFrame:
    if system not in SYSTEMS:
        raise ValueError(f"Unknown system {system!r}; expected one of {tuple(SYSTEMS)}")
    path = (processed_dir or processed_root()) / f"{system}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_icd10.py")
    return pd.read_parquet(path)


def coverage(gold: Counter, listed: set[str], prefix: int | None = None) -> dict:
    """How many gold codes are in `listed`, by unique code and by occurrence.

    `gold` counts (document, code) occurrences. With `prefix`, a gold code of at least that
    length counts as found if any listed code shares its first `prefix` characters.
    """
    if prefix:
        heads = {code[:prefix] for code in listed if len(code) >= prefix}
        missing = {c for c in gold if len(c) < prefix or c[:prefix] not in heads}
    else:
        missing = set(gold) - listed
    total = sum(gold.values())
    return {
        "unique": len(gold),
        "unique_found": len(gold) - len(missing),
        "occurrences": total,
        "occurrences_found": total - sum(gold[c] for c in missing),
        "missing": sorted(missing),
    }
