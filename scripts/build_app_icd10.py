"""Bundle a compact ICD-10 lookup for the demo Space: app/icd10.json.gz.

CMS FY2018 ICD-10-CM / PCS long titles (public domain) plus the official CodiEsp code lists
(needed for the 7th-character alignment). Codes only in the CodiEsp list get its English title.
"""

import gzip
import json

from authlens.config import REPO_ROOT
from authlens.data.icd10 import load_icd10
from authlens.extraction.postprocess import KINDS, official_list_path


def main() -> None:
    bundle: dict = {"release": "CMS ICD-10 FY2018 (CM + PCS), public domain", "cms": {}}
    bundle["official"], bundle["extra"] = {}, {}
    for kind, system in zip(KINDS, ("cm", "pcs"), strict=True):
        table = load_icd10(system)
        bundle["cms"][kind] = dict(zip(table.code, table.description, strict=True))
        official, extra = [], {}
        for line in official_list_path(kind).read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if not parts[0].strip():
                continue
            code = parts[0].strip().upper()
            official.append(code)
            if code not in bundle["cms"][kind] and len(parts) > 2:
                extra[code] = parts[2].strip()
        bundle["official"][kind] = sorted(official)
        bundle["extra"][kind] = extra
    out = REPO_ROOT / "app" / "icd10.json.gz"
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(bundle, handle, ensure_ascii=False, separators=(",", ":"))
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", {k: len(v) for k, v in bundle["cms"].items()})


if __name__ == "__main__":
    main()
