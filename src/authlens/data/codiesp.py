"""Parse the CodiEsp corpus into one JSONL file per official split, and load it back.

Annotation files per split: D (diagnoses, ICD-10-CM), P (procedures, ICD-10-PCS) and X
(both, with text spans). The X offsets are character offsets into the *Spanish* text.
Discontinuous mentions have several fragments ("start end;start end"): `start`/`end` cover
the whole mention and `fragments` holds the exact pieces.
"""

import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from authlens.config import get_settings

logger = logging.getLogger(__name__)

SPLITS = ("train", "dev", "test")
RELEASE_DIR = "final_dataset_v4_to_publish"
SPAN_TYPES = {"DIAGNOSTICO": "dx", "PROCEDIMIENTO": "px"}
CODE_PATTERNS = {
    "dx": re.compile(r"[A-Z]\d[0-9A-Z](\.[0-9A-Z]{1,4})?"),  # ICD-10-CM
    "px": re.compile(r"[0-9A-HJ-NP-Z]{7}"),  # ICD-10-PCS: 7 characters, no I or O
}


class TestSetAccessError(RuntimeError):
    """Raised when the locked test split is requested without allow_test=True."""

    __test__ = False  # the name starts with "Test"; tell pytest it is not a test class


def normalise_code(code: str) -> str:
    """Uppercase and remove whitespace. The dot is kept."""
    return "".join(code.split()).upper()


def is_valid_code(code: str, code_type: str) -> bool:
    return CODE_PATTERNS[code_type].fullmatch(code) is not None


def raw_root() -> Path:
    return get_settings().paths.data_raw / "codiesp" / RELEASE_DIR


def processed_root() -> Path:
    return get_settings().paths.data_processed / "codiesp"


def _read_text(path: Path) -> str:
    # Bytes + decode: no newline translation, so span offsets stay valid.
    return path.read_bytes().decode("utf-8")


def _read_tsv(path: Path, columns: int) -> list[list[str]]:
    rows = [line.split("\t") for line in _read_text(path).split("\n") if line.strip()]
    for number, row in enumerate(rows, start=1):
        if len(row) != columns:
            raise ValueError(f"{path.name}:{number}: expected {columns} columns, got {len(row)}")
    return rows


def parse_split(root: Path, split: str) -> tuple[list[dict], list[tuple[str, str, str, str]]]:
    """Return (records, nonconforming) for one split.

    Only documents with at least one gold annotation are kept. `nonconforming` lists
    (split, doc_id, type, code) for codes that fail the format check; they are kept in
    the records, never dropped.
    """
    folder = root / split
    codes: dict[str, dict[str, set[str]]] = {"dx": defaultdict(set), "px": defaultdict(set)}
    spans: dict[str, list[dict]] = defaultdict(list)

    for code_type, letter in (("dx", "D"), ("px", "P")):
        for doc_id, code in _read_tsv(folder / f"{split}{letter}.tsv", columns=2):
            codes[code_type][doc_id].add(normalise_code(code))

    for doc_id, label, code, reference, position in _read_tsv(folder / f"{split}X.tsv", columns=5):
        fragments = [[int(n) for n in part.split()] for part in position.split(";")]
        spans[doc_id].append(
            {
                "code": normalise_code(code),
                "type": SPAN_TYPES[label],
                "start": min(start for start, _ in fragments),
                "end": max(end for _, end in fragments),
                "text": reference,
                "lang": "es",
                "fragments": fragments,
            }
        )

    records = []
    nonconforming = []
    for doc_id in sorted(set(codes["dx"]) | set(codes["px"]) | set(spans)):
        record = {
            "doc_id": doc_id,
            "split": split,
            "text_en": _read_text(folder / "text_files_en" / f"{doc_id}.txt"),
            "text_es": _read_text(folder / "text_files" / f"{doc_id}.txt"),
            "dx_codes": sorted(codes["dx"].get(doc_id, ())),
            "px_codes": sorted(codes["px"].get(doc_id, ())),
            "spans": sorted(
                spans.get(doc_id, []),
                key=lambda s: (s["start"], s["end"], s["code"], s["type"]),
            ),
        }
        for code_type in ("dx", "px"):
            nonconforming.extend(
                (split, doc_id, code_type, code)
                for code in record[f"{code_type}_codes"]
                if not is_valid_code(code, code_type)
            )
        records.append(record)
    return records, nonconforming


def build_processed(root: Path | None = None, out_dir: Path | None = None) -> dict[str, int]:
    """Write {train,dev,test}.jsonl and the list of non-conforming codes. Return doc counts."""
    root = root or raw_root()
    out_dir = out_dir or processed_root()
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found. Run: python scripts/download_codiesp.py")
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    problems = []
    for split in SPLITS:
        records, nonconforming = parse_split(root, split)
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        counts[split] = len(records)
        problems.extend(nonconforming)
        for code_type in ("dx", "px"):
            bad = [code for _, _, kind, code in nonconforming if kind == code_type]
            if bad:
                logger.warning(
                    "%s: %d %s code assignments (%d unique) do not match the %s format, "
                    "e.g. %s. Kept as they are.",
                    split,
                    len(bad),
                    code_type,
                    len(set(bad)),
                    "ICD-10-CM" if code_type == "dx" else "ICD-10-PCS",
                    ", ".join(sorted(set(bad))[:5]),
                )

    listing = ["split\tdoc_id\ttype\tcode", *("\t".join(row) for row in problems)]
    (out_dir / "nonconforming_codes.tsv").write_text("\n".join(listing) + "\n", encoding="utf-8")
    return counts


def load_codiesp(split: str, allow_test: bool = False, processed_dir: Path | None = None) -> list:
    """Load one processed split. The test split is locked unless allow_test=True."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    if split == "test" and not allow_test:
        raise TestSetAccessError(
            "The CodiEsp test split is locked. Develop on dev; pass allow_test=True only for "
            "final evaluation or dataset-level checks."
        )
    path = (processed_dir or processed_root()) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/prepare_codiesp.py")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]
