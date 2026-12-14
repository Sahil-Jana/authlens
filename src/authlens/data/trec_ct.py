"""TREC Clinical Trials 2021/2022: download, streaming parse, and loading.

Both years search the same corpus (a ClinicalTrials.gov snapshot of 2021-04-27). 2021 is the
development year; 2022 is held out and loads only with allow_test=True.

ir_datasets downloads and verifies the corpus and the 2021 qrels, and parses the topics. The
trial XML is parsed here because ir_datasets has no gender or age fields and returns an empty
`conditions`. It has no 2022 qrels either, so those come straight from NIST.
"""

import csv
import hashlib
import json
import logging
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from authlens.config import get_settings
from authlens.data.codiesp import TestSetAccessError

logger = logging.getLogger(__name__)

YEARS = (2021, 2022)
TEST_YEAR = 2022
LABELS = (0, 1, 2)  # not relevant, excluded, eligible
CORPUS_PARTS = 5
QRELS_2022_URL = "https://trec.nist.gov/data/trials/qrels2022.txt"
QRELS_2022_MD5 = "64946c7c3dfc2f36dcb0e098a434fc9a"
BATCH_SIZE = 5000

SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("title", pa.string()),
        ("brief_summary", pa.string()),
        ("conditions", pa.list_(pa.string())),
        ("gender", pa.string()),
        ("min_age", pa.float64()),
        ("max_age", pa.float64()),
        ("inclusion_criteria", pa.list_(pa.string())),
        ("exclusion_criteria", pa.list_(pa.string())),
        ("raw_criteria_text", pa.string()),
        ("split_status", pa.string()),
    ]
)

YEARS_PER_UNIT = {
    "year": 1.0,
    "month": 1 / 12,
    "week": 7 / 365.25,
    "day": 1 / 365.25,
    "hour": 1 / (24 * 365.25),
    "minute": 1 / (60 * 24 * 365.25),
}

# A list marker: "-", "*", "•", "1.", "2)", "(3)" or "a)".
BULLET = re.compile(r"^\s*(?:[-*•·‣◦]|\(?\d{1,2}[.)]|\(?[a-zA-Z]\))\s+")
# A section heading: optional marker, a few words, "inclusion"/"exclusion", then either
# "criteria" or a colon. Anything after the colon is the first criterion.
HEADING = re.compile(
    r"""^\s*(?:(?:[-*•]|\d{1,2}[.)]|[IVX]{1,4}\.|[A-Za-z][.)])\s*)?
        (?P<before>[^:.;]{0,60}?)
        \b(?P<kind>inclusion|exclusion)\b
        (?P<between>[^:.;]{0,20}?)
        (?:\bcriteri(?:a|on)\b(?P<after>[^:.;]{0,60}))?
        (?P<end>:|[.;]?\s*$)
        (?P<rest>.*)$""",
    re.IGNORECASE | re.VERBOSE,
)


# --- parsing ------------------------------------------------------------------------------


def parse_age(text: str | None) -> float | None:
    """'18 Years' -> 18.0, '6 Months' -> 0.5, 'N/A' or missing -> None."""
    match = re.fullmatch(r"\s*(\d+)\s*([A-Za-z]+?)s?\s*", text or "")
    if not match or match[2].lower() not in YEARS_PER_UNIT:
        return None
    return int(match[1]) * YEARS_PER_UNIT[match[2].lower()]


def _heading(line: str, after_blank: bool) -> tuple[str, str] | None:
    """(kind, text following the heading) if the line opens a criteria section."""
    match = HEADING.match(line)
    if not match:
        return None
    if match["end"] != ":":
        bare = line.strip().rstrip(".;").lower() == match["kind"].lower()
        # Without "criteria", a colon, or being the whole line, this is just a sentence.
        if match["after"] is None and not bare:
            return None
        # "Exclusion" alone or "Exclusion criteria." may be the end of a wrapped sentence.
        weak = bare or match["end"].startswith((".", ";"))
        if weak and not (after_blank and match["kind"][0].isupper()):
            return None
    words = f"{match['before']} {match['between']}".lower()
    if re.search(r"\b(?:inclusion|exclusion)\b|\bnot?\b|\bsee\b|\bmeet", words):
        return None  # "Inclusion and Exclusion Criteria:", "No exclusion criteria", ...
    # "Exclusion criteria are the same as inclusion ..." is prose, not a heading.
    if match["end"] != ":" and len((match["after"] or "").split()) > 5:
        return None
    # Not kind.lower(): IGNORECASE also matches "İnclusion", which lowercases to another string.
    kind = "exclusion" if match["kind"][0] in "eE" else "inclusion"
    return kind, match["rest"].strip()


def split_criteria(text: str) -> tuple[list[str], list[str], str]:
    """Split eligibility text into (inclusion, exclusion, status).

    A criterion is a bulleted item or a paragraph; wrapped lines are joined. Text before the
    first heading is not assigned to either list. status is "ok" when both lists are
    non-empty, else "empty", "no_heading", "inclusion_only" or "exclusion_only".
    """
    items: dict[str, list[str]] = {"inclusion": [], "exclusion": []}
    section, current = None, []

    def flush():
        criterion = " ".join(" ".join(current).split())
        if section and criterion:
            items[section].append(criterion)
        current.clear()

    after_blank = True
    for line in text.splitlines():
        heading = _heading(line, after_blank)
        after_blank = not line.strip()
        if heading:
            flush()
            section, rest = heading
            if rest:
                current.append(rest)
        elif not line.strip():
            flush()
        elif BULLET.match(line):
            flush()
            current.append(BULLET.sub("", line, count=1))
        else:
            current.append(line)
    flush()

    inclusion, exclusion = items["inclusion"], items["exclusion"]
    if not text.strip():
        status = "empty"
    elif inclusion and exclusion:
        status = "ok"
    elif inclusion:
        status = "inclusion_only"
    elif exclusion:
        status = "exclusion_only"
    else:
        status = "no_heading"
    return inclusion, exclusion, status


def _clean(element: ET.Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def parse_trial(xml: bytes) -> dict:
    root = ET.fromstring(xml)
    # Elements are tested with `is not None`: a leaf element is falsy.
    criteria_node = root.find("eligibility/criteria/textblock")
    criteria = (criteria_node.text or "") if criteria_node is not None else ""
    inclusion, exclusion, status = split_criteria(criteria)
    return {
        "nct_id": _clean(root.find("id_info/nct_id")),
        "title": _clean(root.find("official_title")) or _clean(root.find("brief_title")),
        "brief_summary": _clean(root.find("brief_summary")),
        "conditions": [_clean(node) for node in root.findall("condition")],
        "gender": _clean(root.find("eligibility/gender")) or None,
        "min_age": parse_age(root.findtext("eligibility/minimum_age")),
        "max_age": parse_age(root.findtext("eligibility/maximum_age")),
        "inclusion_criteria": inclusion,
        "exclusion_criteria": exclusion,
        "raw_criteria_text": criteria.strip("\n"),
        "split_status": status,
    }


def iter_trials(archives: Iterable[Path]) -> Iterator[dict]:
    """Yield trials one XML file at a time, without extracting the zips."""
    for archive in archives:
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if name.endswith(".xml"):
                    yield parse_trial(bundle.read(name))


def write_trials(trials: Iterable[dict], path: Path, batch_size: int = BATCH_SIZE) -> Counter:
    """Write trials to Parquet in batches. Returns the count of each split_status."""
    path.parent.mkdir(parents=True, exist_ok=True)
    statuses: Counter = Counter()
    seen: set[str] = set()
    batch: list[dict] = []
    partial = path.with_suffix(".parquet.part")
    with pq.ParquetWriter(partial, SCHEMA) as writer:
        for trial in trials:
            if trial["nct_id"] in seen:
                raise ValueError(f"Duplicate nct_id in the corpus: {trial['nct_id']}")
            seen.add(trial["nct_id"])
            statuses[trial["split_status"]] += 1
            batch.append(trial)
            if len(batch) == batch_size:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch.clear()
                logger.info("%d trials", len(seen))
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    partial.replace(path)
    return statuses


# --- download and prepare -----------------------------------------------------------------


def raw_root() -> Path:
    return get_settings().paths.data_raw / "trec_ct"


def processed_root() -> Path:
    return get_settings().paths.data_processed / "trec_ct"


def _ir_datasets():
    # ir_datasets reads its home directory at import time.
    os.environ.setdefault("IR_DATASETS_HOME", str(raw_root()))
    import ir_datasets

    return ir_datasets


def corpus_archives() -> list[Path]:
    """Paths of the corpus zips, downloading (md5-checked) any that are missing."""
    ir = _ir_datasets()
    downloads = ir.util.DownloadConfig.context("clinicaltrials", ir.util.home_path())
    return [Path(downloads[f"docs/2021/{n}"].path()) for n in range(1, CORPUS_PARTS + 1)]


def _qrels_2022_path() -> Path:
    path = raw_root() / "qrels2022.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # NIST rejects urllib's default User-Agent with a 403.
        request = urllib.request.Request(QRELS_2022_URL, headers={"User-Agent": "authlens"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        digest = hashlib.md5(data).hexdigest()
        if digest != QRELS_2022_MD5:
            raise ValueError(f"Unexpected md5 for {QRELS_2022_URL}: {digest}")
        path.write_bytes(data)
    return path


def _topics_and_qrels(year: int) -> tuple[list[dict], list[tuple[str, str, int]]]:
    dataset = _ir_datasets().load(f"clinicaltrials/2021/trec-ct-{year}")
    topics = [
        {"topic_id": q.query_id, "year": year, "text": q.text.strip()}
        for q in dataset.queries_iter()
    ]
    if year == 2021:
        qrels = [(q.query_id, q.doc_id, q.relevance) for q in dataset.qrels_iter()]
    else:
        lines = _qrels_2022_path().read_text(encoding="utf-8").splitlines()
        qrels = [(t, d, int(label)) for t, _, d, label in (x.split() for x in lines if x)]
    return topics, qrels


def download() -> None:
    corpus_archives()
    for year in YEARS:
        _topics_and_qrels(year)


def write_topics_and_qrels(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        topics, qrels = _topics_and_qrels(year)
        with (out / f"topics_{year}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in topics)
        with (out / f"qrels_{year}.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["topic_id", "nct_id", "label"])
            writer.writerows(qrels)
        logger.info("%d: %d topics, %d judgements", year, len(topics), len(qrels))


def prepare() -> Counter:
    out = processed_root()
    write_topics_and_qrels(out)
    return write_trials(iter_trials(corpus_archives()), out / "trials.parquet")


# --- loading ------------------------------------------------------------------------------


def load_trec(year: int, allow_test: bool = False, processed_dir: Path | None = None) -> dict:
    """Topics and qrels of one year. 2022 is held out unless allow_test=True."""
    if year not in YEARS:
        raise ValueError(f"Unknown year {year!r}; expected one of {YEARS}")
    if year == TEST_YEAR and not allow_test:
        raise TestSetAccessError(
            "TREC CT 2022 is the held-out test year. Develop on 2021; pass allow_test=True only "
            "for final evaluation or dataset-level checks."
        )
    folder = processed_dir or processed_root()
    topics_path, qrels_path = folder / f"topics_{year}.jsonl", folder / f"qrels_{year}.tsv"
    if not (topics_path.exists() and qrels_path.exists()):
        raise FileNotFoundError(f"{folder} is incomplete. Run: python scripts/prepare_trec.py")
    with topics_path.open(encoding="utf-8") as handle:
        topics = [json.loads(line) for line in handle]
    with qrels_path.open(encoding="utf-8", newline="") as handle:
        qrels = [
            {"topic_id": r["topic_id"], "nct_id": r["nct_id"], "label": int(r["label"])}
            for r in csv.DictReader(handle, delimiter="\t")
        ]
    return {"topics": topics, "qrels": qrels}


def missing_from_corpus(qrels: list[dict], corpus_ids: set[str]) -> list[tuple[str, str]]:
    """Judged (topic_id, nct_id) pairs whose trial is not in the corpus."""
    return [(q["topic_id"], q["nct_id"]) for q in qrels if q["nct_id"] not in corpus_ids]
