"""BM25 over the full TREC CT corpus with bm25s (sparse, memory-efficient).

The index is built once and saved to data/interim/bm25_trec_ct/ with the nct_id list.
Index text per trial: title + conditions + brief summary + inclusion criteria, capped at
MAX_CHARS so very long trials do not dominate memory.
"""

import json
import logging
import time
from pathlib import Path

import bm25s
import pyarrow.parquet as pq
import Stemmer

from authlens.config import get_settings

logger = logging.getLogger(__name__)

MAX_CHARS = 3000
INDEX_COLUMNS = ["nct_id", "title", "conditions", "brief_summary", "inclusion_criteria"]
_stemmer = Stemmer.Stemmer("english")


def index_dir() -> Path:
    return get_settings().paths.data_interim / "bm25_trec_ct"


def trials_path() -> Path:
    return get_settings().paths.data_processed / "trec_ct" / "trials.parquet"


def index_text(row: dict) -> str:
    parts = [
        row["title"] or "",
        " ; ".join(row["conditions"] or []),
        row["brief_summary"] or "",
        " ".join(row["inclusion_criteria"] or []),
    ]
    return " ".join(p for p in parts if p)[:MAX_CHARS]


def _tokenize(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer, show_progress=False)


def build_index(out: Path | None = None) -> dict:
    """Build and save the index; returns build stats."""
    out = out or index_dir()
    start = time.perf_counter()
    ids, texts = [], []
    for batch in pq.ParquetFile(trials_path()).iter_batches(
        batch_size=20000, columns=INDEX_COLUMNS
    ):
        for row in batch.to_pylist():
            ids.append(row["nct_id"])
            texts.append(index_text(row))
    logger.info("read %d trials in %.0fs", len(ids), time.perf_counter() - start)
    tokens = _tokenize(texts)
    del texts
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=False)
    out.mkdir(parents=True, exist_ok=True)
    retriever.save(out)
    (out / "nct_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    seconds = time.perf_counter() - start
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    stats = {"n_trials": len(ids), "build_seconds": seconds, "size_mb": size / 1e6}
    (out / "build_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return stats


class Bm25Index:
    def __init__(self, path: Path | None = None):
        path = path or index_dir()
        if not (path / "nct_ids.json").exists():
            raise FileNotFoundError(f"No BM25 index at {path}. Run scripts/run_retrieval.py.")
        self.retriever = bm25s.BM25.load(path, mmap=True)
        self.ids = json.loads((path / "nct_ids.json").read_text(encoding="utf-8"))

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        tokens = bm25s.tokenize([query], stopwords="en", stemmer=_stemmer, show_progress=False)
        docs, scores = self.retriever.retrieve(tokens, k=k, show_progress=False)
        return [(self.ids[d], float(s)) for d, s in zip(docs[0], scores[0], strict=True)]
