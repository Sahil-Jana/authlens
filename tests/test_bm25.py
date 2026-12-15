import pytest

pytest.importorskip("bm25s")
pytest.importorskip("Stemmer")

from authlens.retrieval.bm25 import Bm25Index, index_dir, index_text


def test_index_text_truncates():
    row = {
        "title": "T",
        "conditions": ["a", "b"],
        "brief_summary": "S" * 9000,
        "inclusion_criteria": ["x"],
    }
    text = index_text(row)
    assert text.startswith("T a ; b") and len(text) == 3000


@pytest.mark.skipif(not (index_dir() / "nct_ids.json").exists(), reason="BM25 index not built")
def test_search_returns_k_ranked():
    hits = Bm25Index().search("anaplastic astrocytoma temozolomide", k=5)
    assert len(hits) == 5 and hits[0][1] >= hits[-1][1]
