"""CodiEsp tests.

Parser and loader tests use a tiny synthetic corpus and always run. Tests on the real
processed files skip when data/processed/codiesp is absent (as in CI).
"""

import pytest

from authlens.data.codiesp import (
    SPLITS,
    TestSetAccessError,
    build_processed,
    is_valid_code,
    load_codiesp,
    normalise_code,
    processed_root,
)

# Official split sizes, as stated in the release README and found in the files.
EXPECTED_DOCS = {"train": 500, "dev": 250, "test": 250}

has_data = all((processed_root() / f"{split}.jsonl").exists() for split in SPLITS)
needs_data = pytest.mark.skipif(not has_data, reason="data/processed/codiesp is absent")


@pytest.fixture
def toy_processed(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    for split in SPLITS:
        folder = raw / split
        for sub in ("text_files", "text_files_en"):
            (folder / sub).mkdir(parents=True)
        doc = f"{split}-doc-1"
        (folder / "text_files" / f"{doc}.txt").write_bytes("Dolor de tórax agudo".encode())
        (folder / "text_files_en" / f"{doc}.txt").write_bytes(b"Acute chest pain")
        # A file without any gold label must be ignored.
        (folder / "text_files" / "unlabelled.txt").write_bytes(b"x")
        (folder / f"{split}D.tsv").write_bytes(f"{doc}\t r07.9 \n{doc}\tR07.9\n".encode())
        (folder / f"{split}P.tsv").write_bytes(f"{doc}\tbw03\n".encode())
        row = f"{doc}\tDIAGNOSTICO\tr07.9\tDolor agudo\t0 5;15 20\n"
        (folder / f"{split}X.tsv").write_bytes(row.encode())
    build_processed(raw, out)
    return out


def test_parser_builds_expected_record(toy_processed):
    (record,) = load_codiesp("dev", processed_dir=toy_processed)
    assert record["dx_codes"] == ["R07.9"]
    assert record["px_codes"] == ["BW03"]
    (span,) = record["spans"]
    assert (span["start"], span["end"], span["lang"], span["type"]) == (0, 20, "es", "dx")
    pieces = [record["text_es"][a:b] for a, b in span["fragments"]]
    assert " ".join(pieces) == span["text"]


def test_nonconforming_codes_are_listed_not_dropped(toy_processed):
    listing = (toy_processed / "nonconforming_codes.tsv").read_text(encoding="utf-8")
    assert "BW03" in listing


@pytest.mark.parametrize(
    ("code", "code_type", "valid"),
    [
        ("N44.8", "dx", True),
        ("S22.49XA", "dx", True),
        ("R69", "dx", True),
        ("N448", "dx", False),
        ("BW03ZZZ", "px", True),
        ("BW03", "px", False),
        ("BW03ZZI", "px", False),
    ],
)
def test_code_formats(code, code_type, valid):
    assert is_valid_code(code, code_type) is valid


def test_normalise_code_keeps_dot():
    assert normalise_code(" s22.49xa\r\n") == "S22.49XA"


def test_loader_blocks_test_split_without_flag(toy_processed):
    with pytest.raises(TestSetAccessError):
        load_codiesp("test", processed_dir=toy_processed)
    assert load_codiesp("test", allow_test=True, processed_dir=toy_processed)


def test_loader_rejects_unknown_split():
    with pytest.raises(ValueError):
        load_codiesp("validation")


@needs_data
def test_processed_files_exist():
    for split in SPLITS:
        assert (processed_root() / f"{split}.jsonl").stat().st_size > 0


@needs_data
def test_doc_counts_and_no_id_overlap():
    ids = {s: [r["doc_id"] for r in load_codiesp(s, allow_test=True)] for s in SPLITS}
    assert {split: len(found) for split, found in ids.items()} == EXPECTED_DOCS
    everything = [doc_id for found in ids.values() for doc_id in found]
    assert len(everything) == len(set(everything))


@needs_data
def test_codes_are_normalised():
    for split in SPLITS:
        for record in load_codiesp(split, allow_test=True):
            for key in ("dx_codes", "px_codes"):
                codes = record[key]
                assert codes == sorted(set(codes))
                assert all(code == normalise_code(code) for code in codes)
            assert all(is_valid_code(code, "dx") for code in record["dx_codes"])
