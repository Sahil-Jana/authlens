"""Download and extract the official CodiEsp corpus (Zenodo record 3837305, v1.4).

Idempotent: does nothing if the corpus is already extracted. The archive is verified against
the MD5 that Zenodo publishes for the record.
"""

import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from authlens.config import get_settings

RECORD_ID = "3837305"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
ARCHIVE_NAME = "codiesp.zip"
ARCHIVE_MD5 = "0642277ab2e7234f7053316b57c5e28c"
MARKER_NAME = ".extracted"
HEADERS = {"User-Agent": "authlens"}

# Valid-code lists of the official evaluation script (not part of the Zenodo archive).
CODES_URL = (
    "https://raw.githubusercontent.com/TEMU-BSC/codiesp-evaluation-script/"
    "976fc1119845d0cd252f1f1103c799c280f32a1d/codiesp_codes/"
)
CODE_LISTS = {
    "codiesp-D_codes.tsv": "d6585341ee7c0e4e861da7e17955bd0b",
    "codiesp-P_codes.tsv": "f4fe069973a4b8f92ea3f9b1aa2272df",
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_url(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120)


def fetch_record() -> dict:
    with open_url(API_URL) as response:
        return json.load(response)


def print_record(record: dict) -> None:
    meta = record["metadata"]
    print(f"Record:  https://zenodo.org/records/{RECORD_ID}")
    print(f"Title:   {meta['title']}")
    print(f"Version: {meta['version']} ({meta['publication_date']})")
    print(f"License: {meta['license']['id']}")
    print("Files:")
    for item in record["files"]:
        print(f"  {item['key']}  {item['size']} bytes  {item['checksum']}")


def download(url: str, target: Path) -> None:
    partial = target.with_suffix(target.suffix + ".part")
    with open_url(url) as response, partial.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    partial.replace(target)


def download_code_lists() -> bool:
    folder = get_settings().paths.data_raw / "codiesp_codes"
    folder.mkdir(parents=True, exist_ok=True)
    for name, checksum in CODE_LISTS.items():
        target = folder / name
        if not (target.exists() and md5sum(target) == checksum):
            print(f"Downloading {name} ...")
            download(CODES_URL + name, target)
        if md5sum(target) != checksum:
            print(f"ERROR: checksum mismatch for {target}.")
            return False
    return True


def main() -> int:
    if not download_code_lists():
        return 1
    target_dir = get_settings().paths.data_raw / "codiesp"
    marker = target_dir / MARKER_NAME
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == ARCHIVE_MD5:
        print(f"Already present: {target_dir} (skipping download)")
        return 0

    record = fetch_record()
    print_record(record)
    remote = {item["key"]: item for item in record["files"]}[ARCHIVE_NAME]
    if remote["checksum"] != f"md5:{ARCHIVE_MD5}":
        print(f"ERROR: Zenodo checksum {remote['checksum']} differs from the pinned one.")
        return 1

    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / ARCHIVE_NAME
    if not (archive.exists() and md5sum(archive) == ARCHIVE_MD5):
        print(f"Downloading {ARCHIVE_NAME} ...")
        download(remote["links"]["self"], archive)
    actual = md5sum(archive)
    if actual != ARCHIVE_MD5:
        print(f"ERROR: checksum mismatch (got {actual}). Delete {archive} and retry.")
        return 1
    print(f"Checksum OK: md5:{actual}")

    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target_dir)  # zipfile strips absolute paths and ".." components
    marker.write_text(ARCHIVE_MD5 + "\n", encoding="utf-8")
    print(f"Extracted to {target_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
