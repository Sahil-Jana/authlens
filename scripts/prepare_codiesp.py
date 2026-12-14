"""Parse the downloaded CodiEsp corpus into data/processed/codiesp/{train,dev,test}.jsonl."""

import logging

from authlens.data.codiesp import build_processed, processed_root

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    counts = build_processed()
    for split, count in counts.items():
        print(f"{split}: {count} documents")
    print(f"Written to {processed_root()}")
