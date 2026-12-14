"""Write data/processed/trec_ct/: trials.parquet, topics and qrels."""

import logging

from authlens.data.trec_ct import prepare

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    statuses = prepare()
    print(f"{statuses.total()} trials; criteria split: {dict(statuses)}")
