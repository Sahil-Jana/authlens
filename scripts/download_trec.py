"""Download TREC Clinical Trials 2021/2022: corpus, topics and qrels. Safe to rerun."""

import logging

from authlens.data.trec_ct import download

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download()
