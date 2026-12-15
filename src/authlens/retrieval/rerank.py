"""Cross-encoder reranking on CPU."""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANKERS = {
    "R1": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "R2": "ncbi/MedCPT-Cross-Encoder",
}
CRITERIA_CHARS = 1500
MAX_LENGTH = 512


def rerank_text(trial: dict) -> str:
    """title + conditions + summary + the start of the eligibility criteria."""
    parts = [
        trial["title"] or "",
        "Conditions: " + "; ".join(trial["conditions"] or []),
        trial["brief_summary"] or "",
        "Eligibility: " + " ".join((trial["raw_criteria_text"] or "").split())[:CRITERIA_CHARS],
    ]
    return " ".join(p for p in parts if p.strip())


class CrossEncoder:
    def __init__(self, name: str, batch_size: int = 16):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        self.batch_size = batch_size

    @torch.inference_mode()
    def score(self, query: str, docs: list[str]) -> list[float]:
        out = []
        for i in range(0, len(docs), self.batch_size):
            enc = self.tokenizer(
                [query] * len(docs[i : i + self.batch_size]),
                docs[i : i + self.batch_size],
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            logits = self.model(**enc).logits
            out.extend(logits.reshape(len(enc["input_ids"]), -1)[:, 0].tolist())
        return out
