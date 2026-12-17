"""Cross-encoder reranker: scores (reviews, item metadata) pairs jointly."""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import item_text, query_text
from .encoder import autocast


class Reranker(torch.nn.Module):
    CONFIG = "reranker_config.json"

    def __init__(self, name_or_path, max_len=None, per_review_words=None, item_words=None):
        super().__init__()
        cfg = {}
        cfg_path = Path(name_or_path) / self.CONFIG
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
        self.max_len = max_len or cfg.get("max_len", 512)
        self.per_review_words = per_review_words or cfg.get("per_review_words", 50)
        self.item_words = item_words or cfg.get("item_words", 160)
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name_or_path, num_labels=1, ignore_mismatched_sizes=True)

    def query(self, reviews):
        return query_text(reviews, self.per_review_words)

    def doc(self, item):
        return item_text(item, self.item_words)

    def forward(self, queries, docs):
        dev = next(self.parameters()).device
        batch = self.tok(queries, docs, max_length=self.max_len, truncation="longest_first",
                         padding=True, return_tensors="pt").to(dev)
        return self.model(**batch).logits.squeeze(-1).float()

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / self.CONFIG).write_text(json.dumps(
            {"max_len": self.max_len, "per_review_words": self.per_review_words, "item_words": self.item_words}, indent=1))

    @torch.no_grad()
    def score_pairs(self, queries, docs, batch_size=256, progress=None):
        """queries/docs: aligned lists of strings -> numpy scores."""
        self.eval()
        order = np.argsort([-(len(q) + len(d)) for q, d in zip(queries, docs)], kind="stable")
        out = np.zeros(len(queries), dtype=np.float32)
        it = range(0, len(order), batch_size)
        if progress:
            from tqdm import tqdm
            it = tqdm(it, desc=progress, mininterval=30)
        for s in it:
            ids = order[s:s + batch_size]
            with autocast():
                out[ids] = self([queries[j] for j in ids], [docs[j] for j in ids]).cpu().numpy()
        return out
