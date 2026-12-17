"""Bi-encoder wrapper (shared weights for reviews and items) with mean/CLS pooling and E5-style prefixes."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_PREFIX = {"query": "query: ", "doc": "passage: "}  # E5 convention


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast():
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


class Encoder(torch.nn.Module):
    CONFIG = "encoder_config.json"

    def __init__(self, name_or_path, pooling=None, query_prefix=None, doc_prefix=None):
        super().__init__()
        cfg = {}
        cfg_path = Path(name_or_path) / self.CONFIG
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
        self.pooling = pooling or cfg.get("pooling", "mean")
        self.query_prefix = query_prefix if query_prefix is not None else cfg.get("query_prefix", DEFAULT_PREFIX["query"])
        self.doc_prefix = doc_prefix if doc_prefix is not None else cfg.get("doc_prefix", DEFAULT_PREFIX["doc"])
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path)

    @property
    def dim(self):
        return self.model.config.hidden_size

    def forward(self, input_ids, attention_mask, **kw):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            e = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(e.float(), dim=-1)

    def tokenize(self, texts, max_len):
        return self.tok(texts, max_length=max_len, truncation=True, padding=True, return_tensors="pt")

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / self.CONFIG).write_text(json.dumps(
            {"pooling": self.pooling, "query_prefix": self.query_prefix, "doc_prefix": self.doc_prefix}, indent=1))

    @torch.no_grad()
    def encode(self, texts, max_len, batch_size=128, kind="doc", progress=None):
        """Encode texts (prefix added here) -> float16 numpy [n, dim], L2-normalised."""
        prefix = self.query_prefix if kind == "query" else self.doc_prefix
        self.eval()
        dev = next(self.parameters()).device
        order = np.argsort([-len(t) for t in texts], kind="stable")  # length-sorted batches
        out = np.zeros((len(texts), self.dim), dtype=np.float16)
        it = range(0, len(texts), batch_size)
        if progress:
            from tqdm import tqdm
            it = tqdm(it, desc=progress, mininterval=30)
        for s in it:
            ids = order[s:s + batch_size]
            batch = self.tokenize([prefix + texts[j] for j in ids], max_len).to(dev)
            with autocast():
                e = self(**batch)
            out[ids] = e.cpu().numpy().astype(np.float16)
        return out


@torch.no_grad()
def dense_search(q_emb, d_emb, k, agg=None, chunk=1024):
    """q_emb: [n, dim] or [n, r, dim] (per-review, aggregated by `agg` in {'max','mean'}). Returns top-k (idx, scores)."""
    dev = device()
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    d = torch.from_numpy(d_emb).to(dev, dt)
    idx_all, sc_all = [], []
    for s in range(0, len(q_emb), chunk):
        q = torch.from_numpy(q_emb[s:s + chunk]).to(dev, dt)
        if q.dim() == 3:
            sc = torch.einsum("nrd,md->nrm", q, d).float()
            sc = sc.max(1).values if agg == "max" else sc.mean(1)
        else:
            sc = (q @ d.T).float()
        v, i = sc.topk(k, dim=1)
        idx_all.append(i.cpu().numpy())
        sc_all.append(v.cpu().numpy())
    return np.concatenate(idx_all), np.concatenate(sc_all)
