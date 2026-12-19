"""Shared utilities: seeding, data loading, text building, dev split, evaluation, run I/O, submission."""
import csv
import html
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 42
DATA_DIR = Path(os.environ.get("DATA_DIR", "project_release"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs"))
RUN_DIR = OUT_DIR / "runs"
KS = (1, 5, 10, 20, 50, 100, 200)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


def save_checkpoint(model, args, epoch, t0):
    """Save after every epoch so a stopped instance keeps the last finished epoch."""
    model.save(args.out)
    with open(Path(args.out) / "train_args.json", "w") as f:
        json.dump({**vars(args), "completed_epochs": epoch + 1}, f, indent=1)
    log(f"saved checkpoint after epoch {epoch} to {args.out} ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------- data

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_train_dev(train, dev_frac=0.1, seed=SEED):
    """Stratified (by category_path) hold-out split of the labelled instances."""
    by_cat = defaultdict(list)
    for inst in train:
        by_cat[inst["category_path"]].append(inst)
    rng = random.Random(seed)
    tr, dev = [], []
    for cat in sorted(by_cat):
        group = sorted(by_cat[cat], key=lambda x: x["query_id"])
        rng.shuffle(group)
        n_dev = max(1, round(len(group) * dev_frac))
        dev.extend(group[:n_dev])
        tr.extend(group[n_dev:])
    tr.sort(key=lambda x: x["query_id"])
    dev.sort(key=lambda x: x["query_id"])
    return tr, dev


class Data:
    """Catalog + query splits. Splits: 'train' (train minus dev), 'dev', 'full' (all labelled), 'test'."""

    def __init__(self, data_dir=DATA_DIR):
        data_dir = Path(data_dir)
        self.catalog = load_json(data_dir / "catalog.json")
        self.item_ids = [it["item_id"] for it in self.catalog]
        self.id2idx = {iid: i for i, iid in enumerate(self.item_ids)}
        full = load_json(data_dir / "train_gold.json")
        test = load_json(data_dir / "test_queries.json")
        tr, dev = split_train_dev(full)
        self.splits = {"train": tr, "dev": dev, "full": full, "test": test}
        self.taxonomy = [l.strip() for l in open(data_dir / "category_taxonomy.txt", encoding="utf-8") if l.strip()]

    def queries(self, split):
        return self.splits[split]

    def gold(self, split):
        insts = self.splits[split]
        if "item_id" not in insts[0]:
            return None
        return np.array([self.id2idx[q["item_id"]] for q in insts], dtype=np.int64)

    def gold_for(self, split, qids):
        """Gold catalog indices aligned with `qids` (None for unlabelled splits)."""
        insts = self.splits[split]
        if "item_id" not in insts[0]:
            return None
        by_qid = {q["query_id"]: self.id2idx[q["item_id"]] for q in insts}
        return np.array([by_qid[q] for q in qids], dtype=np.int64)


# ----------------------------------------------------------------------------- text

_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_TAGS = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean(text):
    if not text:
        return ""
    text = _VIDEO.sub(" ", text)
    text = _TAGS.sub(" ", text)
    text = html.unescape(text)
    return _WS.sub(" ", text).strip()


def truncate_words(text, n):
    if n is None or n <= 0:
        return text
    words = text.split(" ")
    return text if len(words) <= n else " ".join(words[:n])


def item_text(item, max_words=None):
    parts = [clean(item["title"])]
    if item.get("store"):
        parts.append("Brand: " + clean(item["store"]))
    for field in ("features", "description"):
        if item.get(field):
            parts.append(clean(item[field]))
    return truncate_words(" | ".join(p for p in parts if p), max_words)


def review_texts(inst):
    return [clean(r["text"]) for r in inst["reviews"]]


def query_text(reviews, max_words_per_review=None, sep=" | "):
    """Concatenate reviews; each review is truncated separately so all of them survive tokenizer truncation."""
    return sep.join(truncate_words(r, max_words_per_review) for r in reviews if r)


# ----------------------------------------------------------------------------- evaluation

def recall_at(idx, gold, ks=KS):
    """idx: [n, K] ranked catalog indices, gold: [n]. Returns dict of Recall@k and MRR (within K)."""
    hit = idx == gold[:, None]
    found = hit.any(1)
    pos = np.where(found, hit.argmax(1), idx.shape[1])
    out = {f"R@{k}": float((pos < k).mean()) for k in ks if k <= idx.shape[1]}
    out["MRR"] = float(np.where(found, 1.0 / (pos + 1), 0.0).mean())
    return out


def fmt_metrics(m):
    return " ".join(f"{k}={v:.4f}" for k, v in m.items())


def log_metrics(name, split, metrics, extra=""):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{name}\t{split}\t{fmt_metrics(metrics)}\t{extra}\n"
    with open(OUT_DIR / "results.tsv", "a", encoding="utf-8") as f:
        f.write(line)
    log(f"{name} [{split}] {fmt_metrics(metrics)} {extra}")


# ----------------------------------------------------------------------------- runs

def topk(scores, k):
    """Row-wise top-k of a dense score matrix -> (indices, scores), sorted descending."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, 1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, 1), np.take_along_axis(part_scores, order, 1)


def run_path(name, split):
    return RUN_DIR / name / f"{split}.npz"


def save_run(name, split, qids, idx, scores):
    path = run_path(name, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, qids=np.array(qids), idx=idx.astype(np.int32), scores=scores.astype(np.float32))


def load_run(name, split):
    z = np.load(run_path(name, split))
    return list(z["qids"]), z["idx"].astype(np.int64), z["scores"]


def load_run_map(name, split):
    """qid -> (idx row, score row). Split 'full' is assembled from the 'train' and 'dev' runs."""
    out = {}
    for s in (["train", "dev"] if split == "full" else [split]):
        qids, idx, sc = load_run(name, s)
        out.update({q: (i, v) for q, i, v in zip(qids, idx, sc)})
    return out


def load_pseudo(data, path):
    """Self-training instances written by src/pseudo_label.py -> list of (split, query instance, item index)."""
    by_split, out = {}, []
    for p in load_json(path)["labels"]:
        split = p["split"]
        if split not in by_split:
            by_split[split] = {q["query_id"]: q for q in data.queries(split)}
        out.append((split, by_split[split][p["query_id"]], int(p["item_idx"])))
    return out


def evaluate_and_save(name, split, data, qids, idx, scores, extra=""):
    save_run(name, split, qids, idx, scores)
    gold = data.gold_for(split, qids)
    if gold is not None:
        log_metrics(name, split, recall_at(idx, gold), extra)


# ----------------------------------------------------------------------------- submission

def write_submission(path, data, run_name, top_k=10):
    qids, idx, _ = load_run(run_name, "test")
    test_qids = [q["query_id"] for q in data.queries("test")]
    assert qids == test_qids, "test run is not aligned with test_queries.json order"
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, top_k + 1)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        for qid, row in zip(qids, idx):
            items, seen = [], set()
            for j in row:
                if j not in seen:
                    seen.add(j)
                    items.append(data.item_ids[j])
                if len(items) == top_k:
                    break
            assert len(items) == top_k, f"{qid}: fewer than {top_k} distinct candidates"
            w.writerow([qid] + items)
    log(f"wrote {len(qids)} rows to {path}")
