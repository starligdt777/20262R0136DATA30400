"""Dense retrieval with a (zero-shot or fine-tuned) bi-encoder.

How the five reviews are used (--aggs):
  concat : reviews truncated individually and concatenated -> one query embedding
  mean   : each review embedded separately, similarity averaged over reviews
  max    : each review embedded separately, max similarity over reviews

  python -m src.dense --model intfloat/e5-base-v2 --name e5b_zs --aggs concat mean max --splits dev
"""
import argparse

import numpy as np
import torch

from .common import OUT_DIR, Data, evaluate_and_save, item_text, log, query_text, review_texts, set_seed
from .encoder import Encoder, dense_search, device


def catalog_embeddings(enc, data, name, max_len, bs, recompute=False, limit=None):
    path = OUT_DIR / "emb" / name / "catalog.npy"
    if path.exists() and not recompute and limit is None:
        log(f"loading cached catalog embeddings {path}")
        return np.load(path)
    texts = [item_text(it) for it in data.catalog[:limit]]
    emb = enc.encode(texts, max_len, bs, kind="doc", progress="catalog")
    if limit is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
    return emb


def encode_queries(enc, insts, agg, args):
    if agg == "concat":
        texts = [query_text(review_texts(q), args.per_review_words) for q in insts]
        return enc.encode(texts, args.q_max_len, args.bs, kind="query", progress="queries")
    flat = [r for q in insts for r in review_texts(q)]
    emb = enc.encode(flat, args.review_max_len, args.bs * 2, kind="query", progress="reviews")
    return emb.reshape(len(insts), -1, emb.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--aggs", nargs="+", default=["concat"], choices=["concat", "mean", "max"])
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--q_max_len", type=int, default=512)
    ap.add_argument("--d_max_len", type=int, default=384)
    ap.add_argument("--review_max_len", type=int, default=160)
    ap.add_argument("--per_review_words", type=int, default=80)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N queries per split and N*20 catalog items")
    args = ap.parse_args()
    set_seed()

    data = Data()
    enc = Encoder(args.model).to(device())
    if device().type == "cuda":
        enc = enc.to(torch.bfloat16)
    cat_limit = args.limit * 20 if args.limit else None
    d_emb = catalog_embeddings(enc, data, args.name, args.d_max_len, args.bs, args.recompute, cat_limit)

    for split in args.splits:
        insts = data.queries(split)[:args.limit]
        qids = [q["query_id"] for q in insts]
        per_review = None
        for agg in args.aggs:
            if agg == "concat":
                q_emb = encode_queries(enc, insts, agg, args)
            else:
                if per_review is None:
                    per_review = encode_queries(enc, insts, agg, args)
                q_emb = per_review
            idx, sc = dense_search(q_emb, d_emb, args.k, agg=agg)
            run = args.name if len(args.aggs) == 1 else f"{args.name}-{agg}"
            if args.limit:
                run = f"debug-{run}"
                gold = data.gold(split)
                if gold is not None:  # only items inside the truncated catalog can be found
                    log(f"[debug] {split}: gold within limited catalog = {(gold[:len(insts)] < len(d_emb)).mean():.3f}")
            evaluate_and_save(run, split, data, qids, idx, sc, f"model={args.model} agg={agg}")


if __name__ == "__main__":
    main()
