"""Rerank the top --depth candidates of a first-stage run with a fine-tuned cross-encoder.

  python -m src.rerank --model outputs/models/rr_minilm --cand_run hyb --name rr --splits dev test
"""
import argparse

import numpy as np
import torch

from .common import Data, evaluate_and_save, load_run, log, review_texts, set_seed
from .encoder import device
from .reranker import Reranker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cand_run", default="hyb")
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    set_seed()

    data = Data()
    rr = Reranker(args.model).to(device())
    if device().type == "cuda":
        rr = rr.to(torch.bfloat16)
    doc_cache = {}

    for split in args.splits:
        qids, idx, _ = load_run(args.cand_run, split)
        qids, idx = qids[:args.limit], idx[:args.limit, :args.depth]
        by_qid = {q["query_id"]: q for q in data.queries(split)}
        q_texts, d_texts = [], []
        for qid, row in zip(qids, idx):
            q = rr.query(review_texts(by_qid[qid]))
            for j in row:
                if j not in doc_cache:
                    doc_cache[j] = rr.doc(data.catalog[j])
                q_texts.append(q)
                d_texts.append(doc_cache[j])
        log(f"[{split}] scoring {len(q_texts)} pairs")
        sc = rr.score_pairs(q_texts, d_texts, args.bs, progress=f"rerank {split}").reshape(idx.shape)
        order = np.argsort(-sc, axis=1, kind="stable")
        name = f"debug-{args.name}" if args.limit else args.name
        evaluate_and_save(name, split, data, qids, np.take_along_axis(idx, order, 1),
                          np.take_along_axis(sc, order, 1), f"model={args.model} cand={args.cand_run} depth={args.depth}")


if __name__ == "__main__":
    main()
