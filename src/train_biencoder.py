"""Fine-tune the bi-encoder (reviews -> item metadata) with a contrastive InfoNCE objective.

Negatives: all other items in the batch (in-batch) + hard negatives sampled from first-stage runs (BM25 / dense).
Augmentation: review order is shuffled and, with probability --subset_p, only a random subset of reviews is used.

  python -m src.train_biencoder --init intfloat/e5-base-v2 --out outputs/models/bienc_e5b
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from .common import (SEED, Data, item_text, load_pseudo, load_run_map, log, query_text, review_texts,
                     save_checkpoint, set_seed)
from .encoder import Encoder, autocast, device


def build_query(reviews, rng, subset_p, min_reviews, per_review_words):
    revs = [reviews[i] for i in rng.permutation(len(reviews))]
    if rng.random() < subset_p and len(revs) > min_reviews:
        revs = revs[:rng.integers(min_reviews, len(revs) + 1)]
    return query_text(revs, per_review_words)


def sample_negatives(cand_rows, gold, rng, n_hard, lo, hi):
    if n_hard == 0 or not cand_rows:
        return []
    row = cand_rows[rng.integers(len(cand_rows))][lo:hi]
    row = row[row != gold]
    if len(row) == 0:
        return []
    return list(rng.choice(row, size=min(n_hard, len(row)), replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="intfloat/e5-base-v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_split", default="train", choices=["train", "full"])
    ap.add_argument("--hn_runs", nargs="*", default=["bm25"], help="runs to mine hard negatives from")
    ap.add_argument("--n_hard", type=int, default=1)
    ap.add_argument("--hn_lo", type=int, default=3, help="hard negatives are sampled from ranks [lo, hi)")
    ap.add_argument("--hn_hi", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--temp", type=float, default=0.02)
    ap.add_argument("--no_sym", action="store_true", help="disable the item->reviews direction of the loss")
    ap.add_argument("--q_max_len", type=int, default=512)
    ap.add_argument("--d_max_len", type=int, default=384)
    ap.add_argument("--per_review_words", type=int, default=80)
    ap.add_argument("--subset_p", type=float, default=0.5)
    ap.add_argument("--min_reviews", type=int, default=2)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--pseudo", default=None, help="self-training labels from src/pseudo_label.py, added to training")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N training instances")
    ap.add_argument("--max_steps", type=int, default=None, help="cap on optimisation steps (also the LR schedule length)")
    ap.add_argument("--max_minutes", type=float, default=None, help="wall-clock guard: save and stop after N minutes")
    args = ap.parse_args()
    set_seed()

    data = Data()
    insts = data.queries(args.train_split)[:args.limit]
    qids = [q["query_id"] for q in insts]
    gold = [int(g) for g in data.gold_for(args.train_split, qids)]
    reviews = [review_texts(q) for q in insts]
    item_texts = [item_text(it) for it in data.catalog]
    hn_maps = {args.train_split: [load_run_map(r, args.train_split) for r in args.hn_runs]}
    hn_rows = [[m[q][0] for m in hn_maps[args.train_split]] for q in qids]
    log(f"training on {len(insts)} labelled instances; hard negatives from {args.hn_runs}")
    if args.pseudo:  # self-training: confident predictions on unlabelled queries
        pseudo = load_pseudo(data, args.pseudo)
        for split, q, item in pseudo:
            if split not in hn_maps:
                hn_maps[split] = [load_run_map(r, split) for r in args.hn_runs]
            reviews.append(review_texts(q))
            gold.append(item)
            hn_rows.append([m[q["query_id"]][0] for m in hn_maps[split]])
        log(f"+ {len(pseudo)} pseudo-labelled instances from {args.pseudo}")
    n_inst = len(reviews)

    dev = device()
    enc = Encoder(args.init).to(dev)
    if not args.no_grad_ckpt:
        enc.model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(n_inst / args.bs)
    total = steps_per_epoch * args.epochs if args.max_steps is None else min(args.max_steps, steps_per_epoch * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)

    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        rng = np.random.default_rng(SEED + epoch)
        perm = rng.permutation(n_inst)
        enc.train()
        run_loss, run_acc, n_log = 0.0, 0.0, 0
        for s in range(0, len(perm), args.bs):
            b = perm[s:s + args.bs]
            if len(b) < 2:
                continue
            q_texts = [build_query(reviews[i], rng, args.subset_p, args.min_reviews, args.per_review_words) for i in b]
            doc_ids, pos = [], []
            slot = {}
            for i in b:  # positives first, then hard negatives (deduplicated)
                if gold[i] not in slot:
                    slot[gold[i]] = len(doc_ids)
                    doc_ids.append(gold[i])
                pos.append(slot[gold[i]])
            for i in b:
                for j in sample_negatives(hn_rows[i], gold[i], rng, args.n_hard, args.hn_lo, args.hn_hi):
                    if j not in slot:
                        slot[j] = len(doc_ids)
                        doc_ids.append(j)
            pos = torch.tensor(pos, device=dev)

            q_batch = enc.tokenize([enc.query_prefix + t for t in q_texts], args.q_max_len).to(dev)
            d_batch = enc.tokenize([enc.doc_prefix + item_texts[j] for j in doc_ids], args.d_max_len).to(dev)
            with autocast():
                q = enc(**q_batch)
                d = enc(**d_batch)
            scores = q @ d.T / args.temp
            loss = F.cross_entropy(scores, pos)
            if not args.no_sym:
                loss = 0.5 * (loss + F.cross_entropy(d[pos] @ q.T / args.temp, torch.arange(len(b), device=dev)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.item()
            run_acc += (scores.argmax(1) == pos).float().mean().item()
            n_log += 1
            if step % args.log_every == 0 or step == total:
                log(f"epoch {epoch} step {step}/{total} loss {run_loss / n_log:.4f} in-batch acc {run_acc / n_log:.3f} "
                    f"docs/batch {len(doc_ids)} ({time.time() - t0:.0f}s)")
                run_loss, run_acc, n_log = 0.0, 0.0, 0
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60 and step < total:
                log(f"time budget of {args.max_minutes:.0f} min reached at step {step}/{total}; stopping early")
                total = step
            if step >= total:
                break
        args.completed_steps = step
        save_checkpoint(enc, args, epoch, t0)
        if step >= total:
            break


if __name__ == "__main__":
    main()
