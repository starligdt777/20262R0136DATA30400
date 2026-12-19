"""Fine-tune the cross-encoder reranker with a learning-to-rank objective over first-stage candidates.

Each training group = gold item + (group-1) negatives sampled from the top --neg_depth candidates of --cand_run.
Losses: listwise  softmax cross-entropy over the group (ListNet top-1)
        pairwise  RankNet logistic loss on (gold, negative) pairs
        pointwise binary cross-entropy per pair

  python -m src.train_reranker --cand_run hyb --out outputs/models/rr_minilm
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from .common import SEED, Data, load_pseudo, load_run_map, log, review_texts, save_checkpoint, set_seed
from .encoder import autocast, device
from .reranker import Reranker


def group_loss(scores, kind):
    """scores: [B, G], column 0 is the gold item."""
    if kind == "listwise":
        return F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device))
    if kind == "pairwise":
        return F.softplus(scores[:, 1:] - scores[:, :1]).mean()
    labels = torch.zeros_like(scores)
    labels[:, 0] = 1.0
    return F.binary_cross_entropy_with_logits(scores, labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_split", default="train", choices=["train", "full"])
    ap.add_argument("--cand_run", default="hyb")
    ap.add_argument("--neg_depth", type=int, default=50)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8, help="queries per optimisation step")
    ap.add_argument("--micro_bs", type=int, default=None, help="queries per forward pass (gradient accumulation)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--loss", default="listwise", choices=["listwise", "pairwise", "pointwise"])
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--per_review_words", type=int, default=50)
    ap.add_argument("--item_words", type=int, default=160)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--pseudo", default=None, help="self-training labels from src/pseudo_label.py, added to training")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=None)
    args = ap.parse_args()
    set_seed()

    data = Data()
    insts = data.queries(args.train_split)[:args.limit]
    qids = [q["query_id"] for q in insts]
    gold = [int(g) for g in data.gold_for(args.train_split, qids)]
    reviews = [review_texts(q) for q in insts]
    cand = {args.train_split: load_run_map(args.cand_run, args.train_split)}
    negs = []
    for q, g in zip(qids, gold):
        row = cand[args.train_split][q][0][:args.neg_depth]
        negs.append(row[row != g])
    log(f"training reranker on {len(insts)} groups (1 gold + {args.group - 1} negatives from top-{args.neg_depth} "
        f"of '{args.cand_run}'), loss={args.loss}")
    if args.pseudo:  # self-training: confident predictions on unlabelled queries
        pseudo = load_pseudo(data, args.pseudo)
        for split, q, item in pseudo:
            if split not in cand:
                cand[split] = load_run_map(args.cand_run, split)
            row = cand[split][q["query_id"]][0][:args.neg_depth]
            reviews.append(review_texts(q))
            gold.append(item)
            negs.append(row[row != item])
        log(f"+ {len(pseudo)} pseudo-labelled groups from {args.pseudo}")
    n_inst = len(reviews)

    dev = device()
    rr = Reranker(args.init, args.max_len, args.per_review_words, args.item_words).to(dev)
    if args.grad_ckpt:
        rr.model.gradient_checkpointing_enable()
    doc_cache = {}

    def doc(j):
        if j not in doc_cache:
            doc_cache[j] = rr.doc(data.catalog[j])
        return doc_cache[j]

    opt = torch.optim.AdamW(rr.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(n_inst / args.bs)
    total = steps_per_epoch * args.epochs if args.max_steps is None else min(args.max_steps, steps_per_epoch * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)
    micro = args.micro_bs or args.bs

    step, t0 = 0, time.time()
    run_loss, run_acc, n_log = 0.0, 0.0, 0
    for epoch in range(args.epochs):
        rng = np.random.default_rng(SEED + epoch)
        perm = rng.permutation(n_inst)
        rr.train()
        for s in range(0, len(perm), args.bs):
            b = perm[s:s + args.bs]
            opt.zero_grad(set_to_none=True)
            for ms in range(0, len(b), micro):
                mb = b[ms:ms + micro]
                q_texts, d_texts = [], []
                for i in mb:
                    revs = [reviews[i][r] for r in rng.permutation(len(reviews[i]))]
                    q = rr.query(revs)
                    pool = negs[i]
                    chosen = rng.choice(pool, size=min(args.group - 1, len(pool)), replace=False)
                    chosen = np.concatenate([chosen, rng.choice(pool, size=args.group - 1 - len(chosen))]) \
                        if len(chosen) < args.group - 1 else chosen
                    for j in [gold[i], *chosen]:
                        q_texts.append(q)
                        d_texts.append(doc(int(j)))
                with autocast():
                    scores = rr(q_texts, d_texts).view(len(mb), args.group)
                loss = group_loss(scores, args.loss) * len(mb) / len(b)
                loss.backward()
                run_loss += loss.item()
                run_acc += (scores.argmax(1) == 0).float().sum().item() / len(b)
            torch.nn.utils.clip_grad_norm_(rr.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            n_log += 1
            if step % args.log_every == 0 or step == total:
                log(f"epoch {epoch} step {step}/{total} loss {run_loss / n_log:.4f} "
                    f"group top1 acc {run_acc / n_log:.3f} ({time.time() - t0:.0f}s)")
                run_loss, run_acc, n_log = 0.0, 0.0, 0
            if step >= total:
                break
        save_checkpoint(rr, args, epoch, t0)
        if step >= total:
            break


if __name__ == "__main__":
    main()
