"""Fuse several runs (e.g. BM25 + dense, or reranker + first stage) into one ranking.

Methods: 'z'   per-query z-normalised score, weighted sum (items missing from a run get that run's minimum)
         'rrf' weighted reciprocal rank fusion
With --tune, weights are grid-searched on dev (first run weight fixed to 1) and then applied to every split.

  python -m src.fuse --runs bm25 bienc --tune --name hyb --splits train dev test
"""
import argparse
import itertools

import numpy as np

from .common import Data, evaluate_and_save, load_run, log, set_seed

# first run's weight is fixed to 1, so the grid must reach well above 1 to let it be down-weighted
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0]


def contributions(runs, i, method="z", rrf_k=60):
    """Query i: union of candidates [C] and each run's contribution [R, C] (missing items get the run's minimum)."""
    cands = np.unique(np.concatenate([r[0][i] for r in runs]))
    contrib = np.empty((len(runs), len(cands)))
    for j, (idx, sc) in enumerate(runs):
        pos = np.searchsorted(cands, idx[i])
        if method == "rrf":
            contrib[j] = 0.0
            contrib[j, pos] = 1.0 / (rrf_k + 1 + np.arange(len(pos)))
        else:
            s = sc[i].astype(np.float64)
            z = (s - s.mean()) / (s.std() + 1e-6)
            contrib[j] = z.min()
            contrib[j, pos] = z
    return cands, contrib


def fuse(runs, weights, method="z", k=200, rrf_k=60):
    """runs: list of (idx [n,K], scores [n,K]) aligned by query. Returns fused (idx, scores) with top-k."""
    n = runs[0][0].shape[0]
    out_idx = np.zeros((n, k), dtype=np.int64)
    out_sc = np.full((n, k), -np.inf, dtype=np.float32)
    for i in range(n):
        cands, contrib = contributions(runs, i, method, rrf_k)
        total = np.zeros(len(cands), dtype=np.float64)
        for c, w in zip(contrib, weights):
            if w != 0:
                total += w * c
        m = min(k, len(cands))
        order = np.argsort(-total, kind="stable")[:m]
        out_idx[i, :m] = cands[order]
        out_sc[i, :m] = total[order]
        if m < k:  # pad (never needed with >=1 run of size k)
            out_idx[i, m:] = out_idx[i, 0]
    return out_idx, out_sc


def tune(runs, gold, k, method="z"):
    """Grid-search weights (first fixed to 1) maximising dev R@k. Vectorised over queries: [n, R, C] contributions."""
    n = len(gold)
    per_q = [contributions(runs, i, method) for i in range(n)]
    width = max(len(c) for c, _ in per_q)
    contrib = np.zeros((n, len(runs), width))
    pad = np.full((n, width), -np.inf)
    gold_pos = np.full(n, -1)
    for i, (cands, m) in enumerate(per_q):
        contrib[i, :, :len(cands)] = m
        pad[i, :len(cands)] = 0.0
        hit = np.flatnonzero(cands == gold[i])
        if len(hit):
            gold_pos[i] = hit[0]
    best = None
    for rest in itertools.product(GRID, repeat=len(runs) - 1):
        w = [1.0, *rest]
        total = np.einsum("r,nrc->nc", np.asarray(w), contrib) + pad
        top = np.argpartition(-total, k - 1, axis=1)[:, :k]
        score = float((top == gold_pos[:, None]).any(1).mean())
        if best is None or score > best[0]:
            best = (score, w)
            log(f"weights {w}: R@{k}={score:.4f}")
    return best


def aligned(run_names, split):
    loaded = [load_run(r, split) for r in run_names]
    qids = loaded[0][0]
    for r, (q, _, _) in zip(run_names, loaded):
        assert q == qids, f"run {r} [{split}] is not aligned with {run_names[0]}"
    return qids, [(idx, sc) for _, idx, sc in loaded]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--method", default="z", choices=["z", "rrf"])
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--metric", default="R@10", help="dev metric optimised by --tune (R@k)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--k", type=int, default=200)
    args = ap.parse_args()
    set_seed()
    data = Data()

    weights = args.weights or [1.0] * len(args.runs)
    if args.tune:
        qids, runs = aligned(args.runs, "dev")
        gold = data.gold_for("dev", qids)
        best = tune(runs, np.asarray(gold), int(args.metric.split("@")[1]), args.method)
        weights = best[1]
        log(f"best weights {weights} ({args.metric}={best[0]:.4f})")

    for split in args.splits:
        qids, runs = aligned(args.runs, split)
        idx, sc = fuse(runs, weights, args.method, k=args.k)
        evaluate_and_save(args.name, split, data, qids, idx, sc,
                          f"fuse={args.runs} w={weights} method={args.method}")


if __name__ == "__main__":
    main()
