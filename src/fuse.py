"""Fuse several runs (e.g. BM25 + dense, or reranker + first stage) into one ranking.

Methods: 'z'   per-query z-normalised score, weighted sum (items missing from a run get that run's minimum)
         'rrf' weighted reciprocal rank fusion
With --tune, weights are grid-searched on dev (first run weight fixed to 1) and then applied to every split.

  python -m src.fuse --runs bm25 bienc --tune --name hyb --splits train dev test
"""
import argparse
import itertools

import numpy as np

from .common import Data, evaluate_and_save, load_run, log, recall_at, set_seed

GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]


def fuse(runs, weights, method="z", k=200, rrf_k=60):
    """runs: list of (idx [n,K], scores [n,K]) aligned by query. Returns fused (idx, scores) with top-k."""
    n = runs[0][0].shape[0]
    out_idx = np.zeros((n, k), dtype=np.int64)
    out_sc = np.full((n, k), -np.inf, dtype=np.float32)
    for i in range(n):
        cands = np.unique(np.concatenate([r[0][i] for r in runs]))
        total = np.zeros(len(cands), dtype=np.float64)
        for (idx, sc), w in zip(runs, weights):
            if w == 0:
                continue
            pos = np.searchsorted(cands, idx[i])
            if method == "rrf":
                contrib = np.zeros(len(cands))
                contrib[pos] = 1.0 / (rrf_k + 1 + np.arange(len(pos)))
            else:
                s = sc[i].astype(np.float64)
                z = (s - s.mean()) / (s.std() + 1e-6)
                contrib = np.full(len(cands), z.min())
                contrib[pos] = z
            total += w * contrib
        m = min(k, len(cands))
        order = np.argsort(-total, kind="stable")[:m]
        out_idx[i, :m] = cands[order]
        out_sc[i, :m] = total[order]
        if m < k:  # pad (never needed with >=1 run of size k)
            out_idx[i, m:] = out_idx[i, 0]
    return out_idx, out_sc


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
    ap.add_argument("--metric", default="R@10", help="dev metric optimised by --tune")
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
        best = None
        for rest in itertools.product(GRID, repeat=len(args.runs) - 1):
            w = [1.0, *rest]
            idx, _ = fuse(runs, w, args.method, k=max(10, int(args.metric.split("@")[1]) if "@" in args.metric else 10))
            m = recall_at(idx, gold, ks=(1, 10))
            m.update(recall_at(idx, gold, ks=(idx.shape[1],)))
            score = m.get(args.metric, m["R@10"])
            if best is None or score > best[0]:
                best = (score, w)
                log(f"weights {w}: {args.metric}={score:.4f}")
        weights = best[1]
        log(f"best weights {weights} ({args.metric}={best[0]:.4f})")

    for split in args.splits:
        qids, runs = aligned(args.runs, split)
        idx, sc = fuse(runs, weights, args.method, k=args.k)
        evaluate_and_save(args.name, split, data, qids, idx, sc,
                          f"fuse={args.runs} w={weights} method={args.method}")


if __name__ == "__main__":
    main()
