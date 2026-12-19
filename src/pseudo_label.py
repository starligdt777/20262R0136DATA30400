"""Self-training labels: confident top-1 predictions of a run on unlabelled queries.

The task allows training on the (unlabelled) test reviews. Confidence is the score margin between rank 1 and rank 2.
The margin threshold is the lowest one whose top-1 precision on dev reaches --precision; dev labels are used only for
this calibration, and dev queries are pseudo-labelled like test queries so that dev scores of self-trained models
reflect the same transductive setting as the test set.

  python -m src.pseudo_label --run final7 --precision 0.8 --out outputs/pseudo/final7.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import Data, load_run, log, set_seed


def margin_threshold(margin, correct, precision):
    """Lowest margin threshold whose kept set (margin >= threshold) has top-1 precision >= `precision`."""
    order = np.argsort(-margin, kind="stable")
    prec = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(prec >= precision)
    if len(ok) == 0:
        return np.inf, 0, float("nan")
    n = ok.max() + 1
    return float(margin[order[n - 1]]), int(n), float(prec[n - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run whose top-1 predictions become labels")
    ap.add_argument("--precision", type=float, default=0.8, help="target top-1 precision of the kept set on dev")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"], help="splits to pseudo-label")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_seed()
    data = Data()

    qids, idx, sc = load_run(args.run, "dev")
    correct = idx[:, 0] == data.gold_for("dev", qids)
    thr, n, prec = margin_threshold(sc[:, 0] - sc[:, 1], correct, args.precision)
    log(f"[dev] top-1 precision {correct.mean():.3f}; margin >= {thr:.4f} keeps {n}/{len(qids)} "
        f"({n / len(qids):.1%}) at precision {prec:.3f}")

    labels = []
    for split in args.splits:
        qids, idx, sc = load_run(args.run, split)
        keep = np.flatnonzero(sc[:, 0] - sc[:, 1] >= thr)
        labels += [{"query_id": qids[i], "split": split, "item_idx": int(idx[i, 0])} for i in keep]
        log(f"[{split}] {len(keep)}/{len(qids)} queries pseudo-labelled ({len(keep) / len(qids):.1%})")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": args.run, "precision": args.precision, "threshold": thr, "labels": labels}))
    log(f"wrote {len(labels)} labels to {out}")


if __name__ == "__main__":
    main()
