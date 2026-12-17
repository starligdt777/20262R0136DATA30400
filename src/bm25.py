"""BM25 retrieval over catalog metadata (scipy sparse implementation).

Document = title + brand (weighted field) and features + description (body field).
Query    = concatenation of the five reviews of an instance.

  python -m src.bm25 --tune                 # grid search on dev
  python -m src.bm25 --splits train dev test   # retrieve with the (tuned) defaults
"""
import argparse
import itertools
import json
import re
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp

from .common import OUT_DIR, Data, clean, evaluate_and_save, log, recall_at, review_texts, set_seed, topk

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves also get got one would really much even still well im ive dont didnt
doesnt isnt wasnt cant wont its br
""".split())
_TOK = re.compile(r"[a-z0-9]+")


class Tokenizer:
    def __init__(self, stem=True):
        self.cache = {}
        self.stemmer = None
        if stem:
            import Stemmer
            self.stemmer = Stemmer.Stemmer("english")

    def __call__(self, text):
        out = []
        for t in _TOK.findall(text.lower()):
            if t in STOPWORDS or (len(t) == 1 and not t.isdigit()):
                continue
            s = self.cache.get(t)
            if s is None:
                s = self.stemmer.stemWord(t) if self.stemmer else t
                self.cache[t] = s
            out.append(s)
        return out


def count_matrix(token_lists, vocab, grow):
    indptr, indices, values = [0], [], []
    for toks in token_lists:
        for t, n in Counter(toks).items():
            j = vocab.get(t)
            if j is None:
                if not grow:
                    continue
                j = vocab[t] = len(vocab)
            indices.append(j)
            values.append(n)
        indptr.append(len(indices))
    return np.array(indptr), np.array(indices, dtype=np.int64), np.array(values, dtype=np.float32)


def to_csr(parts, n_cols):
    indptr, indices, values = parts
    return sp.csr_matrix((values, indices, indptr), shape=(len(indptr) - 1, n_cols))


class BM25:
    def __init__(self, catalog, tokenizer):
        t0 = time.time()
        self.vocab = {}
        head = [tokenizer(clean(it["title"]) + " " + clean(it.get("store") or "")) for it in catalog]
        body = [tokenizer(clean(it.get("features") or "") + " " + clean(it.get("description") or "")) for it in catalog]
        head_p = count_matrix(head, self.vocab, grow=True)
        body_p = count_matrix(body, self.vocab, grow=True)
        self.tf_head = to_csr(head_p, len(self.vocab))
        self.tf_body = to_csr(body_p, len(self.vocab))
        self.tokenizer = tokenizer
        log(f"BM25 index: {len(catalog)} docs, vocab {len(self.vocab)} ({time.time() - t0:.0f}s)")

    def doc_weights(self, k1, b, title_w):
        tf = (self.tf_head * title_w + self.tf_body).tocsr()
        tf.sort_indices()
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        avgdl = dl.mean()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        d = tf.data
        w = idf[tf.indices] * d * (k1 + 1) / (d + k1 * (1 - b + b * dl[rows] / avgdl))
        return sp.csr_matrix((w.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape).T.tocsr()

    def query_tf(self, texts):
        return to_csr(count_matrix([self.tokenizer(t) for t in texts], self.vocab, grow=False), len(self.vocab))

    @staticmethod
    def query_weights(qtf, mode):
        q = qtf.copy()
        if mode == "log":
            q.data = 1 + np.log(q.data)
        elif mode == "binary":
            q.data[:] = 1
        return q

    @staticmethod
    def search(q, wt, k, batch=512):
        idx_all, sc_all = [], []
        for s in range(0, q.shape[0], batch):
            scores = (q[s:s + batch] @ wt).toarray()
            idx, sc = topk(scores, k)
            idx_all.append(idx)
            sc_all.append(sc)
        return np.concatenate(idx_all), np.concatenate(sc_all)


def instance_query(inst):
    return " ".join(review_texts(inst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--title_w", type=float, default=2.0)
    ap.add_argument("--qtf", default="log", choices=["raw", "log", "binary"])
    ap.add_argument("--no_stem", action="store_true")
    ap.add_argument("--tune", action="store_true", help="grid search k1/b/title_w/qtf on dev and exit")
    ap.add_argument("--grid_k1", nargs="+", type=float, default=[0.9, 1.2, 1.6, 2.0])
    ap.add_argument("--grid_b", nargs="+", type=float, default=[0.6, 0.75, 0.9])
    ap.add_argument("--grid_title_w", nargs="+", type=float, default=[1, 2, 3])
    ap.add_argument("--grid_qtf", nargs="+", default=["raw", "log"])
    ap.add_argument("--name", default="bm25")
    args = ap.parse_args()
    set_seed()

    data = Data()
    bm25 = BM25(data.catalog, Tokenizer(stem=not args.no_stem))

    if args.tune:
        dev = data.queries("dev")
        qtf = bm25.query_tf([instance_query(q) for q in dev])
        gold = data.gold("dev")
        results = []
        for k1, b, tw in itertools.product(args.grid_k1, args.grid_b, args.grid_title_w):
            wt = bm25.doc_weights(k1, b, tw)
            for mode in args.grid_qtf:
                idx, _ = bm25.search(bm25.query_weights(qtf, mode), wt, 100)
                m = recall_at(idx, gold, ks=(1, 10, 50, 100))
                results.append(({"k1": k1, "b": b, "title_w": tw, "qtf": mode}, m))
                log(f"k1={k1} b={b} title_w={tw} qtf={mode}: R@10={m['R@10']:.4f} R@100={m['R@100']:.4f}")
        results.sort(key=lambda r: (-r[1]["R@10"], -r[1]["R@100"]))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(OUT_DIR / f"bm25_tuning_{time.strftime('%H%M%S')}.json", "w") as f:
            json.dump([{**p, **m} for p, m in results], f, indent=1)
        log("best:", results[0])
        return

    wt = bm25.doc_weights(args.k1, args.b, args.title_w)
    params = f"k1={args.k1} b={args.b} title_w={args.title_w} qtf={args.qtf} stem={not args.no_stem}"
    for split in args.splits:
        insts = data.queries(split)
        q = bm25.query_weights(bm25.query_tf([instance_query(x) for x in insts]), args.qtf)
        idx, sc = bm25.search(q, wt, args.k)
        evaluate_and_save(args.name, split, data, [x["query_id"] for x in insts], idx, sc, params)


if __name__ == "__main__":
    main()
