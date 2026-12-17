# Which Product Are These Reviews About? — DATA304 Final Project

Given five reviews of the same (unknown) product, rank 10 candidate products out of a 50,000-item catalog.
Metric: Recall@10.

## Pipeline

```
5 reviews ──┬─> BM25 (title/brand-weighted fields) ─────────────┐
            │                                                    ├─> z-score fusion ─> top-50 ─> cross-encoder ─> fusion ─> top-10
            └─> fine-tuned bi-encoder (E5, InfoNCE) ─────────────┘     ("hyb")          reranker (listwise LTR)   ("final")
catalog metadata (title, store, features, description) is indexed by both first-stage retrievers
```

| Stage | Script | Notes |
|---|---|---|
| BM25 | `src/bm25.py` | scipy sparse implementation, Snowball stemming, title+brand field weight, parameters tuned on dev |
| Dense retrieval | `src/dense.py` | E5 bi-encoder; reviews used as `concat` / `mean` / `max` of per-review similarities |
| Bi-encoder fine-tuning | `src/train_biencoder.py` | symmetric InfoNCE, in-batch + BM25 hard negatives, random review subsets/order |
| Fusion | `src/fuse.py` | per-query z-normalised weighted sum (or RRF); weights grid-searched on dev |
| Reranker fine-tuning | `src/train_reranker.py` | cross-encoder, 1 gold + 15 negatives from first-stage top-50; listwise / pairwise / pointwise loss |
| Reranking | `src/rerank.py` | rescores the top-50 first-stage candidates |
| Submission | `src/make_submission.py` | writes and validates the Kaggle CSV |

A stratified 10% hold-out of `train_gold.json` (2,050 instances, all 500 categories) is used as the dev set
(`src/common.py: split_train_dev`, seed 42). All dev numbers are computed against the full 50,000-item catalog.

## Setup

```bash
pip install -r requirements.txt        # Python >= 3.10, CUDA GPU (developed on a 24 GB GPU)
```

Place the course data files in `project_release/` (or set `DATA_DIR`):

```
project_release/catalog.json  train_gold.json  test_queries.json  category_taxonomy.txt
```

## Running

```bash
bash scripts/smoke_test.sh             # optional: few-minute check of every stage on tiny subsets
STUDENT_ID=<id> bash run_all.sh        # full pipeline -> submissions/<id>_final.csv
```

`run_all.sh` also writes the intermediate submissions (`bm25.csv`, `e5b_zs.csv`, `bienc_e5b.csv`, `hyb.csv`, `rr.csv`).
Ranked candidate lists are stored in `outputs/runs/<name>/<split>.npz` and every evaluation is appended to
`outputs/results.tsv`.

## Reproducibility

- Seeds are fixed to 42 for Python, NumPy and PyTorch (`src/common.py: set_seed`), `PYTHONHASHSEED=42`,
  cuDNN deterministic mode; all sampling (batches, negatives, augmentation) uses seeded NumPy generators.
- No external data and no LLM API calls are used.

## Pretrained models

| Model | Use | Training data (per model card / paper) |
|---|---|---|
| `intfloat/e5-base-v2` | bi-encoder init / zero-shot baseline | CCPairs (Reddit, StackExchange, Wikipedia, scientific papers, Common Crawl, news) + MS MARCO, NQ, NLI |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | reranker init | MS MARCO passage ranking |

None of these models is fine-tuned on Amazon product data.
