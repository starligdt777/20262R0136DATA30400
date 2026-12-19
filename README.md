# Which Product Are These Reviews About? — DATA304 Final Project

Given five reviews of the same (unknown) product, rank 10 candidate products out of a 50,000-item catalog.
Metric: Recall@10.

## Pipeline

```
                 ┌─ BM25 (title/brand-weighted fields) ───────────────────┐
5 reviews ───────┼─ E5-base bi-encoder  (fine-tuned, round-2 negatives) ──┼─> z-score fusion ─> top-50 ─┬─> MiniLM cross-encoder ──┐
(query)          ├─ E5-large bi-encoder (fine-tuned, round-2 negatives) ──┤    (hybrid)                 │   (listwise LTR)         ├─> z-score fusion ─> top-10
                 ├─ E5-large bi-encoder (fine-tuned, round-3 negatives) ──┤                             └──────────────────────────┘
                 └─ E5-large bi-encoder (self-trained, see step 5) ───────┘
catalog item = "title | Brand: store | features | description"
```

1. **First stage.** BM25 and fine-tuned E5 bi-encoders retrieve 200 candidates each; their scores are z-normalised per
   query and summed with weights tuned on dev Recall@50.
2. **Hard-negative rounds.** Bi-encoders are trained with InfoNCE on in-batch negatives plus hard negatives sampled from
   ranks 3–100 of an earlier run: round 1 uses BM25, round 2 the round-1 hybrid, round 3 the round-2 hybrid.
3. **Learning to rank.** MiniLM cross-encoders are fine-tuned with a listwise softmax loss over groups of
   1 gold + 15 negatives drawn from the hybrid's top-50, then rescore the top-50.
4. **Fusion with the first stage.** Reranker scores and the hybrid score are fused again with weights tuned on dev
   Recall@10 (`final7`).
5. **Self-training.** The top-1 predictions of `final7` on the unlabelled dev and test queries are kept as
   pseudo-labels when their score margin over rank 2 exceeds a threshold calibrated on dev to precision 0.8
   (6,170 pairs: 611 dev, 5,559 test). E5-large continues from its round-2 checkpoint for 704 steps on the
   17,950 labelled + 6,170 pseudo-labelled pairs with two hard negatives per query from the hybrid's top-50.
   The new bi-encoder is added to the hybrid, the top-50 is reranked again and fused as in step 4 (`final9`).
   No gold label of a dev or test query is used; only their review text and the model's own predictions.

| Stage | Script | Notes |
|---|---|---|
| BM25 | `src/bm25.py` | scipy sparse implementation, Snowball stemming, title+brand field weight, parameters tuned on dev |
| Dense retrieval | `src/dense.py` | E5 bi-encoder; reviews used as `concat` / `mean` / `max` of per-review similarities |
| Bi-encoder fine-tuning | `src/train_biencoder.py` | symmetric InfoNCE (τ=0.02), in-batch + mined hard negatives, random review subsets/order |
| Pseudo-labelling | `src/pseudo_label.py` | confident top-1 predictions on unlabelled queries, margin threshold calibrated on dev |
| Fusion | `src/fuse.py` | per-query z-normalised weighted sum (or RRF); weights grid-searched on dev |
| Reranker fine-tuning | `src/train_reranker.py` | cross-encoder, 1 gold + 15 negatives from first-stage top-50; listwise / pairwise / pointwise loss |
| Reranking | `src/rerank.py` | rescores the top-50 first-stage candidates |
| Submission | `src/make_submission.py` | writes and validates the Kaggle CSV |

A stratified 10% hold-out of `train_gold.json` (2,050 instances, all 500 categories) is used as the dev set
(`src/common.py: split_train_dev`, seed 42); models are trained on the remaining 17,950. All dev numbers are computed
against the full 50,000-item catalog.

## Results (dev, 2,050 queries)

| Run | Method | R@1 | R@10 | R@50 | MRR |
|---|---|---|---|---|---|
| `bm25` | BM25 (k1=6, b=1, title weight 6, stemming) | 0.242 | 0.534 | 0.764 | 0.338 |
| `e5b_zs-concat` | E5-base zero-shot, reviews concatenated | 0.226 | 0.522 | 0.758 | 0.326 |
| `e5b_zs-mean` / `-max` | E5-base zero-shot, mean / max over reviews | 0.157 / 0.178 | 0.441 / 0.440 | 0.704 / 0.678 | 0.250 / 0.265 |
| `bienc_e5b` | E5-base fine-tuned, BM25 negatives | 0.330 | 0.685 | 0.889 | 0.446 |
| `hyb` | `bienc_e5b` + 0.7·BM25 | 0.366 | 0.701 | 0.901 | 0.478 |
| `rr` | MiniLM reranker (listwise) on `hyb` top-50 | 0.351 | 0.677 | 0.901 | 0.457 |
| `final` | `rr` + 1.5·`hyb` | 0.387 | 0.728 | 0.901 | 0.500 |
| `bienc_e5b_r2` | E5-base fine-tuned, round-2 negatives | 0.338 | 0.694 | 0.899 | 0.457 |
| `bienc_e5l` | E5-large fine-tuned, round-2 negatives | 0.386 | 0.723 | 0.913 | 0.500 |
| `hyb3` | `bienc_e5l` + 0.5·`bienc_e5b_r2` + 0.3·BM25 | 0.400 | 0.742 | 0.928 | 0.516 |
| `bienc_e5l_r3` | E5-large fine-tuned, round-3 negatives | 0.386 | 0.723 | 0.914 | 0.500 |
| `hyb4` | `bienc_e5l_r3` + 3·`hyb3` | 0.401 | 0.743 | 0.929 | 0.518 |
| `rr_h3` | `rr` model on `hyb3` top-50 | 0.352 | 0.683 | 0.928 | 0.460 |
| `rr4` | MiniLM reranker, 2 epochs on `hyb3` negatives, on `hyb3` top-50 | 0.356 | 0.694 | 0.928 | 0.469 |
| `rr5` | `rr4` model on `hyb4` top-50 | 0.356 | 0.695 | 0.929 | 0.469 |
| `final_h3` | `rr_h3` + 2·`hyb3` | 0.408 | 0.754 | 0.928 | 0.527 |
| `final7` | `rr5` + 0.05·`rr4` + 0.2·`rr_h3` + 10·`hyb4` | 0.405 | 0.757 | 0.930 | 0.523 |
| `bienc_e5l_st` | E5-large self-trained (from `bienc_e5l`, + pseudo-labels of `final7`) | 0.410 | 0.747 | 0.925 | 0.522 |
| `hyb5` | `bienc_e5l_st` + 1.5·`hyb4` | 0.415 | 0.749 | 0.931 | 0.529 |
| `rr6` | `rr4` model on `hyb5` top-50 | 0.356 | 0.696 | 0.931 | 0.470 |
| `final9a` | `rr5` + 3·`hyb5` | 0.426 | 0.765 | 0.930 | 0.540 |
| **`final9`** | `rr6` + 3·`hyb5` | 0.427 | **0.767** | 0.931 | 0.541 |

Fusion weights are tuned on the same dev set, so fused dev scores are slightly optimistic. With 2,050 dev queries the
standard error of R@10 is about 0.01, so differences between the `final*` runs are within noise.
The self-training pseudo-labels include 611 dev queries (489 of them correct), so `bienc_e5l_st` has seen `final7`'s
predictions for those queries and its dev scores are optimistic as well.
Loss ablation for the reranker (on `hyb` top-50, dev only): pairwise 0.663 R@10 alone and 0.724 fused, against 0.677 and
0.728 for the listwise loss (`rr`, `final`).
A cross-encoder initialised from the fine-tuned E5-base bi-encoder (`rr2`, see `sagemaker/queue.sh`) reached only
0.669 R@10 and was 4× slower than MiniLM, so it is not part of the final pipeline.

## Setup

```bash
pip install -r requirements.txt        # Python >= 3.10, CUDA GPU (developed on a 24 GB NVIDIA L4)
```

Place the course data files in `project_release/` (or set `DATA_DIR`):

```
project_release/catalog.json  train_gold.json  test_queries.json  category_taxonomy.txt
```

## Running

```bash
bash scripts/smoke_test.sh             # optional: few-minute check of every stage on tiny subsets
STUDENT_ID=<id> bash run_all.sh        # full pipeline (~13 GPU-hours on an L4) -> submissions/<id>_final.csv
```

`run_all.sh` also writes every intermediate submission as `submissions/<run>/<id>_final.csv`.
Ranked candidate lists are stored in `outputs/runs/<run>/<split>.npz`, models in `outputs/models/`, and every
evaluation is appended to `outputs/results.tsv`. Training steps are skipped when the model already exists (`FORCE=1`
retrains).

`sagemaker/queue.sh` is the resumable experiment queue actually used on the course SageMaker instance (launched from
`sagemaker/run.ipynb`); it contains every experiment, including ablations and the ones not kept in `run_all.sh`.

## Reproducibility

- Seeds are fixed to 42 for Python, NumPy and PyTorch (`src/common.py: set_seed`), `PYTHONHASHSEED=42`,
  cuDNN deterministic mode; all sampling (batches, negatives, augmentation) uses seeded NumPy generators.
- No external data and no LLM API calls are used.

## Pretrained models

| Model | Use | Training data (per model card / paper) |
|---|---|---|
| `intfloat/e5-base-v2` | bi-encoder init / zero-shot baseline | CCPairs (Reddit, StackExchange, Wikipedia, scientific papers, Common Crawl, news) + MS MARCO, NQ, NLI |
| `intfloat/e5-large-v2` | bi-encoder init | same as `e5-base-v2` |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | reranker init | MS MARCO passage ranking |
| `cross-encoder/ms-marco-electra-base` | reranker init (experiment) | MS MARCO passage ranking |

None of these models is fine-tuned on Amazon product data.
