#!/usr/bin/env bash
# End-to-end pipeline. Reproduces every reported submission (BM25, zero-shot dense, fine-tuned dense,
# hybrid, learning-to-rank reranker, final) under ./submissions.
#   STUDENT_ID=<id> bash run_all.sh
# Expensive training steps are skipped when their output already exists (set FORCE=1 to retrain).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=42
STUDENT_ID=${STUDENT_ID:-studentID}
FORCE=${FORCE:-0}
SUB=submissions
MODELS=outputs/models

need() { [ "$FORCE" = 1 ] || [ ! -f "$1" ]; }

# 1. BM25 (CPU)
python -m src.bm25 --splits train dev test
python -m src.make_submission --run bm25 --out $SUB/bm25.csv

# 2. Zero-shot dense retrieval (E5-base); three ways of using the five reviews
python -m src.dense --model intfloat/e5-base-v2 --name e5b_zs --aggs concat mean max --splits dev test
python -m src.make_submission --run e5b_zs-concat --out $SUB/e5b_zs.csv

# 3. Fine-tuned bi-encoder (InfoNCE, in-batch + BM25 hard negatives, review subset augmentation)
need $MODELS/bienc_e5b/encoder_config.json && \
    python -m src.train_biencoder --init intfloat/e5-base-v2 --out $MODELS/bienc_e5b
python -m src.dense --model $MODELS/bienc_e5b --name bienc_e5b --splits train dev test --recompute
python -m src.make_submission --run bienc_e5b --out $SUB/bienc_e5b.csv

# 4. Hybrid first stage (weights tuned on dev for candidate recall)
python -m src.fuse --runs bienc_e5b bm25 --tune --metric R@50 --name hyb --splits train dev test
python -m src.make_submission --run hyb --out $SUB/hyb.csv

# 5. Cross-encoder reranker fine-tuned with a listwise learning-to-rank loss
need $MODELS/rr_minilm/reranker_config.json && \
    python -m src.train_reranker --cand_run hyb --out $MODELS/rr_minilm
python -m src.rerank --model $MODELS/rr_minilm --cand_run hyb --name rr --splits dev test
python -m src.make_submission --run rr --out $SUB/rr.csv

# 6. Final ranking: reranker score fused with the first stage
python -m src.fuse --runs rr hyb --tune --metric R@10 --name final --splits dev test
python -m src.make_submission --run final --out $SUB/${STUDENT_ID}_final.csv
