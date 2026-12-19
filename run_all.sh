#!/usr/bin/env bash
# End-to-end pipeline. Reproduces the final submission and every intermediate one reported
# (BM25, zero-shot dense, fine-tuned dense, hybrids, LTR rerankers, ensembles) as submissions/<run>/<id>_final.csv.
#   STUDENT_ID=<id> bash run_all.sh          # ~13 GPU-hours on one NVIDIA L4 (24 GB)
# Training steps are skipped when their model already exists (set FORCE=1 to retrain).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=true
PY=${PYTHON:-python}
STUDENT_ID=${STUDENT_ID:-studentID}
FORCE=${FORCE:-0}
M=outputs/models

need() { [ "$FORCE" = 1 ] || [ ! -f "$1" ]; }
sub() { $PY -m src.make_submission --run "$1" --out "submissions/$1/${STUDENT_ID}_final.csv"; }

# 1. BM25 (CPU, ~3 min)
$PY -m src.bm25 --splits train dev test
sub bm25

# 2. Zero-shot dense retrieval with E5-base; three ways of using the five reviews (~5 min)
$PY -m src.dense --model intfloat/e5-base-v2 --name e5b_zs --aggs concat mean max --splits dev test
sub e5b_zs-concat

# 3. Fine-tuned E5-base bi-encoder (InfoNCE, in-batch + BM25 hard negatives) and hybrid with BM25 (~50 min)
need $M/bienc_e5b/encoder_config.json && \
    $PY -m src.train_biencoder --init intfloat/e5-base-v2 --out $M/bienc_e5b
$PY -m src.dense --model $M/bienc_e5b --name bienc_e5b --splits train dev test --recompute
sub bienc_e5b
$PY -m src.fuse --runs bienc_e5b bm25 --tune --metric R@50 --name hyb --splits train dev test
sub hyb

# 4. MiniLM cross-encoder fine-tuned with a listwise LTR loss on hyb candidates, fused with hyb (~35 + 45 min)
need $M/rr_minilm/reranker_config.json && \
    $PY -m src.train_reranker --cand_run hyb --out $M/rr_minilm
$PY -m src.rerank --model $M/rr_minilm --cand_run hyb --name rr --splits dev test
sub rr
$PY -m src.fuse --runs rr hyb --tune --metric R@10 --name final --splits dev test
sub final

# 5. Round-2 hard negatives mined from hyb: E5-base again and E5-large (~45 + 95 min)
need $M/bienc_e5b_r2/encoder_config.json && \
    $PY -m src.train_biencoder --init intfloat/e5-base-v2 --hn_runs hyb --out $M/bienc_e5b_r2
$PY -m src.dense --model $M/bienc_e5b_r2 --name bienc_e5b_r2 --splits train dev test --recompute
sub bienc_e5b_r2
$PY -m src.fuse --runs bienc_e5b_r2 bm25 --tune --metric R@50 --name hyb2 --splits train dev test
sub hyb2
need $M/bienc_e5l/encoder_config.json && \
    $PY -m src.train_biencoder --init intfloat/e5-large-v2 --hn_runs hyb --lr 1e-5 --epochs 2 --out $M/bienc_e5l
$PY -m src.dense --model $M/bienc_e5l --name bienc_e5l --splits train dev test --recompute --bs 64
sub bienc_e5l
$PY -m src.fuse --runs bienc_e5l bienc_e5b_r2 bm25 --tune --metric R@50 --name hyb3 --splits train dev test
sub hyb3

# 6. Rerank hyb3: the step-4 reranker and a 2-epoch MiniLM reranker trained on hyb3 candidates (~40 + 65 + 40 min)
$PY -m src.rerank --model $M/rr_minilm --cand_run hyb3 --name rr_h3 --splits dev test
sub rr_h3
$PY -m src.fuse --runs rr_h3 hyb3 --tune --metric R@10 --name final_h3 --splits dev test
sub final_h3
need $M/rr_minilm2/reranker_config.json && \
    $PY -m src.train_reranker --cand_run hyb3 --epochs 2 --out $M/rr_minilm2
$PY -m src.rerank --model $M/rr_minilm2 --cand_run hyb3 --name rr4 --splits dev test
sub rr4

# 7. Round-3 hard negatives mined from hyb3 for E5-large, reranked by the 2-epoch MiniLM (~95 + 40 min)
need $M/bienc_e5l_r3/encoder_config.json && \
    $PY -m src.train_biencoder --init intfloat/e5-large-v2 --hn_runs hyb3 --lr 1e-5 --epochs 2 --out $M/bienc_e5l_r3
$PY -m src.dense --model $M/bienc_e5l_r3 --name bienc_e5l_r3 --splits train dev test --recompute --bs 64
sub bienc_e5l_r3
$PY -m src.fuse --runs bienc_e5l_r3 hyb3 --tune --metric R@50 --name hyb4 --splits train dev test
sub hyb4
$PY -m src.rerank --model $M/rr_minilm2 --cand_run hyb4 --name rr5 --splits dev test
sub rr5

# 8. Reranker ensemble fused with the first stage (weights tuned on dev R@10)
$PY -m src.fuse --runs rr5 rr4 rr_h3 hyb4 --tune --metric R@10 --name final7 --splits dev test
sub final7

# 9. Self-training: confident final7 predictions on the unlabelled dev/test queries become pseudo-labels (margin
#    threshold calibrated on dev to precision 0.8); E5-large continues from step 5 on train + pseudo pairs with two
#    hard negatives from hyb4's top-50, 704 steps (~125 + 10 min)
$PY -m src.pseudo_label --run final7 --precision 0.8 --out outputs/pseudo/final7.json
need $M/bienc_e5l_st/encoder_config.json && \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m src.train_biencoder --init $M/bienc_e5l \
        --hn_runs hyb4 --hn_lo 0 --hn_hi 50 --n_hard 2 --pseudo outputs/pseudo/final7.json \
        --lr 1e-5 --epochs 4 --max_steps 704 --out $M/bienc_e5l_st
$PY -m src.dense --model $M/bienc_e5l_st --name bienc_e5l_st --splits dev test --recompute --bs 64
sub bienc_e5l_st
$PY -m src.fuse --runs bienc_e5l_st hyb4 --tune --metric R@50 --name hyb5 --splits dev test
sub hyb5

# 10. Final ranking: the 2-epoch MiniLM reranker on hyb5's top-50, fused with hyb5 (~40 min)
$PY -m src.rerank --model $M/rr_minilm2 --cand_run hyb5 --name rr6 --splits dev test
sub rr6
$PY -m src.fuse --runs rr6 hyb5 --tune --metric R@10 --name final9 --splits dev test
sub final9
cp submissions/final9/${STUDENT_ID}_final.csv submissions/${STUDENT_ID}_final.csv
echo "final submission: submissions/${STUDENT_ID}_final.csv"
