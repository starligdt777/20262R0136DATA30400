#!/usr/bin/env bash
# Experiment queue for the SageMaker notebook (launched from sagemaker/run.ipynb).
# Each step runs once: finished steps leave a marker in outputs/done/ and are skipped on re-run,
# so re-running after an auto-stop resumes from the first unfinished step.
# Logs: logs/<step>.log. After every step, logs/metrics/submissions are pushed to the results repo.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
# tokenizer threads matter: single-threaded tokenization was the reranker bottleneck (~335 pairs/s)
export HF_HOME=${HF_HOME:-/home/ec2-user/SageMaker/hf} PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=true
SID=${STUDENT_ID:-studentID}
M=outputs/models
sub() { echo "$PY -m src.make_submission --run $1 --out submissions/$1/${SID}_final.csv"; }  # one folder per run
mkdir -p logs outputs/done submissions

step() {
    local name=$1; shift
    if [ -f "outputs/done/$name" ]; then echo "[skip] $name"; return 0; fi
    echo "[$(date +%H:%M:%S)] start $name"
    local t0=$SECONDS
    if bash -c "$*" > "logs/$name.log" 2>&1; then
        touch "outputs/done/$name"
        echo "[$(date +%H:%M:%S)] done  $name ($(( (SECONDS - t0) / 60 )) min)"
        grep -h "\[dev\] R@1=" "logs/$name.log" | sed 's/^/    /' || true
        bash sagemaker/push_results.sh "$name" > /dev/null 2>&1 || true
    else
        echo "[$(date +%H:%M:%S)] FAILED $name -> logs/$name.log"
        tail -n 25 "logs/$name.log"
        bash sagemaker/push_results.sh "FAILED $name" > /dev/null 2>&1 || true
        exit 1
    fi
}

# ---- session 1: smoke test + baseline pipeline -------------------------------------------------
step bm25        "$PY -m src.bm25 --splits train dev test && $PY -m src.make_submission --run bm25 --out submissions/bm25.csv"
step smoke       "PYTHON=$PY bash scripts/smoke_test.sh"
step e5b_zs      "$PY -m src.dense --model intfloat/e5-base-v2 --name e5b_zs --aggs concat mean max --splits dev test && $PY -m src.make_submission --run e5b_zs-concat --out submissions/e5b_zs.csv"
step bienc_train "$PY -m src.train_biencoder --init intfloat/e5-base-v2 --out $M/bienc_e5b"
step bienc_ret   "$PY -m src.dense --model $M/bienc_e5b --name bienc_e5b --splits train dev test --recompute && $PY -m src.make_submission --run bienc_e5b --out submissions/bienc_e5b.csv"
step hyb         "$PY -m src.fuse --runs bienc_e5b bm25 --tune --metric R@50 --name hyb --splits train dev test && $PY -m src.make_submission --run hyb --out submissions/hyb.csv"
step rr_train    "$PY -m src.train_reranker --cand_run hyb --out $M/rr_minilm"
step rr_ret      "$PY -m src.rerank --model $M/rr_minilm --cand_run hyb --name rr --splits dev test && $PY -m src.make_submission --run rr --out submissions/rr.csv"
step final       "$PY -m src.fuse --runs rr hyb --tune --metric R@10 --name final --splits dev test && $PY -m src.make_submission --run final --out submissions/${SID}_final.csv"

# ---- session 2: round-2 hard negatives, domain-adapted cross-encoder, E5-large ----------------
# round-2 negatives: mined from the fine-tuned hybrid ('hyb') instead of BM25
step bienc2_train "$PY -m src.train_biencoder --init intfloat/e5-base-v2 --hn_runs hyb --out $M/bienc_e5b_r2"
step bienc2_ret   "$PY -m src.dense --model $M/bienc_e5b_r2 --name bienc_e5b_r2 --splits train dev test --recompute && $(sub bienc_e5b_r2)"
step hyb2         "$PY -m src.fuse --runs bienc_e5b_r2 bm25 --tune --metric R@50 --name hyb2 --splits train dev test && $(sub hyb2)"
# cross-encoder initialised from the fine-tuned bi-encoder (domain-adapted) instead of MS MARCO MiniLM
step rr2_train    "$PY -m src.train_reranker --init $M/bienc_e5b_r2 --cand_run hyb2 --lr 2e-5 --grad_ckpt --out $M/rr_e5b"
step rr2_ret      "$PY -m src.rerank --model $M/rr_e5b --cand_run hyb2 --name rr2 --splits dev test && $(sub rr2)"
step final2       "$PY -m src.fuse --runs rr2 hyb2 --tune --metric R@10 --name final2 --splits dev test && $(sub final2)"
# larger bi-encoder with round-2 negatives
step bienl_train  "$PY -m src.train_biencoder --init intfloat/e5-large-v2 --hn_runs hyb --lr 1e-5 --epochs 2 --out $M/bienc_e5l"
step bienl_ret    "$PY -m src.dense --model $M/bienc_e5l --name bienc_e5l --splits train dev test --recompute --bs 64 && $(sub bienc_e5l)"
step hyb3         "$PY -m src.fuse --runs bienc_e5l bienc_e5b_r2 bm25 --tune --metric R@50 --name hyb3 --splits train dev test && $(sub hyb3)"

# ---- session 3: MiniLM rerankers on the E5-large hybrid + reranker ensemble ---------------------
# the E5-initialised cross-encoder (rr2) was weaker than MiniLM (dev R@10 0.669 vs 0.677) and 4x slower,
# so reranking of hyb3 uses MiniLM only
step rr_h3_ret    "$PY -m src.rerank --model $M/rr_minilm --cand_run hyb3 --name rr_h3 --splits dev test && $(sub rr_h3)"
step final_h3     "$PY -m src.fuse --runs rr_h3 hyb3 --tune --metric R@10 --name final_h3 --splits dev test && $(sub final_h3)"
step rr4_train    "$PY -m src.train_reranker --cand_run hyb3 --epochs 2 --out $M/rr_minilm2"
step rr4_ret      "$PY -m src.rerank --model $M/rr_minilm2 --cand_run hyb3 --name rr4 --splits dev test && $(sub rr4)"
step final4       "$PY -m src.fuse --runs rr4 rr_h3 hyb3 --tune --metric R@10 --name final4 --splits dev test && $(sub final4)"
step final5       "$PY -m src.fuse --runs rr4 rr_h3 rr2 hyb3 --tune --metric R@10 --name final5 --splits dev test && $(sub final5)"
# E5-large was the biggest single gain (dev R@10 0.723): retrain it on round-3 negatives mined from hyb3
step bienl3_train "$PY -m src.train_biencoder --init intfloat/e5-large-v2 --hn_runs hyb3 --lr 1e-5 --epochs 2 --out $M/bienc_e5l_r3"
step bienl3_ret   "$PY -m src.dense --model $M/bienc_e5l_r3 --name bienc_e5l_r3 --splits train dev test --recompute --bs 64 && $(sub bienc_e5l_r3)"
step hyb4         "$PY -m src.fuse --runs bienc_e5l_r3 hyb3 --tune --metric R@50 --name hyb4 --splits train dev test && $(sub hyb4)"
step rr5_ret      "$PY -m src.rerank --model $M/rr_minilm2 --cand_run hyb4 --name rr5 --splits dev test && $(sub rr5)"
step final6       "$PY -m src.fuse --runs rr5 rr_h3 hyb4 --tune --metric R@10 --name final6 --splits dev test && $(sub final6)"

# ---- session 4: re-tune the ensembles with the wider weight grid (CPU only, a few minutes) -------
# final4 hit the old grid edge (hyb3 weight 3.0) and scored below final_h3
step final4w      "$PY -m src.fuse --runs rr4 rr_h3 hyb3 --tune --metric R@10 --name final4w --splits dev test && $(sub final4w)"
step final7       "$PY -m src.fuse --runs rr5 rr4 rr_h3 hyb4 --tune --metric R@10 --name final7 --splits dev test && $(sub final7)"

# ---- session 5: LTR loss ablation (dev only) and a base-size MS MARCO cross-encoder ---------------
# same setup as rr (MiniLM, hyb candidates, 1 epoch, listwise); only the loss differs
step rrpair_train  "$PY -m src.train_reranker --cand_run hyb --loss pairwise --out $M/rr_minilm_pair"
step rrpair_ret    "$PY -m src.rerank --model $M/rr_minilm_pair --cand_run hyb --name rr_pair --splits dev && $PY -m src.fuse --runs rr_pair hyb --tune --metric R@10 --name final_pair --splits dev"
step rrpoint_train "$PY -m src.train_reranker --cand_run hyb --loss pointwise --out $M/rr_minilm_point"
step rrpoint_ret   "$PY -m src.rerank --model $M/rr_minilm_point --cand_run hyb --name rr_point --splits dev && $PY -m src.fuse --runs rr_point hyb --tune --metric R@10 --name final_point --splits dev"
# ELECTRA-base cross-encoder (MS MARCO only) instead of MiniLM; trained on hyb3 candidates, reranks hyb4
step rrel_train    "$PY -m src.train_reranker --init cross-encoder/ms-marco-electra-base --cand_run hyb3 --lr 2e-5 --grad_ckpt --out $M/rr_electra"
step rrel_ret      "$PY -m src.rerank --model $M/rr_electra --cand_run hyb4 --name rr_el --splits dev test && $(sub rr_el)"
step final8        "$PY -m src.fuse --runs rr_el rr5 rr_h3 hyb4 --tune --metric R@10 --name final8 --splits dev test && $(sub final8)"

echo "[$(date +%H:%M:%S)] queue finished"
