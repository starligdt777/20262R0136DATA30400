#!/usr/bin/env bash
# Experiment queue for the SageMaker notebook (launched from sagemaker/run.ipynb).
# Each step runs once: finished steps leave a marker in outputs/done/ and are skipped on re-run,
# so re-running after an auto-stop resumes from the first unfinished step.
# Logs: logs/<step>.log. After every step, logs/metrics/submissions are pushed to the results repo.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export HF_HOME=${HF_HOME:-/home/ec2-user/SageMaker/hf} PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false
SID=${STUDENT_ID:-studentID}
M=outputs/models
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

echo "[$(date +%H:%M:%S)] queue finished"
