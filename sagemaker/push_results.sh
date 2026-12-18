#!/usr/bin/env bash
# Copy logs, metrics and submission CSVs into the results repo and push.  Usage: push_results.sh "<message>"
set -uo pipefail
cd "$(dirname "$0")/.."
R=${RESULTS_REPO:-/home/ec2-user/SageMaker/bda-final-runs}
[ -d "$R/.git" ] || { echo "no results repo at $R (skipped)"; exit 0; }
mkdir -p "$R/logs" "$R/submissions"
cp -f logs/*.log "$R/logs/" 2>/dev/null || true
cp -f outputs/results.tsv outputs/bm25_tuning*.json "$R/" 2>/dev/null || true
cp -f submissions/*.csv "$R/submissions/" 2>/dev/null || true
cd "$R"
git add -A
git -c user.name=sagemaker -c user.email=sagemaker@noreply.local commit -q -m "${1:-update}" || exit 0
git push -q origin HEAD
