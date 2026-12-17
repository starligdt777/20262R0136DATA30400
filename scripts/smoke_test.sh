#!/usr/bin/env bash
# Quick end-to-end check of every GPU stage on tiny subsets (a few minutes). Run once on a new machine.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=42

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", "transformers", transformers.__version__)
EOF

# BM25 runs are real (CPU, ~2 min) and are reused by later stages
[ -f outputs/runs/bm25/test.npz ] || python -m src.bm25 --splits train dev test

python -m src.dense --model intfloat/e5-base-v2 --name e5b_zs --aggs concat mean max --splits dev --limit 64
python -m src.train_biencoder --init intfloat/e5-base-v2 --out outputs/models/debug_bienc \
    --limit 256 --max_steps 4 --bs 16 --log_every 1
python -m src.dense --model outputs/models/debug_bienc --name bienc --splits dev --limit 64
python -m src.train_reranker --cand_run bm25 --out outputs/models/debug_rr --limit 64 --max_steps 4 --bs 4 --log_every 1
python -m src.rerank --model outputs/models/debug_rr --cand_run bm25 --name rr --splits dev --limit 32 --depth 20
python -m src.fuse --runs bm25 --name debug-fuse --splits dev
echo "smoke test OK"
