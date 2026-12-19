#!/usr/bin/env bash
# Download the fine-tuned checkpoints (GitHub release assets, about 5 GB) into outputs/models/.
# With them in place run_all.sh skips every training step and only runs retrieval, reranking and fusion.
#   bash scripts/download_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${MODEL_URL:-https://github.com/starligdt777/20262R0136DATA30400/releases/download/models-v1}
MODELS=${MODELS:-"bienc_e5b bienc_e5b_r2 bienc_e5l bienc_e5l_r3 bienc_e5l_r4 rr_minilm rr_minilm2"}
mkdir -p outputs/models
for m in $MODELS; do
    if [ -d "outputs/models/$m" ]; then echo "[skip] $m"; continue; fi
    echo "[download] $m"
    curl -fL --retry 3 -o "outputs/models/$m.tar" "$URL/$m.tar"
    tar -xf "outputs/models/$m.tar" -C outputs/models
    rm -f "outputs/models/$m.tar"
done
echo "models are in outputs/models/"
