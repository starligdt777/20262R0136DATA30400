#!/usr/bin/env bash
# Upload the trained models and the dev run files as assets of a GitHub release: the external storage that
# README.md links to and scripts/download_models.sh reads. Run once on the training machine:
#   bash sagemaker/upload_models.sh
# Needs a GitHub token that can write to the repository: GITHUB_TOKEN, or the stored git credentials.
# Finished assets are skipped, so the script can simply be run again after a failure.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
REPO=${GITHUB_REPO:-starligdt777/20262R0136DATA30400}
TAG=${TAG:-models-v1}
MODELS=${MODELS:-"bienc_e5b bienc_e5b_r2 bienc_e5l bienc_e5l_r3 bienc_e5l_r4 rr_minilm rr_minilm2"}
CRED=${CRED_FILE:-/home/ec2-user/SageMaker/.git-credentials}
TOKEN=${GITHUB_TOKEN:-$(sed -nE 's#^https://[^:/]+:([^@]+)@github\.com.*#\1#p' "$CRED" 2>/dev/null | head -n 1 || true)}
[ -n "$TOKEN" ] || { echo "no GitHub token found: set GITHUB_TOKEN"; exit 1; }
API=https://api.github.com/repos/$REPO
TMP=outputs/upload
mkdir -p "$TMP"

api() { curl -sS -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" "$@"; }
field() { $PY -c "import json, sys; print(json.load(sys.stdin).get('$1', ''))" 2>/dev/null || true; }

rel=$(api "$API/releases/tags/$TAG")
id=$(echo "$rel" | field id)
if [ -z "$id" ]; then
    body="Fine-tuned checkpoints for run_all.sh (see README.md). Unpack each <model>.tar into outputs/models/."
    rel=$(api -X POST "$API/releases" -d "{\"tag_name\": \"$TAG\", \"name\": \"Trained models\", \"body\": \"$body\"}")
    id=$(echo "$rel" | field id)
fi
[ -n "$id" ] || { echo "could not open release $TAG of $REPO (token without write access?): $rel"; exit 1; }
echo "release $TAG of $REPO (id $id)"

upload() {
    local f=$1 name code info
    name=$(basename "$f")
    # an asset left by an interrupted upload has to be deleted before the name can be used again
    info=$(api "$API/releases/$id/assets?per_page=100" | $PY -c "
import json, sys
for a in json.load(sys.stdin):
    if a['name'] == '$name':
        print(a['id'], a['state'])")
    if [ -n "$info" ]; then
        if [ "${info#* }" = uploaded ]; then echo "[skip] $name"; return 0; fi
        api -X DELETE "$API/releases/assets/${info%% *}" > /dev/null
    fi
    echo "[upload] $name ($(du -h "$f" | cut -f1))"
    code=$(curl -sS -o "$TMP/response.json" -w '%{http_code}' -X POST \
        -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/octet-stream" \
        --data-binary @"$f" "https://uploads.github.com/repos/$REPO/releases/$id/assets?name=$name")
    [ "$code" = 201 ] || { echo "upload of $name failed (HTTP $code): $(cat "$TMP/response.json")"; return 1; }
}

for m in $MODELS; do
    [ -d "outputs/models/$m" ] || { echo "missing outputs/models/$m"; exit 1; }
    tar -cf "$TMP/$m.tar" -C outputs/models "$m"
    upload "$TMP/$m.tar"
    rm -f "$TMP/$m.tar"
done

# dev rankings of every run and the metric log: small, and enough to redo the analysis without a GPU
tar -czf "$TMP/runs_dev.tar.gz" outputs/results.tsv outputs/runs/*/dev.npz
upload "$TMP/runs_dev.tar.gz"
rm -f "$TMP/runs_dev.tar.gz" "$TMP/response.json"
echo "done: https://github.com/$REPO/releases/tag/$TAG"
