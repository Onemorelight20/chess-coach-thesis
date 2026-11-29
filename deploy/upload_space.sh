#!/usr/bin/env bash
# Завантажує мінімальний набір файлів застосунку в Hugging Face Space одним комітом.
# Використання: deploy/upload_space.sh <hf-користувач>/<назва-space>
set -euo pipefail
SPACE="${1:?Використання: deploy/upload_space.sh <hf-користувач>/<назва-space>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp "$ROOT/app.py" "$ROOT/Dockerfile" "$ROOT/requirements-deploy.txt" "$ROOT/sample_test.pgn" "$STAGE/"
cp "$ROOT/deploy/space_README.md" "$STAGE/README.md"
rsync -a --exclude '__pycache__' "$ROOT/src/" "$STAGE/src/"
mkdir -p "$STAGE/data"
cp "$ROOT/data/puzzles.parquet" "$STAGE/data/"

hf upload "$SPACE" "$STAGE" . --repo-type=space \
  --commit-message="Deploy $(git -C "$ROOT" rev-parse --short HEAD)"
