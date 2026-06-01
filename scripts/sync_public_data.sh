#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

python -m src.data_pipeline.sync_public_data \
  --raw-dir data/raw \
  --chembl-limit 20 \
  --include-pubchem \
  --pubchem-limit 10 \
  --timeout 120 \
  --retries 2
