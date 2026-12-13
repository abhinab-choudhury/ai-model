#!/usr/bin/env bash
# One-shot pipeline: download -> train -> report. Usage: ./run_all.sh [extra train.py args...]
set -euo pipefail
cd "$(dirname "$0")"
python -m src.download_data
python -m src.train "$@"
echo "Done. See outputs/metrics.json"
