#!/usr/bin/env bash
# =============================================================================
# MOLD_DL — one-command pipeline: pull -> install -> download -> train -> report
#
# Usage:
#   ./run_all.sh                                   # full 5-language run (defaults)
#   ./run_all.sh --languages en hi de              # paper Table 2 subset
#   ./run_all.sh --max-per-language 8000           # balanced pooled run
#   ./run_all.sh --epochs 12 --feature-k 20000     # any src/train.py args pass through
#   ./run_all.sh --quick                           # fast smoke run: classical only, EN
#   ./run_all.sh --skip-install --skip-download    # reuse env + cached data
#   HF_TOKEN=hf_xxx ./run_all.sh                   # enable gated Spanish superset
#
# Env knobs: PYTHON=python3  SKIP_INSTALL=1  SKIP_DOWNLOAD=1  NO_PULL=1  DEMO=0
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
QUICK=0
TRAIN_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --quick)          QUICK=1 ;;
    --skip-install)   SKIP_INSTALL=1 ;;
    --skip-download)  SKIP_DOWNLOAD=1 ;;
    --no-pull)        NO_PULL=1 ;;
    --demo)           DEMO=1 ;;
    --no-demo)        DEMO=0 ;;
    *)                TRAIN_ARGS+=("$arg") ;;
  esac
done
SKIP_INSTALL="${SKIP_INSTALL:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
NO_PULL="${NO_PULL:-0}"
DEMO="${DEMO:-1}"

banner() { printf '\n===== %s =====\n' "$*"; }

# --- 0. update code ----------------------------------------------------------
if [ "$NO_PULL" = "0" ] && [ -d .git ]; then
  banner "0/4 Pulling latest code (git pull --ff-only)"
  git pull --ff-only || echo "  (pull skipped/failed — continuing with local code)"
else
  banner "0/4 Pull skipped"
fi

# --- 1. dependencies ---------------------------------------------------------
if [ "$SKIP_INSTALL" = "1" ]; then
  banner "1/4 Install skipped (--skip-install)"
else
  banner "1/4 Installing dependencies ($PYTHON)"
  "$PYTHON" --version
  "$PYTHON" -m pip install --quiet --upgrade pip
  "$PYTHON" -m pip install --quiet -r requirements.txt
  "$PYTHON" -c "import torch, sklearn, pandas; print('  torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
fi

# --- 2. data -----------------------------------------------------------------
if [ "$SKIP_DOWNLOAD" = "1" ]; then
  banner "2/4 Download skipped (--skip-download)"
else
  banner "2/4 Downloading datasets (EN/HI/DE/ES/BN -> data/processed/all.csv)"
  "$PYTHON" -m src.download_data
fi
[ -f data/processed/all.csv ] || { echo "ERROR: data/processed/all.csv not found. Run without --skip-download first."; exit 1; }

# --- 3. train ----------------------------------------------------------------
if [ "$QUICK" = "1" ]; then
  banner "3/4 Quick run: classical baselines only, English"
  "$PYTHON" -m src.train --skip-dl --languages en "${TRAIN_ARGS[@]}"
else
  banner "3/4 Training ensemble (args: ${TRAIN_ARGS[*]:-defaults})"
  "$PYTHON" -m src.train "${TRAIN_ARGS[@]}"
fi

# --- 4. report + demo --------------------------------------------------------
banner "4/4 Results"
echo "--- outputs/metrics.json ---"
cat outputs/metrics.json
echo
echo "Artifacts: outputs/metrics.json  outputs/confusion_matrix_ensemble.png"
echo "           outputs/test_predictions.csv  outputs/ensemble.pkl  outputs/best_model.pt"

if [ "$DEMO" = "1" ] && [ -f outputs/ensemble.pkl ]; then
  banner "Demo predictions (trained model, new text)"
  "$PYTHON" -m src.predict \
    "you are an idiot and everyone hates you" \
    "have a great day, see you tomorrow" \
    "तुम बहुत अच्छे हो" \
    "du bist ein Idiot" \
    "eres un idiota" \
    "তুমি খুব ভালো" || echo "WARNING: demo prediction failed (training artifacts above are unaffected)"
fi

banner "DONE"
echo "Re-run anytime. Logs/artifacts stay in outputs/ (git-ignored except output/)."
