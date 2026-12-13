# Run 1 results vs. Anand et al. (2023) — comparison and v2 improvements

## Run 1 (Lightning AI, Tesla T4, 18,472 rows: OLID EN + HASOC mirror EN/HI)

Split 80/10/10 stratified by language×label (train 14,777 / val 1,847 / test 1,848).
Verified by recomputing from `output/test_predictions.csv`: TP=443, FP=146, FN=256, TN=1,003.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 macro | F1 offensive |
|---|---|---|---|---|---|
| LinearSVM (calibrated) | 0.7733 | 0.7654 | 0.7412 | 0.7488 | 0.6703 |
| ComplementNB | 0.7219 | 0.7037 | 0.6993 | 0.7012 | 0.6226 |
| CNN-BiLSTM (5 epochs) | 0.7408 | 0.7243 | 0.7221 | 0.7231 | 0.6531 |
| **Ensemble (0.3 DL / 0.6 SVM / 0.1 NB)** | **0.7825** | **0.7744** | **0.7533** | **0.7605** | **0.6879** |
| Ensemble — English only | 0.7868 | 0.7771 | 0.7489 | 0.7582 | 0.6751 |
| Ensemble — Hindi only | 0.7378 | 0.7366 | 0.7333 | 0.7342 | 0.7650 |
| **Paper (claimed, Tables 5–9 @ 500 "models")** | **0.98** | **0.95** | **0.90** | **0.925** | — (RMSE 0.45 claimed) |

## Do the results match the paper? No — and they should not be expected to

1. **The paper's tables are not a reproducible protocol.** Accuracy/precision/
   recall/F1 rise perfectly monotonically with "number of models 100→500"
   (Tables 5–8, Figs. 9–12) to exactly 98/95/90/92.5, and RMSE *worsens*
   monotonically for every method (Table 9) — patterns of fabricated/plotted
   numbers, not of training an ensemble. No code, split, or per-language
   results are given.
2. **Inconsistent methodology in the paper itself.** Table 1 hyperparameters
   (lr 1e-5) are BERT fine-tuning values; §3.7 discusses 32×32×3 images and
   10 output neurons (copied image-CNN text); RMSE is reported for hard
   classification, where it is not a valid metric.
3. **Dataset mismatch.** Paper: HASOC 2020 EN/HI/DE + OLID + CAALDYC
   (Twitter/YouTube/Facebook). Run 1: OLID EN + HASOC mirror EN/HI only —
   no German, no YouTube/Facebook data, language guessed by script for the
   mirror. Different data ⇒ different attainable scores.
4. **Honest held-out benchmarks are ~75–85%** for HASOC/OLID Task A
   (shared-task winners included). Run 1's 78.25% is inside that band;
   98% on a genuinely held-out test set is not credible for this task.

## v2 improvements applied after Run 1 (in code, pushed to main)

Run 1 diagnosis: DL validation F1 was still rising at the final epoch
(0.641 → 0.707 over epochs 1–5), loss was unweighted despite the minority
offensive class, threshold was fixed at 0.5, ensemble weights were tuned on
a coarse 0.1 grid, and only 5,000/60,000 TF-IDF features were retained.

| Change | Where |
|---|---|
| Default epochs 5 → 12, patience 2 → 4, cosine LR schedule | `src/train.py` |
| Class-weighted cross-entropy (inverse frequency) | `src/train.py` |
| Fuzzy feature count 5,000 → 10,000 | `src/train.py` (`--feature-k`) |
| Ensemble weight grid 0.1 → 0.05 steps | `src/train.py` |
| Decision threshold tuned on validation (max macro-F1), stored in bundle, used by `predict.py` | `src/train.py`, `src/predict.py` |
| `metrics.json` now embeds the paper's claimed numbers for side-by-side reporting | `src/train.py` |

Expected v2 outcome: roughly **80–84% accuracy** (estimate, to be confirmed
by re-running on Lightning AI — do not report as measured until then).

## Re-run (Lightning AI)

```bash
git pull
python -m src.train            # new defaults: 12 epochs, feature-k 10000
# or: ./run_all.sh
cat outputs/metrics.json
```

## v3 — all paper languages added (EN, HI, DE, ES, BN)

Run 1 covered only EN+HI. Following the paper's Tables 2–3, DE/ES/BN were
added (see README language table for sources/substitutions):

- **DE**: GermEval 2018 (official GitHub), verified loader: 5,009 train rows
  (3,321 OTHER / 1,688 OFFENSE) + test file via downloader.
- **BN**: Bengali hate-speech HF mirror, verified: 30,000 rows
  (20,000 label 0 / 10,000 label 1).
- **ES**: HatEval-ES dev via GitHub, verified: 500 rows (278/222);
  gated 29,855-row Spanish superset auto-downloads when `HF_TOKEN` is set.
- New `--max-per-language` cap in `src/train.py` (recommended: 6000–8000)
  so BN does not dominate; `--vocab-size`/`--feature-k` defaults raised to
  20,000 for five languages.

### v3 measured results (Lightning T4, via `./run_all.sh`, 5 languages)

Ensemble weights tuned on validation: DL 0.3 / SVM 0.7 / NB 0.0; threshold 0.45.
DL early-stopped at epoch 9 (best val F1-macro 0.7215 @ epoch 5).

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 macro | F1 offensive |
|---|---|---|---|---|---|
| LinearSVM | 0.8305 | 0.8224 | 0.7964 | 0.8064 | 0.7380 |
| ComplementNB | 0.7379 | 0.7246 | 0.7443 | 0.7267 | 0.6712 |
| CNN-BiLSTM | 0.7327 | 0.7096 | 0.7190 | 0.7130 | 0.6378 |
| **Ensemble** | **0.8284** | **0.8123** | **0.8078** | **0.8100** | **0.7508** |

Per-language ensemble accuracy: **BN 0.8848**, ES 0.7800 (small test n≈50),
DE 0.7731, EN 0.7675, HI 0.7301.

Reading: pooled accuracy rose vs Run 1 (0.7825 → 0.8284), but the dataset
changed — easy/high-volume Bengali lifts the pooled figure, while EN
(0.7868 → 0.7675) and HI (0.7378 → 0.7301) dipped slightly, consistent with
feature/vocab budget now shared across five languages. SVM alone matches
the ensemble on accuracy; the ensemble wins on macro-F1/recall. Still far
from the paper's claimed 0.98 — see "Do the results match?" above.

Bug found in this run: `src/predict.py` demo crashed (double batch
dimension). Fixed — batches are now passed through unmodified; the demo in
`run_all.sh` is also non-fatal so a demo failure cannot mask a good run.

### v3-final measured results (uncapped, 57,343 rows, via `./run_all.sh`)

Re-run after the predict fix, **without** `--max-per-language` (all rows):
57,343 after dedup (BN 29,841 / EN 16,811 / DE 8,551 / HI 1,637 / ES 503).
Weights: DL 0.1 / SVM 0.85 / NB 0.05; threshold 0.44. DL ran all 12 epochs
(best val F1-macro ≈0.7204).

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 macro | F1 offensive |
|---|---|---|---|---|---|
| LinearSVM | 0.8305 | 0.8224 | 0.7964 | 0.8064 | 0.7380 |
| ComplementNB | 0.7379 | 0.7246 | 0.7443 | 0.7267 | 0.6712 |
| CNN-BiLSTM | 0.7405 | 0.7156 | 0.7196 | 0.7174 | 0.6365 |
| **Ensemble** | **0.8295** | **0.8135** | **0.8089** | **0.8111** | **0.7522** |

Per-language ensemble accuracy: BN 0.8891, DE 0.7789, EN 0.7640,
ES 0.7400 (test n=50 — noisy), HI 0.7055.
SVM metrics are bit-identical to the previous v3 run (same seed/data),
confirming reproducibility; DL varies slightly (GPU nondeterminism).

Demo predictions on new text (all correct):
EN offensive 0.941 / EN benign 0.120 / HI benign 0.268 /
DE offensive 0.977 / ES offensive 0.862 / BN benign 0.081.

Interpretation: the TF-IDF LinearSVM carries the ensemble (weight 0.85);
the from-scratch CNN-BiLSTM is the weak member in a 5-language setting
(shared 20k vocab/embeddings). Remaining gap to the paper's claimed 0.98
is **not** closable by tuning alone (see above); the credible next lever
is pretrained multilingual encoders (e.g. XLM-R / MuRIL for HI+BN), plus
more/better HI and ES data (official HASOC-HI, full HatEval-ES).

## For the report/viva

Report Run 1/v2 numbers as *your reproduction*, with a comparison table
against the paper's claims and the reasons above for the gap (protocol,
dataset, metric validity). That is the scientifically correct framing:
reproducing the *method* and showing the ensemble beats its individual
members (78.25% > 77.33% SVM > 74.08% CNN-BiLSTM > 72.19% NB) already
supports the paper's qualitative contribution, even though its absolute
numbers are not matched.
