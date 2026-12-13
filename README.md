# Multilingual Offensive Language Detection (MOLD_DL)

Reimplementation of **Anand et al., "Deep learning and natural language
processing in computation for offensive language detection in online social
networks by feature selection and ensemble classification techniques"**,
*Theoretical Computer Science* 943 (2023) 203–218.

```
raw text → preprocessing → TF-IDF → fuzzy feature selection → CNN features
                                                      ↘
                        ensemble (v4 stacking): XLM-R transformer (default; CNN-BiLSTM fallback) + LinearSVM + ComplementNB + LogisticRegression
                                                      → Offensive / Not offensive
```

## Mapping to the paper (and honest deviations)

| Paper | This repo |
|---|---|
| Collect HASOC 2020 (EN/HI/DE), OLID, CAALDYC | `src/download_data.py` auto-downloads OLID (EN) + a labeled HASOC mirror; official HASOC/CAALDYC files dropped in `data/raw/manual/` are auto-detected |
| Preprocessing: noise removal, filtering, stop-word removal, segmentation | `src/preprocess.py` (NFC normalize, URL→`url`, @user→`user`, hashtag word kept, Unicode tokenization). Stop-words are *not* removed for the DL model — removing them usually hurts; TF-IDF `min_df`/feature selection handles noise instead |
| Fuzzy-based CNN feature selection (Eqs. 1–6) | Eqs. 1–6 need an O(n²) similarity matrix and are not defined for sparse text. Substitute: χ² discriminativeness score → fuzzy membership `1−exp(−score/median)` → keep top-K TF-IDF features, membership-weighted (`src/features.py`). CNN then extracts n-gram features from embeddings (`src/model.py`) |
| Ensemble BiLSTM + Naïve Bayes hybrid SVM | v4: stacking ensemble (logistic meta-learner over transformer/CNN-BiLSTM + calibrated LinearSVC + ComplementNB + LogisticRegression), strategy chosen by 5-fold CV on the **validation** split only (`src/train.py`, `src/classical.py`) |
| Hyperparameters (Table 2): lr 1e-5, Adam ε 1e-8, 3 epochs, max_len 120, grad-norm 1.0, warmup 0.1 | These are transformer fine-tuning values → v4 default DL backend is **XLM-RoBERTa-base** fine-tuned with them (lr default 2e-5, `--tf-lr 1e-5` for the exact paper value). From-scratch CNN-BiLSTM fallback keeps lr 1e-3. max_len 120, ε 1e-8, grad-clip 1.0, warmup 0.1 kept for the transformer |
| Accuracy 94.6% @300 (conference) / 98% (journal), RMSE 42.5–45% | **Expect ≈85–88% pooled held-out** with v4 (estimate until re-run on Lightning; v3-final measured 82.95%). The paper's values are internally inconsistent (94.6% accuracy ⇒ hard-RMSE 23.2%, not 42.5%) and not reproducible on an untouched test set — see `RESULTS_COMPARISON.md`. Probability-RMSE (sqrt-Brier) is now reported alongside macro-F1 (`src/metrics.py`) |
| 80:20 train/val split | 80/10/10 **stratified by language×label**, so test is never used for tuning |

## Run on Lightning AI (GPU)

1. Push this folder to GitHub:
   ```bash
   cd offensive-detection && git init && git add . && git commit -m "MOLD_DL implementation"
   git remote add origin <your-repo-url> && git push -u origin main
   ```
2. On [lightning.ai](https://lightning.ai) create a **Studio** (GPU machine),
   clone your repo, then:
   ```bash
   pip install -r requirements.txt
   python -m src.download_data
   python -m src.train                            # v4 defaults: XLM-R transformer backend
   python -m src.train --dl-backend cnnbilstm     # from-scratch CNN-BiLSTM only (paper flow)
   python -m src.train --tf-lr 1e-5               # exact paper Table 2 LR for the transformer
   python -m src.train --languages en             # quick English-only run
   ```
   `src/train.py` auto-selects CUDA when a GPU is present. A full run on a
   T4/L4 takes minutes; the classical-only smoke run is:
   ```bash
   python -m src.train --skip-dl
   ```
3. Results in `outputs/`: `metrics.json`, `confusion_matrix_ensemble.png`,
   `test_predictions.csv`, `ensemble.pkl`, and DL artifacts (`transformer_dl.pt` + `tokenizer/` for XLM-R, or `best_model.pt` for CNN-BiLSTM). **v4 requires retraining** — old checkpoints use the previous CNN architecture and are skipped with a warning by `predict.py`.
4. Predict on new text:
   ```bash
   python -m src.predict "some text here" --interactive
   ```

## Languages (paper Tables 2–3: EN, HI, DE, ES, BN)

`python -m src.download_data` now fetches all five, matching the paper's
language set (exact paper files where publicly available, documented
substitutes where not):

| Lang | Source in this repo | Rows (approx.) | Note |
|---|---|---|---|
| EN | OLID (HF mirror) | 14,087 | Paper Table 3: 14,100 ✓ |
| HI | HASOC basic mirror (script-detected) | ~1,642 of 4,749 | Paper Table 3 says 8,000; full HASOC-HI via `manual/` below |
| DE | GermEval 2018 official GitHub | 8,407 | Substitute for HASOC-DE (not openly downloadable) |
| ES | HatEval-ES dev (GitHub) | 500 | Small automatic fallback; set `HF_TOKEN` (with access) to auto-download the 29,855-row Spanish superset instead, or drop full HatEval-ES in `manual/` |
| BN | Bengali hate-speech CSV (HF mirror) | 30,000 | Paper Table 3 says 4,000 (Facebook); this source is larger/different domain — disclosed in `RESULTS_COMPARISON.md` |

Bengali (30k) would dominate a pooled run, so cap per language:

```bash
python -m src.train --max-per-language 8000   # all 5 languages, balanced-ish
python -m src.train --languages en hi de      # paper Table 2 (HASOC) subset
python -m src.train --languages en hi de es bn --max-per-language 6000
```

Vocab/feature defaults were raised for 5 languages (`--vocab-size 20000`,
`--feature-k 20000`). Set `HF_TOKEN=...` in the Lightning AI environment to
enable the gated Spanish superset; without it the ES dev fallback is used
and a message says so.

## Getting the official HASOC 2020 / CAALDYC files (optional)

HASOC 2020 EN/HI/DE and CAALDYC are not openly downloadable. If you obtain
them (shared-task organizers / Kaggle), save as `data/raw/manual/hasoc_en.csv`,
`hasoc_hi.csv`, `hasoc_de.csv` — any of these column styles work:
`subtask_a`/`binary class` labels (`OFF`/`HOF` → offensive, `NOT` → not),
text in `tweet`/`cleaned_tweet`/`rawtweets`/`text`. Then re-run
`python -m src.download_data` (manual files are merged, de-duplicated).

Note: the HuggingFace `pranjali94/HASOC2020_Roman` mirror contains **no
labels**, so it is deliberately not used as a supervised source.

## Local (laptop, CPU-only) run

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.download_data
python -m src.train --skip-dl        # seconds; check the baseline score first
python -m src.train --epochs 3       # full DL run, ~30–60 min on 6 cores
python tests/test_smoke.py
```

## Layout

```
src/download_data.py  OLID + HASOC mirror -> data/processed/all.csv
src/preprocess.py     cleaning, tokenization, label/language normalization
src/features.py       TF-IDF + fuzzy chi-square feature selection, DL vocab selection
src/dataset.py        vocabulary + PyTorch dataset
src/model.py          CNN (kernels 3/4/5) -> BiLSTM (packed, masked attention pooling) + classifier
src/transformer_model.py  XLM-RoBERTa fine-tuning (default DL backend, v4)
src/classical.py      calibrated LinearSVM (C tuned on val) + ComplementNB + LogisticRegression + stacking
src/train.py          split -> train everything -> choose ensemble on val -> test metrics (once)
src/predict.py        load bundle, classify new text
src/metrics.py        accuracy/precision/recall/F1 (macro + offensive), confusion matrix
tests/test_smoke.py   preprocessing + model-shape tests
```
