# Multilingual Offensive Language Detection (MOLD_DL)

Reimplementation of **Anand et al., "Deep learning and natural language
processing in computation for offensive language detection in online social
networks by feature selection and ensemble classification techniques"**,
*Theoretical Computer Science* 943 (2023) 203–218.

```
raw text → preprocessing → TF-IDF → fuzzy feature selection → CNN features
                                                      ↘
                        ensemble: CNN-BiLSTM + LinearSVM(calibrated) + ComplementNB
                                                      → Offensive / Not offensive
```

## Mapping to the paper (and honest deviations)

| Paper | This repo |
|---|---|
| Collect HASOC 2020 (EN/HI/DE), OLID, CAALDYC | `src/download_data.py` auto-downloads OLID (EN) + a labeled HASOC mirror; official HASOC/CAALDYC files dropped in `data/raw/manual/` are auto-detected |
| Preprocessing: noise removal, filtering, stop-word removal, segmentation | `src/preprocess.py` (NFC normalize, URL→`url`, @user→`user`, hashtag word kept, Unicode tokenization). Stop-words are *not* removed for the DL model — removing them usually hurts; TF-IDF `min_df`/feature selection handles noise instead |
| Fuzzy-based CNN feature selection (Eqs. 1–6) | Eqs. 1–6 need an O(n²) similarity matrix and are not defined for sparse text. Substitute: χ² discriminativeness score → fuzzy membership `1−exp(−score/median)` → keep top-K TF-IDF features, membership-weighted (`src/features.py`). CNN then extracts n-gram features from embeddings (`src/model.py`) |
| Ensemble BiLSTM + Naïve Bayes hybrid SVM | Soft-voting ensemble of CNN-BiLSTM + calibrated LinearSVC + ComplementNB; weights tuned on the **validation** split (`src/train.py`) |
| Hyperparameters (Table 1): lr 1e-5, Adam ε 1e-8, 3 epochs, max_len 120 | max_len 120 kept. lr 1e-5 is a BERT fine-tuning value; this from-scratch model uses lr 1e-3, 5 epochs + early stopping |
| Accuracy 98%, precision 95%, recall 90%, F1 92.5%, RMSE 45% on Tesla K80 | **Expect ≈78–85%** (realistic HASOC/OLID range). RMSE is not meaningful for hard classification and is replaced by macro-F1 + confusion matrix + per-language metrics (`src/metrics.py`) |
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
   python -m src.train                            # defaults: 12 epochs (see RESULTS_COMPARISON.md)
   python -m src.train --languages en             # quick English-only run
   ```
   `src/train.py` auto-selects CUDA when a GPU is present. A full run on a
   T4/L4 takes minutes; the classical-only smoke run is:
   ```bash
   python -m src.train --skip-dl
   ```
3. Results in `outputs/`: `metrics.json`, `confusion_matrix_ensemble.png`,
   `test_predictions.csv`, `best_model.pt`, `ensemble.pkl`.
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
src/model.py          CNN (kernels 3/4/5, max-pool) + BiLSTM + classifier
src/classical.py      calibrated LinearSVM + ComplementNB
src/train.py          split -> train everything -> tune ensemble on val -> test metrics
src/predict.py        load bundle, classify new text
src/metrics.py        accuracy/precision/recall/F1 (macro + offensive), confusion matrix
tests/test_smoke.py   preprocessing + model-shape tests
```
