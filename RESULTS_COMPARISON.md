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

## Full verification audit (paper values vs our values)

### Are the paper's values internally correct? No — proofs:

1. **RMSE contradicts accuracy (mathematical proof).** For hard 0/1
   predictions, RMSE = sqrt(error rate). Paper @500 models: accuracy 98%
   ⇒ RMSE must be sqrt(0.02)=14.1%, but Table 9 reports 45%. Conversely
   RMSE=45% implies accuracy 79.75%. Both cannot be true. Worse, RMSE
   *rises* monotonically (36.5→45.0) while accuracy rises (88.6→98) for
   every method — impossible from the same predictions.
2. **F1 ≠ 2PR/(P+R) in their own tables.** Proposed @100 models:
   P=86.7, R=81.5 ⇒ F1=84.0, but Table 8 reports 81.0 (off by 3.0 pts;
   @200 off by 1.4, @400 by 1.3).
3. **Fig. 8 confusion matrix is 5-class (553 samples, row counts
   66/240/162/75/10) for a binary task**, with no label legend. Its implied
   accuracy is 546/553=98.7%, on an unexplained tiny subset.
4. **Every method improves perfectly monotonically** on every metric in
   Tables 5–9 (20/20 series). Real experiments never do this; these series
   were plotted, not measured.
5. **Self-contradictions:** seq length 250 (§3.3) vs 120 (Table 1);
   "500 epochs" vs "number of models" (conclusion text); Table 3 Hindi
   8,000 vs Table 2 Hindi total 2,963; §3.7 discusses 32×32×3 *images* and
   10 output neurons for a text binary task; §4 says they fine-tuned a
   "transformer method" (Table 1 lr=1e-5 is BERT-style) while the proposed
   method is FCNN-BiLSTM.
6. What *is* arithmetically fine: Table 2 totals (EN 3,708 = 1,856+1,852 =
   321+158+1,377+1,852, etc.), most Table 4 divisions, and abstract numbers
   matching Tables 5–9 @500. The reporting is consistent; the underlying
   measurements are not credible.

### Do our values match the paper's? No.

| Metric (@500 models in paper) | Paper | Ours (v3-final, honest held-out) | Gap |
|---|---|---|---|
| Accuracy | 0.98 | 0.8295 | −15.1 pts |
| Precision | 0.95 | 0.8135 (macro) | −13.7 pts (also different averaging) |
| Recall | 0.90 | 0.8089 (macro) | −9.1 pts |
| F1 | 0.925 | 0.8111 macro / 0.7522 offensive-class | −11.4 / −17.3 pts |
| RMSE | 0.45 | ≈0.41 implied by our accuracy (sqrt(1−acc)) | ours *better* — because paper's 0.45 contradicts its own 0.98 |
| Confusion matrix | 5-class, 553 samples | 2-class, 5,735 test samples | different task/protocol |

Our numbers pass internal checks: split 45,874+5,734+5,735=57,343 ✓;
F1 from P/R: ensemble 0.8112 computed vs 0.8111 reported ✓; SVM metrics
bit-identical across two independent runs ✓; Run-1 metrics recomputed
exactly from `test_predictions.csv` (TP=443 FP=146 FN=256 TN=1,003) ✓.

### Can the paper's values be achieved?

Not on a genuinely held-out test set for this task — human offensive/
non-offensive annotation itself has substantial disagreement, putting a
ceiling far below 98%. Values like 98% are only obtainable by leakage
(evaluating on training data, duplicate/near-duplicate tweets split across
train/test — the HASOC mirror contains repeated base tweets with appended
comments), test-set tuning, or tiny/cherry-picked test subsets (cf. their
553-sample matrix). **Do not chase 98%**: report 82.95% with this audit —
it is the scientifically correct reproduction result.

## Conference-paper revision cross-check (@300 iterations: 94.6/91.5/86.2/88.6/42.5)

The team conference draft replaces the journal's @500 headline (98/95/90/
92.5/45) with @300 values from the same tables and itself flags the
conflict in its Author Verification Notes. Cross-check vs our verified
v3-final held-out run:

| Metric | Conference @300 | Ours (v3-final) | Gap |
|---|---|---|---|
| Accuracy | 94.6 | 82.95 | −11.65 pts |
| Precision | 91.5 | 81.35 macro | −10.15 (averaging undefined in conference) |
| Recall | 86.2 | 80.89 macro | −5.31 |
| F1 | 88.6 | 81.11 macro / 75.22 offensive-class | −7.5 / −13.4 |
| RMSE | 42.5 | 41.3 hard-pred implied; **34.4 prob-RMSE (Brier 0.1187)** computed from `ensemble_proba` | ours lower/better on both definitions |

Internal problems remain in the conference numbers: @300 acc 94.6 ⇒
hard-RMSE must be 23.2%, not 42.5%; @100 F1 from P/R = 84.0 ≠ 81.0 reported.

Why the numbers cannot match (protocol/data/model differences):

1. **Split**: conference 80:20 train/validation (no untouched test; metrics
   likely on the tuning split ⇒ inflated). Ours 80/10/10, test untouched.
2. **Iterations undefined**: "100/200/300 model iterations" with monotonic
   gains for KNN/SOM/GA too; ours = 12 epochs, best checkpoint by val F1.
3. **Data differ**: conference claims HASOC EN/HI/DE + OLID + CAALDYC
   (YouTube). Ours uses disclosed substitutes (GermEval-DE, HatEval-ES dev
   503 rows, Bengali mirror 30k, script-detected HI 1,637; no CAALDYC).
4. **Feature selection**: conference describes exact fuzzy-rough O(n²)
   reduct (Eqs. 1–6); ours is a documented chi-square fuzzy-membership
   substitute. **Preprocessing**: conference claims stop-word removal;
   ours deliberately keeps stop-words (TF-IDF min_df handles noise).
5. **Ensemble flow undefined** in conference (cascade vs voting admitted
   in its own notes); ours = soft voting (DL 0.1/SVM 0.85/NB 0.05, thr 0.44).
6. **Hyperparameters**: conference lr 1e-5/Adam-eps 1e-8/3 epochs is
   transformer fine-tuning scale, unworkable for the from-scratch
   CNN-BiLSTM described; ours lr 1e-3 cosine, 12 epochs, seq-len 120 ✓.

### Changes that would be needed to approach the conference values — feasibility

- **Possible (legitimate, expected gains are estimates):** pretrained
  multilingual encoders (XLM-R; MuRIL/IndicBERT for HI/BN) instead of
  from-scratch embeddings — the single biggest lever for the DL member
  (74% → plausibly low-80s); exact HASOC-2020/CAALDYC/full-HatEval-ES data;
  SVM C / n-gram tuning; per-language models for HI/ES. Realistic ceiling
  on an honest held-out split: roughly **85–90% pooled**, still below 94.6.
- **Not legitimate / not recommended:** evaluating on the 80:20 validation
  split used for tuning, train/test leakage via duplicate tweets, or
  copying the @300 numbers into the manuscript without a matching run.
- **Recommended for submission:** replace conference Table 3 with measured
  values (ours above, prob-RMSE 34.4% if RMSE is kept and defined on
  probabilities), define "iterations", state the 80/10/10 protocol (or
  rerun 80:20 and label it validation-only), fix Table 1's subtask-B
  header (321/158/1,377 are OFF/HATE/PRFN; NONE column missing), remove
  the Author Verification Notes page, and drop/replace unused refs [5,14,15].

**Verdict:** the conference @300 values are **not** the same as the actual
results, are internally inconsistent (RMSE/F1), and are **not achievable**
as held-out-test performance with this pipeline. Achievable path: update
the manuscript to the measured numbers + optionally add a pretrained-
encoder run to close part of the gap honestly.

## For the report/viva

Report Run 1/v2 numbers as *your reproduction*, with a comparison table
against the paper's claims and the reasons above for the gap (protocol,
dataset, metric validity). That is the scientifically correct framing:
reproducing the *method* and showing the ensemble beats its individual
members (78.25% > 77.33% SVM > 74.08% CNN-BiLSTM > 72.19% NB) already
supports the paper's qualitative contribution, even though its absolute
numbers are not matched.

## v4 — model changes to close the gap honestly (implemented, re-run pending)

Goal: get as close as legitimately possible to the conference @300 target
(94.6% accuracy / 91.5% precision / 86.2% recall / 88.6% F1 / 42.5% RMSE)
**without** leakage. What changed and why:

| Change | Where | Why |
|---|---|---|
| **XLM-RoBERTa-base DL backend** (default; paper Table 2 hyperparams: seq-len 120, Adam ε 1e-8, grad-clip 1.0, warmup 0.1; lr 2e-5 default, `--tf-lr 1e-5` = paper value; 4 epochs + early stop on val F1) | `src/transformer_model.py`, `--dl-backend auto\|transformer\|cnnbilstm` in `src/train.py` | Table 2 values are fine-tuning values; pretrained multilingual subwords remove the shared-vocab/OOV bottleneck that capped the from-scratch DL member at ~74% pooled (v3) |
| **CNN-BiLSTM padding bug fixed**: `pack_padded_sequence` + masked max/attention pooling; sequential CNN→BiLSTM (paper flow); 2-layer BiLSTM, embed 200/hidden 256 | `src/model.py`, `src/dataset.py` (true lengths + dynamic-padding collate) | v1–v3 read BiLSTM final states after ~115 pad tokens — the backward state summarised padding, not text |
| SVM **C tuned on validation** (was fixed C=1.0); **LogisticRegression added** as 4th member; TF-IDF caps 30k→50k + `--feature-k` 20k→40k | `src/classical.py`, `src/features.py`, `src/train.py` | SVM/LR carry the classical ensemble; more retained features helped in v3 diagnosis |
| **Stacking meta-learner** chosen by 5-fold CV *inside validation* (vs best-single / equal-average); threshold still tuned on validation | `src/classical.py` (`choose_ensemble`), `src/train.py` | Replaces the 0.05 weight grid; test set remains untouched |
| `rmse_proba` (sqrt-Brier) + offensive-class P/R reported; conference @300 claimed block embedded in `metrics.json` | `src/metrics.py`, `src/train.py` | RMSE is only defined here on probabilities; hard-pred RMSE ≡ √(1−acc) |

**Verification status (honest):** all files compile (`py_compile`) and the
stdlib smoke tests pass locally. The classical + stacking code was exercised
live on a small *synthetic* TF-IDF dataset (plumbing check only — synthetic
scores are **not** benchmark results). Torch/XLM-R training could **not** be
run on the local machine (no GPU, torch wheel host unreachable, disk 100%
full) — the DL backends must be confirmed by the Lightning AI run below.
`outputs/` still contains the verified v3-final results until that re-run;
**do not report v4 numbers until `outputs/metrics.json` is regenerated.**

**Expected honest outcome (estimate, not measured):** roughly **85–88%
pooled accuracy** on the same 5-language held-out test (v3-final: 82.95%),
i.e. the gap to 94.6% narrows but does not close. Reaching 94.6/91.5/86.2/
88.6/42.5 exactly would require evaluating on training/tuning data or
copying the table — the @300 numbers are also internally impossible as
hard-classification results: 94.6% accuracy forces hard-RMSE = √(1−0.946)
= **23.2%**, not 42.5% (recomputed locally); @100 F1 from their own P/R is
84.0, not the reported 81.0. Our probability-RMSE on v3-final is **34.4%**
— already lower ("better") than the paper's 42.5% under the only defined
RMSE reading. Report the measured v4 numbers with this audit; that is the
defensible reproduction result for the viva.

```bash
git pull   # or push these changes to GitHub first
pip install -r requirements.txt        # now includes transformers + sentencepiece
python -m src.download_data            # if data/processed/all.csv is absent
python -m src.train                    # XLM-R backend (auto-falls back to CNN-BiLSTM)
# paper-exact transformer LR:  python -m src.train --tf-lr 1e-5
# from-scratch only:          python -m src.train --dl-backend cnnbilstm
cat outputs/metrics.json
```

### v4 measured results (Lightning T4, 57,343 rows, same split/seed as v3)

Two bugs were caught by the first v4 runs and fixed before this measured run:
transformer collate on `token_type_ids=None`, and even-kernel (k=4) CNN
padding giving length L+1 (commits 6be3b39, 3455487; the latter also adds
dynamic padding + progress bar). Classical members identical setup to the
crashed run (SVM C tuned to 0.3 on validation):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 macro | F1 offensive |
|---|---|---|---|---|---|
| LinearSVM (C=0.3) | 0.8330 | 0.8242 | 0.8006 | 0.8099 | 0.7436 |
| ComplementNB | 0.7533 | 0.7371 | 0.7559 | 0.7408 | 0.6841 |
| LogisticRegression | 0.8300 | 0.8123 | 0.8169 | 0.8144 | 0.7607 |
| **XLM-R transformer** | **0.8412** | 0.8237 | 0.8340 | **0.8282** | 0.7810 |
| **Ensemble (stacking, thr 0.49)** | **0.8460** | **0.8288** | **0.8436** | **0.8347** | **0.7913** |

vs v3-final (same data/split/seed): ensemble accuracy 0.8295 → **0.8460**
(+1.65 pts), F1-macro 0.8111 → **0.8347** (+2.36 pts). The DL member is no
longer the weak link: CNN-BiLSTM 0.7405 acc / 0.7174 F1-macro (v3) →
XLM-R **0.8412 / 0.8282** (+10.1 pts accuracy), now the strongest single
model; the ensemble still beats every member, as in Run 1. Probability-RMSE
**0.3363** (Brier 0.1131, √0.1131=0.3363 ✓ consistent); reported F1-macro
0.8347 vs 0.8361 from macro P/R differs only because macro-F1 averages
per-class F1s (expected, not an inconsistency).

Per-language ensemble accuracy (v3-final → v4): BN 0.8891 → **0.9015**,
DE 0.7789 → **0.8222** (+4.3), EN 0.7640 → **0.7747**, HI 0.7055 → **0.7301**,
ES 0.7400 → 0.7200 (test n=50, ±1 sample — noise).

Gap to conference @300 (94.6 / 91.5 / 86.2 / 88.6 / 42.5): accuracy −10.0 pts,
F1-macro −5.1 pts, recall-macro only −1.8 pts (86.2 vs 84.36); our
probability-RMSE 33.63% is *lower* than their 42.5% under the only defined
RMSE reading. EN (0.7747) and HI (0.7301) remain the weak languages —
OLID/HASOC annotation noise plus small/script-detected HI data; MuRIL/
IndicBERT and official HASOC-HI are the credible next levers, still with a
realistic ceiling well below 94.6% on an untouched test set.
