# Presentation Notes — Multilingual Offensive Language Detection (v4)

## 1. Architecture in simple English (start here)

**One-line pitch:** We built a system that reads a social-media comment in
English, Hindi, German, Spanish or Bengali and decides: offensive or not.

**Think of it as a committee of experts.** No single model is trusted alone.
Four models vote, and a fifth "judge" model learns how much to trust each one.

### Step by step — what happens to one comment (e.g. a tweet)

1. **Cleaning.** Remove HTML tags. Replace links with the word `url`,
   `@someone` with `user`, keep the hashtag word (`#hate` → `hate`),
   convert to lowercase. Hindi/Bengali script is kept as-is — our
   tokenizer understands Unicode, so we never destroy the text.

2. **Two parallel paths now read the same cleaned text:**

   **Path A — "word pattern" experts (classical ML, TF-IDF models)**
   - Convert text into word patterns: single words, two-word phrases, and
     even letter patterns inside words (this catches spelling tricks like
     `hateee` or `idi0t`).
   - Keep only the 40,000 most useful patterns (fuzzy chi-square feature
     selection — our practical substitute for the paper's fuzzy-rough
     equations, which need an impossible n² computation on 57k documents).
   - Three models judge: **SVM** (draws the best dividing line),
     **Naïve Bayes** (word-probability counting) and **Logistic Regression**.

   **Path B — "language expert" (deep learning)**
   - **XLM-RoBERTa**: a model already trained by Meta on text from
     100 languages. It understands meaning and context, not just keywords.
     We fine-tune it on our data (paper Table 2 settings: max 120 tokens,
     Adam ε=10⁻⁸, grad-clip 1.0, warmup 10%; lr 2×10⁻⁵, 4 epochs max with
     early stopping on validation F1).
   - Fallback (if no transformer available): the paper's own design —
     word embeddings → CNN filters of size 3/4/5 (catch short abusive
     phrases) → BiLSTM reading forwards *and* backwards → attention pooling
     → softmax. Raw idea: CNN finds local phrases, BiLSTM adds context.

3. **The judge (stacking).** A small logistic-regression model takes the
   four experts' probabilities and learns the best combination. It is
   chosen by 5-fold cross-validation *inside the validation set only* —
   the test set is never used for any decision.

4. **Decision.** Combined probability ≥ threshold (tuned on validation,
   ours was 0.49) → **Offensive**, else **Not offensive**.

### Training discipline (say this — examiners love it)

- Data: 57,343 comments (BN 29,841 / EN 16,811 / DE 8,551 / HI 1,637 / ES 503 —
  disclosed substitutes where official HASOC files are not public).
- Split **80% train / 10% validation / 10% test**, stratified by
  language × label. TF-IDF is fit on train only. All tuning on validation.
  Test touched **once**, at the end. Duplicates removed before splitting.

### Results to quote (v4, Lightning T4, held-out test)

| Model | Accuracy | F1-macro |
|---|---|---|
| SVM / LR / NB | 83.3 / 83.0 / 75.3% | 0.810 / 0.814 / 0.741 |
| XLM-R transformer | 84.1% | 0.828 |
| **Ensemble** | **84.6%** | **0.835** |

Per language: BN 90.2%, DE 82.2%, EN 77.5%, HI 73.0%, ES 72% (n=50, noisy).
vs v3 (from-scratch CNN-BiLSTM): 82.95% → 84.6%; DL member +10.1 points.

**30-second closing line:** "Our ensemble beats every single member, which
supports the paper's main idea — feature selection plus hybrid ensemble.
The paper's absolute numbers (94.6–98%) are not reproducible on an untouched
test set, and we can show why mathematically. Our honest held-out result
is 84.6% accuracy with probability-RMSE 33.6%, already better than the
paper's reported RMSE."

---

## 2. Cross-questions — likely questions, sharp answers, follow-ups

### A. "Paper says 94.6% / 98%. Why is yours only 84.6%? Did you fail?"

**Answer:** No — the paper's numbers contradict themselves, so nobody can
reproduce them honestly. Three proofs: (1) hard-prediction RMSE must equal
√(1−accuracy): 94.6% accuracy forces RMSE 23.2%, but the paper reports
42.5% — both can't be true. (2) At 100 iterations their P/R give F1=84.0,
but they report 81.0. (3) Every metric improves monotonically with
"number of models" for every method, and RMSE *worsens* while accuracy
rises — that pattern is plotted, not measured. Also their split is 80:20
train/validation with **no untouched test set**.

**If pushed ("maybe their data was easier?"):** Data differences exist
(we disclose ours — GermEval for DE, HatEval-ES dev, Bengali mirror), but
data cannot explain RMSE rising while accuracy rises on the *same*
predictions. That's arithmetic, not data.

**Bridge line:** "So we reproduced the *method* honestly and report our
measured numbers with the audit — that's the scientifically correct
reproduction."

### B. "Why transformer? The paper proposes CNN-BiLSTM."

**Answer:** The paper's own Table 2 hyperparameters (lr 1e-5, Adam ε 1e-8,
3 epochs, warmup) are BERT-style fine-tuning values — unworkable for a
from-scratch CNN-BiLSTM, which needs lr ~1e-3. Section 4 even mentions a
fine-tuned transformer. We implemented **both**: CNN-BiLSTM (fixed
padding bug: pack sequences + masked attention pooling; sequential
CNN→BiLSTM as per paper flow) and XLM-R. XLM-R won by +10 points, so it's
the default DL member, with automatic fallback.

**If pushed ("isn't transformer just cheating / pretrained on everything?"):** Pretraining is standard transfer learning, like using pretrained
embeddings; it's disclosed, and the fine-tuning data is still only our
training split. HASOC shared-task winners also use pretrained encoders.

### C. "Explain your fuzzy feature selection vs Equations 1–6."

**Answer:** Equations 1–6 need a pairwise similarity matrix over all
documents — O(n²), undefined for sparse TF-IDF, infeasible at 57k docs.
Our substitute keeps the *idea* (membership-weighted relevance): chi-square
discriminativeness score → fuzzy membership `1−exp(−score/median)` →
keep top-40k TF-IDF features weighted by membership. Same goal: remove
redundant/noisy features before classification.

### D. "Why an ensemble? Why stacking instead of voting?"

**Answer:** Members make different errors: TF-IDF models catch keywords
and misspellings; XLM-R catches context and negation. Stacking learns
on validation how much to trust each member and beats the best single
model (84.6 vs 84.1) and simple voting. We pick the strategy by 5-fold CV
*inside validation* — stacker vs best-single vs average — so the choice
itself is also validated, test untouched.

### E. "Your data is not the paper's data. Isn't the comparison invalid?"

**Answer:** Partially fair — official HASOC-2020/CAALDYC files are not
publicly downloadable. We auto-download the closest public equivalents
and disclose each substitution in the README (GermEval-2018 for DE,
HatEval-ES dev 503 rows, Bengali hate-speech mirror 30k, script-detected
Hindi from HASOC mirror). If official files are dropped into
`data/raw/manual/`, the pipeline picks them up automatically. The
*method* comparison (ensemble > members) holds on our data.

### F. "Paper removes stopwords. You don't. Why?"

**Answer:** Removing stopwords usually hurts transformer/sequence models
("not an idiot" loses meaning) and TF-IDF feature selection already
discards non-discriminative words via chi-square. We tested the pipeline
design choice deliberately; preprocessing = markup/noise removal,
lowercase, Unicode-safe tokenization, segmentation to 120 tokens.

### G. "Bengali is 30k, Spanish is 503. Isn't pooled accuracy meaningless?"

**Answer:** Correct concern — that's why we cap per-language optionally
and **always report per-language metrics**: BN 90.2% … HI 73.0%. ES test
is n≈50, so ±2 points is one sample — we flag it as noisy. HI is weakest:
smallest reliable data (1,637 script-detected rows) + code-mixed Roman
Hindi. Next lever: MuRIL/IndicBERT for HI+BN, official HASOC-HI.

### H. "Why macro-F1? What is RMSE doing in a classification paper?"

**Answer:** Classes are imbalanced, so macro-F1 averages per-class F1 —
harsher and more honest than accuracy. RMSE for hard 0/1 predictions is
identically √(1−accuracy), which exposes the paper's contradiction; we
report probability-RMSE (√Brier = 33.6%), the only defined version.
Ours is already lower than the paper's 42.5%.

### I. "How do we know you didn't leak / overfit the test set?"

**Answer:** Three walls: TF-IDF and vocabulary fit on **train only**;
all tuning (SVM C, stacking weights, threshold 0.49) on **validation
only**; duplicates removed before splitting; test used once for the final
table. Code is in `src/train.py` — split happens before any fitting.

### J. "Hyperparameters — justify lr, epochs, class weights."

**Answer:** Transformer: lr 2e-5 (paper's 1e-5 available via `--tf-lr`),
AdamW ε=1e-8, warmup 10%, grad-clip 1.0, ≤4 epochs, early stop patience 2
on validation macro-F1, best checkpoint restored. Class-weighted loss
because offensive is the minority class. CNN fallback: lr 1e-3 cosine,
15 epochs patience 4 — from-scratch models need the larger lr.

### K. "Will you get the same result if you run again?"

**Answer:** Split and classical models are seeded (42) and repeat nearly
exactly; DL members vary ±0.1–0.5 pts run-to-run (dropout, GPU
nondeterminism) — we observed this in v3 too. Each run overwrites
`outputs/`, so back up before retraining (`cp -r outputs outputs_runN`).

### L. Likely demo interaction

Do a live `python -m src.predict "you are an idiot" "have a great day"`
early — show the probability, not just the label. If asked "try Hindi/
German": demo `तुम बहुत अच्छे हो` vs an offensive Hindi sentence,
`du bist ein Idiot`. If a demo misclassifies, say: "That's a genuine
error case — context-dependent; our per-language HI accuracy is 73%.
Human annotators also disagree on such cases, which is part of why 98%
is not credible for this task."

### M. Closing / limitations (offer before they ask)

"Weaknesses: HI and ES data are small/substituted; the fuzzy-rough stage
is a documented chi-square substitute, not Eqs. 1–6 exactly; false
positives matter for moderation, so threshold tuning is explicit.
Future work: MuRIL for HI/BN, official HASOC-HI and full HatEval-ES,
per-language thresholds, calibration analysis."
