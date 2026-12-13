"""End-to-end training: fuzzy feature selection -> classical ensemble members
-> CNN-BiLSTM -> soft-voting ensemble tuned on validation -> test evaluation.

Usage (Lightning AI GPU or local CPU):
    python -m src.download_data
    python -m src.train --epochs 5 --languages en hi de
    python -m src.train --languages en            # quick English-only run
Outputs land in outputs/ (metrics.json, confusion matrices, best_model.pt,
ensemble.pkl, test_predictions.csv).
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classical import positive_proba, train_classical      # noqa: E402
from src.dataset import TextDataset, build_vocab               # noqa: E402
from src.features import FuzzyFeatureSelector, build_tfidf, select_vocabulary  # noqa: E402
from src.metrics import compute_metrics, save_confusion_matrix  # noqa: E402
from src.model import CNNBiLSTM                                # noqa: E402
from src.preprocess import clean_text                          # noqa: E402

BASE = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split(df: pd.DataFrame, seed: int):
    """80/10/10 stratified by language+label (paper used 80:20 with no test set)."""
    strata = df["language"].astype(str) + "_" + df["label"].astype(str)
    if strata.value_counts().min() < 30:        # a stratum too small to stratify
        strata = df["label"].astype(str)
    s1 = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)
    tr, tmp = next(s1.split(df, strata))
    s2 = StratifiedShuffleSplit(1, test_size=0.5, random_state=seed)
    va_rel, te_rel = next(s2.split(df.iloc[tmp], strata.iloc[tmp]))
    return df.iloc[tr], df.iloc[tmp[va_rel]], df.iloc[tmp[te_rel]]


@torch.no_grad()
def dl_predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        logits = model(x.to(device))
        out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_dl(train_ds, val_ds, args, device, vocab_size: int):
    model = CNNBiLSTM(vocab_size=vocab_size, embed_dim=args.embed_dim,
                      lstm_hidden=args.hidden, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # inversely proportional class weights (offensive class is the minority)
    counts = np.bincount(train_ds.y, minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2,
                            num_workers=args.num_workers)
    best_f1, best_state, patience_left = -1.0, None, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        scheduler.step()
        val_proba = dl_predict_proba(model, val_loader, device)
        f1 = compute_metrics(val_ds.y, (val_proba >= 0.5).astype(int))["f1_macro"]
        print(f"  epoch {epoch}: train loss {total/len(train_loader):.4f}  val F1-macro {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_state, patience_left = f1, copy.deepcopy(model.state_dict()), args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("  early stopping"); break
    model.load_state_dict(best_state)
    return model


def tune_threshold(y_val, proba) -> float:
    """Pick the decision threshold maximising validation macro-F1 (not fixed 0.5)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.01):
        f1 = compute_metrics(y_val, (proba >= t).astype(int))["f1_macro"]
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 2)


def tune_ensemble_weights(y_val, p_dl, p_svm, p_nb) -> tuple[float, float, float]:
    best, best_w = -1.0, (0.5, 0.3, 0.2)
    for w_dl in np.arange(0, 1.01, 0.05):
        for w_svm in np.arange(0, 1.01 - w_dl, 0.05):
            w_nb = 1.0 - w_dl - w_svm
            blended = w_dl * p_dl + w_svm * p_svm + w_nb * p_nb
            f1 = compute_metrics(y_val, (blended >= 0.5).astype(int))["f1_macro"]
            if f1 > best:
                clean = lambda v: round(float(v), 2) + 0.0  # normalise -0.0
                best, best_w = f1, (clean(w_dl), clean(w_svm), clean(w_nb))
    return best_w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "data/processed/all.csv"))
    ap.add_argument("--languages", nargs="+", default=None, help="e.g. en hi de es bn (default: all)")
    ap.add_argument("--max-per-language", type=int, default=0,
                    help="cap rows per language before splitting (0 = no cap; "
                         "use e.g. 8000 so Bengali 30k does not dominate the pooled model)")
    ap.add_argument("--output-dir", default=str(BASE / "outputs"))
    ap.add_argument("--epochs", type=int, default=12,
                    help="run 1 showed val F1 still rising at epoch 5")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="from-scratch model; paper's 1e-5 is a BERT fine-tuning value")
    ap.add_argument("--seq-len", type=int, default=120, help="paper Table 1: max seq length 120")
    ap.add_argument("--embed-dim", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--vocab-size", type=int, default=20000,
                    help="DL vocab tokens (20k for 5 languages; was 10k for EN/HI)")
    ap.add_argument("--feature-k", type=int, default=20000, help="top TF-IDF features kept")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--skip-dl", action="store_true", help="classical models only (fast smoke run)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          or args.device == "cuda" else "cpu")
    print(f"device: {device}  " + (torch.cuda.get_device_name(0) if device.type == "cuda" else "(CPU)"))
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df["text"] = df["text"].fillna("").map(clean_text)
    df = df[df["text"].str.len() > 0]
    if args.languages:
        df = df[df["language"].isin(args.languages)]
    if args.max_per_language > 0:
        df = (df.groupby("language", group_keys=False)
                .apply(lambda g: g.sample(n=min(len(g), args.max_per_language),
                                           random_state=args.seed)))
        print(f"after per-language cap {args.max_per_language}: {len(df)} rows")
    print(f"rows: {len(df)}  languages: {sorted(df.language.unique())}")
    print(df.groupby(["language", "label"]).size().to_string())

    train_df, val_df, test_df = stratified_split(df.reset_index(drop=True), args.seed)
    print(f"split: train {len(train_df)}  val {len(val_df)}  test {len(test_df)}")

    # ---- fuzzy feature selection on TF-IDF (fit on train only) ----
    print("[1/4] TF-IDF + fuzzy-chi2 feature selection ...")
    vectorizer = build_tfidf()
    X_tr = vectorizer.fit_transform(train_df["text"])
    selector = FuzzyFeatureSelector(args.feature_k).fit(X_tr, train_df["label"].values)
    X_train = selector.transform(X_tr)
    X_val = selector.transform(vectorizer.transform(val_df["text"]))
    X_test = selector.transform(vectorizer.transform(test_df["text"]))
    print(f"  features: {X_tr.shape[1]} -> {X_train.shape[1]}")

    # ---- classical ensemble members ----
    print("[2/4] Training LinearSVM + ComplementNB ...")
    svm, nb = train_classical(X_train, train_df["label"].values)
    results = {}
    probs_val = {"svm": positive_proba(svm, X_val), "nb": positive_proba(nb, X_val)}
    probs_test = {"svm": positive_proba(svm, X_test), "nb": positive_proba(nb, X_test)}
    for name, p in probs_test.items():
        results[name] = compute_metrics(test_df["label"], (p >= 0.5).astype(int))
        print(f"  {name}: {results[name]}")

    # ---- deep model ----
    bundle = {"vectorizer": vectorizer, "selector": selector, "svm": svm, "nb": nb,
              "args": vars(args)}
    if not args.skip_dl:
        print("[3/4] Training CNN-BiLSTM ...")
        allowed = select_vocabulary(list(train_df["text"]), train_df["label"].values,
                                    args.vocab_size)
        vocab = build_vocab(list(train_df["text"]), allowed=allowed)
        print(f"  vocab: {len(vocab)} tokens (chi2-selected)")
        bundle["vocab"] = vocab
        train_ds = TextDataset(list(train_df["text"]), train_df["label"].values, vocab, args.seq_len)
        val_ds = TextDataset(list(val_df["text"]), val_df["label"].values, vocab, args.seq_len)
        test_ds = TextDataset(list(test_df["text"]), test_df["label"].values, vocab, args.seq_len)
        model = train_dl(train_ds, val_ds, args, device, len(vocab))
        torch.save({"state_dict": model.state_dict(), "vocab_size": len(vocab),
                    "config": {"embed_dim": args.embed_dim, "hidden": args.hidden,
                               "dropout": args.dropout, "seq_len": args.seq_len}},
                   out_dir / "best_model.pt")
        probs_val["dl"] = dl_predict_proba(model, DataLoader(val_ds, batch_size=256), device)
        probs_test["dl"] = dl_predict_proba(model, DataLoader(test_ds, batch_size=256), device)
        results["cnn_bilstm"] = compute_metrics(test_df["label"], (probs_test["dl"] >= 0.5).astype(int))
        print(f"  cnn_bilstm: {results['cnn_bilstm']}")

        # ---- soft-voting ensemble, weights tuned on validation only ----
        print("[4/4] Tuning ensemble weights on validation ...")
        w = tune_ensemble_weights(val_df["label"].values, probs_val["dl"],
                                  probs_val["svm"], probs_val["nb"])
        print(f"  weights (dl, svm, nb) = {w}")
        bundle["ensemble_weights"] = w
        ens_val = w[0] * probs_val["dl"] + w[1] * probs_val["svm"] + w[2] * probs_val["nb"]
        ens_test = w[0] * probs_test["dl"] + w[1] * probs_test["svm"] + w[2] * probs_test["nb"]
    else:
        print("[3-4/4] DL skipped (--skip-dl); ensemble = SVM/NB average")
        bundle["ensemble_weights"] = (0.0, 0.5, 0.5)
        ens_val = 0.5 * probs_val["svm"] + 0.5 * probs_val["nb"]
        ens_test = 0.5 * probs_test["svm"] + 0.5 * probs_test["nb"]

    threshold = tune_threshold(val_df["label"].values, ens_val)
    bundle["threshold"] = threshold
    print(f"  decision threshold (tuned on val) = {threshold}")
    ens_pred = (ens_test >= threshold).astype(int)
    results["ensemble"] = compute_metrics(test_df["label"], ens_pred)
    per_lang = {}
    for lang in sorted(test_df["language"].unique()):
        mask = np.where(test_df["language"].values == lang)[0]
        per_lang[lang] = compute_metrics(test_df["label"].values[mask], ens_pred[mask])
    results["ensemble_per_language"] = per_lang
    results["decision_threshold"] = threshold
    results["paper_claimed"] = {"accuracy": 0.98, "precision": 0.95, "recall": 0.90,
                                "f1": 0.925, "rmse": 0.45,
                                "note": "Anand et al. Tables 5-9 at 500 models; "
                                        "not reproducible under an honest held-out protocol"}
    print(f"  ensemble: {results['ensemble']}")
    print(f"  per-language: {per_lang}")

    # ---- artifacts ----
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    save_confusion_matrix(test_df["label"].values, ens_pred,
                          str(out_dir / "confusion_matrix_ensemble.png"), "Ensemble (test)")
    pred_df = test_df.copy()
    pred_df["ensemble_proba"] = ens_test; pred_df["ensemble_pred"] = ens_pred
    for k, p in probs_test.items():
        pred_df[f"{k}_proba"] = p
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
    with open(out_dir / "ensemble.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved to {out_dir}: metrics.json, confusion_matrix_ensemble.png, "
          f"test_predictions.csv, ensemble.pkl" + (", best_model.pt" if not args.skip_dl else ""))


if __name__ == "__main__":
    main()
