"""End-to-end training (v4): fuzzy feature selection -> classical members
(LinearSVM + ComplementNB + LogisticRegression) -> DL member (pretrained
XLM-R transformer by default, CNN-BiLSTM fallback) -> stacking ensemble
chosen on validation -> held-out test evaluation.

Usage (Lightning AI GPU or local CPU):
    python -m src.download_data
    python -m src.train                                  # transformer backend (auto)
    python -m src.train --dl-backend cnnbilstm           # from-scratch CNN-BiLSTM only
    python -m src.train --languages en hi de             # paper Table 2 subset
    python -m src.train --skip-dl                        # classical only (fast smoke)
Outputs land in outputs/ (metrics.json, confusion matrices, best_model.pt /
transformer_dl.pt + tokenizer/, ensemble.pkl, test_predictions.csv).

Honesty note: the delegate/conf. paper's @300 values (94.6% acc etc.) are NOT
reproducible on a held-out test set — see RESULTS_COMPARISON.md audit. This
script never tunes on test; the test split is touched once, at the end.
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
from src.classical import choose_ensemble, positive_proba, train_classical  # noqa: E402
from src.dataset import TextDataset, build_vocab, collate_fn               # noqa: E402
from src.features import FuzzyFeatureSelector, build_tfidf, select_vocabulary  # noqa: E402
from src.metrics import compute_metrics, rmse_proba, save_confusion_matrix  # noqa: E402
from src.model import CNNBiLSTM                                            # noqa: E402
from src.preprocess import clean_text                                      # noqa: E402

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


# ---- CNN-BiLSTM backend ------------------------------------------------------
@torch.no_grad()
def dl_predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, lengths, _ in loader:
        logits = model(x.to(device), lengths.to(device))
        out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_dl_cnn(train_ds, val_ds, args, device, vocab_size: int):
    model = CNNBiLSTM(vocab_size=vocab_size, embed_dim=args.embed_dim,
                      lstm_hidden=args.hidden, num_layers=args.num_layers,
                      dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    counts = np.bincount(train_ds.y, minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2,
                            num_workers=args.num_workers, collate_fn=collate_fn)
    best_f1, best_state, patience_left = -1.0, None, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, lengths, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), y)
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
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ---- transformer backend ------------------------------------------------------
def train_dl_transformer(train_df, val_df, test_df, args, device, out_dir):
    """Returns (probs_val['dl'], probs_test['dl']) and saves artifacts.
    Raises on any failure; caller falls back to CNN-BiLSTM."""
    from src.transformer_model import (TransformerDataset, make_transformer_collate,
                                       save_transformer_bundle, train_transformer,
                                       transformer_predict_proba)
    from torch.utils.data import DataLoader as DL
    model, tokenizer = train_transformer(list(train_df["text"]), train_df["label"].values,
                                         list(val_df["text"]), val_df["label"].values,
                                         args, device)
    from src.transformer_model import DEFAULT_MODEL
    save_transformer_bundle(model, tokenizer, out_dir)
    val_ds = TransformerDataset(list(val_df["text"]), val_df["label"].values, tokenizer, max_len=args.seq_len)
    test_ds = TransformerDataset(list(test_df["text"]), test_df["label"].values, tokenizer, max_len=args.seq_len)
    _collate = make_transformer_collate(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)
    pv = transformer_predict_proba(model, DL(val_ds, batch_size=64, collate_fn=_collate), device)
    pt = transformer_predict_proba(model, DL(test_ds, batch_size=64, collate_fn=_collate), device)
    return pv, pt, (getattr(args, "model_name", DEFAULT_MODEL) or DEFAULT_MODEL)


def tune_threshold(y_val, proba) -> float:
    """Pick the decision threshold maximising validation macro-F1 (not fixed 0.5)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.01):
        f1 = compute_metrics(y_val, (proba >= t).astype(int))["f1_macro"]
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE / "data/processed/all.csv"))
    ap.add_argument("--languages", nargs="+", default=None, help="e.g. en hi de es bn (default: all)")
    ap.add_argument("--max-per-language", type=int, default=0,
                    help="cap rows per language before splitting (0 = no cap)")
    ap.add_argument("--output-dir", default=str(BASE / "outputs"))
    ap.add_argument("--dl-backend", default="auto", choices=["auto", "transformer", "cnnbilstm", "none"],
                    help="auto = XLM-R transformer if available else CNN-BiLSTM (default)")
    ap.add_argument("--model-name", default="FacebookAI/xlm-roberta-base",
                    help="HF transformer for --dl-backend transformer")
    ap.add_argument("--tf-lr", type=float, default=2e-5,
                    help="transformer LR (paper Table 2: 1e-5; 2e-5 usually fits XLM-R-base better)")
    ap.add_argument("--tf-epochs", type=int, default=4)
    ap.add_argument("--tf-patience", type=int, default=2)
    ap.add_argument("--tf-batch-size", type=int, default=16)
    ap.add_argument("--tf-dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=15, help="CNN-BiLSTM epochs (fallback backend)")
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="from-scratch CNN LR; paper's 1e-5 is a fine-tuning value")
    ap.add_argument("--seq-len", type=int, default=120, help="paper Table 2: max seq length 120")
    ap.add_argument("--embed-dim", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--vocab-size", type=int, default=30000)
    ap.add_argument("--feature-k", type=int, default=40000, help="top TF-IDF features kept")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--skip-dl", action="store_true", help="classical models only (fast smoke run)")
    args = ap.parse_args()
    if args.skip_dl:
        args.dl_backend = "none"

    set_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          or args.device == "cuda" else "cpu")
    print(f"device: {device}  " + (torch.cuda.get_device_name(0) if device.type == "cuda" else "(CPU)"))
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df["text"] = df["text"].fillna("").map(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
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
    print("[2/4] Training LinearSVM + ComplementNB + LogisticRegression ...")
    classical = train_classical(X_train, train_df["label"].values,
                                X_val, val_df["label"].values)
    results = {}
    probs_val, probs_test = {}, {}
    for name, mdl in classical.items():
        probs_val[name] = positive_proba(mdl, X_val)
        probs_test[name] = positive_proba(mdl, X_test)
        results[name] = compute_metrics(test_df["label"], (probs_test[name] >= 0.5).astype(int))
        print(f"  {name}: {results[name]}")

    # ---- deep model ----
    bundle = {"vectorizer": vectorizer, "selector": selector,
              "svm": classical["svm"], "nb": classical["nb"], "lr": classical["lr"],
              "args": vars(args)}
    backend_used = "none"
    if args.dl_backend != "none":
        use_tf = args.dl_backend == "transformer"
        if args.dl_backend == "auto":
            try:
                import transformers  # noqa: F401
                use_tf = True
            except Exception as e:  # noqa: BLE001
                print(f"  transformers unavailable ({e}); falling back to CNN-BiLSTM")
                use_tf = False
        if use_tf:
            print(f"[3/4] Training transformer ({args.model_name}) ...")
            try:
                pv, pt, used_name = train_dl_transformer(train_df, val_df, test_df, args, device, out_dir)
                probs_val["dl"], probs_test["dl"] = pv, pt
                backend_used = "transformer"
                bundle["dl_backend"] = "transformer"
                bundle["model_name"] = used_name
                results["transformer"] = compute_metrics(test_df["label"], (pt >= 0.5).astype(int))
                print(f"  transformer: {results['transformer']}")
            except Exception as e:  # noqa: BLE001
                print(f"  transformer backend failed ({e}); falling back to CNN-BiLSTM")
                use_tf = False
        if not use_tf and backend_used != "transformer":
            print("[3/4] Training CNN-BiLSTM ...")
            allowed = select_vocabulary(list(train_df["text"]), train_df["label"].values,
                                        args.vocab_size)
            vocab = build_vocab(list(train_df["text"]), allowed=allowed)
            print(f"  vocab: {len(vocab)} tokens (chi2-selected)")
            bundle["vocab"] = vocab
            bundle["dl_backend"] = "cnnbilstm"
            train_ds = TextDataset(list(train_df["text"]), train_df["label"].values, vocab, args.seq_len)
            val_ds = TextDataset(list(val_df["text"]), val_df["label"].values, vocab, args.seq_len)
            test_ds = TextDataset(list(test_df["text"]), test_df["label"].values, vocab, args.seq_len)
            model = train_dl_cnn(train_ds, val_ds, args, device, len(vocab))
            torch.save({"state_dict": model.state_dict(), "vocab_size": len(vocab),
                        "arch": "v2",
                        "config": {"embed_dim": args.embed_dim, "hidden": args.hidden,
                                   "num_layers": args.num_layers, "dropout": args.dropout,
                                   "seq_len": args.seq_len}},
                       out_dir / "best_model.pt")
            probs_val["dl"] = dl_predict_proba(model, DataLoader(val_ds, batch_size=256, collate_fn=collate_fn), device)
            probs_test["dl"] = dl_predict_proba(model, DataLoader(test_ds, batch_size=256, collate_fn=collate_fn), device)
            results["cnn_bilstm"] = compute_metrics(test_df["label"], (probs_test["dl"] >= 0.5).astype(int))
            print(f"  cnn_bilstm: {results['cnn_bilstm']}")
            backend_used = "cnnbilstm"

    # ---- ensemble: strategy chosen by CV inside validation, test untouched ----
    print("[4/4] Choosing ensemble on validation ...")
    if len(probs_val) >= 2 and len(val_df) >= 100:
        from src.classical import stack_predict
        ensemble_spec, ens_val = choose_ensemble(probs_val, val_df["label"].values)
        ens_test = stack_predict(ensemble_spec, probs_test) if ensemble_spec["type"] == "stacker" \
            else sum(ensemble_spec["weights"][m] * probs_test[m] for m in ensemble_spec["members"])
        bundle["ensemble"] = ensemble_spec
        print(f"  ensemble: {ensemble_spec['type']} members={ensemble_spec['members']}"
              + (f" weights={ensemble_spec['weights']}" if ensemble_spec["type"] == "weights" else ""))
    else:
        only = next(iter(probs_val))
        ensemble_spec = {"type": "weights", "weights": {only: 1.0}, "members": [only]}
        bundle["ensemble"] = ensemble_spec
        ens_val, ens_test = probs_val[only], probs_test[only]
    bundle["dl_backend_used"] = backend_used

    threshold = tune_threshold(val_df["label"].values, ens_val)
    bundle["threshold"] = threshold
    print(f"  decision threshold (tuned on val) = {threshold}")
    ens_pred = (ens_test >= threshold).astype(int)
    results["ensemble"] = compute_metrics(test_df["label"], ens_pred)
    results["ensemble"]["rmse_proba"] = rmse_proba(test_df["label"].values, ens_test)
    results["ensemble"]["brier"] = round(float(np.mean((ens_test - test_df["label"].values) ** 2)), 4)
    per_lang = {}
    for lang in sorted(test_df["language"].unique()):
        mask = np.where(test_df["language"].values == lang)[0]
        per_lang[lang] = compute_metrics(test_df["label"].values[mask], ens_pred[mask])
    results["ensemble_per_language"] = per_lang
    results["decision_threshold"] = threshold
    results["dl_backend_used"] = backend_used
    results["conference_paper_claimed_300"] = {"accuracy": 0.946, "precision": 0.915, "recall": 0.862,
                                "f1": 0.886, "rmse": 0.425,
                                "note": "conference draft Table 3 @300 iterations; internally "
                                        "inconsistent (RMSE/F1) — see RESULTS_COMPARISON.md"}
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
    artifacts = "metrics.json, confusion_matrix_ensemble.png, test_predictions.csv, ensemble.pkl"
    if backend_used == "transformer":
        artifacts += ", transformer_dl.pt, tokenizer/"
    elif backend_used == "cnnbilstm":
        artifacts += ", best_model.pt"
    print(f"\nSaved to {out_dir}: {artifacts}")
    print("Next: python -m src.predict \"some text\"   (see README for expected honest range)")


if __name__ == "__main__":
    main()
