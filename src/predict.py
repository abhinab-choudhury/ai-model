"""Predict offensive / not-offensive for new text using a trained ensemble.

Usage:
    python -m src.predict "you are an idiot"
    python -m src.predict --interactive
Requires outputs/ensemble.pkl (+ transformer_dl.pt/tokenizer/ or best_model.pt)
from src.train (v4). Legacy v1-v3 bundles (ensemble_weights tuple + old CNN
architecture) still work for the classical members; the DL member is skipped
with a warning if its checkpoint cannot be loaded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classical import positive_proba, stack_predict       # noqa: E402
from src.dataset import TextDataset, collate_fn               # noqa: E402
from src.model import CNNBiLSTM                               # noqa: E402
from src.preprocess import clean_text                         # noqa: E402

BASE = Path(__file__).resolve().parent.parent


class Predictor:
    def __init__(self, out_dir: Path = BASE / "outputs"):
        self.out_dir = Path(out_dir)
        with open(self.out_dir / "ensemble.pkl", "rb") as f:
            import pickle
            self.bundle = pickle.load(f)
        self.ensemble = self.bundle.get("ensemble")
        # legacy v1-v3 weights (dl, svm, nb)
        self.legacy_w = self.bundle.get("ensemble_weights")
        self.threshold = float(self.bundle.get("threshold", 0.5))
        self.backend = self.bundle.get("dl_backend_used") or self.bundle.get("dl_backend") or "none"
        self.model = None
        self.model_kind = None
        self.tokenizer = None
        self.seq_len = 120
        self._load_dl()

    def _load_dl(self):
        b = self.bundle
        # --- transformer backend (v4) ---
        ckpt_tf = self.out_dir / "transformer_dl.pt"
        if self.backend == "transformer" and ckpt_tf.exists():
            try:
                from transformers import AutoTokenizer
                from src.transformer_model import load_transformer_bundle
                tok_dir = self.out_dir / "tokenizer"
                self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
                self.model = load_transformer_bundle(
                    b.get("model_name", "FacebookAI/xlm-roberta-base"), ckpt_tf, torch.device("cpu"))
                self.model_kind = "transformer"
                return
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: could not load transformer DL member ({e}); using classical only")
                self.model = None
        # --- CNN-BiLSTM backend (v4 'v2' arch, or legacy attempt) ---
        ckpt_path = self.out_dir / "best_model.pt"
        if ckpt_path.exists() and "vocab" in b:
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                cfg = ckpt["config"]
                self.model = CNNBiLSTM(
                    vocab_size=ckpt["vocab_size"], embed_dim=cfg["embed_dim"],
                    lstm_hidden=cfg["hidden"], num_layers=cfg.get("num_layers", 2),
                    dropout=cfg.get("dropout", 0.4))
                self.model.load_state_dict(ckpt["state_dict"])
                self.model.eval()
                self.seq_len = cfg.get("seq_len", 120)
                self.model_kind = "cnnbilstm"
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: could not load CNN-BiLSTM member ({e}); "
                      "retrain with src/train.py (v4) for the DL member")

    def _dl_proba(self, cleaned: list[str]) -> np.ndarray | None:
        if self.model is None:
            return None
        if self.model_kind == "transformer":
            from src.transformer_model import (TransformerDataset, make_transformer_collate,
                                               transformer_predict_proba)
            ds = TransformerDataset(cleaned, [0] * len(cleaned), self.tokenizer, max_len=self.seq_len)
            _pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 1
            return transformer_predict_proba(
                self.model, DataLoader(ds, batch_size=64, collate_fn=make_transformer_collate(_pad)),
                torch.device("cpu"))
        ds = TextDataset(cleaned, [0] * len(cleaned), self.bundle["vocab"], self.seq_len)
        parts = []
        with torch.no_grad():
            for x, lengths, _ in DataLoader(ds, batch_size=64, collate_fn=collate_fn):
                parts.append(torch.softmax(self.model(x, lengths), 1)[:, 1])
        return torch.cat(parts).numpy() if parts else np.array([])

    def predict_proba(self, texts: list[str]) -> list[float]:
        cleaned = [clean_text(t) for t in texts]
        b = self.bundle
        X = b["selector"].transform(b["vectorizer"].transform(cleaned))
        probs: dict[str, np.ndarray] = {}
        if "svm" in b:
            probs["svm"] = positive_proba(b["svm"], X)
        if "nb" in b:
            probs["nb"] = positive_proba(b["nb"], X)
        if b.get("lr") is not None:
            probs["lr"] = positive_proba(b["lr"], X)
        dl = self._dl_proba(cleaned)
        if dl is not None:
            probs["dl"] = dl

        ens = self.ensemble
        if ens and ens.get("type") == "stacker" and all(m in probs for m in ens["members"]):
            p = stack_predict(ens, probs)
        elif ens and ens.get("type") == "weights":
            tot = sum(ens["weights"][m] for m in ens["members"] if m in probs)
            p = (sum(ens["weights"][m] * probs[m] for m in ens["members"] if m in probs) / tot
                 if tot > 0 else np.mean(list(probs.values()), axis=0))
        elif self.legacy_w is not None:      # v1-v3 bundle
            w_dl, w_svm, w_nb = self.legacy_w
            p = w_svm * probs.get("svm", 0) + w_nb * probs.get("nb", 0)
            if dl is not None:
                p = p + w_dl * dl
        else:
            p = np.mean(list(probs.values()), axis=0)
        return [round(float(v), 4) for v in np.asarray(p)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="text(s) to classify")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--output-dir", default=str(BASE / "outputs"))
    args = ap.parse_args()
    predictor = Predictor(Path(args.output_dir))
    if args.interactive:
        while True:
            try:
                t = input("text (blank to quit): ").strip()
            except EOFError:
                break
            if not t:
                break
            p = predictor.predict_proba([t])[0]
            print(f"  offensive proba={p:.3f} -> {'OFFENSIVE' if p >= predictor.threshold else 'not offensive'}")
    elif args.text:
        for t, p in zip(args.text, predictor.predict_proba(args.text)):
            print(f"{p:.3f}  {'OFFENSIVE' if p >= predictor.threshold else 'not'}  {t}")
    else:
        ap.print_help()
