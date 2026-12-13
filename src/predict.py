"""Predict offensive / not-offensive for new text using a trained ensemble.

Usage:
    python -m src.predict "you are an idiot"
    python -m src.predict --interactive
Requires outputs/ensemble.pkl (+ best_model.pt) from src.train.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classical import positive_proba                       # noqa: E402
from src.dataset import TextDataset                            # noqa: E402
from src.model import CNNBiLSTM                                # noqa: E402
from src.preprocess import clean_text                          # noqa: E402
from torch.utils.data import DataLoader                        # noqa: E402

BASE = Path(__file__).resolve().parent.parent


class Predictor:
    def __init__(self, out_dir: Path = BASE / "outputs"):
        with open(out_dir / "ensemble.pkl", "rb") as f:
            self.bundle = pickle.load(f)
        self.w_dl, self.w_svm, self.w_nb = self.bundle.get("ensemble_weights", (0.5, 0.3, 0.2))
        self.threshold = float(self.bundle.get("threshold", 0.5))
        self.model = None
        ckpt_path = out_dir / "best_model.pt"
        if ckpt_path.exists() and "vocab" in self.bundle:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            self.model = CNNBiLSTM(vocab_size=ckpt["vocab_size"],
                                   embed_dim=cfg["embed_dim"],
                                   lstm_hidden=cfg["hidden"], dropout=cfg["dropout"])
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()
            self.seq_len = cfg["seq_len"]

    def predict_proba(self, texts: list[str]) -> list[float]:
        cleaned = [clean_text(t) for t in texts]
        b = self.bundle
        X = b["selector"].transform(b["vectorizer"].transform(cleaned))
        p = self.w_svm * positive_proba(b["svm"], X) + self.w_nb * positive_proba(b["nb"], X)
        if self.model is not None and self.w_dl > 0:
            ds = TextDataset(cleaned, [0] * len(cleaned), b["vocab"], self.seq_len)
            dl_parts = []
            with torch.no_grad():
                for x_batch, _ in DataLoader(ds, batch_size=64):
                    # x_batch is already batched (B, L) — do NOT unsqueeze again
                    dl_parts.append(torch.softmax(self.model(x_batch), 1)[:, 1])
            dl = torch.cat(dl_parts) if dl_parts else torch.empty(0)
            p = p + self.w_dl * dl.numpy()
        return [round(float(v), 4) for v in p]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="text(s) to classify")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()
    predictor = Predictor()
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
