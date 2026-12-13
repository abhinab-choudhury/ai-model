"""Pretrained multilingual transformer backend (v4) — the strongest DL member.

Why this exists: the paper's Table 2 hyperparameters (lr 1e-5, Adam eps 1e-8,
3 epochs, max seq length 120, max grad norm 1.0, warmup ratio 0.1) are
BERT/XLM-R *fine-tuning* values, not values that work for a from-scratch
CNN-BiLSTM (which needs lr ~1e-3). The paper's Sec. 4 also mentions a
fine-tuned transformer. XLM-RoBERTa-base covers EN/HI/DE/ES/BN subwords in
one tokenizer, which removes the shared-vocab/OOV bottleneck that limited the
from-scratch model to ~74% pooled accuracy in v3.

Defaults follow the paper where sensible (max_len 120, eps 1e-8, grad-clip
1.0, warmup 0.1) with lr/epochs exposed (--tf-lr/--tf-epochs) because the
paper's lr=1e-5/3-epoch setting typically underfits XLM-R-base; 2e-5 is the
usual fine-tuning rate. Early stopping is on validation macro-F1; the held-out
test set is never used for tuning.

Requires: pip install transformers sentencepiece  (in requirements.txt).
Import is lazy-safe: train.py falls back to CNN-BiLSTM if unavailable/offline.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

DEFAULT_MODEL = "FacebookAI/xlm-roberta-base"


class TransformerClassifier(nn.Module):
    """AutoModel encoder + mean pooling (masked) + linear head."""

    def __init__(self, encoder, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        last = self.encoder(**kwargs).last_hidden_state          # (B, L, H)
        if attention_mask is not None:
            m = attention_mask.unsqueeze(-1).to(last.dtype)
            pooled = (last * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled = last[:, 0]
        return self.head(self.dropout(pooled))


def build_model(model_name: str, device, dropout: float = 0.1) -> TransformerClassifier:
    from transformers import AutoModel
    encoder = AutoModel.from_pretrained(model_name)
    return TransformerClassifier(encoder, dropout=dropout).to(device)


class TransformerDataset(Dataset):
    """Variable-length tokenization (no padding here); transformer_collate
    pads dynamically to the longest sequence *in the batch* — tweets are
    typically ~20 tokens, so padding everything to 120 wastes most compute."""

    def __init__(self, texts: list[str], labels, tokenizer, max_len: int = 120):
        enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.input_ids = [list(map(int, ids)) for ids in enc["input_ids"]]
        tt = enc.get("token_type_ids")
        self.token_type_ids = [[int(v) for v in t] for t in tt] if tt is not None else None
        self.y = [int(v) for v in labels]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        ids = self.input_ids[i]
        tt = self.token_type_ids[i] if self.token_type_ids is not None else None
        return ids, [1] * len(ids), tt, torch.tensor(self.y[i], dtype=torch.long)


def make_transformer_collate(pad_id: int):
    """Collate that right-pads to the longest sequence in the batch.
    token_type_ids may be None (XLM-R)."""
    def collate(batch):
        maxlen = max(1, max(len(b[0]) for b in batch))
        ids = torch.full((len(batch), maxlen), int(pad_id), dtype=torch.long)
        mask = torch.zeros(len(batch), maxlen, dtype=torch.long)
        has_tt = bool(batch) and batch[0][2] is not None
        tt = torch.zeros(len(batch), maxlen, dtype=torch.long) if has_tt else None
        y = torch.empty(len(batch), dtype=torch.long)
        for i, (seq, m, t, label) in enumerate(batch):
            n = min(len(seq), maxlen)
            ids[i, :n] = torch.tensor(seq[:n], dtype=torch.long)
            mask[i, :n] = torch.tensor(m[:n], dtype=torch.long)
            if has_tt:
                tt[i, :n] = torch.tensor(t[:n], dtype=torch.long)
            y[i] = label
        return ids, mask, tt, y
    return collate


def transformer_collate(batch, pad_id: int = 1):
    """Default collate (pad_id=1 is XLM-R <pad>); prefer make_transformer_collate."""
    return make_transformer_collate(pad_id)(batch)


def _batch_tensors(batch, device):
    """Move an already-collated (ids, mask, tt, y) tuple to device."""
    ids, mask, tt, y = batch
    return (ids.to(device), mask.to(device),
            tt.to(device) if tt is not None else None, y.to(device))


@torch.no_grad()
def transformer_predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        ids, mask, tt, _ = _batch_tensors(batch, device)
        logits = model(ids, mask, tt)
        out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_transformer(texts_train, y_train, texts_val, y_val, args, device,
                      model_name: str | None = None):
    """Fine-tune XLM-R. Returns (model_with_best_val_weights, tokenizer)."""
    from transformers import AutoTokenizer
    from src.metrics import compute_metrics

    name = model_name or getattr(args, "model_name", DEFAULT_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(name)
    # XLM-R tokenizer has no pad_token set by default in some versions
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.cls_token
    model = build_model(name, device, dropout=getattr(args, "tf_dropout", 0.1))

    print(f"  [transformer] tokenizing train/val for {name} ...")
    train_ds = TransformerDataset(texts_train, y_train, tokenizer, max_len=args.seq_len)
    val_ds = TransformerDataset(texts_val, y_val, tokenizer, max_len=args.seq_len)
    bs = getattr(args, "tf_batch_size", 16)
    collate = make_transformer_collate(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, collate_fn=collate)
    print(f"  [transformer] {len(train_loader)} steps/epoch (batch {bs}, dynamic padding)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.tf_lr, eps=1e-8, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.tf_epochs)
    warmup_steps = max(1, int(0.1 * total_steps))               # paper: warmup ratio 0.1

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    counts = np.bincount(np.asarray(y_train), minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    best_f1, best_state, patience_left = -1.0, None, getattr(args, "tf_patience", 2)
    for epoch in range(1, args.tf_epochs + 1):
        model.train()
        total = 0.0
        from tqdm import tqdm
        for batch in tqdm(train_loader, desc=f"transformer epoch {epoch}/{args.tf_epochs}", leave=False):
            ids, mask, tt, y = _batch_tensors(batch, device)
            opt.zero_grad()
            loss = loss_fn(model(ids, mask, tt), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)     # paper Table 2
            opt.step(); sched.step()
            total += loss.item()
        proba = transformer_predict_proba(model, val_loader, device)
        f1 = compute_metrics(y_val, (proba >= 0.5).astype(int))["f1_macro"]
        print(f"  [transformer] epoch {epoch}: train loss {total / max(1, len(train_loader)):.4f}  val F1-macro {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = getattr(args, "tf_patience", 2)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("  [transformer] early stopping"); break
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  [transformer] best val F1-macro {best_f1:.4f}")
    return model, tokenizer


def save_transformer_bundle(model, tokenizer, out_dir) -> dict:
    """Save wrapper state_dict + tokenizer files; returns info for ensemble.pkl."""
    import json
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "hidden_size": model.encoder.config.hidden_size}, out_dir / "transformer_dl.pt")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "transformer_config.json").write_text(
        json.dumps({"hidden_size": model.encoder.config.hidden_size}))
    return {"hidden_size": model.encoder.config.hidden_size}


def load_transformer_bundle(model_name: str, ckpt_path, device, dropout: float = 0.1):
    model = build_model(model_name, device, dropout=dropout)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
