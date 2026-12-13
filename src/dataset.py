"""Vocabulary + PyTorch dataset for the CNN-BiLSTM model (v4: true lengths)."""
from __future__ import annotations

from collections import Counter

import torch
from torch.utils.data import Dataset

from src.preprocess import tokenize

PAD, UNK = "<pad>", "<unk>"


class Vocab:
    def __init__(self, tokens: list[str]):
        self.stoi = {PAD: 0, UNK: 1}
        for t in tokens:
            if t not in self.stoi:
                self.stoi[t] = len(self.stoi)

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    def encode_with_length(self, text: str, max_len: int) -> tuple[list[int], int]:
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids)), max(1, len(ids))


def build_vocab(texts: list[str], allowed: list[str] | None = None,
                min_freq: int = 2) -> Vocab:
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(tokenize(t))
    if allowed is not None:                      # chi-square selected tokens
        keep = set(allowed)
        tokens = [t for t, c in counts.items() if t in keep and c >= 1]
    else:
        tokens = [t for t, c in counts.items() if c >= min_freq]
    return Vocab(tokens)


class TextDataset(Dataset):
    """Items are (ids_padded_to_max_len, true_length, label). Use collate_fn
    for dynamic padding to the longest sequence in the batch."""

    def __init__(self, texts: list[str], labels, vocab: Vocab, max_len: int):
        encoded = [vocab.encode_with_length(t, max_len) for t in texts]
        self.X = [e[0] for e in encoded]
        self.lengths = [e[1] for e in encoded]
        self.y = [int(v) for v in labels]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return torch.tensor(self.X[i], dtype=torch.long), self.lengths[i], torch.tensor(self.y[i], dtype=torch.long)


def collate_fn(batch):
    """Trim pads: return (x (B, Lmax_batch), lengths (B,), y (B,))."""
    max_len = max(1, max(int(b[1]) for b in batch))
    x = torch.zeros(len(batch), max_len, dtype=torch.long)
    lengths = torch.empty(len(batch), dtype=torch.long)
    y = torch.empty(len(batch), dtype=torch.long)
    for i, (ids, length, label) in enumerate(batch):
        n = min(int(length), max_len)
        x[i, :n] = ids[:n]
        lengths[i] = n
        y[i] = label
    return x, lengths, y
