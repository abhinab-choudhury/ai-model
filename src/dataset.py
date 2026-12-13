"""Vocabulary + PyTorch dataset for the CNN-BiLSTM model."""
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
    def __init__(self, texts: list[str], labels, vocab: Vocab, max_len: int):
        self.X = [vocab.encode(t, max_len) for t in texts]
        self.y = [int(v) for v in labels]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return torch.tensor(self.X[i], dtype=torch.long), torch.tensor(self.y[i], dtype=torch.long)
