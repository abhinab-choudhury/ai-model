"""CNN feature extraction + BiLSTM classifier (paper Sections 3.3-3.8), v4.

Paper flow (conference draft Sec. 2-3): embeddings -> CNN local features ->
BiLSTM contextual modelling -> classifier. This implementation is therefore
*sequential* (CNN feature sequence feeds the BiLSTM), unlike v1-v3 which ran
CNN and BiLSTM in parallel.

v4 fixes a real bug in v1-v3: the BiLSTM final hidden states were read after
up to ~115 pad tokens (sequences are padded to 120), so the backward state
summarised padding rather than the last real token. v4 uses
pack_padded_sequence with true lengths and masked pooling (max + learned
attention) over the LSTM outputs, plus the CNN global-max features as a
residual local-feature branch.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNBiLSTM(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 2,
                 embed_dim: int = 200, num_filters: int = 128,
                 kernel_sizes=(3, 4, 5), lstm_hidden: int = 256,
                 num_layers: int = 2, dropout: float = 0.4, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.kernel_sizes = tuple(kernel_sizes)
        # No built-in padding: padding=k//2 gives output length L+1 for even
        # kernels (k=4) -> mismatch. Forward pads asymmetrically instead.
        self.convs = nn.ModuleList(
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes)
        self.relu = nn.ReLU()
        cnn_dim = num_filters * len(kernel_sizes)          # CNN sequence channels
        self.bilstm = nn.LSTM(cnn_dim, lstm_hidden, num_layers=num_layers,
                              batch_first=True, bidirectional=True,
                              dropout=dropout if num_layers > 1 else 0.0)
        self.attn_query = nn.Parameter(torch.randn(2 * lstm_hidden) * 0.01)
        pooled_dim = 2 * (2 * lstm_hidden) + cnn_dim       # attn + max LSTM pooled, CNN global
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(pooled_dim, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None:                                # derive from pad mask
            lengths = (x != self.pad_idx).sum(dim=1)
        lengths = lengths.to(dtype=torch.long).clamp(min=1)
        emb = self.embedding(x)                            # (B, L, D)
        cnn_in = emb.transpose(1, 2)                       # (B, D, L)
        branches, globals_ = [], []
        for conv, k in zip(self.convs, self.kernel_sizes):  # Sections 3.4-3.5 (same-length convs)
            padded = nn.functional.pad(cnn_in, (k // 2, k - 1 - k // 2))
            f = self.relu(conv(padded))                    # (B, F, L) for every k
            branches.append(f)
            globals_.append(f.max(dim=2).values)           # global max-pool per filter
        cnn_seq = torch.cat(branches, dim=1).transpose(1, 2)   # (B, L, 3F) -> BiLSTM input
        packed = nn.utils.rnn.pack_padded_sequence(
            cnn_seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.bilstm(packed)
        seq, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                  total_length=x.size(1))  # (B, L, 2H)
        mask = (torch.arange(seq.size(1), device=x.device).unsqueeze(0)
                < lengths.to(x.device).unsqueeze(1))       # (B, L) True = real token
        max_pool = seq.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        scores = (seq * self.attn_query).sum(dim=-1).masked_fill(~mask, float("-inf"))
        attn_pool = (seq * torch.softmax(scores, dim=1).unsqueeze(-1)).sum(dim=1)
        feats = torch.cat([attn_pool, max_pool, torch.cat(globals_, dim=1)], dim=1)
        h = self.relu(self.fc1(self.dropout(feats)))
        return self.fc2(self.dropout(h))                   # logits; softmax in loss/eval
