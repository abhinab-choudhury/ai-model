"""CNN feature extraction + BiLSTM classifier (paper Sections 3.3-3.8).

Embedding -> [CNN branches (kernel 3/4/5 -> ReLU -> max-pool)]  (= "selected features")
          -> [BiLSTM over the embeddings]                       (context both ways)
concat -> dropout -> Dense -> 2-way softmax probabilities
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNBiLSTM(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 2,
                 embed_dim: int = 100, num_filters: int = 128,
                 kernel_sizes=(3, 4, 5), lstm_hidden: int = 128,
                 dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes)
        self.relu = nn.ReLU()
        self.bilstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True,
                              bidirectional=True)
        feat = num_filters * len(kernel_sizes) + 2 * lstm_hidden
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)                              # (B, L, D)
        cnn_in = emb.transpose(1, 2)                         # (B, D, L)
        cnn_feats = []
        for conv in self.convs:                              # Sections 3.4-3.5
            f = self.relu(conv(cnn_in))                      # (B, F, L-k+1)
            cnn_feats.append(f.max(dim=2).values)            # global max-pool
        _, (h, _) = self.bilstm(emb)                         # (2, B, H)
        lstm_feat = torch.cat([h[0], h[1]], dim=1)           # last fwd+bwd states
        feats = torch.cat(cnn_feats + [lstm_feat], dim=1)
        return self.fc(self.dropout(feats))                  # logits; softmax in loss/eval
