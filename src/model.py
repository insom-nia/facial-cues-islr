"""Small Transformer encoder. Only the input projection differs between configurations."""
from __future__ import annotations

import torch
from torch import nn


class SignTransformer(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, num_frames: int,
                 d_model: int = 128, heads: int = 4, layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.position = nn.Parameter(torch.zeros(1, num_frames, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.project(x) + self.position)
        return self.head(h.mean(dim=1))
