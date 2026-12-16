"""Lightweight text classifiers for baseline experiments."""

from __future__ import annotations

import torch
from torch import nn

from distributed_trainer.models.base import ClassificationModel


class TextCNN(ClassificationModel):
    """Kim-style TextCNN with an IST-partitionable dense head."""

    def __init__(
        self,
        *,
        vocab_size: int,
        embed_dim: int = 128,
        num_classes: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        pad_idx: int = 0,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        num_filters: int = 64,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2)
                for k in kernel_sizes
            ]
        )
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        conv_out = num_filters * len(kernel_sizes)
        self.fc1 = nn.Linear(conv_out, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.ist_layer_pairs: tuple[tuple[nn.Linear, nn.Linear], ...] = ((self.fc1, self.fc2),)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Token ids ``[B, T]``.
            lengths: Optional sequence lengths (unused; kept for collate compat).

        Returns:
            Logits ``[B, num_classes]``.
        """
        del lengths
        # embedding: [B, T, E] -> [B, E, T] for Conv1d
        emb = self.embedding(input_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            h = self.act(conv(emb))
            h = torch.amax(h, dim=-1)
            pooled.append(h)
        h = torch.cat(pooled, dim=-1)
        h = self.drop(self.act(self.fc1(h)))
        return self.fc2(h)
