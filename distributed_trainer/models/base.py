"""Shared model utilities."""

from __future__ import annotations

from typing import Iterator

import torch
from torch import nn


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    """Count parameters in a module."""
    params: Iterator[torch.nn.Parameter] = (
        (p for p in module.parameters() if p.requires_grad)
        if trainable_only
        else module.parameters()
    )
    return sum(p.numel() for p in params)


class ClassificationModel(nn.Module):
    """Marker base class for models that emit class logits."""

    def forward(self, *args, **kwargs) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError
