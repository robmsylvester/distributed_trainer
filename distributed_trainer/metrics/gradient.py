"""Gradient statistics and alignment probes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn


def flatten_grads(parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    """Concatenate parameter gradients into a single 1-D vector.

    Parameters without gradients contribute zeros of matching shape.
    """
    chunks: list[torch.Tensor] = []
    for param in parameters:
        if param.grad is None:
            chunks.append(torch.zeros(param.numel(), device=param.device, dtype=param.dtype))
        else:
            chunks.append(param.grad.detach().reshape(-1))
    if not chunks:
        return torch.zeros(0)
    return torch.cat(chunks)


def gradient_global_norm(parameters: Iterable[nn.Parameter]) -> float:
    """L2 norm of the concatenated gradient vector."""
    flat = flatten_grads(parameters)
    if flat.numel() == 0:
        return 0.0
    return float(flat.norm(p=2).item())


def gradient_cosine_alignment(grad_a: torch.Tensor, grad_b: torch.Tensor) -> float:
    """Cosine similarity between two flattened gradient vectors."""
    if grad_a.numel() == 0 or grad_b.numel() == 0:
        return 0.0
    if grad_a.shape != grad_b.shape:
        raise ValueError(f"Shape mismatch: {grad_a.shape} vs {grad_b.shape}")
    denom = grad_a.norm(p=2) * grad_b.norm(p=2)
    if float(denom) == 0.0:
        return 0.0
    return float(torch.dot(grad_a, grad_b).div(denom).item())


@dataclass
class GradientProbe:
    """Compare a candidate gradient estimate against the true full-network grad.

    Typical IST usage:
      1. Compute true grads on a probe batch with the full model.
      2. Snapshot ``true = probe.snapshot(model)``.
      3. Zero grads, run the worker / subnet forward-backward.
      4. ``alignment = probe.alignment(model, true)``.
    """

    def snapshot(self, model: nn.Module) -> torch.Tensor:
        """Capture the current parameter gradients as a flat CPU tensor."""
        return flatten_grads(model.parameters()).detach().cpu()

    def alignment(self, model: nn.Module, reference: torch.Tensor) -> float:
        """Cosine alignment between current grads and a reference snapshot."""
        current = flatten_grads(model.parameters()).detach().cpu()
        return gradient_cosine_alignment(current, reference)

    def named_norms(self, model: nn.Module) -> dict[str, float]:
        """Per-parameter gradient L2 norms keyed by parameter name."""
        out: dict[str, float] = {}
        for name, param in model.named_parameters():
            if param.grad is None:
                out[name] = 0.0
            else:
                out[name] = float(param.grad.detach().norm(p=2).item())
        return out
