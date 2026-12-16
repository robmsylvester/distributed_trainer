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


def flatten_params(parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    """Concatenate parameter values into a single detached 1-D vector (a copy)."""
    chunks = [param.detach().reshape(-1) for param in parameters]
    if not chunks:
        return torch.zeros(0)
    return torch.cat(chunks).clone()


def update_alignment(
    params_before: torch.Tensor,
    params_after: torch.Tensor,
    reference_grad: torch.Tensor,
) -> float:
    """Cosine between the descent direction actually taken and ``reference_grad``.

    The applied update is ``params_after - params_before``; descent moves
    against the gradient, so a perfect full-gradient step scores ``1.0``.
    """
    descent = params_before - params_after
    return gradient_cosine_alignment(descent, reference_grad)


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
    """Compare a model's current ``.grad`` tensors against a reference gradient.

    Usage:
      1. Backpropagate the reference loss and ``ref = probe.snapshot(model)``.
      2. Zero grads and backpropagate the candidate loss.
      3. ``alignment = probe.alignment(model, ref)``.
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
