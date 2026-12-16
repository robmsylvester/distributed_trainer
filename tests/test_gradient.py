"""Gradient probe unit tests."""

from __future__ import annotations

import torch
from torch import nn

from distributed_trainer.metrics.gradient import (
    GradientProbe,
    flatten_grads,
    flatten_params,
    gradient_cosine_alignment,
    update_alignment,
)


def test_update_alignment_scores_a_gradient_step_as_one() -> None:
    before = torch.tensor([1.0, -2.0, 0.5])
    grad = torch.tensor([0.3, 0.1, -0.4])
    assert abs(update_alignment(before, before - 0.1 * grad, grad) - 1.0) < 1e-5
    assert abs(update_alignment(before, before + 0.1 * grad, grad) + 1.0) < 1e-5


def test_flatten_params_returns_a_copy() -> None:
    model = nn.Linear(3, 2)
    flat = flatten_params(model.parameters())
    with torch.no_grad():
        model.weight.add_(1.0)
    assert not torch.equal(flat, flatten_params(model.parameters()))


def test_identical_grads_align() -> None:
    a = torch.tensor([1.0, 2.0, 3.0])
    assert abs(gradient_cosine_alignment(a, a) - 1.0) < 1e-5


def test_orthogonal_grads() -> None:
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.0, 1.0])
    assert abs(gradient_cosine_alignment(a, b)) < 1e-6


def test_probe_snapshot_roundtrip() -> None:
    model = nn.Linear(4, 2)
    x = torch.randn(3, 4)
    y = torch.randint(0, 2, (3,))
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    probe = GradientProbe()
    snap = probe.snapshot(model)
    assert snap.numel() == flatten_grads(model.parameters()).numel()
    assert abs(probe.alignment(model, snap) - 1.0) < 1e-5
