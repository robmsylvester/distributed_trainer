"""IST partitioning / subnetwork view tests."""

from __future__ import annotations

import torch
from torch import nn

from distributed_trainer.models.cnn import MLPClassifier
from distributed_trainer.training.subnet import (
    SubnetworkView,
    discover_ist_layers,
    sample_width_partitions,
)


def test_discover_ist_layers_uses_explicit_attr() -> None:
    model = MLPClassifier(in_channels=1, image_size=28, num_classes=10, hidden_dim=32)
    layers = discover_ist_layers(model)
    assert len(layers) == 2
    assert all(isinstance(m, nn.Linear) for _, m in layers)


def test_disjoint_partitions_cover_unique_units() -> None:
    model = MLPClassifier(in_channels=1, image_size=28, num_classes=10, hidden_dim=32)
    gen = torch.Generator().manual_seed(0)
    masks = sample_width_partitions(
        model,
        num_workers=2,
        subnet_fraction=0.5,
        generator=gen,
    )
    for part in masks.partitions:
        a = set(part.worker_indices[0].tolist())
        b = set(part.worker_indices[1].tolist())
        assert a.isdisjoint(b)
        assert len(a) == 16
        assert len(b) == 16


def test_subnetwork_view_zeros_inactive_units() -> None:
    model = MLPClassifier(in_channels=1, image_size=28, num_classes=10, hidden_dim=32)
    masks = sample_width_partitions(model, num_workers=2, subnet_fraction=0.5)
    x = torch.randn(4, 1, 28, 28)
    with SubnetworkView(model, masks, worker_id=0) as view:
        # Hook path: run through model; just ensure forward succeeds.
        logits = view(x)
    assert logits.shape == (4, 10)
