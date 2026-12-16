"""IST partitioning, subnetwork view, ownership, and merge tests."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from distributed_trainer.models.cnn import MLPClassifier, SimpleCNN
from distributed_trainer.training.subnet import (
    SubnetMerger,
    SubnetworkView,
    clone_state,
    discover_ist_layers,
    ownership_masks,
    sample_width_partitions,
)


def _mlp(hidden_dim: int = 32) -> MLPClassifier:
    return MLPClassifier(
        in_channels=1, image_size=28, num_classes=10, hidden_dim=hidden_dim, dropout=0.0
    )


def test_discover_ist_layers_uses_declared_pairs() -> None:
    model = _mlp()
    pairs = discover_ist_layers(model)
    assert [(p.producer_name, p.consumer_name) for p in pairs] == [
        ("fc1", "fc2"),
        ("fc2", "fc3"),
    ]


def test_discover_ist_layers_falls_back_to_consecutive_linears() -> None:
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 2))
    pairs = discover_ist_layers(model)
    assert [(p.producer_name, p.consumer_name) for p in pairs] == [("0", "2"), ("2", "4")]


def test_disjoint_partitions_cover_unique_units() -> None:
    model = _mlp()
    gen = torch.Generator().manual_seed(0)
    masks = sample_width_partitions(model, num_workers=2, subnet_fraction=0.5, generator=gen)
    for part in masks.partitions:
        a = set(part.worker_indices[0].tolist())
        b = set(part.worker_indices[1].tolist())
        assert a.isdisjoint(b)
        assert len(a) == len(b) == 16


def test_overlapping_partitions_when_fraction_exceeds_share() -> None:
    model = _mlp()
    masks = sample_width_partitions(model, num_workers=4, subnet_fraction=0.5)
    for part in masks.partitions:
        assert all(idx.numel() == 16 for idx in part.worker_indices)


def test_view_zeros_inactive_units_and_rescales_kept_units() -> None:
    model = _mlp().eval()
    masks = sample_width_partitions(model, num_workers=2, subnet_fraction=0.5)
    kept = masks.indices_for(0, "fc1")
    dropped = masks.indices_for(1, "fc1")
    x = torch.randn(4, 1, 28, 28)
    full_fc1 = model.fc1(model.flatten(x))

    captured: dict[str, torch.Tensor] = {}

    def capture_fc2_input(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        captured["in"] = inputs[0].detach().clone()

    probe = model.fc2.register_forward_pre_hook(capture_fc2_input)
    with SubnetworkView(model, masks, worker_id=0, rescale=True) as view:
        logits = view(x)
    probe.remove()

    assert logits.shape == (4, 10)
    fc2_in = captured["in"]
    assert torch.all(fc2_in[:, dropped] == 0)
    torch.testing.assert_close(fc2_in[:, kept], 2.0 * torch.relu(full_fc1[:, kept]))
    assert not model.fc1._forward_hooks, "hooks must be removed on exit"


def test_ownership_masks_cover_rows_and_consumer_columns() -> None:
    model = _mlp()
    masks = sample_width_partitions(model, num_workers=2, subnet_fraction=0.5)
    owned = ownership_masks(model, masks, worker_id=0)
    k1 = masks.indices_for(0, "fc1")
    k2 = masks.indices_for(0, "fc2")

    assert set(owned) == {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "fc3.weight"}
    assert owned["fc1.weight"][k1].all() and owned["fc1.weight"].sum() == k1.numel() * 784
    expected_fc2 = torch.zeros(32, 32, dtype=torch.bool)
    expected_fc2[k2.unsqueeze(1), k1.unsqueeze(0)] = True
    assert torch.equal(owned["fc2.weight"], expected_fc2)
    assert owned["fc3.weight"][:, k2].all() and owned["fc3.weight"].sum() == 10 * k2.numel()


def test_disjoint_ownership_partitions_every_entry_once() -> None:
    model = _mlp()
    masks = sample_width_partitions(model, num_workers=2, subnet_fraction=0.5)
    a = ownership_masks(model, masks, 0)
    b = ownership_masks(model, masks, 1)
    for name in ("fc1.weight", "fc1.bias", "fc3.weight"):
        assert torch.equal(a[name] ^ b[name], torch.ones_like(a[name]))
    # fc2 cross-blocks (worker-0 rows x worker-1 cols) belong to no one.
    assert not (a["fc2.weight"] & b["fc2.weight"]).any()


def test_merger_takes_owned_entries_and_averages_shared() -> None:
    model = _mlp()
    masks = sample_width_partitions(model, num_workers=2, subnet_fraction=0.5)
    start = clone_state(model)
    merger = SubnetMerger(model)

    trained = {}
    for worker_id, value in enumerate((1.0, 3.0)):
        model.load_state_dict(start)
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(value)
        trained[worker_id] = ownership_masks(model, masks, worker_id)
        merger.add(model, trained[worker_id])
    merger.write_to(model, start)

    fc1 = model.fc1.weight
    assert torch.all(fc1[trained[0]["fc1.weight"]] == 1.0)
    assert torch.all(fc1[trained[1]["fc1.weight"]] == 3.0)
    assert torch.all(model.fc3.bias == 2.0), "shared params are averaged"
    unowned = ~(trained[0]["fc2.weight"] | trained[1]["fc2.weight"])
    torch.testing.assert_close(model.fc2.weight[unowned], start["fc2.weight"][unowned])


def test_merger_averages_batchnorm_running_stats() -> None:
    model = SimpleCNN(in_channels=1, num_classes=10, hidden_dim=8)
    masks = sample_width_partitions(model, num_workers=2, subnet_fraction=0.5)
    start = clone_state(model)
    merger = SubnetMerger(model)
    bn = model.features[1]
    for worker_id, value in enumerate((2.0, 4.0)):
        model.load_state_dict(start)
        bn.running_mean.fill_(value)
        merger.add(model, ownership_masks(model, masks, worker_id))
    merger.write_to(model, start)
    assert torch.all(bn.running_mean == 3.0)


def test_invalid_fraction_rejected() -> None:
    with pytest.raises(ValueError):
        sample_width_partitions(_mlp(), num_workers=2, subnet_fraction=0.0)
