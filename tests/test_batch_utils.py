"""Data-iteration helper tests."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from distributed_trainer.training.batch_utils import RepeatingLoader, make_probe_loader


def _loader(n: int = 64, batch_size: int = 8) -> DataLoader:
    ds = TensorDataset(torch.arange(n).float().unsqueeze(1), torch.zeros(n, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def test_repeating_loader_reshuffles_each_pass() -> None:
    torch.manual_seed(0)
    loader = _loader()
    repeating = RepeatingLoader(loader)
    passes = []
    for _ in range(3):
        order = torch.cat([next(repeating)[0].squeeze(1) for _ in range(len(loader))])
        assert sorted(order.tolist()) == list(range(64)), "each pass covers the dataset once"
        passes.append(order)
    assert not torch.equal(passes[0], passes[1]) or not torch.equal(passes[1], passes[2])


def test_probe_loader_does_not_shift_training_order() -> None:
    def first_batch_after(probe: bool) -> torch.Tensor:
        torch.manual_seed(123)
        loader = _loader()
        if probe:
            next(iter(make_probe_loader(loader, seed=7)))
        return next(iter(loader))[0]

    assert torch.equal(first_batch_after(False), first_batch_after(True))
