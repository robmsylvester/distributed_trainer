"""Device helper tests."""

from __future__ import annotations

from distributed_trainer.device import resolve_device, seed_everything


def test_resolve_cpu() -> None:
    info = resolve_device("cpu")
    assert info.kind == "cpu"
    assert str(info.device) == "cpu"


def test_seed_everything_runs() -> None:
    seed_everything(123)
