"""Config loading tests."""

from __future__ import annotations

from pathlib import Path

from distributed_trainer.config import TrainJobConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_validates() -> None:
    cfg = TrainJobConfig()
    assert cfg.experiment.strategy == "full_sgd"
    assert cfg.ist.subnet_fraction == 0.5


def test_load_baseline_configs() -> None:
    for name in (
        "baseline1_full_sgd.yaml",
        "baseline2_ist.yaml",
        "smoke_mnist_full_sgd.yaml",
        "smoke_mnist_ist.yaml",
    ):
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.experiment.name
        assert cfg.experiment.strategy in {"full_sgd", "ist"}
