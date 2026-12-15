"""CPU smoke tests for Baseline 1 and Baseline 2 without dataset downloads."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from distributed_trainer.config.schema import (
    DataConfig,
    ExperimentConfig,
    ISTConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
    TrainJobConfig,
)
from distributed_trainer.data.base import DataBundle, DatasetSpec
from distributed_trainer.device import resolve_device
from distributed_trainer.models.cnn import MLPClassifier
from distributed_trainer.training.full_sgd import FullSGDTrainer
from distributed_trainer.training.ist import ISTTrainer


def _toy_bundle(batch_size: int = 8) -> DataBundle:
    images = torch.randn(32, 1, 28, 28)
    labels = torch.randint(0, 10, (32,))
    ds = TensorDataset(images, labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return DataBundle(
        train_loader=loader,
        val_loader=val_loader,
        spec=DatasetSpec(
            name="toy_mnist",
            modality="image",
            num_classes=10,
            description="Synthetic",
            default_in_channels=1,
        ),
        num_classes=10,
        extras={"modality": "image"},
    )


def _job(strategy: str, tmp_path: Path) -> TrainJobConfig:
    return TrainJobConfig(
        experiment=ExperimentConfig(
            name=f"test_{strategy}",
            strategy=strategy,  # type: ignore[arg-type]
            seed=0,
            output_dir=tmp_path,
            device="cpu",
        ),
        data=DataConfig(name="mnist", root=tmp_path / "data", batch_size=8, num_workers=0),
        model=ModelConfig(name="mlp", num_classes=10, hidden_dim=32, in_channels=1),
        optim=OptimConfig(name="sgd", lr=0.05, momentum=0.0, weight_decay=0.0),
        train=TrainConfig(
            epochs=1,
            log_every=1,
            grad_probe_every=1,
            eval_every_epochs=1,
            checkpoint_every_epochs=1,
        ),
        ist=ISTConfig(num_workers=2, subnet_fraction=0.5, local_steps=2, seed=0),
    )


def test_full_sgd_smoke(tmp_path: Path) -> None:
    cfg = _job("full_sgd", tmp_path)
    data = _toy_bundle()
    model = MLPClassifier(in_channels=1, image_size=28, num_classes=10, hidden_dim=32)
    trainer = FullSGDTrainer(model, data, cfg, device_info=resolve_device("cpu"))
    history = trainer.fit()
    trainer.close()
    assert "train/loss" in history
    assert (tmp_path / "test_full_sgd" / "tb").exists()
    assert (tmp_path / "test_full_sgd" / "plots" / "metrics.png").is_file()


def test_ist_smoke(tmp_path: Path) -> None:
    cfg = _job("ist", tmp_path)
    data = _toy_bundle()
    model = MLPClassifier(in_channels=1, image_size=28, num_classes=10, hidden_dim=32)
    trainer = ISTTrainer(model, data, cfg, device_info=resolve_device("cpu"))
    history = trainer.fit()
    trainer.close()
    assert "train/loss" in history
    assert (tmp_path / "test_ist" / "checkpoints" / "best.pt").is_file()
