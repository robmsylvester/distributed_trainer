"""CPU tests for Baseline 1 and Baseline 2 without dataset downloads."""

from __future__ import annotations

import json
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
from distributed_trainer.metrics.gradient import flatten_params
from distributed_trainer.models.cnn import MLPClassifier, SimpleCNN
from distributed_trainer.training.full_sgd import FullSGDTrainer
from distributed_trainer.training.ist import ISTTrainer


def _toy_bundle(batch_size: int = 8, num_samples: int = 32) -> DataBundle:
    images = torch.randn(num_samples, 1, 28, 28)
    labels = torch.randint(0, 10, (num_samples,))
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


def _job(strategy: str, tmp_path: Path, *, grad_probe_every: int = 1) -> TrainJobConfig:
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
        optim=OptimConfig(name="sgd", lr=0.05, momentum=0.9, weight_decay=1e-4),
        train=TrainConfig(
            epochs=1,
            log_every=1,
            grad_probe_every=grad_probe_every,
            grad_probe_batches=2,
            eval_every_epochs=1,
            checkpoint_every_epochs=1,
        ),
        ist=ISTConfig(num_workers=2, local_steps=2, seed=0),
    )


def _mlp() -> MLPClassifier:
    torch.manual_seed(0)
    return MLPClassifier(in_channels=1, image_size=28, num_classes=10, hidden_dim=32)


def _logged_keys(run_dir: Path) -> set[str]:
    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return {key for line in lines for key in json.loads(line)}


def test_full_sgd_smoke(tmp_path: Path) -> None:
    trainer = FullSGDTrainer(
        _mlp(), _toy_bundle(), _job("full_sgd", tmp_path), device_info=resolve_device("cpu")
    )
    history = trainer.fit()
    trainer.close()
    assert "train/loss" in history
    assert (tmp_path / "test_full_sgd" / "tb").exists()
    assert (tmp_path / "test_full_sgd" / "plots" / "metrics.png").is_file()
    keys = _logged_keys(tmp_path / "test_full_sgd")
    assert {"grad/minibatch_alignment", "grad/round_update_alignment"} <= keys
    assert {"samples_seen", "optimizer_steps", "rounds", "val/loss"} <= keys


def test_ist_smoke(tmp_path: Path) -> None:
    trainer = ISTTrainer(
        _mlp(), _toy_bundle(), _job("ist", tmp_path), device_info=resolve_device("cpu")
    )
    history = trainer.fit()
    trainer.close()
    assert "train/loss" in history
    assert (tmp_path / "test_ist" / "checkpoints" / "best.pt").is_file()
    assert "grad/round_update_alignment" in _logged_keys(tmp_path / "test_ist")


def test_epoch_budgets_match_in_samples(tmp_path: Path) -> None:
    data = _toy_bundle(num_samples=32)
    full = FullSGDTrainer(
        _mlp(), data, _job("full_sgd", tmp_path), device_info=resolve_device("cpu")
    )
    full.train_epoch(1)
    full.close()
    ist = ISTTrainer(_mlp(), data, _job("ist", tmp_path), device_info=resolve_device("cpu"))
    ist.train_epoch(1)
    ist.close()

    assert full.budget.samples_seen == ist.budget.samples_seen == 32
    assert full.budget.optimizer_steps == ist.budget.optimizer_steps == 4
    assert full.budget.rounds == 4
    assert ist.budget.rounds == 1


def test_probing_does_not_change_training(tmp_path: Path) -> None:
    def final_params(strategy: str, every: int) -> torch.Tensor:
        cls = FullSGDTrainer if strategy == "full_sgd" else ISTTrainer
        cfg = _job(strategy, tmp_path / f"{strategy}_{every}", grad_probe_every=every)
        trainer = cls(_mlp(), _toy_bundle(), cfg, device_info=resolve_device("cpu"))
        trainer.train_epoch(1)
        trainer.close()
        return flatten_params(trainer.model.parameters())

    for strategy in ("full_sgd", "ist"):
        torch.testing.assert_close(final_params(strategy, 1), final_params(strategy, 10_000))


def test_reference_gradient_preserves_buffers(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = SimpleCNN(in_channels=1, num_classes=10, hidden_dim=16)
    cfg = _job("full_sgd", tmp_path)
    cfg.model.name = "simple_cnn"
    trainer = FullSGDTrainer(model, _toy_bundle(), cfg, device_info=resolve_device("cpu"))
    before = {n: b.clone() for n, b in trainer.model.named_buffers()}
    reference = trainer.reference_gradient()
    trainer.close()

    assert reference.norm() > 0
    for name, buf in trainer.model.named_buffers():
        assert torch.equal(buf, before[name]), name
    assert all(p.grad is None for p in trainer.model.parameters())


class _RecordingIST(ISTTrainer):
    """Records the weights each worker starts from."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.worker_starts: list[torch.Tensor] = []

    def _train_worker(self, masks, worker_id, meter) -> None:
        self.worker_starts.append(flatten_params(self.model.parameters()))
        super()._train_worker(masks, worker_id, meter)


def test_ist_workers_start_from_the_same_snapshot(tmp_path: Path) -> None:
    trainer = _RecordingIST(
        _mlp(), _toy_bundle(), _job("ist", tmp_path), device_info=resolve_device("cpu")
    )
    trainer.train_epoch(1)
    trainer.close()
    first, second = trainer.worker_starts[:2]
    torch.testing.assert_close(first, second)
    assert not torch.equal(first, flatten_params(trainer.model.parameters()))
