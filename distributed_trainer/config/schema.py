"""Pydantic v2 configuration schema for baseline experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ExperimentConfig(BaseModel):
    """Top-level experiment identity and I/O."""

    name: str = "experiment"
    strategy: Literal["full_sgd", "ist"] = "full_sgd"
    seed: int = 42
    output_dir: Path = Path("./runs")
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    deterministic: bool = False


class DataConfig(BaseModel):
    """Dataset selection and DataLoader settings."""

    name: str = "cifar10"
    root: Path = Path("./data")
    batch_size: int = Field(default=128, ge=1)
    num_workers: int = Field(default=2, ge=0)
    download: bool = True
    val_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    max_train_samples: int | None = Field(default=None, ge=1)
    max_val_samples: int | None = Field(default=None, ge=1)


class ModelConfig(BaseModel):
    """Model architecture hyperparameters."""

    name: str = "simple_cnn"
    num_classes: int = Field(default=10, ge=2)
    hidden_dim: int = Field(default=256, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    # Text models
    vocab_size: int = Field(default=10000, ge=2)
    embed_dim: int = Field(default=128, ge=1)
    # Image models
    in_channels: int = Field(default=3, ge=1)


class OptimConfig(BaseModel):
    """Optimizer and LR schedule knobs."""

    name: Literal["sgd", "adam", "adamw"] = "sgd"
    lr: float = Field(default=0.1, gt=0.0)
    momentum: float = Field(default=0.9, ge=0.0)
    weight_decay: float = Field(default=5.0e-4, ge=0.0)
    betas: tuple[float, float] = (0.9, 0.999)


class TrainConfig(BaseModel):
    """Training loop cadence and logging."""

    epochs: int = Field(default=10, ge=1)
    log_every: int = Field(default=50, ge=1)
    grad_probe_every: int = Field(default=100, ge=1)
    eval_every_epochs: int = Field(default=1, ge=1)
    max_grad_norm: float | None = Field(default=None, gt=0.0)
    checkpoint_every_epochs: int = Field(default=1, ge=1)


class ISTConfig(BaseModel):
    """Independent Subnetwork Training hyperparameters.

    Workers each receive a random disjoint partition of hidden units
    (fraction ``subnet_fraction`` of width), train for ``local_steps``
    SGD iterations, then parameters are written back into the global model
    and a new partition is drawn.
    """

    num_workers: int = Field(default=4, ge=1)
    subnet_fraction: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Fraction of hidden units kept per layer in each subnet.",
    )
    local_steps: int = Field(default=10, ge=1)
    seed: int = 42
    sync_batchnorm_stats: bool = False


class TrainJobConfig(BaseModel):
    """Complete validated job configuration."""

    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    ist: ISTConfig = Field(default_factory=ISTConfig)

    @field_validator("experiment")
    @classmethod
    def _validate_strategy_fields(cls, experiment: ExperimentConfig) -> ExperimentConfig:
        return experiment

    def run_dir(self) -> Path:
        """Directory for this experiment's logs and checkpoints."""
        return self.experiment.output_dir / self.experiment.name


def load_config(path: str | Path) -> TrainJobConfig:
    """Load and validate a YAML (or JSON-compatible YAML) config file.

    Args:
        path: Path to a ``.yaml`` / ``.yml`` configuration file.

    Returns:
        Validated :class:`TrainJobConfig`.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    return TrainJobConfig.model_validate(raw)
