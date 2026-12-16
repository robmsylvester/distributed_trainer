"""Trainer factory."""

from __future__ import annotations

from torch import nn

from distributed_trainer.config.schema import TrainJobConfig
from distributed_trainer.data.base import DataBundle
from distributed_trainer.device import DeviceInfo
from distributed_trainer.training.base_trainer import BaseTrainer
from distributed_trainer.training.full_sgd import FullSGDTrainer
from distributed_trainer.training.ist import ISTTrainer

_TRAINER_MAP: dict[str, type[BaseTrainer]] = {
    "full_sgd": FullSGDTrainer,
    "ist": ISTTrainer,
}


def build_trainer(
    model: nn.Module,
    data: DataBundle,
    config: TrainJobConfig,
    *,
    device_info: DeviceInfo | None = None,
) -> BaseTrainer:
    """Construct the trainer matching ``config.experiment.strategy``."""
    strategy = config.experiment.strategy
    if strategy not in _TRAINER_MAP:
        known = ", ".join(sorted(_TRAINER_MAP))
        raise KeyError(f"Unknown strategy '{strategy}'. Known: {known}")
    return _TRAINER_MAP[strategy](model, data, config, device_info=device_info)
