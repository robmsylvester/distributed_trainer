"""Training strategies (full SGD, IST) and shared utilities."""

from distributed_trainer.training.base_trainer import BaseTrainer
from distributed_trainer.training.full_sgd import FullSGDTrainer
from distributed_trainer.training.ist import ISTTrainer
from distributed_trainer.training.registry import build_trainer

__all__ = [
    "BaseTrainer",
    "FullSGDTrainer",
    "ISTTrainer",
    "build_trainer",
]
