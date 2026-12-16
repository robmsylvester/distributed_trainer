"""Shared dataset abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from torch.utils.data import DataLoader, Dataset

Modality = Literal["image", "text"]


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Static metadata describing a registered dataset."""

    name: str
    modality: Modality
    num_classes: int
    description: str
    default_in_channels: int | None = None


@dataclass(slots=True)
class DataBundle:
    """Train / val loaders plus dataset metadata for a training run."""

    train_loader: DataLoader
    val_loader: DataLoader
    spec: DatasetSpec
    num_classes: int
    extras: dict[str, Any]


class BaseDatasetBuilder(ABC):
    """Download and construct train/val datasets for one registered name."""

    spec: DatasetSpec

    @abstractmethod
    def download(self, root: Path) -> Path:
        """Ensure dataset files exist under ``root``; return the local path."""

    @abstractmethod
    def build(
        self,
        root: Path,
        *,
        val_fraction: float,
        download: bool,
        max_train_samples: int | None = None,
        max_val_samples: int | None = None,
        seed: int = 42,
    ) -> tuple[Dataset, Dataset, dict[str, Any]]:
        """Return ``(train_dataset, val_dataset, extras)``.

        ``extras`` may include tokenizer / vocab / transforms needed by the model.
        """


CollateFn = Callable[[list[Any]], Any]
