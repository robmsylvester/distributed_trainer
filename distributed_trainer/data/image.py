"""Image dataset downloaders (torchvision)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

from distributed_trainer.data.base import BaseDatasetBuilder, DatasetSpec

_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD = (0.2470, 0.2435, 0.2616)
_MNIST_MEAN = (0.1307,)
_MNIST_STD = (0.3081,)


def _maybe_subset(dataset: Dataset, max_samples: int | None, seed: int) -> Dataset:
    if max_samples is None or max_samples >= len(dataset):  # type: ignore[arg-type]
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()  # type: ignore[arg-type]
    return Subset(dataset, indices)


class _TorchvisionImageBuilder(BaseDatasetBuilder):
    """Shared helper for torchvision classification datasets.

    Uses the official train split for training and the official test split
    as validation (common for these baselines).
    """

    dataset_cls: type
    train_transform: transforms.Compose
    eval_transform: transforms.Compose

    def download(self, root: Path) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        self.dataset_cls(root=str(root), train=True, download=True)
        self.dataset_cls(root=str(root), train=False, download=True)
        return root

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
        del val_fraction  # Official test split is used as validation.
        root.mkdir(parents=True, exist_ok=True)
        train_ds = self.dataset_cls(
            root=str(root),
            train=True,
            download=download,
            transform=self.train_transform,
        )
        val_ds = self.dataset_cls(
            root=str(root),
            train=False,
            download=download,
            transform=self.eval_transform,
        )
        train_ds = _maybe_subset(train_ds, max_train_samples, seed)
        val_ds = _maybe_subset(val_ds, max_val_samples, seed + 1)
        extras = {
            "modality": "image",
            "train_transform": self.train_transform,
            "eval_transform": self.eval_transform,
        }
        return train_ds, val_ds, extras


class CIFAR10Builder(_TorchvisionImageBuilder):
    """CIFAR-10 image classification (10 classes, 32×32 RGB)."""

    spec = DatasetSpec(
        name="cifar10",
        modality="image",
        num_classes=10,
        description="CIFAR-10 (torchvision)",
        default_in_channels=3,
    )
    dataset_cls = datasets.CIFAR10
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
        ]
    )


class CIFAR100Builder(_TorchvisionImageBuilder):
    """CIFAR-100 image classification (100 classes, 32×32 RGB)."""

    spec = DatasetSpec(
        name="cifar100",
        modality="image",
        num_classes=100,
        description="CIFAR-100 (torchvision)",
        default_in_channels=3,
    )
    dataset_cls = datasets.CIFAR100
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
        ]
    )


class MNISTBuilder(_TorchvisionImageBuilder):
    """MNIST handwritten digits (10 classes, 28×28 grayscale)."""

    spec = DatasetSpec(
        name="mnist",
        modality="image",
        num_classes=10,
        description="MNIST (torchvision)",
        default_in_channels=1,
    )
    dataset_cls = datasets.MNIST
    train_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(_MNIST_MEAN, _MNIST_STD),
        ]
    )
    eval_transform = train_transform


class FashionMNISTBuilder(_TorchvisionImageBuilder):
    """Fashion-MNIST clothing classification (10 classes, 28×28 grayscale)."""

    spec = DatasetSpec(
        name="fashion_mnist",
        modality="image",
        num_classes=10,
        description="Fashion-MNIST (torchvision)",
        default_in_channels=1,
    )
    dataset_cls = datasets.FashionMNIST
    train_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(_MNIST_MEAN, _MNIST_STD),
        ]
    )
    eval_transform = train_transform


IMAGE_BUILDERS: dict[str, BaseDatasetBuilder] = {
    "cifar10": CIFAR10Builder(),
    "cifar100": CIFAR100Builder(),
    "mnist": MNISTBuilder(),
    "fashion_mnist": FashionMNISTBuilder(),
}
