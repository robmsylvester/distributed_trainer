"""Convolutional baselines for image classification."""

from __future__ import annotations

import torch
from torch import nn

from distributed_trainer.models.base import ClassificationModel


class SimpleCNN(ClassificationModel):
    """Small CNN suitable for CIFAR / MNIST-scale experiments.

    Architecture keeps a clear width axis in the final MLP head so IST can
    partition hidden units without rewriting convolutional filters.
    """

    def __init__(
        self,
        *,
        in_channels: int = 3,
        num_classes: int = 10,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 4 * 4, hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

        # (producer, consumer) pairs whose hidden units IST partitions.
        self.ist_layer_pairs: tuple[tuple[nn.Linear, nn.Linear], ...] = ((self.fc1, self.fc2),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Image batch ``[B, C, H, W]``.

        Returns:
            Logits ``[B, num_classes]``.
        """
        h = self.flatten(self.features(x))
        h = self.drop(self.act(self.fc1(h)))
        return self.fc2(h)


class MLPClassifier(ClassificationModel):
    """Fully-connected MLP over flattened images (useful for MNIST)."""

    def __init__(
        self,
        *,
        in_channels: int = 1,
        image_size: int = 28,
        num_classes: int = 10,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        in_features = in_channels * image_size * image_size
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.ist_layer_pairs: tuple[tuple[nn.Linear, nn.Linear], ...] = (
            (self.fc1, self.fc2),
            (self.fc2, self.fc3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.flatten(x)
        h = self.drop(self.act(self.fc1(h)))
        h = self.drop(self.act(self.fc2(h)))
        return self.fc3(h)
