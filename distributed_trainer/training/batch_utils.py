"""Batch unpacking helpers shared by trainers."""

from __future__ import annotations

from typing import Any

import torch


def move_batch_to_device(batch: Any, device: torch.device) -> Any:
    """Recursively move tensors in a batch structure to ``device``."""
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, (list, tuple)):
        moved = [move_batch_to_device(x, device) for x in batch]
        return type(batch)(moved)
    if isinstance(batch, dict):
        return {k: move_batch_to_device(v, device) for k, v in batch.items()}
    return batch


def unpack_batch(
    batch: Any,
    *,
    modality: str,
) -> tuple[tuple[Any, ...], torch.Tensor]:
    """Normalize DataLoader batches into ``(model_args, labels)``.

    Image loaders yield ``(images, labels)``.
    Text loaders yield ``(input_ids, lengths, labels)``.
    """
    if modality == "image":
        inputs, labels = batch
        return (inputs,), labels
    if modality == "text":
        if len(batch) == 3:
            input_ids, lengths, labels = batch
            return (input_ids, lengths), labels
        input_ids, labels = batch
        return (input_ids,), labels
    raise ValueError(f"Unsupported modality: {modality}")


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Top-1 accuracy for a classification batch."""
    preds = logits.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    return float(correct) / max(1, labels.size(0))
