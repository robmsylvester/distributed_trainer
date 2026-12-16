"""Batch unpacking helpers shared by trainers."""

from __future__ import annotations

from typing import Any, Iterator

import torch
from torch.utils.data import DataLoader


class RepeatingLoader:
    """Iterate a DataLoader forever, starting a fresh pass whenever one ends.

    Each new pass calls ``iter(loader)`` again, so a shuffling loader reshuffles
    every pass (unlike ``itertools.cycle``, which caches and replays the first
    pass and holds it all in memory).
    """

    def __init__(self, loader: DataLoader) -> None:
        self.loader = loader
        self._iterator: Iterator[Any] = iter(loader)

    def __iter__(self) -> RepeatingLoader:
        return self

    def __next__(self) -> Any:
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self.loader)
            return next(self._iterator)


def make_probe_loader(loader: DataLoader, *, seed: int) -> DataLoader:
    """Build an independently shuffled view of ``loader``'s dataset for probes.

    Probe batches come from their own seeded sampler so that probing never
    shifts the order in which the training loader visits data.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=loader.collate_fn,
        num_workers=0,
    )


def batch_size_of(batch: Any, *, modality: str) -> int:
    """Number of examples in a loader batch."""
    _, labels = unpack_batch(batch, modality=modality)
    return int(labels.size(0))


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
