"""Dataset registry and DataLoader factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from distributed_trainer.config.schema import DataConfig
from distributed_trainer.data.base import BaseDatasetBuilder, DataBundle, DatasetSpec
from distributed_trainer.data.image import IMAGE_BUILDERS
from distributed_trainer.data.text import TEXT_BUILDERS

DATASET_REGISTRY: dict[str, BaseDatasetBuilder] = {
    **IMAGE_BUILDERS,
    **TEXT_BUILDERS,
}


def list_datasets() -> list[DatasetSpec]:
    """Return metadata for every registered dataset."""
    return [builder.spec for builder in DATASET_REGISTRY.values()]


def get_builder(name: str) -> BaseDatasetBuilder:
    """Look up a dataset builder by registry name."""
    key = name.lower().strip()
    if key not in DATASET_REGISTRY:
        known = ", ".join(sorted(DATASET_REGISTRY))
        raise KeyError(f"Unknown dataset '{name}'. Known: {known}")
    return DATASET_REGISTRY[key]


def download_dataset(name: str, root: str | Path) -> Path:
    """Download (or refresh) a registered dataset under ``root``."""
    builder = get_builder(name)
    return builder.download(Path(root))


def build_dataloaders(
    data_cfg: DataConfig,
    *,
    seed: int = 42,
    vocab_size: int = 10000,
) -> DataBundle:
    """Construct train/val DataLoaders from a :class:`DataConfig`.

    Args:
        data_cfg: Dataset and loader settings.
        seed: RNG seed for subsetting / splits.
        vocab_size: Vocabulary cap for text builders.

    Returns:
        :class:`DataBundle` ready for training.
    """
    builder = get_builder(data_cfg.name)
    build_kwargs: dict[str, Any] = {
        "root": Path(data_cfg.root),
        "val_fraction": data_cfg.val_fraction,
        "download": data_cfg.download,
        "max_train_samples": data_cfg.max_train_samples,
        "max_val_samples": data_cfg.max_val_samples,
        "seed": seed,
    }
    if builder.spec.modality == "text":
        build_kwargs["vocab_size"] = vocab_size

    train_ds, val_ds, extras = builder.build(**build_kwargs)
    collate_fn = extras.get("collate_fn")

    # pin_memory helps CUDA hosts; it is unnecessary on MPS/CPU and can warn.
    try:
        import torch

        pin_memory = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        pin_memory = False

    loader_kwargs: dict[str, Any] = {
        "batch_size": data_cfg.batch_size,
        "num_workers": data_cfg.num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": data_cfg.num_workers > 0,
    }
    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        spec=builder.spec,
        num_classes=builder.spec.num_classes,
        extras=extras,
    )
