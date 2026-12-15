"""Model factory / registry."""

from __future__ import annotations

from typing import Any, Callable

from torch import nn

from distributed_trainer.config.schema import ModelConfig
from distributed_trainer.models.cnn import MLPClassifier, SimpleCNN
from distributed_trainer.models.text_cnn import TextCNN

ModelFactory = Callable[..., nn.Module]

MODEL_REGISTRY: dict[str, ModelFactory] = {
    "simple_cnn": SimpleCNN,
    "mlp": MLPClassifier,
    "text_cnn": TextCNN,
}


def list_models() -> list[str]:
    """Registered model names."""
    return sorted(MODEL_REGISTRY)


def build_model(model_cfg: ModelConfig, *, extras: dict[str, Any] | None = None) -> nn.Module:
    """Instantiate a model from config and optional data ``extras``.

    Args:
        model_cfg: Architecture hyperparameters.
        extras: Dataset extras (e.g. ``vocab_size``, ``pad_idx``, modality).

    Returns:
        An ``nn.Module`` emitting classification logits.
    """
    extras = extras or {}
    name = model_cfg.name.lower().strip()
    if name not in MODEL_REGISTRY:
        known = ", ".join(list_models())
        raise KeyError(f"Unknown model '{model_cfg.name}'. Known: {known}")

    kwargs: dict[str, Any] = {
        "num_classes": model_cfg.num_classes,
        "hidden_dim": model_cfg.hidden_dim,
        "dropout": model_cfg.dropout,
    }

    if name in {"simple_cnn", "mlp"}:
        kwargs["in_channels"] = model_cfg.in_channels or extras.get("in_channels", 3)
        if name == "mlp":
            # MNIST-sized default; callers can override via config later if needed.
            kwargs.setdefault("image_size", 28 if kwargs["in_channels"] == 1 else 32)

    if name == "text_cnn":
        kwargs["vocab_size"] = extras.get("vocab_size", model_cfg.vocab_size)
        kwargs["embed_dim"] = model_cfg.embed_dim
        kwargs["pad_idx"] = extras.get("pad_idx", 0)

    return MODEL_REGISTRY[name](**kwargs)
