"""Thin TensorBoard wrapper used by trainers."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    """Log scalars, histograms, and text to a local TensorBoard run directory."""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self.log_dir))

    def log_scalars(self, tag_to_value: Mapping[str, float], step: int) -> None:
        for tag, value in tag_to_value.items():
            self._writer.add_scalar(tag, float(value), global_step=step)

    def log_histogram(self, tag: str, values: torch.Tensor, step: int) -> None:
        self._writer.add_histogram(tag, values.detach().float().cpu(), global_step=step)

    def log_text(self, tag: str, text: str, step: int = 0) -> None:
        self._writer.add_text(tag, text, global_step=step)

    def flush(self) -> None:
        self._writer.flush()

    def close(self) -> None:
        self._writer.flush()
        self._writer.close()

    def __enter__(self) -> TensorBoardLogger:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
