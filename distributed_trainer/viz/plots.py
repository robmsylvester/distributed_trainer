"""Matplotlib helpers for offline metric dumps."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_metric_curves(
    history: Mapping[str, Sequence[float]],
    output_path: str | Path,
    *,
    title: str = "Training metrics",
) -> Path:
    """Plot metric histories and save a PNG.

    Args:
        history: Mapping of series name → sequence of values (one per epoch/step).
        output_path: Destination ``.png`` path.
        title: Figure title.

    Returns:
        Path to the written image.
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, values in history.items():
        ax.plot(list(values), label=name)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel("value")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)
    return output
