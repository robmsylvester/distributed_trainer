"""Device selection and reproducibility helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

DeviceKind = Literal["cuda", "mps", "cpu", "auto"]


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """Resolved compute device and human-readable summary."""

    device: torch.device
    kind: Literal["cuda", "mps", "cpu"]
    name: str
    cuda_available: bool
    mps_available: bool

    def __str__(self) -> str:
        return f"{self.kind}:{self.name}"


def resolve_device(preference: DeviceKind = "auto") -> DeviceInfo:
    """Pick a torch device from an explicit preference or best available.

    Args:
        preference: ``"auto"`` selects CUDA, then MPS, then CPU.

    Returns:
        Resolved :class:`DeviceInfo`.
    """
    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    if preference == "auto":
        if cuda_ok:
            kind: Literal["cuda", "mps", "cpu"] = "cuda"
        elif mps_ok:
            kind = "mps"
        else:
            kind = "cpu"
    else:
        kind = preference
        if kind == "cuda" and not cuda_ok:
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        if kind == "mps" and not mps_ok:
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")

    device = torch.device(kind)
    if kind == "cuda":
        name = torch.cuda.get_device_name(device.index or 0)
    elif kind == "mps":
        name = "Apple MPS"
    else:
        name = "CPU"

    return DeviceInfo(
        device=device,
        kind=kind,
        name=name,
        cuda_available=cuda_ok,
        mps_available=mps_ok,
    )


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs.

    Args:
        seed: Base seed.
        deterministic: If True, enable deterministic CuDNN algorithms (slower).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
