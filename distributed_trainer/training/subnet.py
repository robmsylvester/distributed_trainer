"""Subnetwork partitioning utilities for Independent Subnetwork Training.

IST randomly partitions the *width* of selected Linear layers into disjoint
worker masks, trains each masked subnetwork independently for a few local
steps, then writes updated weights back into the global model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(slots=True)
class WidthPartition:
    """Disjoint neuron-index masks for one Linear layer across workers."""

    layer_name: str
    out_features: int
    worker_indices: list[torch.Tensor]  # each LongTensor of kept output units


@dataclass(slots=True)
class SubnetMaskSet:
    """Collection of width partitions for one IST round."""

    partitions: list[WidthPartition]
    num_workers: int

    def indices_for(self, worker_id: int, layer_name: str) -> torch.Tensor:
        """Return kept output indices for ``(worker_id, layer_name)``."""
        for part in self.partitions:
            if part.layer_name == layer_name:
                return part.worker_indices[worker_id]
        raise KeyError(f"No partition for layer '{layer_name}'")


def discover_ist_layers(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    """Find Linear layers marked for IST width partitioning.

    Prefers an explicit ``model.ist_width_layers`` attribute; otherwise falls
    back to every ``nn.Linear`` except the final classifier if detectable.
    """
    explicit = getattr(model, "ist_width_layers", None)
    if explicit is not None:
        # Map modules back to names.
        id_to_name = {id(module): name for name, module in model.named_modules()}
        layers: list[tuple[str, nn.Linear]] = []
        for module in explicit:
            if not isinstance(module, nn.Linear):
                raise TypeError("ist_width_layers entries must be nn.Linear")
            name = id_to_name.get(id(module))
            if name is None:
                raise ValueError("ist_width_layers module is not attached to model")
            layers.append((name, module))
        return layers

    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if len(linears) <= 1:
        return linears
    # Drop the last linear (classifier head) by default.
    return linears[:-1]


def sample_width_partitions(
    model: nn.Module,
    *,
    num_workers: int,
    subnet_fraction: float,
    generator: torch.Generator | None = None,
) -> SubnetMaskSet:
    """Sample disjoint (or overlapping if fraction*workers > 1) width masks.

    When ``num_workers * subnet_fraction <= 1``, masks are disjoint partitions
    of the output units. Otherwise workers sample independently with replacement
    (overlapping subnetworks), matching the “random subnet” literature more
    closely under aggressive width budgets.
    """
    if not 0.0 < subnet_fraction <= 1.0:
        raise ValueError("subnet_fraction must be in (0, 1]")
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")

    partitions: list[WidthPartition] = []
    for name, layer in discover_ist_layers(model):
        width = layer.out_features
        keep = max(1, int(round(width * subnet_fraction)))
        keep = min(keep, width)

        if num_workers * keep <= width:
            # Disjoint partition of a random permutation.
            perm = torch.randperm(width, generator=generator)
            chunks: list[torch.Tensor] = []
            offset = 0
            for _ in range(num_workers):
                chunks.append(perm[offset : offset + keep].clone())
                offset += keep
            worker_indices = chunks
        else:
            worker_indices = [
                torch.randperm(width, generator=generator)[:keep].clone()
                for _ in range(num_workers)
            ]

        partitions.append(
            WidthPartition(layer_name=name, out_features=width, worker_indices=worker_indices)
        )

    return SubnetMaskSet(partitions=partitions, num_workers=num_workers)


class SubnetworkView(nn.Module):
    """Thin wrapper that applies output-unit masks on IST Linear layers.

    Forward activations for masked-out units are zeroed after each partitioned
    Linear. Gradients therefore only flow through the active subnetwork units.
    Parameter tensors remain shared with the global model (views / same storage)
    so optimizer steps update the global weights in-place.
    """

    def __init__(self, model: nn.Module, mask_set: SubnetMaskSet, worker_id: int) -> None:
        super().__init__()
        if not 0 <= worker_id < mask_set.num_workers:
            raise IndexError("worker_id out of range")
        self.model = model
        self.mask_set = mask_set
        self.worker_id = worker_id
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._install_hooks()

    def _install_hooks(self) -> None:
        name_to_module = dict(self.model.named_modules())
        for part in self.mask_set.partitions:
            module = name_to_module[part.layer_name]
            kept = part.worker_indices[self.worker_id]

            def _make_hook(kept_idx: torch.Tensor):
                def hook(_module: nn.Module, _inp, output: torch.Tensor) -> torch.Tensor:
                    # output: [B, out_features]
                    mask = torch.zeros(
                        output.shape[-1],
                        device=output.device,
                        dtype=output.dtype,
                    )
                    mask[kept_idx.to(output.device)] = 1.0
                    return output * mask

                return hook

            self._hooks.append(module.register_forward_hook(_make_hook(kept)))

    def remove_hooks(self) -> None:
        """Detach forward hooks (call when the round ends)."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def __enter__(self) -> SubnetworkView:
        return self

    def __exit__(self, *exc) -> None:
        self.remove_hooks()
