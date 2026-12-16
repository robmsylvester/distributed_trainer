"""Subnetwork partitioning, masking, and merging for Independent Subnetwork Training.

IST partitions the hidden units of selected ``nn.Linear`` layers ("producers")
across workers. A worker that owns hidden units ``K`` of a producer owns:

* the producer's weight rows ``K`` and bias entries ``K``, and
* the matching input columns ``K`` of the layer that consumes those units.

Everything else (convolutional features, embeddings, classifier bias, ...) is
shared: every worker trains its own copy and the copies are averaged on merge.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class ISTLayerPair:
    """A partitioned layer and the layer that consumes its hidden units."""

    producer_name: str
    producer: nn.Linear
    consumer_name: str
    consumer: nn.Linear


@dataclass(slots=True)
class WidthPartition:
    """Kept hidden-unit indices of one producer layer, per worker."""

    layer_name: str
    out_features: int
    worker_indices: list[torch.Tensor]  # each a LongTensor of kept output units


@dataclass(slots=True)
class SubnetMaskSet:
    """Width partitions for every producer layer in one IST round."""

    partitions: list[WidthPartition]
    num_workers: int

    def indices_for(self, worker_id: int, layer_name: str) -> torch.Tensor:
        """Return kept output indices for ``(worker_id, layer_name)``."""
        for part in self.partitions:
            if part.layer_name == layer_name:
                return part.worker_indices[worker_id]
        raise KeyError(f"No partition for layer '{layer_name}'")


def discover_ist_layers(model: nn.Module) -> list[ISTLayerPair]:
    """Find the (producer, consumer) Linear pairs IST should partition.

    Models may declare ``model.ist_layer_pairs`` as a sequence of
    ``(producer, consumer)`` modules. Otherwise consecutive ``nn.Linear`` layers
    in registration order are paired, so the last Linear is only ever a consumer.
    """
    id_to_name = {id(module): name for name, module in model.named_modules()}

    declared = getattr(model, "ist_layer_pairs", None)
    if declared is None:
        linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
        declared = list(zip(linears[:-1], linears[1:]))

    pairs: list[ISTLayerPair] = []
    for producer, consumer in declared:
        if not isinstance(producer, nn.Linear) or not isinstance(consumer, nn.Linear):
            raise TypeError("ist_layer_pairs entries must be (nn.Linear, nn.Linear)")
        if producer.out_features != consumer.in_features:
            raise ValueError(
                f"Consumer in_features ({consumer.in_features}) does not match "
                f"producer out_features ({producer.out_features})"
            )
        producer_name = id_to_name.get(id(producer))
        consumer_name = id_to_name.get(id(consumer))
        if producer_name is None or consumer_name is None:
            raise ValueError("ist_layer_pairs module is not attached to the model")
        pairs.append(ISTLayerPair(producer_name, producer, consumer_name, consumer))
    return pairs


def sample_width_partitions(
    model: nn.Module,
    *,
    num_workers: int,
    subnet_fraction: float,
    generator: torch.Generator | None = None,
) -> SubnetMaskSet:
    """Sample per-worker hidden-unit masks for every producer layer.

    When ``num_workers * kept <= width`` the masks are disjoint slices of one
    random permutation (classic IST). Otherwise each worker samples its units
    independently, so subnetworks overlap.
    """
    if not 0.0 < subnet_fraction <= 1.0:
        raise ValueError("subnet_fraction must be in (0, 1]")
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")

    partitions: list[WidthPartition] = []
    for pair in discover_ist_layers(model):
        width = pair.producer.out_features
        keep = min(width, max(1, int(round(width * subnet_fraction))))

        if num_workers * keep <= width:
            perm = torch.randperm(width, generator=generator)
            worker_indices = [perm[w * keep : (w + 1) * keep].clone() for w in range(num_workers)]
        else:
            worker_indices = [
                torch.randperm(width, generator=generator)[:keep].clone()
                for _ in range(num_workers)
            ]

        partitions.append(
            WidthPartition(
                layer_name=pair.producer_name,
                out_features=width,
                worker_indices=worker_indices,
            )
        )

    return SubnetMaskSet(partitions=partitions, num_workers=num_workers)


class SubnetworkView(nn.Module):
    """Run the global model as one worker's subnetwork via forward hooks.

    Outputs of each producer layer are zeroed outside the worker's kept units.
    With ``rescale=True`` the kept units are multiplied by ``width / kept`` so
    the consumer sees the same expected input magnitude as in the full network.
    Parameters are shared with the wrapped model; the hooks are removed on exit.
    """

    def __init__(
        self,
        model: nn.Module,
        mask_set: SubnetMaskSet,
        worker_id: int,
        *,
        rescale: bool = True,
    ) -> None:
        super().__init__()
        if not 0 <= worker_id < mask_set.num_workers:
            raise IndexError("worker_id out of range")
        self.model = model
        self.mask_set = mask_set
        self.worker_id = worker_id
        self.rescale = rescale
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._install_hooks()

    def _install_hooks(self) -> None:
        name_to_module = dict(self.model.named_modules())
        for part in self.mask_set.partitions:
            module = name_to_module[part.layer_name]
            kept = part.worker_indices[self.worker_id]
            scale = part.out_features / kept.numel() if self.rescale else 1.0
            self._hooks.append(module.register_forward_hook(_make_mask_hook(kept, scale)))

    def remove_hooks(self) -> None:
        """Detach forward hooks."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def __enter__(self) -> SubnetworkView:
        return self

    def __exit__(self, *exc) -> None:
        self.remove_hooks()


def _make_mask_hook(kept: torch.Tensor, scale: float):
    """Forward hook that keeps (and scales) only ``kept`` output units."""
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def hook(_module: nn.Module, _inputs, output: torch.Tensor) -> torch.Tensor:
        key = (output.device, output.dtype)
        mask = cache.get(key)
        if mask is None:
            mask = torch.zeros(output.shape[-1], device=output.device, dtype=output.dtype)
            mask[kept.to(output.device)] = scale
            cache[key] = mask
        # Scaling pre-activation equals scaling post-activation only for
        # positively homogeneous activations (ReLU), which all IST models use.
        return output * mask

    return hook


def ownership_masks(
    model: nn.Module,
    mask_set: SubnetMaskSet,
    worker_id: int,
) -> dict[str, torch.Tensor]:
    """Boolean masks of the parameter entries ``worker_id`` owns.

    Parameters missing from the result are shared by every worker.
    """
    params = dict(model.named_parameters())
    masks: dict[str, torch.Tensor] = {}

    def _restrict(
        name: str,
        *,
        rows: torch.Tensor | None = None,
        cols: torch.Tensor | None = None,
    ) -> None:
        param = params[name]
        mask = masks.get(name)
        if mask is None:
            mask = torch.ones_like(param, dtype=torch.bool)
        if rows is not None:
            row_mask = torch.zeros(param.shape[0], dtype=torch.bool, device=param.device)
            row_mask[rows.to(param.device)] = True
            mask &= row_mask.view(-1, *([1] * (param.dim() - 1)))
        if cols is not None:
            col_mask = torch.zeros(param.shape[1], dtype=torch.bool, device=param.device)
            col_mask[cols.to(param.device)] = True
            mask &= col_mask.view(1, -1)
        masks[name] = mask

    for pair in discover_ist_layers(model):
        kept = mask_set.indices_for(worker_id, pair.producer_name)
        _restrict(f"{pair.producer_name}.weight", rows=kept)
        if pair.producer.bias is not None:
            _restrict(f"{pair.producer_name}.bias", rows=kept)
        _restrict(f"{pair.consumer_name}.weight", cols=kept)
    return masks


class SubnetMerger:
    """Accumulate worker results and merge them back into the global model.

    For every parameter entry, the merged value is the mean over the workers
    that own it; entries owned by no worker keep their round-start value.
    Shared parameters are owned by everyone, so they are plainly averaged.
    Floating-point buffers (e.g. BatchNorm running stats) are averaged too;
    integer buffers keep the last worker's value.
    """

    def __init__(self, model: nn.Module) -> None:
        self._param_sums = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        self._param_counts = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        self._buffer_sums = {
            n: torch.zeros_like(b) for n, b in model.named_buffers() if b.is_floating_point()
        }
        self._num_workers = 0

    @torch.no_grad()
    def add(self, model: nn.Module, owned: dict[str, torch.Tensor]) -> None:
        """Fold in one worker's trained model given its :func:`ownership_masks`."""
        for name, param in model.named_parameters():
            mask = owned.get(name)
            if mask is None:
                self._param_sums[name].add_(param)
                self._param_counts[name].add_(1)
            else:
                weight = mask.to(param.dtype)
                self._param_sums[name].add_(param * weight)
                self._param_counts[name].add_(weight)
        for name, buf in model.named_buffers():
            if name in self._buffer_sums:
                self._buffer_sums[name].add_(buf)
        self._num_workers += 1

    @torch.no_grad()
    def write_to(self, model: nn.Module, start_state: dict[str, torch.Tensor]) -> None:
        """Overwrite ``model`` with the merged result."""
        if self._num_workers == 0:
            raise RuntimeError("No worker results were added")
        for name, param in model.named_parameters():
            counts = self._param_counts[name]
            merged = self._param_sums[name] / counts.clamp_min(1)
            param.copy_(torch.where(counts > 0, merged, start_state[name]))
        for name, buf in model.named_buffers():
            if name in self._buffer_sums:
                buf.copy_(self._buffer_sums[name] / self._num_workers)


def clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Detached copy of every parameter and buffer, keyed like ``state_dict``."""
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
