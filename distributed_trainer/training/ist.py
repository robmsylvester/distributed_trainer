"""Baseline 2 — Independent Subnetwork Training (IST).

Reference: Yuan et al., "Distributed Learning of Fully Connected Neural
Networks using Independent Subnet Training" (VLDB 2022).

Workers are simulated sequentially on one device, but each behaves as if it
ran on its own machine. Every round:

1. Sample hidden-unit partitions for every IST layer pair.
2. Snapshot the global model.
3. For each worker: restore the snapshot, build a fresh optimizer, and train
   the worker's subnetwork for ``local_steps`` steps.
4. Merge: partitioned weights come from their owning worker(s), shared
   weights and float buffers are averaged (see :class:`SubnetMerger`).

Optimizer state is reset every round because the next partition gives each
worker different hidden units, so per-worker momentum would not carry over.
"""

from __future__ import annotations

import logging
import math

import torch
from tqdm.auto import tqdm

from distributed_trainer.metrics.gradient import flatten_params, update_alignment
from distributed_trainer.metrics.tracker import MetricTracker
from distributed_trainer.training.base_trainer import BaseTrainer, build_optimizer
from distributed_trainer.training.batch_utils import (
    RepeatingLoader,
    accuracy_from_logits,
    batch_size_of,
    move_batch_to_device,
    unpack_batch,
)
from distributed_trainer.training.subnet import (
    SubnetMaskSet,
    SubnetMerger,
    SubnetworkView,
    clone_state,
    ownership_masks,
    sample_width_partitions,
)

logger = logging.getLogger(__name__)


class ISTTrainer(BaseTrainer):
    """Independent Subnetwork Training with simulated, independent workers.

    One epoch consumes the same number of training samples as a full-SGD epoch
    (rounded up to whole rounds), spread across workers.

    Logs ``grad/round_update_alignment``: the cosine between the merged round
    update and the full-network gradient at the round's starting weights.
    """

    strategy_name = "ist"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._ist = self.config.ist
        self._partition_rng = torch.Generator()
        self._partition_rng.manual_seed(self._ist.seed)
        self._batches = RepeatingLoader(self.data.train_loader)

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """Run enough IST rounds to consume one pass worth of training samples."""
        meter = MetricTracker()
        rounds = math.ceil(len(self.data.train_loader) / self._ist.batches_per_round)
        pbar = tqdm(range(rounds), desc=f"epoch {epoch} [ist]", leave=False)

        for _ in pbar:
            steps_before = self.global_step
            self._run_round(meter)

            every = self.config.train.log_every
            if self.global_step // every != steps_before // every:
                avgs = meter.averages()
                self.log_metrics(
                    {
                        "train/step_loss": avgs.get("train/loss", 0.0),
                        "train/step_accuracy": avgs.get("train/accuracy", 0.0),
                    }
                )
                pbar.set_postfix(
                    loss=f"{avgs.get('train/loss', 0.0):.3f}",
                    acc=f"{avgs.get('train/accuracy', 0.0):.3f}",
                    align=f"{avgs.get('grad/round_update_alignment', float('nan')):.3f}",
                )

        return meter.averages()

    def _run_round(self, meter: MetricTracker) -> None:
        """Partition, train every worker from the same snapshot, then merge."""
        reference = self.reference_gradient() if self.probe_due() else None

        masks = sample_width_partitions(
            self.model,
            num_workers=self._ist.num_workers,
            subnet_fraction=self._ist.resolved_subnet_fraction,
            generator=self._partition_rng,
        )
        start_state = clone_state(self.model)
        merger = SubnetMerger(self.model)

        for worker_id in range(self._ist.num_workers):
            self.model.load_state_dict(start_state)
            self._train_worker(masks, worker_id, meter)
            merger.add(self.model, ownership_masks(self.model, masks, worker_id))

        merger.write_to(self.model, start_state)
        self.budget.record_round()

        if reference is not None:
            params_before = flatten_params(
                start_state[name] for name, _ in self.model.named_parameters()
            )
            alignment = update_alignment(
                params_before, flatten_params(self.model.parameters()), reference
            )
            self.log_metrics({"grad/round_update_alignment": alignment})
            meter.update({"grad/round_update_alignment": alignment})

    def _train_worker(self, masks: SubnetMaskSet, worker_id: int, meter: MetricTracker) -> None:
        """Train one worker's subnetwork for ``local_steps`` with a fresh optimizer."""
        self.model.train()
        optimizer = build_optimizer(self.model, self.config)
        with SubnetworkView(self.model, masks, worker_id, rescale=self._ist.rescale) as subnet:
            for _ in range(self._ist.local_steps):
                batch = move_batch_to_device(next(self._batches), self.device)
                n = batch_size_of(batch, modality=self.modality)
                optimizer.zero_grad(set_to_none=True)
                model_args, labels = unpack_batch(batch, modality=self.modality)
                logits = subnet(*model_args)
                loss = self.criterion(logits, labels)
                self._ensure_finite(loss)
                loss.backward()
                self._clip_grads_if_configured()
                self.maybe_log_grad_stats()
                optimizer.step()
                self.budget.record_step(n)

                meter.update(
                    {
                        "train/loss": float(loss.item()),
                        "train/accuracy": accuracy_from_logits(logits.detach(), labels),
                    },
                    n=n,
                )
