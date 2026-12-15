"""Baseline 2 — Independent Subnetwork Training (IST).

Reference idea: Yuan et al., “Distributed Learning of Deep Neural Networks
using Independent Subnet Training” (VLDB 2022).

This skeleton runs IST *locally* (simulated workers on one GPU) so the
algorithmic behaviour can be measured before introducing real multi-node
communication. Each round:

1. Sample width partitions across IST layers.
2. For each worker, activate its subnetwork masks and run ``local_steps``
   SGD updates on shared global parameters.
3. Optionally probe gradient alignment vs. a full-network reference batch.
4. Resample partitions on the next round.
"""

from __future__ import annotations

import logging
from itertools import cycle
from typing import Iterator

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from distributed_trainer.metrics.tracker import MetricTracker
from distributed_trainer.training.base_trainer import BaseTrainer
from distributed_trainer.training.batch_utils import (
    accuracy_from_logits,
    move_batch_to_device,
    unpack_batch,
)
from distributed_trainer.training.subnet import SubnetworkView, sample_width_partitions

logger = logging.getLogger(__name__)


class ISTTrainer(BaseTrainer):
    """Independent Subnetwork Training with simulated local workers."""

    strategy_name = "ist"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._ist = self.config.ist
        self._partition_rng = torch.Generator()
        self._partition_rng.manual_seed(self._ist.seed)
        self._batch_iter: Iterator | None = None

    def _next_batch(self, loader: DataLoader):
        if self._batch_iter is None:
            self._batch_iter = cycle(loader)
        return next(self._batch_iter)

    def _probe_alignment(self, probe_batch) -> float | None:
        """Compare a single subnet step's grad direction to the full model."""
        self.model.train()
        # True full-network gradient on the probe batch.
        self.optimizer.zero_grad(set_to_none=True)
        loss_full, _, _ = self._forward_loss(probe_batch)
        loss_full.backward()
        reference = self.grad_probe.snapshot(self.model)

        # One subnet forward-backward for worker 0 under a fresh partition.
        masks = sample_width_partitions(
            self.model,
            num_workers=self._ist.num_workers,
            subnet_fraction=self._ist.subnet_fraction,
            generator=self._partition_rng,
        )
        self.optimizer.zero_grad(set_to_none=True)
        with SubnetworkView(self.model, masks, worker_id=0) as subnet:
            model_args, labels = unpack_batch(probe_batch, modality=self.modality)
            logits = subnet(*model_args)
            loss = self.criterion(logits, labels)
            loss.backward()
        alignment = self.grad_probe.alignment(self.model, reference)
        self.optimizer.zero_grad(set_to_none=True)
        return alignment

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """One epoch composed of IST rounds covering the training loader."""
        self.model.train()
        meter = MetricTracker()
        loader = self.data.train_loader
        steps_per_epoch = max(1, len(loader))
        # Approximate: each "step" in the progress bar is one IST round that
        # consumes num_workers * local_steps micro-batches.
        rounds = max(1, steps_per_epoch // max(1, self._ist.local_steps))
        pbar = tqdm(range(rounds), desc=f"epoch {epoch} [ist]", leave=False)

        for _ in pbar:
            masks = sample_width_partitions(
                self.model,
                num_workers=self._ist.num_workers,
                subnet_fraction=self._ist.subnet_fraction,
                generator=self._partition_rng,
            )

            for worker_id in range(self._ist.num_workers):
                with SubnetworkView(self.model, masks, worker_id=worker_id) as subnet:
                    for _local in range(self._ist.local_steps):
                        batch = move_batch_to_device(self._next_batch(loader), self.device)
                        self.optimizer.zero_grad(set_to_none=True)
                        model_args, labels = unpack_batch(batch, modality=self.modality)
                        logits = subnet(*model_args)
                        loss = self.criterion(logits, labels)
                        loss.backward()
                        self._clip_grads_if_configured()
                        self.maybe_log_grad_stats()
                        self.optimizer.step()

                        acc = accuracy_from_logits(logits.detach(), labels)
                        meter.update(
                            {
                                "train/loss": float(loss.item()),
                                "train/accuracy": acc,
                            },
                            n=labels.size(0),
                        )
                        self.global_step += 1

            if self.global_step % self.config.train.grad_probe_every == 0:
                probe_batch = move_batch_to_device(self._next_batch(loader), self.device)
                alignment = self._probe_alignment(probe_batch)
                if alignment is not None:
                    self.tb.log_scalars({"grad/alignment": alignment}, step=self.global_step)
                    meter.update({"grad/alignment": alignment})

            if self.global_step % self.config.train.log_every == 0:
                avgs = meter.averages()
                self.tb.log_scalars(
                    {
                        "train/step_loss": avgs.get("train/loss", 0.0),
                        "train/step_accuracy": avgs.get("train/accuracy", 0.0),
                    },
                    step=self.global_step,
                )
                pbar.set_postfix(
                    loss=f"{avgs.get('train/loss', 0.0):.3f}",
                    acc=f"{avgs.get('train/accuracy', 0.0):.3f}",
                    align=f"{avgs.get('grad/alignment', 0.0):.3f}",
                )

        return meter.averages()
