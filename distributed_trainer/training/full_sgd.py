"""Baseline 1 — conventional full-network SGD."""

from __future__ import annotations

import logging

from tqdm.auto import tqdm

from distributed_trainer.metrics.tracker import MetricTracker
from distributed_trainer.training.base_trainer import BaseTrainer
from distributed_trainer.training.batch_utils import move_batch_to_device

logger = logging.getLogger(__name__)


class FullSGDTrainer(BaseTrainer):
    """Standard mini-batch SGD / Adam on the complete parameter set.

    This is the reference baseline against which Independent Subnetwork
    Training and later surrogate-loss strategies are compared.
    """

    strategy_name = "full_sgd"

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """One epoch of full-network optimization."""
        self.model.train()
        meter = MetricTracker()
        loader = self.data.train_loader
        pbar = tqdm(loader, desc=f"epoch {epoch} [full_sgd]", leave=False)

        for batch in pbar:
            batch = move_batch_to_device(batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss, _logits, acc = self._forward_loss(batch)
            loss.backward()
            self._clip_grads_if_configured()
            self.maybe_log_grad_stats()
            self.optimizer.step()

            n = batch[1].size(0) if self.modality == "image" else batch[-1].size(0)
            meter.update(
                {"train/loss": float(loss.item()), "train/accuracy": acc},
                n=n,
            )
            self.global_step += 1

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
                )

        return meter.averages()
