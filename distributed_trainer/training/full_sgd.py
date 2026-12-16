"""Baseline 1 — conventional full-network SGD."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from distributed_trainer.metrics.gradient import (
    flatten_grads,
    flatten_params,
    gradient_cosine_alignment,
    update_alignment,
)
from distributed_trainer.metrics.tracker import MetricTracker
from distributed_trainer.training.base_trainer import BaseTrainer
from distributed_trainer.training.batch_utils import batch_size_of, move_batch_to_device

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _UpdateWindow:
    """An open update-alignment measurement spanning several optimizer steps."""

    params_before: torch.Tensor
    reference: torch.Tensor
    end_step: int


class FullSGDTrainer(BaseTrainer):
    """Standard mini-batch SGD / Adam on the complete parameter set.

    This is the reference baseline against which Independent Subnetwork
    Training and later surrogate-loss strategies are compared. Every optimizer
    step counts as one synchronisation round.

    Alignment probes log two references for interpreting IST numbers:

    * ``grad/minibatch_alignment`` — one mini-batch gradient vs. the reference
      full gradient: the noise floor of ordinary SGD.
    * ``grad/round_update_alignment`` — the net update over
      ``update_window_steps`` steps (the samples of one IST round by default)
      vs. the reference gradient at the window start: directly comparable with
      IST's metric of the same name.
    """

    strategy_name = "full_sgd"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._window: _UpdateWindow | None = None

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """One epoch of full-network optimization."""
        self.model.train()
        meter = MetricTracker()
        pbar = tqdm(self.data.train_loader, desc=f"epoch {epoch} [full_sgd]", leave=False)

        for batch in pbar:
            reference = self._maybe_begin_probe()

            batch = move_batch_to_device(batch, self.device)
            n = batch_size_of(batch, modality=self.modality)
            self.optimizer.zero_grad(set_to_none=True)
            loss, _logits, acc = self._forward_loss(batch)
            self._ensure_finite(loss)
            loss.backward()
            self._clip_grads_if_configured()
            self.maybe_log_grad_stats()

            if reference is not None:
                minibatch_alignment = gradient_cosine_alignment(
                    flatten_grads(self.model.parameters()), reference
                )
                self.log_metrics({"grad/minibatch_alignment": minibatch_alignment})
                meter.update({"grad/minibatch_alignment": minibatch_alignment})

            self.optimizer.step()
            self.budget.record_step(n)
            self.budget.record_round()
            meter.update({"train/loss": float(loss.item()), "train/accuracy": acc}, n=n)

            alignment = self._maybe_close_window()
            if alignment is not None:
                meter.update({"grad/round_update_alignment": alignment})

            if self.global_step % self.config.train.log_every == 0:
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
                )

        return meter.averages()

    def _maybe_begin_probe(self) -> torch.Tensor | None:
        """Compute a reference gradient if a probe is due; open a window if none is."""
        if not self.probe_due():
            return None
        reference = self.reference_gradient()
        if self._window is None:
            self._window = _UpdateWindow(
                params_before=flatten_params(self.model.parameters()),
                reference=reference,
                end_step=self.global_step + self.config.resolved_update_window_steps,
            )
        return reference

    def _maybe_close_window(self) -> float | None:
        """Log and return the window's update alignment once it has elapsed."""
        if self._window is None or self.global_step < self._window.end_step:
            return None
        alignment = update_alignment(
            self._window.params_before,
            flatten_params(self.model.parameters()),
            self._window.reference,
        )
        self._window = None
        self.log_metrics({"grad/round_update_alignment": alignment})
        return alignment
