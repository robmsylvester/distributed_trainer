"""Shared training loop scaffolding for all strategies."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.optim import Optimizer

from distributed_trainer.config.schema import TrainJobConfig
from distributed_trainer.data.base import DataBundle
from distributed_trainer.device import DeviceInfo, resolve_device, seed_everything
from distributed_trainer.metrics.budget import TrainingBudget
from distributed_trainer.metrics.gradient import (
    GradientProbe,
    flatten_grads,
    gradient_global_norm,
)
from distributed_trainer.metrics.tracker import MetricTracker
from distributed_trainer.models.base import count_parameters
from distributed_trainer.training.batch_utils import (
    RepeatingLoader,
    accuracy_from_logits,
    make_probe_loader,
    move_batch_to_device,
    unpack_batch,
)
from distributed_trainer.viz.plots import save_metric_curves
from distributed_trainer.viz.tensorboard import TensorBoardLogger

logger = logging.getLogger(__name__)


def build_optimizer(model: nn.Module, cfg: TrainJobConfig) -> Optimizer:
    """Construct an optimizer from job config."""
    optim = cfg.optim
    params = [p for p in model.parameters() if p.requires_grad]
    if optim.name == "sgd":
        return torch.optim.SGD(
            params,
            lr=optim.lr,
            momentum=optim.momentum,
            weight_decay=optim.weight_decay,
        )
    if optim.name == "adam":
        return torch.optim.Adam(
            params,
            lr=optim.lr,
            betas=optim.betas,
            weight_decay=optim.weight_decay,
        )
    if optim.name == "adamw":
        return torch.optim.AdamW(
            params,
            lr=optim.lr,
            betas=optim.betas,
            weight_decay=optim.weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {optim.name}")


class BaseTrainer(ABC):
    """Abstract trainer with evaluation, logging, checkpointing, and grad probes.

    Subclasses implement :meth:`train_epoch` to encode the strategy-specific
    update rule (full SGD vs. IST vs. future surrogates).
    """

    strategy_name: str = "base"

    def __init__(
        self,
        model: nn.Module,
        data: DataBundle,
        config: TrainJobConfig,
        *,
        device_info: DeviceInfo | None = None,
    ) -> None:
        self.config = config
        self.data = data
        self.modality = data.spec.modality
        self.device_info = device_info or resolve_device(config.experiment.device)
        self.device = self.device_info.device

        seed_everything(config.experiment.seed, deterministic=config.experiment.deterministic)

        self.model = model.to(self.device)
        self.optimizer = build_optimizer(self.model, config)
        self.criterion = nn.CrossEntropyLoss()
        self.grad_probe = GradientProbe()
        self.metrics = MetricTracker()

        self.run_dir = config.run_dir()
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.plot_dir = self.run_dir / "plots"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.plot_dir.mkdir(parents=True, exist_ok=True)

        self.tb = TensorBoardLogger(self.run_dir / "tb")
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.metrics_path.write_text("", encoding="utf-8")

        self.budget = TrainingBudget()
        self.current_epoch = 0
        self._next_probe_step = 0
        self._probe_batches = RepeatingLoader(
            make_probe_loader(data.train_loader, seed=config.experiment.seed + 1)
        )
        self._write_run_metadata()

    @property
    def global_step(self) -> int:
        """Optimizer steps taken so far, summed across (simulated) workers."""
        return self.budget.optimizer_steps

    def _write_run_metadata(self) -> None:
        meta = {
            "strategy": self.strategy_name,
            "device": str(self.device_info),
            "param_count": count_parameters(self.model),
            "dataset": self.data.spec.name,
            "modality": self.modality,
            "config": self.config.model_dump(mode="json"),
        }
        path = self.run_dir / "run_metadata.json"
        path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.tb.log_text("run/metadata", json.dumps(meta, indent=2))
        logger.info(
            "Run %s | strategy=%s | device=%s | params=%s",
            self.config.experiment.name,
            self.strategy_name,
            self.device_info,
            f"{meta['param_count']:,}",
        )

    @abstractmethod
    def train_epoch(self, epoch: int) -> dict[str, float]:
        """Run one training epoch; return scalar metrics."""

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Evaluate on the validation loader."""
        self.model.eval()
        meter = MetricTracker()
        for batch in self.data.val_loader:
            batch = move_batch_to_device(batch, self.device)
            model_args, labels = unpack_batch(batch, modality=self.modality)
            logits = self.model(*model_args)
            loss = self.criterion(logits, labels)
            acc = accuracy_from_logits(logits, labels)
            meter.update({"val/loss": float(loss.item()), "val/accuracy": acc}, n=labels.size(0))
        return meter.averages()

    def fit(self) -> dict[str, list[float]]:
        """Full multi-epoch training with periodic eval and checkpointing."""
        history: dict[str, list[float]] = {
            "train/loss": [],
            "train/accuracy": [],
            "val/loss": [],
            "val/accuracy": [],
        }
        best_val = float("inf")

        for epoch in range(1, self.config.train.epochs + 1):
            self.current_epoch = epoch
            train_stats = self.train_epoch(epoch)
            for key in ("train/loss", "train/accuracy"):
                history[key].append(train_stats.get(key, 0.0))
            self.log_metrics(
                {
                    "epoch/train_loss": history["train/loss"][-1],
                    "epoch/train_accuracy": history["train/accuracy"][-1],
                }
            )

            if epoch % self.config.train.eval_every_epochs == 0:
                val_stats = self.evaluate()
                for key, value in val_stats.items():
                    history.setdefault(key, []).append(value)
                self.log_metrics(val_stats)
                logger.info(
                    "Epoch %d/%d train_loss=%.4f train_acc=%.3f val_loss=%.4f val_acc=%.3f",
                    epoch,
                    self.config.train.epochs,
                    train_stats.get("train/loss", 0.0),
                    train_stats.get("train/accuracy", 0.0),
                    val_stats.get("val/loss", 0.0),
                    val_stats.get("val/accuracy", 0.0),
                )
                if val_stats.get("val/loss", best_val) < best_val:
                    best_val = val_stats["val/loss"]
                    self.save_checkpoint(self.ckpt_dir / "best.pt", epoch=epoch, best=True)

            if epoch % self.config.train.checkpoint_every_epochs == 0:
                self.save_checkpoint(self.ckpt_dir / f"epoch_{epoch:03d}.pt", epoch=epoch)

        save_metric_curves(
            {k: v for k, v in history.items() if v},
            self.plot_dir / "metrics.png",
            title=f"{self.config.experiment.name} ({self.strategy_name})",
        )
        self.tb.flush()
        return history

    def save_checkpoint(self, path: Path, *, epoch: int, best: bool = False) -> None:
        """Persist model / optimizer state."""
        payload: dict[str, Any] = {
            "epoch": epoch,
            "best": best,
            "strategy": self.strategy_name,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "budget": self.budget.as_dict(),
            "config": self.config.model_dump(mode="json"),
        }
        torch.save(payload, path)

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log scalars against every budget axis and append them to ``metrics.jsonl``.

        TensorBoard's default x-axis is optimizer steps; each tag is duplicated
        under ``by_samples/`` and ``by_rounds/`` so runs can be compared on
        whichever budget turns out to matter.
        """
        if not metrics:
            return
        budget = self.budget
        self.tb.log_scalars(metrics, step=budget.optimizer_steps)
        self.tb.log_scalars(
            {f"by_samples/{k}": v for k, v in metrics.items()}, step=budget.samples_seen
        )
        self.tb.log_scalars({f"by_rounds/{k}": v for k, v in metrics.items()}, step=budget.rounds)
        record = {
            "epoch": self.current_epoch,
            **budget.as_dict(),
            **{k: float(v) for k, v in metrics.items()},
        }
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def probe_due(self) -> bool:
        """Whether a gradient-alignment probe is scheduled at the current step.

        Probes fire at step 0 and then whenever ``global_step`` reaches the next
        multiple of ``train.grad_probe_every``, even when a strategy advances
        many steps at once (an IST round).
        """
        if self.global_step < self._next_probe_step:
            return False
        every = self.config.train.grad_probe_every
        self._next_probe_step = (self.global_step // every + 1) * every
        return True

    def reference_gradient(self) -> torch.Tensor:
        """Full-network gradient at the current weights, averaged over probe batches.

        Probe batches come from a dedicated loader and RNG state is forked, so
        probing does not change training data order or dropout draws. Buffers
        (e.g. BatchNorm running stats) are restored afterwards and ``.grad`` is
        cleared.
        """
        num_batches = self.config.train.grad_probe_batches
        saved_buffers = {n: b.detach().clone() for n, b in self.model.named_buffers()}
        rng_devices = [self.device.index or 0] if self.device.type == "cuda" else []

        self.model.train()
        self.model.zero_grad(set_to_none=True)
        with torch.random.fork_rng(devices=rng_devices):
            for _ in range(num_batches):
                batch = move_batch_to_device(next(self._probe_batches), self.device)
                loss, _, _ = self._forward_loss(batch)
                (loss / num_batches).backward()
        reference = flatten_grads(self.model.parameters())

        self.model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for name, buf in self.model.named_buffers():
                buf.copy_(saved_buffers[name])
        return reference

    def maybe_log_grad_stats(self, *, force: bool = False) -> dict[str, float]:
        """Log gradient global norm (and optional histograms) on a cadence."""
        if not force and self.global_step % self.config.train.grad_probe_every != 0:
            return {}
        norms = {"grad/global_norm": gradient_global_norm(self.model.parameters())}
        self.log_metrics(norms)
        for name, param in self.model.named_parameters():
            if param.grad is not None and torch.isfinite(param.grad).all():
                self.tb.log_histogram(f"grad_hist/{name}", param.grad, self.global_step)
        return norms

    def _forward_loss(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Shared forward + loss + accuracy for a batch already on device."""
        model_args, labels = unpack_batch(batch, modality=self.modality)
        logits = self.model(*model_args)
        loss = self.criterion(logits, labels)
        acc = accuracy_from_logits(logits, labels)
        return loss, logits, acc

    def _ensure_finite(self, loss: torch.Tensor) -> None:
        """Abort with an actionable message once the training loss diverges."""
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at {self.budget.as_dict()}; "
                "training diverged (try a lower optim.lr or train.max_grad_norm)."
            )

    def _clip_grads_if_configured(self) -> None:
        max_norm = self.config.train.max_grad_norm
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)

    def close(self) -> None:
        self.tb.close()
