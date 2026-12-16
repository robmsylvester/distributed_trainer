"""Training-budget counters used to compare strategies on equal footing.

Full SGD and IST spend compute differently, so every logged metric is indexed
by three budgets:

* ``samples_seen`` — training examples consumed, summed across workers.
* ``optimizer_steps`` — optimizer updates, summed across workers.
* ``rounds`` — synchronisation points with the global model. Every full-SGD
  step is a round (an all-reduce in a real cluster); an IST round is one
  partition / local-train / merge cycle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class TrainingBudget:
    """Monotonic counters describing how much training has been spent."""

    samples_seen: int = 0
    optimizer_steps: int = 0
    rounds: int = 0

    def record_step(self, batch_size: int) -> None:
        """Account for one optimizer step on a batch of ``batch_size`` samples."""
        self.samples_seen += batch_size
        self.optimizer_steps += 1

    def record_round(self) -> None:
        """Account for one synchronisation with the global model."""
        self.rounds += 1

    def as_dict(self) -> dict[str, int]:
        """Counters keyed by name (for JSON logs and checkpoints)."""
        return asdict(self)
