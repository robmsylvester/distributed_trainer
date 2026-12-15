"""In-memory metric aggregation for training loops."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class RunningAverage:
    """Incremental mean tracker."""

    total: float = 0.0
    count: int = 0

    def update(self, value: float, *, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0


@dataclass
class MetricTracker:
    """Collect scalar metrics keyed by name for an epoch or step window."""

    meters: dict[str, RunningAverage] = field(default_factory=lambda: defaultdict(RunningAverage))
    history: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def update(self, metrics: dict[str, float], *, n: int = 1) -> None:
        for key, value in metrics.items():
            self.meters[key].update(value, n=n)

    def averages(self) -> dict[str, float]:
        return {key: meter.avg for key, meter in self.meters.items()}

    def commit_averages(self) -> dict[str, float]:
        """Snapshot current averages into ``history`` and reset meters."""
        avgs = self.averages()
        for key, value in avgs.items():
            self.history[key].append(value)
        self.meters.clear()
        return avgs

    def reset(self) -> None:
        self.meters.clear()
