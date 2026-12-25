"""Keep FLINT accumulation, reporting and schedules aligned across ranks."""

from collections.abc import Iterable, Iterator
from dataclasses import replace

import torch
import torch.distributed as dist

from flint.distributed.plan import ParallelPlan
from flint.engine.trainer.batch import Batch, BatchParts
from flint.engine.trainer.context import StepContext
from flint.engine.trainer.loss_tracker import LossTracker
from flint.engine.trainer.online_metrics import TokenAccuracy
from flint.engine.trainer.optimization import OptimizationEngine
from flint.engine.trainer.schedule import EpochSchedule, Interval, TokenSchedule


def _sum(*values: float) -> list[float]:
    """Sum small counters on the backend's communication device."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return list(values)

    device = "cuda" if dist.get_backend() == "nccl" else "cpu"
    totals = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(totals)
    return [float(value) for value in totals.tolist()]


class DistributedOptimizationEngine(OptimizationEngine):
    """Normalize averaged gradients once per accumulation window."""

    plan: ParallelPlan | None = None

    def _normalizer(self) -> float:
        weight = super()._normalizer()
        if self.config.grad_normalizer == "loss_weights" and dist.is_initialized():
            return _sum(weight)[0] / dist.get_world_size()
        return weight


class DistributedLossTracker(LossTracker):
    """Aggregate batch means or summed losses over every rank."""

    def __init__(self, tracker: LossTracker) -> None:
        """Use local weights for both the pass and the accumulation window.

        Args:
            tracker: Its `batch_weight` must return this rank's contribution
                only. Returning a global count would count each target once
                per worker. The wrapper performs the reductions itself.
        """
        self.tracker = tracker
        self.reset()

    def reset(self) -> None:
        """Start an empty pass."""
        self.tracker.reset()
        self._loss = 0.0
        self._weight = 0.0

    def batch_weight(self, parts: BatchParts) -> float:
        """Return this rank's contribution to the window weight."""
        return self.tracker.batch_weight(parts)

    def update(
        self,
        loss: torch.Tensor,
        parts: BatchParts,
        _predictions: torch.Tensor,
        _ctx: StepContext,
    ) -> None:
        """Accumulate the original loss before any gradient scaling."""
        self._loss += loss.item()
        self._weight += self.batch_weight(parts)

    def compute(self) -> float:
        """Return the running local loss without a per-batch collective."""
        return self._loss / self._weight if self._weight else 0.0

    def compute_pass(self) -> float:
        """Call on all ranks to sum loss and weight before division."""
        loss, weight = _sum(self._loss, self._weight)
        return loss / weight if weight else 0.0


class DistributedTokenAccuracy(TokenAccuracy):
    """Report token accuracy over all ranks."""

    def compute(self) -> float:
        """Call on all ranks to sum correct and valid tokens separately."""
        correct, total = _sum(self._correct, self._total)
        return correct / max(total, 1)


class DistributedTokenSchedule[BatchT: Batch](TokenSchedule[BatchT]):
    """Count inputs collectively. Keep batch counts equal across ranks."""

    def _tokens(self, batch: BatchT) -> int:
        return int(_sum(super()._tokens(batch))[0])


class DistributedEpochSchedule[BatchT: Batch](EpochSchedule[BatchT]):
    """Reseed distributed samplers even when resuming mid-run."""

    def intervals(
        self, loader: Iterable[BatchT], start: int = 1
    ) -> Iterator[Interval[BatchT]]:
        """Bind the zero-based sampler epoch to each pass."""
        for interval in super().intervals(loader, start):
            yield replace(interval, batches=self._batches(loader, interval.number - 1))

    @staticmethod
    def _batches(loader: Iterable[BatchT], epoch: int) -> Iterator[BatchT]:
        for name in ("batch_sampler", "sampler"):
            setter = getattr(getattr(loader, name, None), "set_epoch", None)
            if callable(setter):
                setter(epoch)
                break

        yield from loader
