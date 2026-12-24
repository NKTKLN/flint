"""Reference distributed adapters for FLINT (tested on CPU/gloo, 2-4 ranks).

These are intentionally small wrappers around FLINT's existing abstractions:
- ``GlobalTokenTracker`` + ``AveragedGradientEngine`` for exact per-token
  gradients when DDP/FSDP2/HSDP average gradients across data-parallel ranks.
- ``DistributedEpochSchedule`` to call ``sampler.set_epoch`` each interval.
- ``RankZeroCheckpointer`` to keep a single writer for full-state checkpoints.

They are companion examples for ``docs/multi_gpu_scaling.md``.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from flint import (
    EpochSchedule,
    EveryNIntervals,
    LossTracker,
    OptimizationConfig,
    OptimizationEngine,
    Trainer,
)


def init_distributed() -> tuple[int, int, torch.device]:
    """Initialize torchrun-style distributed state and return (rank, world, device)."""
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError("Launch with torchrun (RANK/WORLD_SIZE/LOCAL_RANK missing).")
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(
                backend=backend,
                device_id=torch.device("cuda", local_rank),
            )
        else:
            dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    return rank, world, device


def comm_device() -> torch.device:
    """Device for small collective tensors (NCCL requires CUDA tensors)."""
    if dist.is_initialized() and dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


class GlobalTokenTracker(LossTracker):
    """Global per-token loss: sum loss and token counts across ranks.

    ``batch_weight`` returns the all-reduced non-padding token count so FLINT's
    ``OptimizationEngine`` normalizes accumulated gradients by the global token
    count when ``grad_normalizer='loss_weights'``.
    """

    def __init__(self, pad_id: int, group: Any | None = None) -> None:
        self.pad_id = pad_id
        self.group = group
        self.reset()

    def reset(self) -> None:
        self.local_sum = 0.0
        self.local_tokens = 0

    def update(self, loss, parts, predictions, ctx) -> None:  # type: ignore[no-untyped-def]
        del predictions, ctx
        targets = parts.require_targets()
        self.local_sum += float(loss.item())
        self.local_tokens += int((targets != self.pad_id).sum().item())

    def batch_weight(self, parts) -> float:  # type: ignore[no-untyped-def]
        targets = parts.require_targets()
        value = float((targets != self.pad_id).sum().item())
        count = torch.tensor(value, device=comm_device())
        if dist.is_initialized():
            dist.all_reduce(count, op=dist.ReduceOp.SUM, group=self.group)
        return float(count.item())

    def compute(self) -> float:
        totals = torch.tensor(
            [self.local_sum, float(self.local_tokens)], device=comm_device()
        )
        if dist.is_initialized():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=self.group)
        return float(totals[0].item() / max(totals[1].item(), 1.0))


class AveragedGradientEngine(OptimizationEngine):
    """Compensate DDP/FSDP/HSDP gradient averaging in backward.

    DDP and FSDP2 average gradients across the data-parallel group by default
    (``ReduceOp.AVG`` / DDP all-reduce mean). Scaling each rank's summed loss
    by the data-parallel size ``dp_size`` makes the reduced gradient a sum
    over ranks; FLINT then divides by the global token weight. For TP+FSDP,
    pass the DP dimension size, not the total world size.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, dp_size: int, **kwargs: Any) -> None:
        super().__init__(optimizer, **kwargs)
        self.dp_size = dp_size

    def backward(self, loss: torch.Tensor, batch_weight: float = 1.0) -> None:
        super().backward(loss * self.dp_size, batch_weight)


class _EpochLoader:
    """Call ``sampler.set_epoch(epoch)`` before iterating a DataLoader."""

    def __init__(self, loader: Any, epoch: int) -> None:
        self.loader = loader
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        sampler = getattr(self.loader, "sampler", None) or getattr(
            self.loader, "batch_sampler", None
        )
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.epoch)
        return iter(self.loader)


class DistributedEpochSchedule(EpochSchedule):
    """EpochSchedule that advances the loader sampler at every interval."""

    def intervals(self, loader, start: int = 1):
        for interval in super().intervals(loader, start):
            yield replace(
                interval,
                batches=_EpochLoader(interval.batches, interval.number - 1),
            )


class RankZeroCheckpointer:
    """Wrap a FLINT Checkpointer so only rank 0 writes; barrier every interval."""

    def __init__(self, inner: EveryNIntervals) -> None:
        self.inner = inner

    def after_interval(self, number: int, store) -> Path | None:  # type: ignore[no-untyped-def]
        path = self.inner.after_interval(number, store) if dist.get_rank() == 0 else None
        if dist.is_initialized():
            dist.barrier()
        return path


def build_loader(
    dataset: Dataset,
    *,
    dp_rank: int,
    dp_size: int,
    batch_size: int,
) -> DataLoader:
    """Shard a map-style dataset across DP ranks with equal batch counts."""
    sampler = DistributedSampler(
        dataset,
        num_replicas=dp_size,
        rank=dp_rank,
        shuffle=True,
        seed=42,
        drop_last=False,
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)


def make_trainer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    dp_size: int,
    loss_fn: torch.nn.Module,
    loss_tracker: LossTracker | None = None,
    amp: str = "auto",
    accumulation_steps: int = 1,
) -> Trainer:
    """Build a FLINT trainer with distributed-safe gradient settings."""
    config = OptimizationConfig(
        amp=amp,  # type: ignore[arg-type]
        accumulation_steps=accumulation_steps,
        grad_normalizer="loss_weights" if loss_tracker is not None else "batches",
    )
    engine = (
        AveragedGradientEngine(optimizer, dp_size=dp_size, config=config)
        if loss_tracker is not None
        else OptimizationEngine(optimizer, config=config)
    )
    return Trainer(
        model,
        loss_fn,  # type: ignore[arg-type]
        engine,
        loss_tracker=loss_tracker,
        device=device,
    )



