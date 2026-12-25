"""Bind torchrun workers to devices and prepare FLINT training components."""

import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
from loguru import logger
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from flint.distributed.plan import DistributedConfig, ParallelPlan, choose_plan
from flint.distributed.topology import detect_domains
from flint.distributed.training import (
    DistributedLossTracker,
    DistributedOptimizationEngine,
)
from flint.engine.trainer.batch import Batch
from flint.engine.trainer.loss_tracker import LossTracker, MeanLossTracker
from flint.engine.trainer.lr_schedulers import LRSchedule
from flint.engine.trainer.online_metrics import Metric
from flint.engine.trainer.optimization import OptimizationConfig
from flint.engine.trainer.progress import NullProgress, ProgressReporter
from flint.engine.trainer.trainer import LossFn, Trainer

_MIN_HSDP_WORLD_SIZE = 4


@dataclass(frozen=True)
class DistributedRun:
    """One torchrun worker, or a local run with no process group."""

    rank: int
    world_size: int
    device: torch.device
    config: DistributedConfig
    _plans: WeakKeyDictionary[nn.Module, ParallelPlan] = field(
        default_factory=WeakKeyDictionary, init=False, repr=False, compare=False
    )

    @property
    def is_main(self) -> bool:
        """Return whether this worker owns shared output."""
        return self.rank == 0

    def plan_for(self, model: nn.Module) -> ParallelPlan | None:
        """Look up a plan locally, including from rank-zero logging code.

        Args:
            model: Model passed to `plan` or returned by `prepare`.

        Returns:
            ParallelPlan | None: Last plan for this model in this run, if any.
        """
        return self._plans.get(model)

    def plan(self, model: nn.Module) -> ParallelPlan:
        """Choose a fresh plan collectively on all workers.

        Args:
            model: Unwrapped CPU model. Call again if the model or available
                memory changes before preparation.

        Returns:
            ParallelPlan: Layout that `prepare` will reuse for this model.
        """
        free = None
        domains = self.config.domains
        if self.device.type == "cuda" and self.config.strategy == "auto":
            if self.config.memory_bytes is None:
                available = torch.tensor(
                    torch.cuda.mem_get_info(self.device)[0], device=self.device
                )
                if self.world_size > 1:
                    dist.all_reduce(available, op=dist.ReduceOp.MIN)
                free = int(available.item())
            if not domains and self.world_size >= _MIN_HSDP_WORLD_SIZE:
                domains = detect_domains(self.device)

        plan = choose_plan(
            sum(p.numel() for p in model.parameters()),
            self.world_size,
            self.config,
            free_bytes=free,
            domains=domains,
        )

        self._plans[model] = plan
        return plan

    def prepare(
        self,
        model: nn.Module,
        *,
        blocks: Iterable[nn.Module] = (),
        find_unused_parameters: bool = False,
    ) -> nn.Module:
        """Wrap a CPU model on every rank before creating the optimizer.

        Args:
            model: Unwrapped model with identical initial weights on all ranks.
                Reuses the last call to `plan` for this model, if any.
            blocks: Modules to shard before the root, ordered leaves first.
            find_unused_parameters: Let DDP detect parameters outside the graph.

        Returns:
            nn.Module: Model to pass to the optimizer and trainer. Inspect
                its layout locally with `plan_for`.
        """
        plan = self.plan_for(model) or self.plan(model)
        if self.is_main:
            logger.info(f"Distributed training: {plan}")
        if plan.mode == "single":
            wrapped = model.to(self.device)
        elif plan.mode == "ddp":
            wrapped = DistributedDataParallel(
                model.to(self.device),
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                find_unused_parameters=find_unused_parameters,
            )
        else:
            wrapped = self._shard(model, blocks, plan)
        self._plans[wrapped] = plan
        return wrapped

    def _shard(
        self, model: nn.Module, blocks: Iterable[nn.Module], plan: ParallelPlan
    ) -> nn.Module:
        names = ("replicate", "shard") if plan.mode == "hsdp" else ("shard",)
        mesh = DeviceMesh(
            self.device.type,
            torch.tensor(plan.mesh_ranks).reshape(plan.mesh_shape),
            mesh_dim_names=names,
        )
        for block in blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
        return model

    def loader[T](
        self,
        dataset: Dataset[T],
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        **kwargs: Any,
    ) -> DataLoader[T]:
        """Give each worker equal sample counts, padding or dropping the tail.

        Args:
            dataset: Map-style dataset shared by all workers.
            batch_size: Samples per worker and batch.
            shuffle: Shuffle indices before dividing them among workers.
            seed: Shared seed for the distributed sampler.
            drop_last: Drop incomplete shards and incomplete local batches.
            **kwargs: Additional DataLoader options such as num_workers.

        Returns:
            DataLoader: This worker's shard, padded by repetition by default.
        """
        sampler: DistributedSampler[T] = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=drop_last,
            **kwargs,
        )

    def trainer(  # noqa: PLR0913
        self,
        model: nn.Module,
        loss_fn: LossFn,
        optimizer: Optimizer,
        *,
        config: OptimizationConfig | None = None,
        scheduler: LRSchedule | LRScheduler | None = None,
        loss_tracker: LossTracker | None = None,
        metrics: Mapping[str, Metric] | None = None,
        progress: ProgressReporter | None = None,
    ) -> Trainer[Batch]:
        """Build a trainer for a prepared model with global loss reporting.

        Call this method, `fit` and `evaluate` on every rank in the same
        order. Precision selection and pass totals can involve collectives.

        Args:
            model: Model returned by `prepare`.
            loss_fn: Mean-reduced loss, or a sum when using a loss tracker.
            optimizer: Optimizer built from the prepared model's parameters.
            config: AMP, accumulation and gradient clipping settings.
            scheduler: Learning-rate schedule to advance with the optimizer.
            loss_tracker: For summed losses, supply a tracker whose
                `batch_weight` counts only local targets. FLINT sums the
                weights across ranks. Never all-reduce them in the tracker.
            metrics: Metrics that perform their own distributed reduction.
            progress: Reporter for rank zero. Other ranks stay silent.

        Returns:
            Trainer: Trainer with global loss reporting and normalization.
        """
        if self.world_size > 1 and not isinstance(
            model, (DistributedDataParallel, FSDPModule)
        ):
            raise ValueError("Call prepare(model) before constructing the optimizer.")
        options = config or OptimizationConfig()
        if loss_tracker is not None:
            options = replace(options, grad_normalizer="loss_weights")
        elif options.grad_normalizer == "loss_weights":
            raise ValueError("loss_weights requires a loss_tracker.")
        options = self._precision(options, isinstance(model, FSDPModule))

        engine = DistributedOptimizationEngine(optimizer, scheduler, options)
        engine.plan = self.plan_for(model)
        return Trainer(
            model,
            loss_fn,
            engine,
            loss_tracker=DistributedLossTracker(loss_tracker or MeanLossTracker()),
            metrics=metrics,
            progress=progress if self.is_main else NullProgress(),
            device=self.device,
        )

    def _precision(
        self, options: OptimizationConfig, sharded: bool
    ) -> OptimizationConfig:
        """Keep the scaler and autocast mode consistent on mixed GPUs."""
        if self.device.type == "cuda" and options.amp in {"auto", "bf16"}:
            supported = torch.tensor(
                int(torch.cuda.is_bf16_supported(including_emulation=False)),
                device=self.device,
            )
            if self.world_size > 1:
                dist.all_reduce(supported, op=dist.ReduceOp.MIN)
            if supported.item():
                return replace(options, amp="bf16")
            if options.amp == "bf16":
                raise ValueError("Every rank must support native bf16.")
            return replace(options, amp="off" if sharded else "fp16")

        if sharded and options.amp == "fp16":
            raise ValueError("Use bf16 or off for sharded gradients.")
        return options


@contextmanager
def distributed(
    config: DistributedConfig | None = None,
    *,
    backend: Literal["nccl", "gloo"] | None = None,
) -> Iterator[DistributedRun]:
    """Use torchrun's environment and release only groups created here.

    NCCL uses LOCAL_RANK as the visible CUDA index. Gloo selects CPU.
    Without a launcher the same script runs on one device.

    Args:
        config: Strategy and memory settings shared by all ranks.
        backend: Override automatic selection of NCCL for CUDA or Gloo for CPU.

    Yields:
        DistributedRun: Worker bound to the default process group.
    """
    active = dist.is_initialized()
    owned = not active and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if active:
        if backend and backend != dist.get_backend():
            raise ValueError("backend conflicts with the existing process group.")
        if dist.get_backend() not in {"nccl", "gloo"}:
            raise ValueError("Expected an NCCL or Gloo process group.")
        backend = "nccl" if dist.get_backend() == "nccl" else "gloo"
    backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    device = torch.device("cpu")
    if backend == "nccl":
        if "LOCAL_RANK" not in os.environ and owned:
            raise ValueError("Launch with torchrun to set LOCAL_RANK.")
        index = (
            int(os.environ["LOCAL_RANK"])
            if "LOCAL_RANK" in os.environ
            else torch.cuda.current_device()
        )
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)

    if owned:
        dist.init_process_group(
            backend, device_id=device if backend == "nccl" else None
        )
    try:
        rank, size = (
            (dist.get_rank(), dist.get_world_size()) if active or owned else (0, 1)
        )
        yield DistributedRun(rank, size, device, config or DistributedConfig())
    finally:
        if owned:
            dist.destroy_process_group()
