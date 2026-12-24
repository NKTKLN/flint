"""Adaptive multi-GPU FLINT example: choose DDP / FSDP2 / HSDP from topology.

Run with torchrun, for example:
    torchrun --standalone --nproc-per-node=gpu examples/distributed/train_adaptive.py
    FLINT_PLAN=fsdp torchrun --standalone --nproc-per-node=2 examples/distributed/train_adaptive.py

On CPU (no CUDA) it falls back to gloo; plan auto uses the topology probe,
which reads FLINT_NVLINK_DOMAINS (e.g. ``"0,1;2,3"``) and
FLINT_GPU_MEMORY_BYTES when provided.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import TensorDataset

from flint import OptimizationConfig, OptimizationEngine, Trainer
from flint_dist import (
    DistributedEpochSchedule,
    build_loader,
    init_distributed,
)
from plan import ParallelPlan, Workload, choose_plan, probe_topology


class ToyModel(nn.Module):
    """Two FSDP-friendly blocks around a linear head."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(8, 32), nn.ReLU()),
                nn.Sequential(nn.Linear(32, 16), nn.ReLU()),
            ]
        )
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def forced_plan(name: str, world: int) -> ParallelPlan:
    """Build a manual plan for experiments/tests."""
    ranks = tuple(range(world))
    if name == "ddp":
        return ParallelPlan(
            mode="ddp",
            mesh_shape=(world,),
            mesh_dim_names=("dp",),
            mesh_ranks=ranks,
            replicate_size=world,
        )
    if name == "fsdp":
        return ParallelPlan(
            mode="fsdp",
            mesh_shape=(world,),
            mesh_dim_names=("dp_shard",),
            mesh_ranks=ranks,
            shard_size=world,
        )
    if name == "hsdp":
        shard = 2 if world % 2 == 0 else world
        replicate = world // shard
        return ParallelPlan(
            mode="hsdp",
            mesh_shape=(replicate, shard),
            mesh_dim_names=("dp_replicate", "dp_shard"),
            mesh_ranks=ranks,
            shard_size=shard,
            replicate_size=replicate,
        )
    raise SystemExit(f"Unsupported FLINT_PLAN={name!r}; use auto|ddp|fsdp|hsdp")


def main() -> None:
    rank, world, device = init_distributed()
    if not torch.cuda.is_available():
        os.environ.setdefault("FLINT_GPU_MEMORY_BYTES", str(64 * 2**30))
    # On CUDA hosts probe_topology reads nvidia-smi topo -m and GPU UUIDs;
    # set FLINT_NVLINK_DOMAINS="0,1;2,3" to override detection.

    torch.manual_seed(0)  # identical initial weights on every rank (FSDP2/TP do not broadcast)
    model = ToyModel()
    parameters = sum(p.numel() for p in model.parameters())
    override = os.environ.get("FLINT_PLAN", "auto")
    if override == "auto":
        topology = probe_topology()
        workload = Workload(
            parameters=parameters,
            activation_bytes_per_gpu=int(os.environ.get("FLINT_ACTIVATION_BYTES", "0")),
        )
        plan = choose_plan(topology, workload)
    else:
        plan = forced_plan(override, world)
    if rank == 0:
        print(f"plan={plan.mode} mesh={plan.mesh_shape} {plan.mesh_dim_names} | {plan.reason}")

    if plan.mode == "pipeline":
        raise SystemExit("Planner requires pipeline parallelism; see docs/multi_gpu_scaling.md §5.6.")
    if plan.mode == "tp_fsdp":
        raise SystemExit("TP requires a model-specific tp_plan; see docs/multi_gpu_scaling.md §5.5.")

    # Toy regression data; each DP rank gets a disjoint, padded-equal shard.
    x = torch.randn(256, 8)
    y = x[:, :4] @ torch.ones(4, 4)
    dataset = TensorDataset(x, y)
    loader = build_loader(dataset, dp_rank=rank, dp_size=world, batch_size=16)

    model = model.to(device)
    if plan.mode == "ddp" and world > 1:
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
        )
    elif plan.mode in {"fsdp", "hsdp"}:
        from torch.distributed.device_mesh import DeviceMesh
        from torch.distributed.fsdp import fully_shard

        rank_map = torch.tensor(plan.mesh_ranks, dtype=torch.int64).reshape(
            plan.mesh_shape
        )
        mesh = DeviceMesh(device.type, rank_map, mesh_dim_names=plan.mesh_dim_names)
        for block in model.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    engine = OptimizationEngine(
        optimizer,
        config=OptimizationConfig(amp="auto"),
    )
    trainer = Trainer(model, nn.MSELoss(), engine, device=device)
    trainer.fit(loader, schedule=DistributedEpochSchedule(3))

    history = trainer.state_store.history
    if rank == 0:
        print("train_loss:", [round(value, 4) for value in history["train_loss"]])

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
