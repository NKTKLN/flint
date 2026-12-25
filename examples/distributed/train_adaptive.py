"""Run with torchrun --standalone --nproc-per-node=2 on CPU or CUDA."""

import os
from typing import cast

import torch
from torch import nn
from torch.utils.data import TensorDataset

from flint.distributed import (
    DistributedConfig,
    DistributedEpochSchedule,
    Strategy,
    distributed,
)


class ToyModel(nn.Module):
    """Two FSDP-friendly blocks around a linear head."""

    def __init__(self) -> None:
        """Build the two blocks and prediction head."""
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(8, 32), nn.ReLU()),
                nn.Sequential(nn.Linear(32, 16), nn.ReLU()),
            ]
        )
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict four values for each input row."""
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def settings() -> DistributedConfig:
    """Read optional experiment overrides in global rank order."""
    domains = os.getenv("FLINT_NVLINK_DOMAINS", "")
    memory = os.getenv("FLINT_GPU_MEMORY_BYTES")
    strategy = cast(Strategy, os.getenv("FLINT_PLAN", "auto"))
    return DistributedConfig(
        strategy=strategy,
        activation_bytes=int(os.getenv("FLINT_ACTIVATION_BYTES", "0")),
        memory_bytes=int(memory) if memory else None,
        domains=tuple(
            tuple(map(int, group.split(","))) for group in domains.split(";") if group
        ),
        shard_size=2 if strategy == "hsdp" and not domains else None,
    )


def main() -> None:
    """Train the same regression model locally or across workers."""
    with distributed(settings()) as run:
        torch.manual_seed(0)
        model = ToyModel()
        x = torch.randn(256, 8)
        y = x[:, :4] @ torch.ones(4, 4)
        loader = run.loader(TensorDataset(x, y), batch_size=16, seed=42)

        wrapped = run.prepare(model, blocks=model.blocks)
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.01)
        trainer = run.trainer(wrapped, nn.MSELoss(), optimizer)
        trainer.fit(loader, schedule=DistributedEpochSchedule(3))

        if run.is_main:
            history = trainer.state_store.history
            print("train_loss:", [round(value, 4) for value in history["train_loss"]])


if __name__ == "__main__":
    main()
