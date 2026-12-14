"""Train a linear model on synthetic data and save its loss curves."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from flint import EpochSchedule, OptimizationEngine, PairBatch, Trainer
from flint.viz import plot_training_history


def main() -> None:
    """Run a reproducible CPU example without downloads."""
    torch.manual_seed(42)
    x = torch.randn(160, 3)
    y = x @ torch.tensor([[1.0], [2.0], [3.0]])
    train = DataLoader(TensorDataset(x[:128], y[:128]), batch_size=16)
    val = DataLoader(TensorDataset(x[128:], y[128:]), batch_size=16)
    model = nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    trainer: Trainer[PairBatch] = Trainer(
        model, nn.MSELoss(), OptimizationEngine(optimizer), device="cpu"
    )
    trainer.fit(train, val, schedule=EpochSchedule(8))
    history = trainer.state_store.history
    plot_training_history(
        history["train_loss"], history["val_loss"], filename="loss.png", show_fig=False
    )


if __name__ == "__main__":
    main()
