# 🪨 FLINT

[![Python](https://img.shields.io/badge/Python-3.13%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ruff](https://img.shields.io/badge/linting-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Tested with pytest](https://img.shields.io/badge/testing-pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-blue)](./LICENSE.md)

[Русская версия](README.ru.md)

**FLINT** (Flexible Library for Iterative Neural Training) runs PyTorch training loops and plots the results. Bring a model, loss function, optimizer and data loaders.

An epoch can contain very different amounts of work across experiments. Use `EpochSchedule`, `StepSchedule` or `TokenSchedule` to decide when FLINT evaluates the model and records metrics.

[Usage guide · Training, evaluation and checkpoints](docs/usage.md)

## 📦 Install with uv

In a project using Python 3.13 or 3.14, install the development version from GitHub.

```sh
uv add git+https://github.com/NKTKLN/flint.git@main
```

## 🚀 Run a CPU experiment

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.

```sh
uv sync --locked
```

The [regression example](examples/regression.py) creates synthetic data locally, trains a linear model for eight epochs and saves `loss.png` in the current directory.

```sh
uv run --locked python examples/regression.py
```

## Classify MNIST digits

Open the [MNIST notebook](examples/mlp_mnist.ipynb) from the repository root. Run the cells to train a multilayer perceptron, plot loss curves and inspect misclassified digits. The first run downloads MNIST to `~/.cache/flint`.

```sh
uv run --locked --extra mnist --with jupyterlab --with ipykernel jupyter lab examples/mlp_mnist.ipynb
```

## 📈 Use your own data

With a model, a scalar loss function and loaders yielding input and target tensors, the same workflow looks like this.

```python
from torch.optim import Adam
from flint import EpochSchedule, OptimizationEngine, Trainer
from flint.viz import plot_training_history

optimizer = Adam(model.parameters())
trainer = Trainer(model, loss_fn, OptimizationEngine(optimizer))
trainer.fit(train_loader, val_loader, schedule=EpochSchedule(10))
history = trainer.state_store.history
plot_training_history(history["train_loss"], history["val_loss"])
```

The distribution is called `flint-torch` and the import is `flint`. Install from this checkout into a separate virtual environment with Python 3.13 or 3.14.

```sh
python -m pip install .
```

## 📁 Package map

| Module | Responsibility |
| --- | --- |
| `flint.engine` | Training, optimization, scheduling, early stopping, checkpointing and inference |
| `flint.data` | Bucketed batches and train/test splits |
| `flint.losses` | Token loss and normalization |
| `flint.metrics` | Binary and multiclass evaluation |
| `flint.viz` | Loss curves, attention maps and confusion matrices |
| `flint.utils` | Seeds, model I/O, YAML configuration, logging and optional Telegram notifications |

Training needs no credentials. Only configure [Telegram variables](.env.example) if you explicitly call the notification helpers. Keep credentials out of Git.

## 🧪 Development

Run the suite with branch coverage for the trainer. The threshold is 90%.

```sh
uv run --locked pytest --cov=src/flint/engine/trainer
```

See [Contributing](CONTRIBUTING.md) for local checks, release artifacts and history.

## 📜 License

[MIT](LICENSE.md)
