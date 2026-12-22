# 🪨 Training with FLINT

[Русская версия](usage.ru.md) · [README](../README.md)

Run the Python blocks in order in one session. You’ll train a CPU classifier on synthetic data, inspect its predictions and resume from a checkpoint. No dataset download or credentials are required.

## 📦 Install

From the FLINT checkout with uv and Python 3.14 (default) or 3.13, install the locked dependencies.

```sh
uv sync --locked
```

For a quick check, run the [regression example](../examples/regression.py). It writes `loss.png` in the working directory.

```sh
uv run --locked python examples/regression.py
```

For the classifier below, open an interactive session.

```sh
uv run --locked python
```

To use FLINT in a different project, activate that project's virtual environment and run the following from the FLINT checkout. Editable installation picks up changes to the source files.

```sh
python -m pip install -e .
```

## 1. Prepare batches

Each training batch contains inputs and targets. Here each row has four features. The sign of the sum of the first two features determines the class. The final 64 rows are reserved for validation.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from flint import (
    EpochSchedule,
    EveryNIntervals,
    NullProgress,
    OptimizationConfig,
    OptimizationEngine,
    Trainer,
    ValLossEarlyStopping,
)

torch.manual_seed(42)
x = torch.randn(320, 4)
y = (x[:, 0] + x[:, 1] > 0).long()
train = DataLoader(TensorDataset(x[:256], y[:256]), batch_size=32, shuffle=True)
val = DataLoader(TensorDataset(x[256:], y[256:]), batch_size=32)
```

## 2. Create the trainer

The model returns two logits per row. CrossEntropyLoss expects raw logits and integer class indices. For regression, use a single output and floating-point targets with matching shape, as in the regression example.

```python
def make_trainer():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    config = OptimizationConfig(amp="off", accumulation_steps=2, grad_clip_norm=1.0)
    engine = OptimizationEngine(optimizer, config=config)
    return Trainer(
        model, nn.CrossEntropyLoss(), engine, device="cpu", progress=NullProgress()
    )


trainer = make_trainer()
```

Two batches contribute to each update, so eight batches produce four optimizer steps per epoch. Remove `progress=NullProgress()` for the default progress bar.

## 3. Train and monitor

Each interval ends with validation when a validation loader is present. The callback receives an interval report with loss and metric values. The checkpointer writes a separate file every two intervals.

```python
trainer.fit(
    train,
    val,
    schedule=EpochSchedule(6),
    callbacks=[lambda report: print(report.values)],
    checkpointer=EveryNIntervals("checkpoints", every=2),
)
history = trainer.state_store.history
print(history.axis, history["val_loss"][-1])
```

`fit` returns `None`. Read the recorded series from the trainer. Without a validation loader, use `history["train_loss"]` alone.

| Schedule | When to use it |
| --- | --- |
| `EpochSchedule(6)` | Six passes over a finite training loader |
| `StepSchedule(engine, max_steps=100, eval_every=20)` | Compare runs by optimizer updates. Pass the same engine instance used by the trainer. |
| `TokenSchedule(budget=100000, eval_every=10000, pad_id=0)` | Compare sequence runs by input tokens, excluding padding with ID zero |

Import schedules from `flint`. For step or token runs, plot against `history.axis` and label it with `history.unit`. The loss helper below numbers points as epochs.

## 4. Evaluate and plot

`evaluate` returns loss and a dictionary of configured metrics. The dictionary is empty here. The validation loader keeps its original order, so the predictions line up with the held-out labels.

```python
from flint.viz import plot_training_history

loss, metrics = trainer.evaluate(val)
logits = trainer.predict(val)
labels = logits.argmax(dim=1)
accuracy = (labels == y[256:]).float().mean().item()
print(f"loss={loss:.4f} accuracy={accuracy:.1%}", metrics)
plot_training_history(
    history["train_loss"],
    history["val_loss"],
    filename="classifier-loss.png",
    show_fig=False,
)
```

Use `show_fig=True` for interactive display. The same module offers `plot_confusion_matrix` for class errors and `plot_attention_matrix` for token alignment.

## 5. Resume and stop early

Save the completed interval explicitly. In a fresh process, repeat sections 1 and 2 to rebuild the loaders and matching model and optimizer before calling `load`. Only load trusted checkpoints.

```python
from pathlib import Path

path = Path("checkpoints/classifier.pt")
trainer.state_store.save(path, interval=history.axis[-1])
resumed = make_trainer()
last = resumed.state_store.load(path, map_location="cpu")
resumed.fit(
    train,
    val,
    start_interval=last + 1,
    schedule=EpochSchedule(10),
    early_stopping=ValLossEarlyStopping(patience=2, restore_best_weights=True),
)
print(resumed.state_store.history.axis)
```

After epoch six, the next epoch is seven. Ten is the final epoch, leaving up to four additional epochs. The restored state includes model weights, optimization state and history. Shuffle order and the early-stopping counter are not restored.

Two consecutive validation checks without improvement trigger stopping. Best weights are restored when this call returns. The history still includes later evaluations, so run `resumed.evaluate(val)` to measure the restored model.

## 🔧 Troubleshooting

| Symptom | Check |
| --- | --- |
| Cannot import Trainer | Print `flint.__file__` in the active environment. The local distribution is `flint-torch` and its import name is `flint`. |
| Missing val_loss | Pass a second loader to fit. |
| Invalid start interval | Set the total epoch count above the last completed epoch. |
| No window on a server | Pass a filename and set `show_fig=False`. |
