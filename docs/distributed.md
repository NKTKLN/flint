# Train one model on multiple GPUs

Run the [regression example](../examples/distributed/train_adaptive.py) from the repository root. Each process uses one visible GPU. Use `CUDA_VISIBLE_DEVICES=2,3` before the command to select physical cards 2 and 3.

```sh
uv run --locked torchrun --standalone --nproc-per-node=2 examples/distributed/train_adaptive.py
```

Use plain Python for one device. On CPU the same example uses Gloo. With CUDA it uses NCCL. The context manager reuses an existing default process group and cleans up groups it creates.

For several experiments in one torchrun job, keep the outer context open. Recreating the NCCL group between experiments can hang. Nested contexts reuse the group, so every rank must enter them in the same order.

```python
from flint.distributed import DistributedConfig, distributed

with distributed():
    for strategy in ("ddp", "fsdp"):
        with distributed(DistributedConfig(strategy=strategy)) as run:
            train_one_model(run)
```

## Which calls need every worker?

**Call collective operations on all ranks in the same order.** Putting one of these calls inside `if run.is_main` can leave the other workers waiting indefinitely.

- Call `run.plan`, `run.prepare` and `run.trainer` on every worker.
- Run `trainer.fit`, validation and `trainer.evaluate` everywhere. Distributed token schedules count inputs collectively on each batch. Distributed accuracy and pass loss reduce totals at the end of each pass.
- Save, inspect and load distributed checkpoints on every worker.

Use `run.is_main` for printing and writing local reports. Reading `run.plan_for(model)` or a completed history is local. Pass `progress=...` to `run.trainer` to customize the reporter on rank zero.

## Adapt an existing training loop

Start with a CPU model and the same seed, dataset and configuration on every worker. Create the optimizer **after** wrapping the model. The batch size is per worker. With two workers, 16 samples each and two accumulation steps, a full update covers 64 samples.

```python
import torch
from torch import nn

from flint import OptimizationConfig
from flint.distributed import (
    DistributedCheckpointer,
    DistributedConfig,
    DistributedEpochSchedule,
    distributed,
)

config = DistributedConfig(strategy="auto", activation_bytes=2 * 1024**3)
with distributed(config) as run:
    torch.manual_seed(42)
    model = run.prepare(nn.Linear(8, 4))
    loader = run.loader(dataset, batch_size=16, seed=42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = run.trainer(
        model,
        nn.MSELoss(),
        optimizer,
        config=OptimizationConfig(accumulation_steps=2),
    )
    checkpoints = DistributedCheckpointer("checkpoints", every=2)
    trainer.fit(loader, schedule=DistributedEpochSchedule(6), checkpointer=checkpoints)
    if run.is_main:
        print(trainer.state_store.history["train_loss"])
```

## Choose a strategy

The planner runs at setup. Call `run.plan(model)` on **all** workers to inspect it before wrapping. The next `run.prepare(model)` reuses that plan for the same model instance. If the model or memory budget changes, call `run.plan(model)` again before preparation. After wrapping, `run.plan_for(wrapped)` returns the selected strategy, mesh and byte estimate without probing devices.

For an offline estimate use `choose_plan(parameters, world_size, config, free_bytes=...)`.

| Strategy | Layout |
| --- | --- |
| `auto` | Use one device locally. Across workers try DDP, then HSDP with equal fast groups, then FSDP2. |
| `ddp` | Replicate all model and optimizer state. |
| `fsdp` | Shard across all workers with PyTorch FSDP2. |
| `hsdp` | Shard inside each group and replicate across groups. Supply `shard_size=2` or explicit groups such as `domains=((0, 2), (1, 3))`. |

Auto budgets 85% of the lowest free CUDA memory, estimates 16 bytes per parameter for FP32 Adam and reserves `activation_bytes` per worker. Tune `memory_utilization`, `bytes_per_parameter` and `activation_bytes` for the actual optimizer, temporary buffers and largest gathered block. Pass `memory_bytes` to override detection. On CPU without a budget, auto assumes replication fits.

With four or more CUDA workers, auto checks NVLink groups by GPU UUID using nvidia-smi. Explicit domains use global ranks and must cover each rank once. Missing topology information disables automatic hybrid sharding. For a deep model pass `run.prepare(model, blocks=model.blocks)` to shard individual blocks before the root.

Auto raises `MemoryError` if even full sharding exceeds the estimate. Explicit strategies bypass this estimate. Measure peak memory with a representative batch. The planner cannot predict every temporary allocation or change strategies during training.

Automatic CUDA precision uses native BF16 when all workers support it. Otherwise DDP uses scaled FP16 and sharded training uses FP32. Explicit FP16 is disabled for sharded training.

## Loss, validation and schedules

For mean-reduced losses FLINT averages batch means. Keep equal local batch sizes. For masked labels use a sum-reduced loss with a matching tracker.

```python
from flint import PerTokenLossTracker
from flint.distributed import DistributedTokenAccuracy

trainer = run.trainer(
    model,
    nn.CrossEntropyLoss(ignore_index=-100, reduction="sum"),
    optimizer,
    loss_tracker=PerTokenLossTracker(-100),
    metrics={"accuracy": DistributedTokenAccuracy(-100)},
)
```

A custom tracker's `batch_weight(parts)` must return the weight of **this rank’s batch only**. For example, workers with two and six valid targets return 2 and 6. FLINT combines them. Returning 8 on both workers would double the denominator and halve the update.

The engine divides averaged gradients by the global target count divided by the worker count once per accumulation window. It skips globally empty windows. The progress bar shows local loss. History and validation use global totals. Custom metrics must reduce their own state before returning values used for scheduling or early stopping.

All workers must run the same number of batches and collectives. The sampler repeats indices to equalize shards by default. Use `drop_last=True` to discard incomplete shards and batches. For exact validation on an uneven dataset, pad to a multiple of the worker count with fully ignored targets and set `shuffle=False`.

Use `DistributedEpochSchedule` to reshuffle on each epoch, `DistributedTokenSchedule` to count input tokens across workers, or FLINT's standard `StepSchedule` for optimizer steps.

## Resume

For predictable recovery, pin the strategy, world size, mesh shape and rank order used when saving. For example, set `DistributedConfig(strategy="fsdp")` for both launches. With `strategy="auto"`, a change in free memory or topology can select a different layout.

To inspect the original layout, call `DistributedCheckpointer.saved_plan(path)` on every worker before wrapping the model. The world size is `len(plan.mesh_ranks)`. Older checkpoints without this metadata return `None`. If the layout changes, FLINT warns and asks PyTorch Distributed Checkpoint to reshard. The test suite covers same-layout recovery for DDP, FSDP2 and HSDP, plus DDP to FSDP2 on two workers with AdamW. Other transitions depend on the model, optimizer and layouts. Keep the original checkpoint until you verify the resumed run.

On all ranks rebuild the model, optimizer and trainer using a shared checkpoint directory. Replace the original fit call with the following to resume after epoch four.

```python
last = checkpoints.load("checkpoints/interval_0004", trainer.state_store)
trainer.fit(
    loader,
    start_interval=last + 1,
    schedule=DistributedEpochSchedule(6),
    checkpointer=checkpoints,
)
```

The checkpoint includes model and optimizer state, scheduler, scaler, step count and history. It does not capture RNG state or an in-progress loader cursor.
