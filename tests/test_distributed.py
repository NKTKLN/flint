import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing import spawn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import TensorDataset

from flint import NullProgress, OptimizationConfig, PairBatch, PerTokenLossTracker
from flint.distributed import (
    DistributedCheckpointer,
    DistributedConfig,
    DistributedEpochSchedule,
    DistributedRun,
    DistributedTokenAccuracy,
    DistributedTokenSchedule,
    Strategy,
    choose_plan,
    distributed,
)
from flint.distributed.topology import _peers


def test_plan_budget_and_mesh() -> None:
    config = DistributedConfig(
        domains=((0, 2), (1, 3)),
        activation_bytes=100,
        memory_utilization=0.5,
    )
    assert choose_plan(100, 4, config, free_bytes=3400).mode == "ddp"
    plan = choose_plan(100, 4, config, free_bytes=1800)
    assert plan.mode == "hsdp"
    assert plan.mesh_shape == (2, 2)
    assert plan.mesh_ranks == (0, 2, 1, 3)
    assert plan.estimated_bytes == 900
    assert choose_plan(100, 4, config, free_bytes=1799).mode == "fsdp"
    with pytest.raises(MemoryError):
        choose_plan(100, 4, config, free_bytes=999)


def test_single_device_budget() -> None:
    with pytest.raises(MemoryError, match="single-device"):
        choose_plan(100, 1, free_bytes=100)


def test_invalid_mesh() -> None:
    with pytest.raises(ValueError, match="partition"):
        choose_plan(10, 4, domains=((0, 1), (1, 3)))
    with pytest.raises(ValueError, match="divisor"):
        choose_plan(10, 4, DistributedConfig(strategy="hsdp", shard_size=3))
    with pytest.raises(ValueError, match="utilization"):
        DistributedConfig(memory_utilization=1.1)


def test_topology_by_uuid() -> None:
    matrix = "\x1b[4mGPU0 GPU1 GPU2 CPU Affinity\x1b[0m\nGPU1 NV12 X PIX 0-15\n"
    assert _peers("b", "0, GPU-A\n1, GPU-B\n2, GPU-C", matrix) == {"a"}


def test_local_run_and_resumed_sampler() -> None:
    with distributed(backend="gloo") as run:
        assert run.is_main and run.world_size == 1
        model = nn.Linear(1, 1)
        assert run.plan_for(model) is None
        plan = run.plan(model)
        assert plan.mode == "single"
        assert run.plan_for(run.prepare(model)) is plan
        loader = run.loader(TensorDataset(torch.arange(16)), 2, seed=42)
        schedule = DistributedEpochSchedule[tuple[torch.Tensor]](8)
        epoch = next(schedule.intervals(loader, start=8))
        list(epoch.batches)
        assert getattr(loader.sampler, "epoch", None) == 7
    assert not dist.is_initialized()


def _train(strategy: Strategy, size: int, directory: Path) -> None:
    config = DistributedConfig(strategy=strategy, shard_size=2 if size == 4 else None)
    with distributed(config) as run:
        torch.manual_seed(0)
        model = nn.Linear(2, 4)
        reference = nn.Linear(2, 4)
        reference.load_state_dict(model.state_dict())
        plan = run.plan(model)
        wrapped = run.prepare(model)
        assert run.plan_for(wrapped) is plan
        progress = NullProgress()
        x = torch.randn(8, 2)
        y = torch.tensor([-100, 2, -100, 0, 0, 3, -100, 1])
        loss = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
        logits = reference(x)
        expected = loss(logits, y) / 5
        accuracy = (logits.argmax(1) == y).sum().item() / 5
        expected.backward()
        torch.optim.SGD(reference.parameters(), lr=0.1).step()

        loader = run.loader(TensorDataset(x, y), 2, shuffle=False)
        trainer = run.trainer(
            wrapped,
            loss,
            torch.optim.SGD(wrapped.parameters(), lr=0.1),
            config=OptimizationConfig(accumulation_steps=3, amp="off"),
            loss_tracker=PerTokenLossTracker(-100),
            metrics={"accuracy": DistributedTokenAccuracy(-100)},
            progress=progress,
        )
        assert (trainer.progress is progress) == run.is_main
        trainer.fit(loader, schedule=DistributedEpochSchedule(1))
        validation, _ = trainer.evaluate(loader)
        assert validation == pytest.approx(loss(reference(x), y).item() / 5)
        history = trainer.state_store.history
        assert history["train_loss"] == pytest.approx([expected.item()])
        assert history["train_accuracy"] == pytest.approx([accuracy])
        assert trainer.optimization.steps == 1
        for param, target in zip(
            wrapped.parameters(), reference.parameters(), strict=True
        ):
            value = param.full_tensor() if hasattr(param, "full_tensor") else param
            torch.testing.assert_close(value.cpu(), target)

        masked = run.loader(TensorDataset(x, torch.full_like(y, -100)), 2)
        trainer.fit(masked, schedule=DistributedEpochSchedule(1))
        assert trainer.optimization.steps == 1
        _resume(run, directory / strategy)
        if strategy == "ddp":
            _resume(run, directory / "reshard", reshard=True)


def _resume(run: DistributedRun, directory: Path, *, reshard: bool = False) -> None:
    torch.manual_seed(42)
    x = torch.randn(48, 8)
    loader = run.loader(TensorDataset(x, x[:, :4]), 3)
    config = OptimizationConfig(amp="off", accumulation_steps=2)
    model = run.prepare(nn.Linear(8, 4))
    optimizer = AdamW(model.parameters(), lr=0.01)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.8)
    trainer = run.trainer(
        model,
        nn.MSELoss(),
        optimizer,
        scheduler=scheduler,
        config=config,
        progress=NullProgress(),
    )
    checkpoints = DistributedCheckpointer(directory)
    trainer.fit(loader, schedule=DistributedEpochSchedule(1), checkpointer=checkpoints)
    path = directory / "interval_0001"
    assert checkpoints.saved_plan(path) == run.plan_for(model)
    trainer.fit(loader, schedule=DistributedEpochSchedule(2), start_interval=2)
    expected = model(x.to(run.device)).detach()

    target = DistributedConfig(strategy="fsdp") if reshard else run.config
    with distributed(target) as other:
        restored = other.prepare(nn.Linear(8, 4))
        opt = AdamW(restored.parameters(), lr=0.3)
        schedule = StepLR(opt, step_size=1, gamma=0.5)
        resumed = other.trainer(
            restored,
            nn.MSELoss(),
            opt,
            scheduler=schedule,
            config=config,
            progress=NullProgress(),
        )
        last = checkpoints.load(path, resumed.state_store)
        assert last == 1
        assert schedule.last_epoch == 1
        assert opt.param_groups[0]["lr"] == pytest.approx(0.008)
        assert resumed.state_store.history.axis == [1]
        resumed.fit(
            loader, schedule=DistributedEpochSchedule(2), start_interval=last + 1
        )
        assert resumed.optimization.steps == trainer.optimization.steps
        assert schedule.state_dict() == scheduler.state_dict()
        assert opt.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
        assert resumed.state_store.history["train_loss"] == pytest.approx(
            trainer.state_store.history["train_loss"]
        )
        torch.testing.assert_close(restored(x.to(run.device)), expected)


def _worker(rank: int, size: int, directory: Path, backend: str) -> None:
    torch.set_num_threads(1)
    if backend == "nccl":
        os.environ["LOCAL_RANK"] = str(rank)
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend,
        init_method=(directory / "group").as_uri(),
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=30),
    )
    try:
        if size == 2:
            _train("ddp", size, directory)
            _train("fsdp", size, directory)
        else:
            _train("hsdp", size, directory)
        assert dist.is_initialized()
        schedule = DistributedTokenSchedule[PairBatch](size, size, pad_id=0)
        batch = (torch.tensor([rank]), torch.tensor([1]))
        window = next(schedule.intervals([batch]))
        assert len(list(window.batches)) == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("size", [2, 4])
def test_distributed_matches_single_process(tmp_path: Path, size: int) -> None:
    spawn(  # type: ignore[no-untyped-call]
        _worker, args=(size, tmp_path, "gloo"), nprocs=size
    )


@pytest.mark.timeout(180)
@pytest.mark.parametrize("size", [2, 4])
def test_cuda_matches_single_process(tmp_path: Path, size: int) -> None:
    if torch.cuda.device_count() < size or not dist.is_nccl_available():
        pytest.skip(f"requires {size} CUDA devices and NCCL")
    spawn(  # type: ignore[no-untyped-call]
        _worker, args=(size, tmp_path, "nccl"), nprocs=size
    )
