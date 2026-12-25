"""Collective checkpoints for replicated and sharded training."""

from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from loguru import logger
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

from flint.distributed.plan import ParallelPlan
from flint.distributed.training import DistributedOptimizationEngine
from flint.engine.trainer.history import TrainingHistory
from flint.engine.trainer.optimization import OptimizationEngine
from flint.engine.trainer.state_store import TrainerStateStore


class DistributedCheckpointer:
    """Write one PyTorch distributed checkpoint directory per saved interval."""

    def __init__(self, directory: str | Path, every: int = 1) -> None:
        """Configure checkpoint storage.

        Args:
            directory: Directory visible to every rank.
            every: Number of intervals between collective saves.
        """
        if every < 1:
            raise ValueError("every must be >= 1.")
        self.directory = Path(directory)
        self.every = every

    @staticmethod
    def _state(store: TrainerStateStore) -> tuple[OptimizationEngine, dict[str, Any]]:
        engine = store.optimization
        if not isinstance(engine, OptimizationEngine):
            raise TypeError("Distributed checkpoints require an OptimizationEngine.")
        model, optimizer = get_state_dict(store.model, engine.optimizer)
        return engine, {"model": model, "optimizer": optimizer}

    def after_interval(self, number: int, store: TrainerStateStore) -> Path | None:
        """Save on every rank at the same interval boundary.

        Args:
            number: Completed interval, counted from one.
            store: Trainer state on this worker.

        Returns:
            Path | None: Shared checkpoint directory, or None between saves.
        """
        if number % self.every:
            return None

        path = self.directory / f"interval_{number:04d}"
        engine, state = self._state(store)
        plan = (
            engine.plan if isinstance(engine, DistributedOptimizationEngine) else None
        )
        extra = engine.state_dict()
        del extra["optimizer"]
        # History grows between saves. Keep its variable keys out of DCP's
        # tensor layout so an empty trainer can restore the whole series.
        buffer = BytesIO()
        torch.save(
            {
                "interval": number,
                "plan": asdict(plan) if plan else None,
                "optimization": extra,
                "history": dict(store.history),
                "axis": store.history.axis,
                "unit": store.history.unit,
            },
            buffer,
        )
        state["trainer"] = buffer.getvalue()
        dcp.save(state, checkpoint_id=path)
        return path

    @staticmethod
    def _metadata(path: str | Path) -> dict[str, Any]:
        state = {"trainer": b""}
        dcp.load(state, checkpoint_id=path)
        extra: dict[str, Any] = torch.load(
            BytesIO(state["trainer"]), map_location="cpu", weights_only=True
        )
        return extra

    @staticmethod
    def saved_plan(path: str | Path) -> ParallelPlan | None:
        """Read the saved layout collectively before constructing a model.

        Args:
            path: Shared checkpoint directory.

        Returns:
            ParallelPlan | None: Original plan, if recorded by the trainer.
        """
        plan = DistributedCheckpointer._metadata(path).get("plan")
        return ParallelPlan(**plan) if plan else None

    @staticmethod
    def load(path: str | Path, store: TrainerStateStore) -> int:
        """Restore collectively, letting PyTorch reshard compatible layouts.

        Args:
            path: Shared checkpoint directory.
            store: Trainer state built on this rank. Prefer the same strategy,
                mesh and world size when resuming.

        Returns:
            int: Last completed interval.
        """
        extra = DistributedCheckpointer._metadata(path)
        engine, state = DistributedCheckpointer._state(store)
        saved = extra.get("plan")
        if saved and isinstance(engine, DistributedOptimizationEngine) and engine.plan:
            current = engine.plan
            if (saved["mode"], saved["mesh_shape"], saved["mesh_ranks"]) != (
                current.mode,
                current.mesh_shape,
                current.mesh_ranks,
            ):
                logger.warning(
                    f"Checkpoint layout changed from {saved} to {current}. "
                    "Attempting resharding with PyTorch Distributed Checkpoint."
                )
        dcp.load(state, checkpoint_id=path)
        set_state_dict(
            store.model,
            engine.optimizer,
            model_state_dict=state["model"],
            optim_state_dict=state["optimizer"],
        )
        engine.load_state_dict(
            {**extra["optimization"], "optimizer": engine.optimizer.state_dict()}
        )
        store.history = TrainingHistory(extra["history"])
        store.history.axis = extra["axis"]
        store.history.unit = extra["unit"]
        return int(extra["interval"])
