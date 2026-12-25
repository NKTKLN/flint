"""Choose data parallelism from the memory budget and rank layout."""

from dataclasses import dataclass
from typing import Literal, get_args

Strategy = Literal["auto", "ddp", "fsdp", "hsdp"]
Domains = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class DistributedConfig:
    """Configure one model shared across the default process group.

    Attributes:
        strategy: Prefer replication when it fits, or force a specific wrapper.
        bytes_per_parameter: Persistent weights, gradients and optimizer state.
            The default estimates FP32 training with Adam.
        activation_bytes: Per-rank reservation for activations and temporary
            allocations, including unsharded layers.
        memory_utilization: Fraction of available memory to budget.
        memory_bytes: Override detected free memory per device, in bytes.
        domains: Fast groups of global ranks, overriding topology detection.
        shard_size: Force this many ranks per HSDP shard group.
    """

    strategy: Strategy = "auto"
    bytes_per_parameter: int = 16
    activation_bytes: int = 0
    memory_utilization: float = 0.85
    memory_bytes: int | None = None
    domains: Domains = ()
    shard_size: int | None = None

    def __post_init__(self) -> None:
        """Reject invalid estimates and conflicting overrides."""
        if self.strategy not in get_args(Strategy):
            raise ValueError(f"Unknown strategy {self.strategy!r}.")
        if self.bytes_per_parameter <= 0 or self.activation_bytes < 0:
            raise ValueError("Invalid parameter or activation byte count.")
        if not 0 < self.memory_utilization <= 1:
            raise ValueError("memory_utilization must be in (0, 1].")
        if self.memory_bytes is not None and self.memory_bytes <= 0:
            raise ValueError("memory_bytes must be positive.")
        if self.shard_size is not None and (
            self.strategy != "hsdp" or self.shard_size <= 1
        ):
            raise ValueError("shard_size requires hsdp and at least two ranks.")


@dataclass(frozen=True)
class ParallelPlan:
    """Describe the wrapper, row-major mesh and estimated bytes per rank."""

    mode: Literal["single", "ddp", "fsdp", "hsdp"]
    mesh_shape: tuple[int, ...]
    mesh_ranks: tuple[int, ...]
    estimated_bytes: int


def choose_plan(
    parameters: int,
    world_size: int,
    config: DistributedConfig = DistributedConfig(),
    *,
    free_bytes: int | None = None,
    domains: Domains = (),
) -> ParallelPlan:
    """Plan a run without allocating the model or starting worker processes.

    Auto uses the smallest device budget. Prefer HSDP when equal fast groups
    can hold a shard each, then try FSDP across all ranks. With no memory
    estimate, assume replication fits. Explicit strategies bypass the budget.

    Args:
        parameters: Number of parameters in the unwrapped model.
        world_size: Number of data-parallel workers.
        config: Strategy and per-device memory settings.
        free_bytes: Free memory on the smallest device, if known.
        domains: Detected fast groups of global ranks.

    Returns:
        ParallelPlan: Strategy, mesh and estimated memory per worker.

    Raises:
        ValueError: If the rank layout or requested strategy is invalid.
        MemoryError: If no automatic plan fits the per-device budget.
    """
    if parameters < 0 or world_size < 1:
        raise ValueError("Expected nonnegative parameters and a positive world_size.")
    ranks = tuple(range(world_size))
    groups = config.domains or domains
    order = tuple(rank for group in groups for rank in group) if groups else ranks
    if any(not group for group in groups) or sorted(order) != list(ranks):
        raise ValueError("Domains must partition all ranks exactly once.")

    state = parameters * config.bytes_per_parameter
    memory = config.memory_bytes or free_bytes
    budget = memory * config.memory_utilization if memory is not None else float("inf")
    mode = config.strategy

    def estimate(size: int) -> int:
        return (state + size - 1) // size + config.activation_bytes

    if world_size == 1:
        if mode in {"fsdp", "hsdp"}:
            raise ValueError("Sharding requires multiple ranks.")
        if mode == "auto" and estimate(1) > budget:
            raise MemoryError(
                "Estimated model memory exceeds the single-device budget."
            )
        return ParallelPlan("single", (1,), ranks, estimate(1))

    if mode == "auto" and estimate(world_size) > budget:
        raise MemoryError("Even full sharding exceeds the estimated per-rank budget.")

    if mode == "ddp" or (mode == "auto" and estimate(1) <= budget):
        return ParallelPlan("ddp", (world_size,), ranks, estimate(1))

    sizes = {len(group) for group in groups}
    shard = config.shard_size or (sizes.pop() if len(sizes) == 1 else 1)
    valid = 1 < shard < world_size and world_size % shard == 0
    if mode == "hsdp" and not valid:
        raise ValueError("HSDP needs equal domains or a proper shard_size divisor.")
    if mode == "hsdp" or (mode == "auto" and valid and estimate(shard) <= budget):
        return ParallelPlan(
            "hsdp", (world_size // shard, shard), order, estimate(shard)
        )

    return ParallelPlan("fsdp", (world_size,), ranks, estimate(world_size))
