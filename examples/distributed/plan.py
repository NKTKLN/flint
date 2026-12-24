"""Topology-aware parallelism planner for FLINT (reference prototype).

Works with CPU-only unit tests by passing an explicit Topology; on GPU hosts
``probe_topology`` reads ``nvidia-smi topo -m`` and gathers NVLink domains
across ranks after ``torch.distributed`` is initialized.
"""

from __future__ import annotations

import math
import os
import re
import socket
import subprocess
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist

Mode = Literal["single", "ddp", "fsdp", "hsdp", "tp_fsdp", "pipeline"]


@dataclass(frozen=True)
class Workload:
    """Static memory/runtime facts used to choose a plan.

    ``parameters`` is the total parameter count of the full model.
    Byte counts are per parameter: BF16 weights/grads and FP32 AdamW states
    are 2 + 2 + 8 = 12 bytes/param; FP32 training is 4 + 4 + 8 = 16.
    """

    parameters: int
    weight_bytes: int = 2
    grad_bytes: int = 2
    optimizer_bytes: int = 8
    activation_bytes_per_gpu: int = 0
    memory_utilization: float = 0.85
    tp_plan_available: bool = False
    requested_tp_size: int | None = None
    prefer_sharding: bool = False

    @property
    def state_bytes(self) -> int:
        return self.parameters * (
            self.weight_bytes + self.grad_bytes + self.optimizer_bytes
        )


@dataclass(frozen=True)
class Topology:
    """World layout: ranks connected by NVLink form a domain."""

    world_size: int
    gpu_memory_bytes: int
    domains: tuple[tuple[int, ...], ...]

    @property
    def has_nvlink(self) -> bool:
        return any(len(domain) > 1 for domain in self.domains)

    @property
    def max_domain(self) -> int:
        return max(len(domain) for domain in self.domains)

    @property
    def single_nvlink_domain(self) -> bool:
        return self.world_size > 1 and len(self.domains) == 1

    def domain_of(self, rank: int) -> int:
        for index, domain in enumerate(self.domains):
            if rank in domain:
                return index
        raise ValueError(f"rank {rank} is not in the topology")


@dataclass(frozen=True)
class ParallelPlan:
    mode: Mode
    mesh_shape: tuple[int, ...] = ()
    mesh_dim_names: tuple[str, ...] = ()
    mesh_ranks: tuple[int, ...] = ()
    shard_size: int = 1
    replicate_size: int = 1
    tp_size: int = 1
    nvlink_shard_fraction: float = 0.0
    reason: str = ""

    @property
    def memory_factor(self) -> int:
        """How many times the full parameter state is divided per GPU."""
        if self.mode in {"single", "ddp"}:
            return 1
        return self.shard_size * self.tp_size


def topology_from_components(
    world_size: int,
    gpu_memory_bytes: int,
    components: list[tuple[int, ...]] | None = None,
) -> Topology:
    """Build a topology from NVLink connected components (ranks).

    ``None`` means no NVLink links: every GPU is its own component.
    """
    if components is None:
        components = [(rank,) for rank in range(world_size)]
    seen: set[int] = set()
    domains: list[tuple[int, ...]] = []
    for component in components:
        ranks = tuple(sorted(component))
        if not ranks or seen.intersection(ranks):
            raise ValueError(f"invalid NVLink component: {component}")
        if any(rank < 0 or rank >= world_size for rank in ranks):
            raise ValueError(f"rank outside 0..{world_size - 1}: {component}")
        seen.update(ranks)
        domains.append(ranks)
    if len(seen) != world_size:
        missing = sorted(set(range(world_size)) - seen)
        domains.extend((rank,) for rank in missing)
    return Topology(
        world_size=world_size,
        gpu_memory_bytes=gpu_memory_bytes,
        domains=tuple(sorted(domains, key=lambda d: (-len(d), d[0]))),
    )


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _chunk_domains(
    domains: tuple[tuple[int, ...], ...], size: int
) -> tuple[list[tuple[int, ...]], list[int], list[bool]]:
    """Split domains into full chunks of ``size``, returning leftovers.

    Returns (chunks, chunk_is_pure_nvlink, leftovers). Leftovers must be
    packed across domains by the caller.
    """
    chunks: list[tuple[int, ...]] = []
    pure: list[bool] = []
    leftovers: list[int] = []
    for domain in domains:
        limit = len(domain) // size * size
        for start in range(0, limit, size):
            chunks.append(tuple(domain[start : start + size]))
            pure.append(True)
        leftovers.extend(domain[limit:])
    return chunks, pure, leftovers


def _pack_groups(
    domains: tuple[tuple[int, ...], ...], size: int
) -> tuple[list[tuple[int, ...]], float]:
    """Partition ranks into groups of ``size``, keeping NVLink domains together."""
    chunks, pure, leftovers = _chunk_domains(domains, size)
    if len(leftovers) % size != 0:
        raise ValueError(f"cannot partition {len(leftovers)} leftovers into {size}")
    for start in range(0, len(leftovers), size):
        chunks.append(tuple(leftovers[start : start + size]))
        pure.append(False)
    fast_ranks = sum(len(chunk) for chunk, ok in zip(chunks, pure) if ok)
    return chunks, fast_ranks / sum(len(chunk) for chunk in chunks)


def _build_tp_groups(
    domains: tuple[tuple[int, ...], ...], tp: int
) -> tuple[list[tuple[int, ...]], list[int | None]]:
    """Build TP groups of size ``tp``, preferring a single NVLink domain."""
    groups: list[tuple[int, ...]] = []
    owners: list[int | None] = []
    leftovers: list[tuple[int, int]] = []  # (rank, domain_id)
    for domain_id, domain in enumerate(domains):
        limit = len(domain) // tp * tp
        for start in range(0, limit, tp):
            groups.append(tuple(domain[start : start + tp]))
            owners.append(domain_id)
        leftovers.extend((rank, domain_id) for rank in domain[limit:])
    for start in range(0, len(leftovers), tp):
        part = leftovers[start : start + tp]
        if len(part) != tp:
            raise ValueError("leftover ranks do not fill a TP group")
        groups.append(tuple(rank for rank, _ in part))
        owners.append(None)
    return groups, owners


def _build_3d_mesh(
    domains: tuple[tuple[int, ...], ...], tp: int, shard: int
) -> tuple[tuple[int, ...], tuple[int, ...], float, float]:
    """Build a (replicate, shard, tp) rank map; returns flat ranks and fractions."""
    tp_groups, tp_owners = _build_tp_groups(domains, tp)
    if len(tp_groups) % shard != 0:
        raise ValueError(f"{len(tp_groups)} TP groups cannot form shard groups of {shard}")
    # Group TP groups by NVLink domain, then pack S TP groups per replica row.
    ordered = sorted(
        range(len(tp_groups)),
        key=lambda i: (-1 if tp_owners[i] is None else tp_owners[i], i),
    )
    rows: list[tuple[int, ...]] = []
    rows_pure = True
    for r_start in range(0, len(ordered), shard):
        row_tp_indices = ordered[r_start : r_start + shard]
        row_domains = {tp_owners[i] for i in row_tp_indices}
        if None in row_domains or len(row_domains) > 1:
            rows_pure = False
        ranks: list[int] = []
        for i in row_tp_indices:
            ranks.extend(tp_groups[i])
        rows.append(tuple(ranks))
    flat = tuple(rank for row in rows for rank in row)
    fast_tp_ranks = sum(
        len(group) for group, owner in zip(tp_groups, tp_owners) if owner is not None
    )
    fast_tp_fraction = fast_tp_ranks / len(flat)
    fast_shard_fraction = 1.0 if rows_pure else 0.0
    return flat, tuple(len(row) for row in rows), fast_tp_fraction, fast_shard_fraction


def _reason_prefix(topo: Topology) -> str:
    domains = ", ".join(str(len(d)) for d in topo.domains)
    return f"world={topo.world_size}, domains=[{domains}]"


def choose_plan(topo: Topology, workload: Workload) -> ParallelPlan:
    """Choose the simplest strategy that fits memory and the interconnect."""
    n = topo.world_size
    if n < 1:
        raise ValueError("world_size must be >= 1")
    if topo.gpu_memory_bytes <= 0:
        raise ValueError("gpu_memory_bytes must be > 0")
    budget = int(topo.gpu_memory_bytes * workload.memory_utilization) - workload.activation_bytes_per_gpu
    if budget <= 0:
        raise ValueError("no memory left for parameters after activation reserve")
    state = workload.state_bytes
    prefix = _reason_prefix(topo)

    if n == 1:
        return ParallelPlan(
            mode="single",
            mesh_shape=(1,),
            mesh_dim_names=("dp_shard",),
            mesh_ranks=(0,),
            reason=f"{prefix}: one GPU, use FLINT directly",
        )

    if state <= budget and not workload.prefer_sharding:
        return ParallelPlan(
            mode="ddp",
            mesh_shape=(n,),
            mesh_dim_names=("dp",),
            mesh_ranks=tuple(range(n)),
            replicate_size=n,
            nvlink_shard_fraction=1.0 if topo.single_nvlink_domain else 0.0,
            reason=(
                f"{prefix}: full model state {state / 2**30:.1f} GiB fits "
                f"{budget / 2**30:.1f} GiB per GPU; DDP"
            ),
        )

    needed = max(2, math.ceil(state / budget))

    def fsdp_plan(reason: str) -> ParallelPlan:
        if state / n > budget:
            return ParallelPlan(
                mode="pipeline",
                reason=(
                    f"{prefix}: state {state / 2**30:.1f} GiB needs shard factor "
                    f"{needed} > {n}; use pipeline parallelism, offload or more GPUs"
                ),
            )
        return ParallelPlan(
            mode="fsdp",
            mesh_shape=(n,),
            mesh_dim_names=("dp_shard",),
            mesh_ranks=tuple(range(n)),
            shard_size=n,
            replicate_size=1,
            nvlink_shard_fraction=1.0 if topo.single_nvlink_domain else 0.0,
            reason=reason,
        )

    if topo.single_nvlink_domain:
        requested_tp = workload.requested_tp_size
        if requested_tp and workload.tp_plan_available and n % requested_tp == 0:
            tp = requested_tp
            shard = n // tp
            if state / n <= budget:
                return ParallelPlan(
                    mode="tp_fsdp",
                    mesh_shape=(shard, tp),
                    mesh_dim_names=("dp_shard", "tp"),
                    mesh_ranks=tuple(range(n)),
                    shard_size=shard,
                    replicate_size=1,
                    tp_size=tp,
                    nvlink_shard_fraction=1.0,
                    reason=(
                        f"{prefix}: one NVLink domain; TP={tp} + FSDP shard={shard} "
                        f"requested, state/shard={state / n / 2**30:.1f} GiB"
                    ),
                )
        return fsdp_plan(
            f"{prefix}: single NVLink domain, state/shard={state / n / 2**30:.1f} GiB; "
            "FSDP2 over all ranks"
        )

    if not topo.has_nvlink:
        return fsdp_plan(
            f"{prefix}: no NVLink, state/shard={state / n / 2**30:.1f} GiB; "
            "FSDP2 is topology-agnostic (budget the slow interconnect)"
        )

    # Mixed topology: some NVLink domains, plus PCIe/network links between them.
    max_domain = topo.max_domain
    candidates = [s for s in _divisors(n) if s <= max_domain and s >= needed]
    if candidates:
        shard = max(candidates)
        groups, fast_fraction = _pack_groups(topo.domains, shard)
        replicate = n // shard
        return ParallelPlan(
            mode="hsdp",
            mesh_shape=(replicate, shard),
            mesh_dim_names=("dp_replicate", "dp_shard"),
            mesh_ranks=tuple(rank for group in groups for rank in group),
            shard_size=shard,
            replicate_size=replicate,
            nvlink_shard_fraction=fast_fraction,
            reason=(
                f"{prefix}: shard={shard} inside {topo.max_domain}-GPU NVLink domains, "
                f"replicate={replicate} across domains; "
                f"{fast_fraction:.0%} shard groups fully NVLink"
            ),
        )

    if workload.tp_plan_available:
        requested_tp = workload.requested_tp_size
        if requested_tp and n % requested_tp == 0 and requested_tp <= max_domain:
            tp = requested_tp
        else:
            tp = max(d for d in _divisors(n) if d <= max_domain and d >= 2)
        for shard in sorted(d for d in _divisors(n // tp) if d >= math.ceil(needed / tp)):
            try:
                flat, row_sizes, tp_fast, shard_fast = _build_3d_mesh(
                    topo.domains, tp, shard
                )
            except ValueError:
                continue
            replicate = n // (tp * shard)
            shape = (replicate, shard, tp)
            if replicate == 1:
                names = ("dp_shard", "tp")
                shape = (shard, tp)
            else:
                names = ("dp_replicate", "dp_shard", "tp")
            if len(flat) != n or len(row_sizes) != replicate:
                continue
            return ParallelPlan(
                mode="tp_fsdp",
                mesh_shape=shape,
                mesh_dim_names=names,
                mesh_ranks=flat,
                shard_size=shard,
                replicate_size=replicate,
                tp_size=tp,
                nvlink_shard_fraction=min(tp_fast, shard_fast),
                reason=(
                    f"{prefix}: state needs factor {needed}; TP={tp} inside NVLink "
                    f"domains, FSDP shard={shard}, replicate={replicate}; "
                    f"TP fast={tp_fast:.0%}, shard fast={shard_fast:.0%}"
                ),
            )

    # No TP plan or it did not fit: shard across all ranks with HSDP/FSDP.
    divisor = next((d for d in _divisors(n) if d >= needed), None)
    if divisor is None:
        return ParallelPlan(
            mode="pipeline",
            reason=(
                f"{prefix}: state {state / 2**30:.1f} GiB needs factor {needed} "
                f"> {n}; use pipeline parallelism, offload or more GPUs"
            ),
        )
    if divisor == n:
        return fsdp_plan(
            f"{prefix}: mixed topology but shard={divisor} exceeds every NVLink "
            f"domain ({max_domain}); FSDP2 across all ranks"
        )
    groups, fast_fraction = _pack_groups(topo.domains, divisor)
    replicate = n // divisor
    return ParallelPlan(
        mode="hsdp",
        mesh_shape=(replicate, divisor),
        mesh_dim_names=("dp_replicate", "dp_shard"),
        mesh_ranks=tuple(rank for group in groups for rank in group),
        shard_size=divisor,
        replicate_size=replicate,
        nvlink_shard_fraction=fast_fraction,
        reason=(
            f"{prefix}: shard={divisor}, replicate={replicate}; "
            f"{fast_fraction:.0%} shard groups fully NVLink (some shard traffic crosses PCIe)"
        ),
    )


def parse_topo_matrix(text: str) -> dict[tuple[int, int], str]:
    """Parse the GPU-to-GPU part of ``nvidia-smi topo -m`` output.

    Returns a symmetric mapping ``(row_gpu, col_gpu) -> cell`` where GPU ids
    are the physical indices printed by nvidia-smi (``GPU0`` -> 0).
    """
    lines = [line.rstrip() for line in text.splitlines()]
    header_idx: int | None = None
    gpu_cols: list[tuple[int, int]] = []
    for idx, line in enumerate(lines):
        cells = line.split()
        matches = [
            (pos, int(m.group(1)))
            for pos, cell in enumerate(cells)
            if (m := re.fullmatch(r"GPU(\d+)", cell))
        ]
        if len(matches) >= 1 and any(
            re.search(r"\bNV\d+\b", other) for other in lines[idx + 1 : idx + 4]
        ):
            header_idx = idx
            gpu_cols = matches
            break
    if header_idx is None:
        raise ValueError("no nvidia-smi topo -m GPU matrix found")
    row_gpus: list[tuple[int, int]] = []  # (row_label_gpu, token_pos)
    matrix: dict[tuple[int, int], str] = {}
    for line in lines[header_idx + 1 :]:
        cells = line.split()
        if not cells or not re.fullmatch(r"GPU\d+", cells[0]):
            if matrix:
                break
            continue
        row_gpu = int(cells[0][3:])
        for header_pos, col_gpu in gpu_cols:
            token_pos = header_pos + 1
            if token_pos >= len(cells):
                continue
            matrix[(row_gpu, col_gpu)] = cells[token_pos]
    if not matrix:
        raise ValueError("GPU rows missing from nvidia-smi topo -m output")
    return matrix


def nvlink_components_from_matrix(matrix: dict[tuple[int, int], str]) -> list[tuple[int, ...]]:
    """Return connected components of GPUs joined by at least one NVLink."""
    gpus = sorted({gpu for pair in matrix for gpu in pair})
    adjacency: dict[int, set[int]] = {gpu: set() for gpu in gpus}
    for (a, b), cell in matrix.items():
        if a != b and re.fullmatch(r"NV\d+", cell) and int(cell[2:]) > 0:
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
    seen: set[int] = set()
    components: list[tuple[int, ...]] = []
    for gpu in gpus:
        if gpu in seen:
            continue
        stack = [gpu]
        component: list[int] = []
        seen.add(gpu)
        while stack:
            node = stack.pop()
            component.append(node)
            for peer in adjacency.get(node, ()):
                if peer not in seen:
                    seen.add(peer)
                    stack.append(peer)
        components.append(tuple(sorted(component)))
    return sorted(components, key=lambda c: (-len(c), c[0]))


def _query_gpu_uuids() -> dict[int, str]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    )
    mapping: dict[int, str] = {}
    for line in output.strip().splitlines():
        index, uuid = (part.strip() for part in line.split(",", 1))
        mapping[int(index)] = uuid.lower()
    return mapping


def _override_components() -> list[tuple[int, ...]] | None:
    raw = os.environ.get("FLINT_NVLINK_DOMAINS")
    if not raw:
        return None
    return [
        tuple(int(rank) for rank in part.split(",") if rank.strip())
        for part in raw.split(";")
        if part.strip()
    ]


def probe_topology() -> Topology:
    """Detect NVLink domains across ranks; requires an initialized process group."""
    if not dist.is_initialized():
        raise RuntimeError("probe_topology requires torch.distributed initialized")
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    override = _override_components()
    if override is not None:
        memory = int(os.environ.get("FLINT_GPU_MEMORY_BYTES", "0"))
        return topology_from_components(world_size, memory, override)

    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        memory = int(props.total_memory)
        own_uuid = str(props.uuid).lower()
        local_info = {"host": socket.gethostname(), "uuid": own_uuid, "peers": []}
        try:
            uuids = _query_gpu_uuids()
            uuid_to_index = {uuid: idx for idx, uuid in uuids.items()}
            matrix = parse_topo_matrix(
                subprocess.check_output(
                    ["nvidia-smi", "topo", "-m"], text=True, timeout=10
                )
            )
            if own_uuid in uuid_to_index:
                own_index = uuid_to_index[own_uuid]
                neighbors = []
                for (row, col), cell in matrix.items():
                    if row == own_index and re.fullmatch(r"NV\d+", cell) and int(cell[2:]) > 0:
                        neighbors.append(col)
                peers = []
                for col in neighbors:
                    peer_uuid = next(
                        (u for u, idx in uuid_to_index.items() if idx == col), None
                    )
                    if peer_uuid is not None:
                        peers.append(peer_uuid)
                local_info["peers"] = peers
        except Exception:
            pass
    else:
        memory = int(os.environ.get("FLINT_GPU_MEMORY_BYTES", "1"))
        local_info = {"host": socket.gethostname(), "uuid": f"cpu-{rank}", "peers": []}

    gathered: list[dict[str, object] | None] = [None] * world_size
    dist.all_gather_object(gathered, local_info)
    memory_tensor = torch.tensor([memory], dtype=torch.int64)
    if dist.get_backend() == "nccl":
        memory_tensor = memory_tensor.to(torch.cuda.current_device())
    dist.all_reduce(memory_tensor, op=dist.ReduceOp.MIN)
    min_memory = int(memory_tensor.item())

    adjacency: dict[int, set[int]] = {i: set() for i in range(world_size)}
    for i, info in enumerate(gathered):
        assert info is not None
        for j, other in enumerate(gathered):
            if i == j or info["host"] != other["host"]:
                continue
            if other["uuid"] in info["peers"]:
                adjacency[i].add(j)
                adjacency[j].add(i)
    seen: set[int] = set()
    components: list[tuple[int, ...]] = []
    for start in range(world_size):
        if start in seen:
            continue
        stack = [start]
        component: list[int] = []
        seen.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for peer in adjacency[node]:
                if peer not in seen:
                    seen.add(peer)
                    stack.append(peer)
        components.append(tuple(sorted(component)))
    return topology_from_components(world_size, min_memory, components)


if __name__ == "__main__":
    sample = """
        GPU0    GPU1    GPU2    GPU3    NIC0    CPU Affinity    NUMA Affinity   GPU NUMA ID
GPU0     X      NV12    PIX     PIX     PIX     0-31            0               N/A
GPU1     NV12    X      PIX     PIX     PIX     0-31            0               N/A
GPU2     PIX     PIX     X      NV2     PIX     0-31            0               N/A
GPU3     PIX     PIX     NV2    X       PIX     0-31            0               N/A

Legend:
  X    = Self
  NV#  = Connection traversing a bonded set of # NVLinks
"""
    matrix = parse_topo_matrix(sample)
    print(nvlink_components_from_matrix(matrix))
