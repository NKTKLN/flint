# Scaling FLINT to N GPUs With and Without NVLink

**Research note and reference implementation patterns**

Repository: `/home/nktkln/Desktop/flint` (FLINT 0.1.0, Python >= 3.13, PyTorch >= 2.13)

Verified locally with Python 3.14.8 and `torch 2.15.0+cu132`. The machine used for verification has **no GPU** (`torch.cuda.is_available() == False`), so all executable checks below were run with `torchrun` + the `gloo` backend on 2–4 CPU ranks. CUDA/NCCL paths were checked against the installed PyTorch 2.15.0 signatures/source and the official documentation cited inline; they were not benchmarked on NVLink hardware in this environment.

---

## 1. Executive summary

FLINT is currently a **single-device trainer**. Its core loop, loss trackers, metrics, schedules and checkpointing assume one process, one model replica and one local file. Scaling FLINT to N GPUs is therefore not just “call DDP”: several FLINT components need a distributed-aware adapter or small API extension.

The adaptive recommendation is:

| Topology | Model fits on one GPU? | First choice | Why |
| --- | --- | --- | --- |
| 1 GPU | yes | FLINT as-is | No change |
| N GPUs, one NVLink domain / NVSwitch | yes (full state) | **DDP** | Full replicas, fast all-reduce over NVLink; simplest |
| N GPUs, one NVLink domain / NVSwitch | no, but fully sharded state fits | **FSDP2** (`fully_shard` over all N) | All-gather / reduce-scatter stay on fast NVLink; shards weights, grads, optimizer states |
| Several NVLink domains (e.g. 2 × 4 GPUs) connected by PCIe / network | state fits within **one domain’s** total memory | **HSDP** `(replicate, shard)` | Shard inside the NVLink domain; replicate across slower links, so slow links only carry the all-reduce of already-sharded gradients |
| Mixed NVLink domains, some GPUs without NVLink | state fits in a subset of fast domains | **DDP** if full model fits, else **HSDP** with best-effort NVLink grouping | Partition ranks into shard groups that maximize NVLink edges; warn when shard groups cross PCIe |
| Model state exceeds one NVLink domain’s aggregate memory, N GPU total still enough | no | **FSDP2 over all N**, or **TP inside NVLink domain + FSDP across DP** | HSDP replicates the model per domain and therefore cannot exceed one domain’s memory; TP reduces per-rank FSDP traffic when a plan exists |
| Very large model / slow interconnect / model partitionable into layers | no, even full sharding fails | **Pipeline parallelism** (optionally with DDP/FSDP/TP per stage) | Point-to-point activations between stages; can place stage cuts on slow links; lower bandwidth than TP/all-gather |

Three findings matter most:

1. **NVLink is a domain, not a boolean.** Detect connected components (and ideally link counts / path types). Place TP, FSDP sharding and NVLS collectives inside NVLink domains; place replication, pipeline cuts, or at least reduced-volume collectives across slower links.
2. **Correctness must be fixed alongside speed.** FLINT currently accumulates loss/metrics locally and normalizes per-token gradients by *local* token counts. With DDP/FSDP2 default gradient **averaging**, exact global per-token gradients require a global token count and a scaling factor (Section 5.2, mathematically derived and verified to `1.5e-8` max weight difference vs. a single-process reference).
3. **Some FLINT code paths need small extensions**, especially: communication-free gradient accumulation for DDP/FSDP2, distributed loss/metric reduction, sampler `set_epoch`, synchronized token schedules, and rank-zero or Distributed Checkpoint (DCP) saving.

---

## 2. What FLINT does today and what blocks multi-GPU

All references are to files in this repository.

| FLINT area | Current behavior | Distributed impact |
| --- | --- | --- |
| `Trainer.__init__` (`src/flint/engine/trainer/trainer.py:63-80`) | Picks `cuda` when available, otherwise `cpu`; calls `model.to(self.device)`; moves batches to one device | Needs per-rank device (`cuda:{local_rank}`); FSDP2 parameters become `DTensor`s, optimizer must be built **after** sharding; verify `.to()` is a no-op on already-sharded model or add a “model already prepared” flag |
| `Trainer._run_pass` (`trainer.py:360-457`) | Local forward/loss/backward; calls `optimization.backward(loss, weight)` then `step_if_ready()`, then `flush()` after the loop | No context around forward+backward for `DDP.no_sync()` or FSDP2 `set_requires_gradient_sync(False)`; no collective reduction of loss/metrics |
| `OptimizationEngine` (`optimization.py:246-530`) | AMP, gradient accumulation, gradient clipping, scheduler; divides accumulated gradients by local `_window_weight` (`optimization.py:437-462`) | Optimizer works with FSDP2 `DTensor` params once created after `fully_shard`; gradient averaging is done by DDP/FSDP2, so per-token loss scaling must account for it; accumulation sync needs a hook |
| `MeanLossTracker` / `PerTokenLossTracker` (`loss_tracker.py:64-168`) | Accumulates floats and token counts on one process | Must all-reduce sums and denominators (weighted average), not average per-rank averages when sample/token counts differ |
| `TokenAccuracy`, `RougeScore`, etc. (`online_metrics.py`) | Local counters or local scorer state | Summable metrics need all-reduce of numerator and denominator; ROUGE-like non-additive metrics need gathered predictions or rank-0 evaluation |
| `TrainerStateStore.save/load` (`state_store.py:39-117`) | `torch.save` / `torch.load` of full `model.state_dict()` and optimizer state | Every rank would write the same file (race/corruption); FSDP2 `state_dict()` contains sharded `DTensor`s, so use DCP for sharded checkpoints or rank-0 save for DDP |
| `EveryNIntervals.after_interval` (`checkpointer.py:70-91`) | Writes `epoch_XXXX.pt` on whoever calls `fit` | Wrap so only rank 0 writes (plus barrier), or use DCP from all ranks |
| `EpochSchedule` (`schedule.py:86-136`) | Yields the same loader every epoch; never calls `set_epoch` | PyTorch requires `DistributedSampler.set_epoch(epoch)` before each epoch or shuffling order never changes |
| `StepSchedule` (`schedule.py:139-239`) | Stops when local `optimization.steps` reaches the target | Safe when every rank takes the same number of micro-batches/steps (e.g. `DistributedSampler` pads to equal lengths) |
| `TokenSchedule` (`schedule.py:242-354`) | Counts tokens in local batches (`_tokens`, line 340) | Ranks with different padding counts stop windows at different batches → collective mismatch/hang; replace with global token accounting |
| `BucketBatchSampler` (`src/flint/data/bucket_batch_sampler.py`) | Samples indices over whole dataset; has `set_epoch` | Must be sharded across ranks (or converted to distributed batch sampler) and have `set_epoch` called each interval |
| `Trainer.predict` / `evaluate` (`trainer.py:290-342`) | Returns local predictions concatenated on CPU; local metrics | Need all-gather of predictions or rank-0 evaluation; FSDP2 forward performs all-gathers, so **all ranks must perform the same number of forward calls**, including during evaluation and `predict` |
| `EarlyStopping` (`early_stopping.py:38-65`) | Copies `model.state_dict()` to CPU when best interval; restores on `fit` exit | With synced val loss all ranks decide identically; tested on FSDP2 CPU/gloo: copying and restoring sharded `DTensor` state worked, but duplicates model memory on every rank |
| `Trainer.fit` callbacks / checkpointer | Called on every rank | Use rank-0 checks for files; collectives must still be called by every rank in the same order |

---

## 3. Hardware and interconnect model

### 3.1 NVLink generations and NVSwitch

NVIDIA’s NVLink page reports the following per-GPU NVLink bandwidths (bidirectional aggregate) and maximum links per GPU:

| NVLink generation | Bandwidth per GPU | Max links per GPU | Platforms |
| --- | --- | --- | --- |
| 4th | 900 GB/s | 18 | NVIDIA Hopper (H100/H200) |
| 5th | 1,800 GB/s | 18 | NVIDIA Blackwell |
| 6th | 3,000 GB/s | 36 | NVIDIA Vera Rubin |

Source: [NVIDIA NVLink & NVLink Switch](https://www.nvidia.com/en-us/data-center/nvlink/). The same page states that NVLink Switch chips provide all-to-all GPU communication at full NVLink speed across a rack, that each NVLink Switch has SHARP engines for in-network reductions and multicast acceleration, and that Vera Rubin NVL72 connects 72 GPUs all-to-all.

Practical implications:

- A **single GPU with NVLink links to peers** is not the same as **all GPUs in a fully connected NVLink domain**. NVSwitch makes an all-to-all non-blocking domain; NVLink bridges between pairs create smaller islands (e.g. pairs), and remaining GPUs talk over PCIe/NUMA/network.
- Assume **locality matters**: TP and frequent all-gathers/reduce-scatters belong inside an NVLink domain; replication and pipeline transfers tolerate slower links better.
- Multi-node NVLink domains exist (e.g. NVL72 with Multi-Node NVLink / MNNVL), but require fabric configuration (IMEX) and NCCL support; otherwise treat each node as a separate NVLink domain connected by Ethernet/InfiniBand. See [NCCL Environment Variables: `NCCL_MNNVL_ENABLE`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).

### 3.2 Detecting topology

`nvidia-smi topo -m` prints the GPU/NIC connection matrix and affinity columns. The official legend ([NVIDIA-SMI documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html)) is:

- `X` = self
- `SYS` = PCIe plus SMP interconnect between NUMA nodes (e.g. QPI/UPI)
- `NODE` = PCIe plus interconnect between PCIe Host Bridges within a NUMA node
- `PHB` = PCIe through a PCIe Host Bridge (typically the CPU)
- `PXB` = multiple PCIe switches without traversing the PCIe Host Bridge
- `PIX` = a single PCIe switch
- `NV#` = connection traversing a bonded set of `#` NVLinks

Useful flags from the same documentation: `nvidia-smi topo -mp` shows PCI-only connections excluding NVLink; `nvidia-smi topo -p2p <r|w|n>` shows P2P read/write/native capability; `nvidia-smi topo -p -i <gpu1>,<gpu2>` shows the most direct PCIe path. Note that `nvidia-smi` enumeration is NVML/PCI order, which can differ from CUDA ordinals when `CUDA_VISIBLE_DEVICES` is set; map GPUs by UUID (`nvidia-smi --query-gpu=index,uuid --format=csv,noheader`) in production probes.

`torch.cuda.can_device_access_peer(i, j)` checks CUDA peer access, but it is only a hint: P2P over PCIe can also return true, so it does not distinguish NVLink from PCIe by itself.

### 3.3 NCCL transport controls relevant to NVLink and non-NVLink

From the [NCCL 2.32.3 Environment Variables reference](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html):

| Variable | Official meaning | When to use |
| --- | --- | --- |
| `NCCL_P2P_LEVEL` | Maximum topological distance for P2P transport: `LOC` never P2P; `NVL` only NVLink; `PIX` same PCI switch; `PXB` across PCI switches; `PHB` same NUMA node via CPU; `SYS` across NUMA/SMP. If unset, NCCL selects a value from architecture/environment. | `NVL` to forbid slow PCIe P2P while keeping NVLink P2P; `PHB`/`SYS` when P2P across PCIe is legal but slower than SHM/network in your measurements |
| `NCCL_P2P_DISABLE=1` | Disables P2P transport (CUDA direct access between GPUs using NVLink or PCI). | Broken ACS/P2P across PCIe switches, or when SHM/network path is faster; **never** set on an NVLink domain where you want NVLink P2P |
| `NCCL_SHM_DISABLE=1` | Disables shared-memory transport; NCCL uses network when P2P cannot happen. | Multi-node/multi-NUMA tuning; benchmark before keeping |
| `NCCL_NVLS_ENABLE` | Enables NVLink SHARP (NVLS), available on third-generation NVSwitch systems (NVLink4) with Hopper and later GPUs. Default `2`: do not fail if unsupported, fail if resources cannot be allocated. `0` disables NVLS resources; `1` enables. | Leave default `2` on Hopper+ NVSwitch; `0` as a diagnostic/workaround if NVLS allocation fails. NCCL 2.27/2.28 briefly tried to fall back silently; 2.29+ reverted to failing if allocation fails (documented pitfall) |
| `NCCL_ALGO` | Comma-separated allow/exclude list; `NVLS` (2.17+) and `NVLSTree` (2.18+) enable NVLink SHARP offload. | Diagnostic/tuning only; NCCL docs discourage persistent overrides |
| `NCCL_PROTO` | Allowed protocols `LL`, `LL128`, `Simple`. Docs explicitly discourage setting except to disable a suspected-buggy protocol; enabling LL128 where unsupported can corrupt data. | Avoid as a routine knob |
| `NCCL_TOPO_DUMP_FILE` | Path to dump detected XML topology. For multi-node NVLink systems reduce to single-host before using as input. | Save topology for debugging `NCCL_TOPO_FILE` / verifying domain detection |
| `NCCL_TOPO_FILE` | Load topology XML before detection (single-host file). | Override/fix topology detection if needed |
| `NCCL_DEBUG`, `NCCL_DEBUG_SUBSYS` | Debug logging; subsystems include `INIT`, `GRAPH`, `P2P`, `SHM`, `NET`, `TUNING`, `NVLS`, etc. | `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET` during bring-up; docs warn not to keep debugging parameters in production scripts |
| `NCCL_MNNVL_ENABLE` | Multi-Node NVLink: `0` disable, `1` enable (fail if unsupported), `2` auto. Requires CUMEM (`NCCL_CUMEM_ENABLE`) and configured IMEX domain. | Only on NVL72-style multi-node NVLink fabrics |
| `NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`, `NCCL_CROSS_NIC`, `NCCL_NET_GDR_LEVEL` | Select RDMA HCAs, socket interface, rail behavior, GPUDirect RDMA level | Multi-node InfiniBand/RoCE tuning |
| `NCCL_BUFFSIZE` | Per-pair communication buffer, default 4 MiB. | Memory-constrained tuning only |

NCCL’s own documentation states that some variables are for system configuration and should be kept in scripts, while debugging/tuning variables should not be used in production or only as temporary workarounds. Treat all performance overrides as experiment-driven and remove them once resolved.

---

## 4. Parallelism strategies and where they fit

### 4.1 Memory model

Let `P` be total parameter count. Full training state per GPU is approximately:

```text
state_per_gpu = P × (weight_bytes + grad_bytes + optimizer_state_bytes) / shard_factor
total_memory_per_gpu ≈ state_per_gpu + activation_bytes + communication/workspace overhead
```

Examples with BF16 parameters/gradients (2 + 2 bytes) and FP32 AdamW states (`m`, `v` = 8 bytes), i.e. ~12 bytes/param, before activations:

- 7B model: ~84 GB of parameter/grad/optimizer state. With 80 GB GPUs and a conservative 85% budget (~68 GB), it does **not** fit one GPU, so DDP OOMs; FSDP2 over 8 GPUs gives ~10.5 GB/GPU plus activation and all-gather peak.
- 20B model: ~240 GB. Needs shard factor ≥ 4 on 80 GB GPUs (~68 GB budget).
- 70B model: ~840 GB. On 8 × 80 GB total is 640 GB raw, so even full sharding cannot fit; pipeline parallelism, CPU/NVMe offload, or more GPUs is required.

These are planning estimates, not measured memory: measure peak memory with `torch.cuda.max_memory_allocated()` and tune `memory_utilization` per model.

### 4.2 Strategy comparison

| Strategy | What is sharded | Communication pattern | Best interconnect | When to choose | FLINT integration cost |
| --- | --- | --- | --- | --- | --- |
| DDP | Nothing: full model + optimizer replica per GPU | All-reduce of every gradient bucket during backward (default bucket size ~25 MB per DDP design note; configurable with `bucket_cap_mb`) | NVLink / NVSwitch; PCIe or network only for small models or few GPUs | Model + optimizer + activations fit per GPU | Low: wrap model in DDP, distributed sampler, rank-0 save, reduce metrics |
| FSDP2 (`fully_shard`) | Parameters, gradients, optimizer states (dim-0 sharded DTensor), optionally CPU offload | All-gather before modules, reduce-scatter of gradients after backward; grouped by module boundaries | NVLink / NVSwitch strongly preferred; works across slower links with higher cost | Full state doesn’t fit, or want memory headroom for larger batches | Medium: bottom-up sharding, optimizer after sharding, DCP checkpoint, accumulation sync hook |
| HSDP | Sharded across `dp_shard` group (inside NVLink domain), replicated across `dp_replicate` groups | Reduce-scatter inside shard group + all-reduce of sharded gradients across replicate groups | NVLink inside domain, network/PCIe between domains | Multiple NVLink domains; state fits within one domain’s aggregate memory | Medium: 2D `DeviceMesh` + `fully_shard(mesh=2d_mesh)` |
| TP (+ SP) | Individual layer weights (column/row parallel), optionally sequence activations | Sharded matmuls with all-reduce / all-gather / reduce-scatter inside TP group; communication is latency-sensitive (blocks compute) | NVLink / NVSwitch, intra-node | Model or activation doesn’t fit even with data sharding, or need to keep tensor shapes efficient while scaling; model must have a TP plan | High: model-specific `parallelize_module` plan; combine with FSDP/HSDP |
| Pipeline parallel (PP) | Weights split by stages (layers), activations in flight per microbatch | Point-to-point stage transfers; 1F1B/GPipe schedules; bubbles | Works across slower links; cuts on slow links | Very large models, many stages, or slow interconnect where all-gather is prohibitive | High: custom schedule loop; FLINT `Trainer` forward/loss assumes full model on one rank |

### 4.3 What PyTorch actually guarantees (API details)

- **DDP**: constructor broadcasts `state_dict()` from rank 0; gradients are bucketed roughly in reverse parameter order and all-reduced asynchronously during backward; `find_unused_parameters=False` is recommended unless needed; `no_sync()` disables gradient synchronization, but **the forward pass must also be inside `no_sync()`** or gradients still sync; `join()` handles uneven inputs. Source: [PyTorch DDP design notes](https://docs.pytorch.org/docs/2.16/notes/ddp.html) and `torch.nn.parallel.DistributedDataParallel.no_sync` docstring in installed 2.15.0.
- **FSDP2**: `fully_shard(module, *, mesh=None, ...)` in torch 2.15.0 (verified signature in installed package). It converts parameters to DTensors in place, all-gathers before forward, reduce-scatters gradients after backward, and must be applied **bottom-up** (submodules first, root last). `mesh` 1D → FSDP with `(Shard(0),)`; 2D → HSDP with `(Replicate(), Shard(0))` across dims `(0=replicate, 1=shard)`. There is no `bucket_cap_mb`; module boundaries define communication groups. Optimizer must be initialized with DTensor parameters *after* `fully_shard`. Source: [FSDP2 API docs](https://docs.pytorch.org/docs/2.16/distributed/fsdp.fully_shard.html) and local `torch/distributed/fsdp/_fully_shard/_fully_shard.py:81-200`. Note: the DeviceMesh recipe currently shows a stale `FSDP(ToyModel(), device_mesh=mesh_2d)` snippet; the actual parameter is `mesh=`.
- **FSDP2 gradient reduction default**: local source `_fsdp_collectives.py:945-1060` uses `ReduceOp.AVG` for both reduce-scatter and all-reduce when `reduce_dtype` is fp32/bf16 and no explicit divide factor is set, with `data_parallel_size = reduce_scatter_group.size() * all_reduce_group.size()`. So DDP, FSDP2 and HSDP all **average** gradients across the data-parallel group by default. This matters for per-token loss weighting (Section 5.2).
- **FSDP2 gradient accumulation**: `FSDPModule.set_requires_gradient_sync(False)` skips reduce-scatter (and HSDP all-reduce) so gradients accumulate without communication; before clipping/step enable sync and call `set_is_last_backward(True)` on the final backward. This is the FSDP2 equivalent of DDP `no_sync`. Source: installed `_fully_shard.py:445-650` docstrings; verified on CPU/gloo that `OptimizationEngine` works with FSDP2, though without these flags it communicates every micro-batch.
- **Tensor parallel**: `parallelize_module`, `ColwiseParallel`, `RowwiseParallel`, `SequenceParallel`, `PrepareModuleInput/Output`; the official TP tutorial recommends TP usually within a host and notes FSDP ring latency grows when world size exceeds ~128/256 GPUs, so TP/SP can reduce FSDP world size; also TP is the known way to scale when global batch size cannot grow with GPU count. Source: [PyTorch TP tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html) and official 2D example [`fsdp_tp_example.py`](https://github.com/pytorch/examples/blob/main/distributed/tensor_parallelism/fsdp_tp_example.py).
- **DeviceMesh**: `init_device_mesh("cuda", (replicate, shard), mesh_dim_names=("dp_replicate", "dp_shard"))` creates process groups; child meshes are sliced with `mesh["dp_shard"]`; an explicit rank tensor `DeviceMesh("cuda", rank_tensor, ...)` allows non-contiguous rank-to-mesh placement (verified on CPU/gloo with `torch.tensor([[0, 2], [1, 3]])`). Source: [Getting Started with DeviceMesh](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html) and installed `DeviceMesh.__init__`.
- **Pipeline parallel**: `PipelineStage(submodule, stage_index, num_stages, device, ...)` wraps a stage; `Schedule1F1B(stage, n_microbatches, loss_fn=..., scale_grads=True)` runs one-forward-one-backward; manual layer split or tracer `pipeline(..., split_spec={...})`; source: [Pipeline Parallelism docs](https://docs.pytorch.org/docs/2.16/distributed/pipelining.html). Also `ScheduleGPipe`, `ScheduleInterleaved1F1B`, etc. exist in installed 2.15.0.
- **Distributed Checkpoint (DCP)**: `dcp.save` / `dcp.load` with `get_state_dict` / `set_state_dict`; DCP writes multiple files (at least one per rank) and can reshard on load across a different world size; it operates in place using model-allocated storage. Source: [Getting Started with Distributed Checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html); verified `dcp.save`/`dcp.load` with FSDP2 on CPU/gloo.
- **Launcher (`torchrun`)**: sets `LOCAL_RANK`, `RANK`, `WORLD_SIZE`, etc.; `--nproc-per-node` accepts integer, `gpu`, `cpu`, `auto`; elastic/fault-tolerant usage `--nnodes=1:4 --max-restarts=3 --rdzv-id=... --rdzv-backend=c10d --rdzv-endpoint=host:port`. Source: [torchrun (Elastic Launch)](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html).
- **DistributedSampler**: `drop_last=False` (default) pads indices so all replicas get equal sample counts; `set_epoch(epoch)` must be called before creating the iterator each epoch; seed must be identical across ranks. Source: [torch.utils.data docs](https://docs.pytorch.org/docs/2.16/utils/data.html#torch.utils.data.distributed.DistributedSampler).

---

## 5. Reference patterns and code

The examples below are intentionally compact. They target FLINT’s existing `Trainer`, `OptimizationEngine` and schedules; where FLINT lacks a hook, that is called out and a minimal extension is proposed.

### 5.1 Lifecycle of a distributed FLINT run

```text
torchrun (sets RANK, LOCAL_RANK, WORLD_SIZE)
  ├─ pick backend: nccl if CUDA else gloo
  ├─ torch.cuda.set_device(device_for_rank)
  ├─ dist.init_process_group(backend, device_id=current_device)
  ├─ probe topology (NVLink components per node, gather across ranks)
  ├─ choose plan: single | ddp | fsdp | hsdp | tp_fsdp | pipeline
  ├─ build model → apply TP (if any) → apply fully_shard / DDP
  ├─ build optimizer AFTER sharding (FSDP2 requirement)
  ├─ build OptimizationEngine + distributed loss/metric wrappers
  ├─ build DP-aware loaders (DistributedSampler or TP-aware sharding)
  ├─ Trainer.fit(...) with rank-aware checkpointer and synced schedules
  └─ destroy_process_group()
```

### 5.2 DDP with FLINT, distributed sampler and exact per-token gradients

**Minimal DDP adapter.** Passing a DDP-wrapped model to FLINT works on CPU/gloo as-is: `Trainer` calls `model.to("cpu")` (no-op), `_forward` calls the DDP wrapper, and `OptimizationEngine` steps the optimizer. On CUDA, move the module to `device`, wrap with `DDP(model, device_ids=[local_rank])`, then pass `device=device` to `Trainer`.

```python
# ddp_flint.py — run: torchrun --standalone --nproc_per_node=2 ddp_flint.py
import os, torch, torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from flint import EpochSchedule, OptimizationConfig, OptimizationEngine, Trainer

def main() -> None:
    dist.init_process_group("gloo" if not torch.cuda.is_available() else "nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    torch.manual_seed(0)
    x = torch.randn(64, 3)
    y = x @ torch.tensor([[1.0], [2.0], [3.0]])
    dataset = TensorDataset(x, y)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(dataset, batch_size=8, sampler=sampler)

    torch.manual_seed(123)                 # same initial weights on every rank
    model = nn.Linear(3, 1).to(device)
    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    optimizer = torch.optim.SGD(ddp.parameters(), lr=0.05)
    engine = OptimizationEngine(optimizer, config=OptimizationConfig(amp="auto"))
    trainer = Trainer(ddp, nn.MSELoss(), engine, device=device)

    for epoch in range(1, 4):
        sampler.set_epoch(epoch)           # IMPORTANT: changes shuffle order per epoch
        trainer.fit(loader, schedule=EpochSchedule(1))  # history axis repeats 1..1 in this demo
    # weights are synchronized across ranks; losses are NOT reduced by default
    dist.destroy_process_group()
```

**Calling `set_epoch` from FLINT's `EpochSchedule`.** FLINT yields the same loader each epoch and does not touch its sampler. Wrap the loader or subclass the schedule:

```python
from dataclasses import replace
from flint import EpochSchedule

class _EpochLoader:
    def __init__(self, loader, epoch: int):
        self.loader, self.epoch = loader, epoch
    def __len__(self) -> int:
        return len(self.loader)
    def __iter__(self):
        sampler = getattr(self.loader, "sampler", None) or getattr(self.loader, "batch_sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.epoch)
        return iter(self.loader)

class DistributedEpochSchedule(EpochSchedule):
    def intervals(self, loader, start=1):
        for interval in super().intervals(loader, start):
            # interval.number is 1-based; DistributedSampler epochs are commonly 0-based
            yield replace(interval, batches=_EpochLoader(interval.batches, interval.number - 1))
```

The same wrapper works for `BucketBatchSampler` because it also exposes `set_epoch` (`bucket_batch_sampler.py:69-71`).

**Rank-zero checkpointer.** `EveryNIntervals` writes a file whenever called; wrapping it avoids every rank writing the same path. A barrier keeps ranks in lockstep.

```python
import torch.distributed as dist
from flint import EveryNIntervals

class RankZeroCheckpointer:
    def __init__(self, inner: EveryNIntervals):
        self.inner = inner
    def after_interval(self, number, store):
        path = self.inner.after_interval(number, store) if dist.get_rank() == 0 else None
        dist.barrier()
        return path
```

For DDP, rank 0's `state_dict` is complete (keys carry a `module.` prefix when saving from the DDP wrapper). Loading must happen into a DDP wrapper of the same structure, or strip the prefix if loading before wrapping.

**Exact per-token loss with gradient averaging.** Suppose local batches contain different numbers of non-padding tokens `T_r` across data-parallel ranks `r = 0..W-1` or micro-batches. The target gradient is:

```text
g_target = (Σ_r Σ_{tokens in r} ∇ℓ) / (Σ_r T_r)
```

DDP/FSDP2/HSDP average gradients across the data-parallel group by default (`Σ_r g_r / W`). FLINT's `PerTokenLossTracker` counts local tokens, so combining it naively with averaging gives `(1/W) Σ_r g_r / T_r`, which is wrong when `T_r` differ.

One exact fix (tested on 2 CPU ranks, max weight difference `1.5e-8` vs. a one-process full-batch reference):

1. Keep `loss_fn` as a **sum** over non-padding tokens.
2. Scale the loss passed to backward by `W_dp` (the data-parallel group size, **not** world size when TP is enabled).
3. Make `batch_weight` return the **all-reduced global token count** for that micro-batch; FLINT's `OptimizationEngine` then divides accumulated gradients by the sum of global token counts.
4. Make the loss tracker's `compute()` all-reduce the loss sum and token count for reporting.

```python
import torch, torch.distributed as dist
from flint import LossTracker, OptimizationConfig, OptimizationEngine, PerTokenLossTracker

def comm_device() -> torch.device:
    return (torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl" else torch.device("cpu"))

class GlobalTokenTracker(LossTracker):
    """Sum loss and non-pad token count; report global per-token loss."""
    def __init__(self, pad_id: int, group=None):
        self.pad_id, self.group = pad_id, group
        self.reset()
    def reset(self):
        self.local_sum, self.local_tokens = 0.0, 0
    def update(self, loss, parts, predictions, ctx):
        targets = parts.require_targets()
        self.local_sum += float(loss.item())
        self.local_tokens += int((targets != self.pad_id).sum().item())
    def batch_weight(self, parts) -> float:
        targets = parts.require_targets()
        t = torch.tensor(float((targets != self.pad_id).sum().item()), device=comm_device())
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=self.group)
        return float(t.item())
    def compute(self) -> float:
        t = torch.tensor([self.local_sum, float(self.local_tokens)], device=comm_device())
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=self.group)
        return float(t[0].item() / max(t[1].item(), 1.0))

class AveragedGradientEngine(OptimizationEngine):
    """Compensate DDP/FSDP/HSDP gradient averaging (divide by W_dp)."""
    def __init__(self, optimizer, dp_size: int, **kwargs):
        super().__init__(optimizer, **kwargs)
        self.dp_size = dp_size
    def backward(self, loss, batch_weight: float = 1.0) -> None:
        super().backward(loss * self.dp_size, batch_weight)

ce = torch.nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
def token_sum_loss(preds, targets):
    return ce(preds.reshape(-1, preds.size(-1)), targets.reshape(-1))

config = OptimizationConfig(amp="off", grad_normalizer="loss_weights",
                            accumulation_steps=2)  # 2 micro-batches per step
engine = AveragedGradientEngine(optimizer, dp_size=dist.get_world_size(), config=config)
trainer = Trainer(ddp, token_sum_loss, engine, loss_tracker=GlobalTokenTracker(0),
                  device=device)
```

Why this works with averaging: each rank's backward gradient is `W_dp · g_r,i`; averaging across `W_dp` ranks yields `Σ_r g_r,i`; FLINT divides by `Σ_i T_global,i` at step time. The same formula holds under TP if `dp_size` is the DP dimension size (`dp_mesh.size()`), not the total world size, because TP ranks compute different parameter shards and only DP replicas exchange gradients.

**Gradient accumulation efficiency.** The example above still enters DDP/FSDP2 communication on every micro-batch (correct but slower than necessary). True communication-free accumulation needs the context to wrap **both forward and backward**, which FLINT's `_run_pass` does not currently expose. Section 8 sketches the minimal `Optimization.microbatch_context(sync=...)` hook and lookahead change.

**DDP `no_sync` correctness caveat.** Installed torch 2.15 warns: *“The forward pass should be included inside the context manager, or else gradients will still be synchronized.”* Do not implement accumulation only inside `OptimizationEngine.backward()`.

### 5.3 FSDP2 with FLINT and DCP checkpointing

`fully_shard` must be applied bottom-up; the optimizer must be created after sharding. In testing on CPU/gloo with 2 ranks, FLINT `Trainer` accepted the `FSDPModule` model, `model.to("cpu")` was a harmless no-op, `OptimizationEngine` (including gradient clipping and AMP-off) worked, and early stopping with `restore_best_weights=True` successfully saved/restored sharded state. This does not replace a CUDA memory/performance test.

```python
import os, torch, torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from flint import OptimizationConfig, OptimizationEngine, Trainer

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
    def forward(self, x):
        return x + self.net(x)

class Tiny(nn.Module):
    def __init__(self, dim=64, layers=4):
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.layers = nn.ModuleList([Block(dim) for _ in range(layers)])
        self.head = nn.Linear(dim, 4)
    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)

def build_fsdp(device: torch.device):
    mesh = init_device_mesh(device.type, (dist.get_world_size(),), mesh_dim_names=("dp",))
    model = Tiny().to(device)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.layers:                 # bottom-up, one group per block
        fully_shard(block, mesh=mesh, mp_policy=mp)
    fully_shard(model, mesh=mesh, mp_policy=mp)  # root: embeddings/head + FSDP hooks
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)  # AFTER sharding
    engine = OptimizationEngine(optimizer, config=OptimizationConfig(amp="auto"))
    return model, optimizer, engine
```

Notes:

- `mp_policy` in FSDP2 handles parameter gather / gradient reduction dtypes; with BF16 native support FLINT's `amp="auto"` also autocasts forward/loss. Keep them consistent (or set `amp="off"` if you rely solely on FSDP2 mixed precision) to avoid double casting surprises.
- `reshard_after_forward=None` defaults to `True` for non-root modules and `False` for root; `True` frees unsharded parameters after forward at the cost of a second all-gather in backward; `False` keeps them in memory. Tune by wrapping granularity (source: FSDP2 docs).
- FSDP2 has no `bucket_cap_mb`; wrapping each transformer block gives per-block all-gather/reduce-scatter overlap. Root-only wrapping produces two blocking collectives for the whole model.
- For `OptimizationEngine` accumulation with FSDP2, call `root.set_requires_gradient_sync(False)` for non-final micro-batches and `root.set_is_last_backward(True)` with sync enabled on the final backward (see Section 8 for where to hook it into FLINT). Without this, it is correct but communicates every micro-batch.

**DCP checkpointing for sharded models.** `TrainerStateStore.save` uses `torch.save` and cannot serialize a sharded FSDP2 model from every rank safely. DCP is the right backend for FSDP2/HSDP/TP+FSDP. Core save/load flow (verified on 2 CPU ranks with FSDP2):

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

# Save: every rank must call dcp.save with the same checkpoint_id.
model_sd, optim_sd = get_state_dict(model, optimizer)
dcp.save({"model": model_sd, "optimizer": optim_sd}, checkpoint_id=str(ckpt_dir))

# Load: build the same sharded model + optimizer first, allocate state dicts, load in place.
new_sd, new_opt_sd = get_state_dict(new_model, new_optimizer)
dcp.load({"model": new_sd, "optimizer": new_opt_sd}, checkpoint_id=str(ckpt_dir))
set_state_dict(new_model, new_optimizer, model_state_dict=new_sd, optim_state_dict=new_opt_sd)
```

A FLINT `Checkpointer` adapter can save model + optimizer via DCP and sidecar FLINT metadata (history, axis, unit, interval, scheduler/scaler state, `engine.steps`) from rank 0 to a small `meta.pt` file, with `dist.barrier()` before returning. Because DCP can re-shard on load, resuming with a different GPU count is possible; the custom sidecar must still be compatible. A shared filesystem path (or object-store DCP storage) is assumed.

### 5.4 HSDP for multiple NVLink domains and mixed topologies

HSDP uses a 2D mesh `(dp_replicate, dp_shard)`: `fully_shard` shards across dimension 1 and replicates across dimension 0. Shard groups should follow NVLink domains; replicate groups cross slower links. Local source `_fsdp_collectives.py` performs reduce-scatter on the shard group and all-reduce on the replicate group, both averaging by default.

```python
import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

# Example: 8 ranks, two NVLink domains {0,1,2,3} and {4,5,6,7}.
# Default order gives mesh shape (2 replicate, 4 shard):
mesh = DeviceMesh("cuda", torch.tensor([[0, 1, 2, 3],
                                        [4, 5, 6, 7]]),
                  mesh_dim_names=("dp_replicate", "dp_shard"))

for block in model.layers:                 # groups parameters per FSDP unit
    fully_shard(block, mesh=mesh)          # 2D mesh => HSDP placements
fully_shard(model, mesh=mesh)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
```

Why explicit rank tensors matter: if NVLink domains are **non-contiguous** in global rank order (for example, ranks `{0,2}` and `{1,3}` are NVLink pairs), build the rank tensor with the pairing along `dp_shard`, e.g. `torch.tensor([[0, 2], [1, 3]])` with names `("dp_replicate", "dp_shard")`. This was verified on 4 CPU/gloo ranks: replicated shards matched between ranks `{0,1}` and `{2,3}` (same local shard sums), proving the custom mesh layout works. If you also remap CUDA devices, call `torch.cuda.set_device(...)` according to the rank→GPU map before creating the mesh.

When domains have **unequal sizes** (e.g. 4 + 8 GPUs), DeviceMesh requires a rectangular mesh for all ranks. Practical options:

1. Choose a shard size that divides the world size and pack ranks into shard groups greedily by NVLink connectivity (see planner below); some groups may cross PCIe. Report which fraction is fully NVLink.
2. Use only equal-sized domains (e.g. gang-schedule 4+4 of an 8-GPU node) or run separate homogeneous jobs.
3. Use 1D FSDP2 across all ranks if the model needs more memory than any single domain provides; accept slow links in all-gather/reduce-scatter.
4. Use pipeline parallelism, which only needs point-to-point links between adjacent stages and can place stage boundaries on slow links.

Important capacity limit: **HSDP replicates the model across `dp_replicate` groups**, so the model state per GPU is divided only by `dp_shard`, not by total world size. HSDP helps throughput and keeps slow links from carrying full-model traffic when the model fits within one NVLink domain’s aggregate memory. If the model state needs more than one domain’s total memory, use FSDP2 across domains (or TP within domains + FSDP across domains) or pipeline parallelism.

### 5.5 Tensor parallel + FSDP/HSDP inside NVLink domains

TP requires a model-specific plan. For a Transformer, shard Q/K/V and MLP up-projections column-wise and output/down-projections row-wise, typically also adding `SequenceParallel` on norms/dropout to shard activations. PyTorch’s official 2D example builds a `(dp, tp)` mesh, runs `parallelize_module` on each block with `tp_mesh`, then calls `fully_shard(model, mesh=dp_mesh)` (source: [`fsdp_tp_example.py`](https://github.com/pytorch/examples/blob/main/distributed/tensor_parallelism/fsdp_tp_example.py); our runnable check used the same pattern on CPU/gloo).

```python
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel, RowwiseParallel, parallelize_module,
)

def build_tp_fsdp(model: nn.Module, dp_size: int, tp_size: int):
    mesh = init_device_mesh("cuda", (dp_size, tp_size), mesh_dim_names=("dp", "tp"))
    tp_mesh, dp_mesh = mesh["tp"], mesh["dp"]

    # Toy 2-layer MLP plan; replace with a plan matching your Transformer block names.
    model = parallelize_module(model, tp_mesh, {
        "0": ColwiseParallel(),
        "2": RowwiseParallel(),
    })
    # Optional: iterate transformer blocks and parallelize each block before sharding.
    fully_shard(model, mesh=dp_mesh)
    return model, tp_mesh, dp_mesh
```

Rules and caveats:

- **Data loader shards by DP rank, not global rank.** Ranks in the same TP group must receive identical inputs. In the official example `dp_rank = dp_mesh.get_local_rank()` seeds the input; use `DistributedSampler(dataset, num_replicas=dp_size, rank=dp_rank, ...)` (or sampler grouping by DP coordinate). Our CPU/gloo 4-rank `(2 dp, 2 tp)` test used this and trained successfully with FLINT.
- **Only call `parallelize_module` once per layer/module**; the plan keys refer to module attribute names relative to the module passed. Layers not listed remain replicated (and must still be sharded by FSDP if large).
- **TP faster path is NVLink/NVSwitch.** `ColwiseParallel` / `RowwiseParallel` insert collectives inside forward/backward, so slow links stall compute. Put the `tp` dimension inside NVLink domains (or inside the same host when using official example).
- **Three-dimensional TP + HSDP:** build a mesh shaped `(dp_replicate, dp_shard, tp)` so TP and sharding happen inside a domain and replication crosses domains. Example: 8 ranks in two 4-GPU NVLink domains → `tp=2` pairs inside each domain; `fully_shard` slice is the 2D `mesh["dp_replicate", "dp_shard"]`; FSDP/HSDP groups smaller than without TP, reducing collectives over slow links. When TP reduces parameter size by `tp_size`, the per-token gradient scaling factor for FSDP/DDP remains `dp_size` (not total world size).
- **Model initialization:** ensure identical initial weights before `parallelize_module` across all ranks (same seed; DP replicas must start identical for synchronization). FSDP2 broadcasts/handles shards; TP layers need consistent values across TP ranks before sharding.

### 5.6 Pipeline parallelism for large models / slow links

Pipeline parallelism is the fallback when parameter/gradient/optimizer state cannot fit even sharded across all GPUs in a single data/tensor group, or when all-gather traffic over PCIe/network is too expensive. `PipelineStage` wraps a contiguous slice of layers; `Schedule1F1B` runs micro-batches with one forward/one backward in steady state. The following 2-rank CPU/gloo example was executed successfully with torch 2.15.0:

```python
# pipeline_min.py — torchrun --standalone --nproc_per_node=2 pipeline_min.py
import torch, torch.distributed as dist
from torch import nn
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

def main() -> None:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    stage_module = [
        nn.Sequential(nn.Linear(8, 16), nn.ReLU()),
        nn.Sequential(nn.Linear(16, 4)),
    ][rank]
    stage = PipelineStage(stage_module, stage_index=rank, num_stages=world,
                          device=torch.device("cpu"))
    n_microbatches = 4
    schedule = Schedule1F1B(stage, n_microbatches=n_microbatches,
                            loss_fn=nn.MSELoss())  # scale_grads=True by default
    optimizer = torch.optim.SGD(stage_module.parameters(), lr=0.01)

    for _ in range(3):
        optimizer.zero_grad()
        x = torch.randn(16, 8)
        y = x[:, :4] @ torch.ones(4, 4)
        if rank == 0:
            schedule.step(x)                       # first stage gets inputs
        elif rank == world - 1:
            losses = []
            schedule.step(target=y, losses=losses) # last stage gets targets
        else:
            schedule.step()                        # middle stages: no args
        optimizer.step()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

FLINT integration note: `Trainer._run_pass` assumes the model returns predictions on every rank and FLINT computes one loss + backward locally. Pipeline training instead owns the forward/backward micro-batch loop inside the schedule, and only the last stage receives targets. A `PipelineTrainer` adapter would need to override the pass loop (or FLINT would need a schedule hook); it is not achievable by just wrapping the optimizer. For manual splitting, build one `nn.Module` per stage with the same layer naming convention; for automatic splitting, `torch.distributed.pipelining.pipeline(...)` traces with `torch.export` and accepts `split_spec`, but requires a full-graph-capturable model (docs: [Pipeline Parallelism](https://docs.pytorch.org/docs/2.16/distributed/pipelining.html)).

Topology placement advice for pipeline + slow links:

- Place stage boundaries so the largest activations/gradients cross NVLink, and **one stage cut** sits on the PCIe/network boundary between NVLink domains (e.g. stages 0..k in domain A, stages k+1.. in domain B). Point-to-point traffic per boundary is one activation tensor per microbatch instead of full-model all-gathers.
- Within each stage, combine with DDP (fits per stage) or FSDP2/HSDP (stage weights too large) across the GPUs assigned to that stage; use `build_stage(wrapped_stage_module, ...)` if wrapping with DDP/FSDP, as shown in the docs (`build_stage` / `PipelineStage`).
- Keep `n_microbatches` large enough to amortize pipeline bubbles; more micro-batches increases peak activation memory (1F1B is designed to limit this vs GPipe).

---

## 6. Adaptive topology probe and planner

The reference prototype is included as `examples/distributed/plan.py` (pure Python + PyTorch, unit-testable on CPU with explicit topologies; `probe_topology()` uses `nvidia-smi topo -m` and `nvidia-smi --query-gpu=index,uuid` on CUDA hosts, with `FLINT_NVLINK_DOMAINS` / `FLINT_GPU_MEMORY_BYTES` environment overrides for testing or manual topology).

### 6.1 Probe algorithm

1. `torchrun` sets `RANK`, `WORLD_SIZE`, `LOCAL_RANK`. Each process sets its CUDA device and initializes the process group with `device_id`:
   ```python
   torch.cuda.set_device(local_gpu)
   dist.init_process_group(backend="nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
   ```
2. Each rank runs `nvidia-smi topo -m`, parses the GPU×GPU matrix, maps its CUDA device UUID to the physical `GPU#` index from `nvidia-smi --query-gpu=index,uuid`, and records which peer UUIDs have an `NV#` cell (at least one NVLink).
3. `dist.all_gather_object` collects `(hostname, gpu_uuid, nvlink_peer_uuids)` from all ranks; connect ranks on the same host when one lists the other's UUID as an NVLink peer. Connected components = NVLink domains (singletons for GPUs with no NVLink).
4. `all_reduce(MIN)` of each rank's GPU total memory gives a conservative common memory budget.

Parser excerpt (self-contained, tested against a synthetic `topo -m` matrix with `NV12`/`NV2`/`PIX`):

```python
import re

def parse_topo_matrix(text: str) -> dict[tuple[int, int], str]:
    """Parse GPU-to-GPU cells of nvidia-smi topo -m; physical GPU labels."""
    lines = [line.rstrip() for line in text.splitlines()]
    header_idx, gpu_cols = None, []
    for idx, line in enumerate(lines):
        cells = line.split()
        matches = [(pos, int(m.group(1))) for pos, cell in enumerate(cells)
                   if (m := re.fullmatch(r"GPU(\d+)", cell))]
        if matches and any(re.search(r"\bNV\d+\b", other)
                           for other in lines[idx + 1: idx + 4]):
            header_idx, gpu_cols = idx, matches
            break
    if header_idx is None:
        raise ValueError("no nvidia-smi topo -m GPU matrix found")
    matrix: dict[tuple[int, int], str] = {}
    for line in lines[header_idx + 1:]:
        cells = line.split()
        if not cells or not re.fullmatch(r"GPU\d+", cells[0]):
            if matrix:
                break
            continue
        row_gpu = int(cells[0][3:])
        for header_pos, col_gpu in gpu_cols:
            if header_pos + 1 < len(cells):
                matrix[(row_gpu, col_gpu)] = cells[header_pos + 1]
    return matrix
```

If `nvidia-smi` is unavailable (containers, WSL, CI), fall back to singleton domains (no NVLink) and `torch.cuda.can_device_access_peer` for a P2P hint. If topology is known externally (Slurm/Kubernetes), pass components explicitly; this is safer than guessing.

### 6.2 Planner heuristic

Inputs:

- `Topology(world_size, gpu_memory_bytes, domains)` where `domains` are NVLink connected components.
- `Workload(parameters, weight_bytes=2, grad_bytes=2, optimizer_bytes=8, activation_bytes_per_gpu, memory_utilization=0.85, tp_plan_available, requested_tp_size, prefer_sharding)`.

Decision order implemented in `examples/distributed/plan.py`:

```text
state_bytes = parameters × (weight_bytes + grad_bytes + optimizer_bytes)
budget = gpu_memory_bytes × memory_utilization − activation_bytes_per_gpu
needed = ceil(state_bytes / budget)

1. world == 1                         → single
2. state_bytes <= budget              → ddp (unless prefer_sharding)
3. no NVLink (all singletons)         → fsdp over all ranks if state/shard fits, else pipeline
4. one NVLink domain covering world   → fsdp over all ranks (or tp_fsdp if requested_tp_size
                                         + tp_plan_available)
5. several NVLink domains, mixed:
   a. if a divisor S of world with needed <= S <= max_domain exists:
        hsdp, shard=S inside domains, replicate=world/S; pack NVLink domains into shard groups
   b. else if tp_plan_available:
        tp_fsdp with TP inside domains, FSDP shard across ranks; report how much is NVLink
   c. else if state fits over all ranks → fsdp across all ranks
   d. else → pipeline (model exceeds total GPU memory)
```

Synthetic checks with 8 × 80 GB GPUs, BF16/AdamW (`state = 12 × params` bytes), 85% memory utilization (68 GB raw budget rounded here as `(80e9 × 0.85)`):

| Topology (NVLink components) | Model params | Plan | Mesh / ranks / fast fraction |
| --- | --- | --- | --- |
| `[(0..7)]` (one NVLink domain) | 7B (84 GB state, needs factor 2) | `fsdp` | `(8,)`, all ranks, 100% NVLink domain |
| `[(0..3), (4..7)]` (2 × 4-GPU domains) | 7B (needs factor 2) | `hsdp` | `(replicate=2, shard=4)`, shard groups = domains, 100% fast |
| `[(0..3), (4..7)]` | 20B (240 GB, needs factor 4) | `hsdp` | `(2, 4)`, groups = domains, 100% fast |
| `[(0,1), (2,3)]` + 4 PCIe singles | 4B (48 GB, fits full) | `ddp` | DDP across 8 ranks; no sharding needed |
| `[(0,1), (2,3)]` + 4 PCIe singles | 20B (needs factor 4) | `hsdp` | `(2, 4)`; shard groups cross domains, 0% fully-NVLink |
| all singletons (no NVLink) | 7B | `fsdp` | `(8,)`, 0% NVLink groups; plan warns to budget slow interconnect |
| one NVLink domain | 70B (840 GB, greater than total 8 × 80 GB) | `pipeline` | needs factor 13 > 8; suggests PP/offload/more GPUs |
| 2 × 4-GPU domains + TP plan available | 30B (360 GB, needs factor 6 > domain size 4) | `tp_fsdp` | mesh `(dp_shard=2, tp=4)`; TP 100% in-domain, FSDP shard crosses domains (0% fast) — TP cuts FSDP traffic by 4× but slow links remain for shard collectives |

Exact values depend on decimal GB vs GiB and utilization; the planner uses raw byte arithmetic and reports `nvlink_shard_fraction` so the caller can see when slow links are involved. The table illustrates the policy, not a fixed threshold.

Heterogeneous-domain caveat: if NVLink domains are [4, 2, 2] the planner still chooses divisors of world size and packs domains greedily; it reports `nvlink_shard_fraction` (fraction of ranks in shard groups wholly inside one NVLink domain). If that fraction is low, consider FSDP2 across all ranks or pipeline parallelism instead of HSDP, or change the scheduling so the job gets equal-sized domains.

### 6.3 Building the explicit DeviceMesh from a plan

```python
import torch
from torch.distributed.device_mesh import DeviceMesh

def mesh_from_plan(plan, device_type: str = "cuda") -> DeviceMesh:
    rank_map = torch.tensor(plan.mesh_ranks, dtype=torch.int64).reshape(plan.mesh_shape)
    return DeviceMesh(device_type, rank_map, mesh_dim_names=plan.mesh_dim_names)

# For tp_fsdp plans:
# mesh = mesh_from_plan(plan)
# tp_mesh = mesh["tp"]
# dp_mesh = mesh["dp_replicate", "dp_shard"] if mesh.ndim == 3 else mesh["dp_shard"]
# model = parallelize_module(model, tp_mesh, tp_plan)
# fully_shard(model, mesh=dp_mesh)
```

The same explicit rank map is what makes non-contiguous NVLink domains work; `DeviceMesh` stores the rank map directly (local `DeviceMesh.__init__` verified).

### 6.4 Launching adaptively

```bash
# Single node, one process per GPU (torchrun picks local ranks):
torchrun --standalone --nproc-per-node=gpu examples/distributed/train_adaptive.py

# Multi-node elastic launch (rendezvous endpoint on a reachable host):
torchrun --nnodes=1:4 --nproc-per-node=gpu --max-restarts=3 \
  --rdzv-id=flint-run --rdzv-backend=c10d --rdzv-endpoint=head-node:29400 \
  examples/distributed/train_adaptive.py

# Force a plan for experiments:
FLINT_PLAN=hsdp torchrun --standalone --nproc-per-node=gpu examples/distributed/train_adaptive.py
```

NCCL environment recipes for the main cases:

| Case | Baseline environment | Notes |
| --- | --- | --- |
| Full NVLink / NVSwitch (Hopper+) | Leave defaults (`NCCL_NVLS_ENABLE=2` auto) | Verify with `nvidia-smi topo -m` → all `NV#`; `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET` during bring-up only |
| NVLink inside nodes, PCIe/NUMA across sockets only | Try defaults first; if P2P across PCIe underperforms, `NCCL_P2P_LEVEL=NVL` (only NVLink P2P; NCCL chooses SHM/net otherwise) | Measure; `NCCL_P2P_DISABLE=1` only if P2P is broken (e.g. ACS) — it also disables NVLink P2P |
| No NVLink, all PCIe, same NUMA | Bench default vs `NCCL_P2P_LEVEL=PIX/PXB/PHB`, and `NCCL_P2P_DISABLE=1` / `NCCL_SHM_DISABLE=1` | Dynamic policy should come from a micro-benchmark on the actual host, not assumptions |
| Multi-node Ethernet/InfiniBand | Set `NCCL_SOCKET_IFNAME` (sockets) or `NCCL_IB_HCA` (RDMA) deliberately; consider `NCCL_CROSS_NIC` per rail design | `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET` for verify; avoid leaving debug env in production |
| Multi-node NVLink (NVL72 / GB200 NVL) | `NCCL_MNNVL_ENABLE=2` (auto) + CUMEM + IMEX domain configured | NVLS only on supported NVSwitch systems; see NCCL docs |

---

## 7. Correctness checklist for distributed FLINT

Use this as a test plan before trusting scaling numbers.

1. **Loss reduction matches a single-process reference.**
   - Equal-size, mean-reduced batches across equal shards: average of rank losses is fine.
   - Variable token counts / `PerTokenLossTracker`: reduce sums and token counts (Section 5.2); assert gradients/weights against a one-process full-batch step (we verified `1.5e-8` max absolute weight difference on 2 CPU ranks).
   - With TP: scale by `dp_size`, not `world_size`.
2. **Every rank executes the same collective sequence in lockstep.**
   - Training: same number of optimizer steps and micro-batches per rank. `DistributedSampler(drop_last=False)` pads to equal length; if using `BucketBatchSampler`, shard batches so every rank gets the same count or drop excess with a consistent rule.
   - Evaluation and `predict`: FSDP2 all-gathers parameters in forward and DDP broadcasts buffers in forward by default. All ranks must call the same number of forward passes. With `DistributedSampler` on validation, padding duplicates samples; mask duplicates in metrics or gather to rank 0 for exact evaluation on a subset. Do not let ranks exit early while others still forward.
   - `StepSchedule`: safe if batches/steps are balanced. `TokenSchedule`: local `_tokens` differs when padding differs; subclass it to all-reduce the token count per batch (using a CUDA scalar on NCCL) so all ranks end windows at the same batch.
3. **`set_epoch` is called every epoch on `DistributedSampler` and `BucketBatchSampler`.** FLINT schedules do not do this; use `DistributedEpochSchedule` or a loader wrapper, including after resume.
4. **Checkpoints have one writer or use DCP.**
   - DDP: rank 0 saves full state (with `module.` prefix awareness) and history; barrier after save.
   - FSDP2/HSDP/TP+FSDP: DCP for model/optimizer plus rank-0 sidecar for FLINT history/scheduler/scaler/interval. Test load on a different world size if elastic resharding matters.
   - Early stopping: decisions must use the same globally reduced val loss on all ranks so `should_stop` and `best_interval` agree everywhere; restored sharded DTensors worked on CPU FSDP2, but be mindful of memory duplication.
5. **Metrics are globally reduced.**
   - Additive counts (`TokenAccuracy`: correct, total) all-reduce both.
   - Averages: all-reduce numerator and denominator, not the per-rank ratio.
   - Non-additive metrics (`RougeScore`, `GeneratedRougeScore`): gather predictions/targets via `all_gather_object` to rank 0 (costly), or run evaluation on a single rank's shard subset, or implement a distributed scorer. `GeneratedRougeScore` calls `generate` one example at a time; if the model is FSDP2/TP, every rank must participate in forward even if only rank 0 should record the result.
6. **Predictions are gathered correctly.** `Trainer.predict` returns only local batches; use `dist.all_gather_object` / tensor all-gather and account for duplicated padded samples in the sampler.
7. **RNG and data order.** Seed model init identically on all ranks; seed data augmentation per rank/epoch (`rank + epoch * world_size` or generator per worker) to avoid identical augmentations across ranks; DataLoader worker seeding must not duplicate streams across ranks.
8. **Memory validation.** Compare estimated peak vs `torch.cuda.max_memory_allocated()`/`mem_get_info`; FSDP2 all-gather peak depends on module grouping (bottom-up wrapping) and `reshard_after_forward`; HSDP memory depends on shard size only, not replica count; activation memory is not reduced by DDP/FSDP (TP/SP and activation checkpointing address activations).
9. **Performance validation.** Measure weak scaling (model fixed, global batch grows) and strong scaling (global batch fixed, local batch shrinks); report step time and throughput; run with `NCCL_ALGO`/`NCCL_PROTO` defaults; verify NVLS use in `NCCL_DEBUG=INFO` logs before assuming NVLink SHARP is active. Remove debug env vars after bring-up.

---

## 8. Recommended FLINT changes (prioritized)

The research prototype shows what can be done without touching FLINT. To make distributed training a first-class, adaptive feature, the following small API additions give the most value:

### P0 — Correctness and ergonomics

1. **Distributed reduction hooks for loss and metrics.**
   - Add an optional `sync(group=None)` (or `reduce(group)`) step to `LossTracker` and `Metric`, or provide built-in distributed wrappers equivalent to `GlobalTokenTracker` and a `DistributedTokenAccuracy`. `Trainer._run_pass` would call `loss_tracker.reduce(group)` and `metric.reduce(group)` after `compute`/before reporting; or let `compute` accept a process group. Keep local-only behavior by default.
   - For non-additive metrics, document the gather-to-rank-0 strategy; do not call collectives inside `update()` per batch unless all ranks process equal batches.

2. **Distributed checkpoint backend in `TrainerStateStore` / `EveryNIntervals`.**
   - Add a rank-aware mode (`save_on_rank=0` with barrier) for full-state DDP checkpoints.
   - Add a DCP backend for sharded model/optimizer state plus sidecar metadata (history axis/unit, scheduler/scaler state, interval). This is required for FSDP2/HSDP/TP+FSDP.

3. **Schedule and sampler epoch hooks.**
   - In `EpochSchedule.intervals`, if the loader (or its `sampler`/`batch_sampler`) exposes `set_epoch`, call it with the epoch number before yielding each interval. This fixes both `DistributedSampler` and FLINT's `BucketBatchSampler` without wrappers.
   - Add `DistributedBucketBatchSampler` (or a sharding option) so bucket batches are split across ranks with equal batch counts across ranks (or explicit drop/pad policy).

4. **Global token accounting in `TokenSchedule`.**
   - Add optional `reduce_tokens: Callable[[int], int]` (or `distributed=True`) to `TokenSchedule` so `_tokens` returns the world/DP-group token count; all ranks then agree on window boundaries. Ensure the all-reduce tensor uses the process group's device (CUDA for NCCL, CPU for gloo).

5. **Accumulation synchronization hook for DDP/FSDP2.** Current `Trainer._run_pass` calls forward, then `optimization.backward()`, with no context around forward. Proposed minimal change:

   ```python
   # optimization.py (sketch)
   class Optimization(ABC):
       @abstractmethod
       def microbatch_context(self, *, sync: bool) -> AbstractContextManager[None]:
           """Context wrapping one forward+backward micro-batch.
           sync=True when this micro-batch closes the accumulation window."""
           raise NotImplementedError

   class OptimizationEngine(Optimization):
       def will_sync(self, *, is_last_in_pass: bool) -> bool:
           pending = self._pending_micro_batches + 1
           return pending >= self.config.accumulation_steps or is_last_in_pass

       def microbatch_context(self, *, sync: bool):
           return self._model.no_sync() if (not sync and hasattr(self._model, "no_sync")) else nullcontext()
   ```

   The engine needs a reference to the wrapped model (e.g. `prepare(device, model=...)` or a `model` attribute set by `Trainer`). `Trainer._run_pass` needs one-item lookahead over `iter(interval.batches)` to know `is_last_in_pass` (needed for the final micro-batch that `flush()` will step) and wrap forward+backward in `optimization.microbatch_context(sync=optimization.will_sync(is_last_in_pass=...))`. For FSDP2, `microbatch_context` calls `root.set_requires_gradient_sync(sync)` and `root.set_is_last_backward(sync)` (and optionally `set_reshard_after_backward(sync)`). DDP's `no_sync()` must include the forward pass; wrapping only `backward()` is incorrect per PyTorch's warning. **This change is not yet in FLINT; the reference examples without it are correct but synchronize every micro-batch.**

6. **Optional `prepare_model` hook in `Trainer`.**
   - Let a strategy prepare/shard the model before `Trainer` calls `.to(device)` and construct the optimizer after sharding; add `move_model: bool = True` or pass an already-prepared model. This makes meta-device init and FSDP2/TP workflows explicit instead of relying on `.to()` being a no-op.

### P1 — Adaptive runtime layer

7. **Topology probe + planner module (`flint.engine.distributed` or `flint.distributed`).**
   - Provide `probe_topology()` (NVML/nvidia-smi + UUID mapping, fallback overrides), `Workload`/`Topology`/`ParallelPlan` dataclasses, `choose_plan()`, and `apply_plan(model, optimizer_factory, plan, device)` that builds TP first, then FSDP2/HSDP, then returns trainer components.
   - Include memory estimation from parameter count and optional profiling hook (`torch.cuda.max_memory_allocated`) to refine model/activation bytes.

8. **Launcher and config integration.**
   - A `flint.distributed.launch` entry point or documented `torchrun` recipe that reads env vars, detects backend, initializes distributed state, and cleans up; optionally parses cluster topology from Slurm (`SLURM_LOCALID`, `SLURM_NNODES`) and exposes `FLINT_PLAN` overrides.
   - Config file support in `flint.utils.config` for `parallel: {mode: auto, tp: auto, ...}`.

### P2 — Model-parallel support

9. **TP plan registry.** TP cannot be inferred safely for arbitrary models; provide adapters for common module structures (Hugging Face Llama-style blocks, ConvNeXt/ViT) or require an explicit `tp_plan` callable. Document unsupported ops / reshape constraints (the TP tutorial notes view ops between colwise and rowwise layers need shard-aware shapes).
10. **Pipeline trainer adapter.** Add `PipelineTrainer` (or hooks in `Trainer._run_pass`) that delegates micro-batch scheduling to `torch.distributed.pipelining`, computes loss only on the last stage, and exposes FLINT history/metrics on rank 0. This is a larger change; keep the standalone PP loop as a reference in the meantime.

---

## 9. Verification performed for this note

All executable checks used the repository virtual environment (`.venv`, Python 3.14.8, torch 2.15.0+cu132) and `torchrun` with `gloo` on CPU:

| Check | Result |
| --- | --- |
| Repo baseline inspection: `git log`, `pyproject.toml`, FLINT trainer/optimizer/schedules/state store/metrics/losses | Done; line references in Section 2 |
| DDP + FLINT `Trainer` on 2 CPU ranks with `DistributedSampler` | Trained; DDP-synchronized weights matched across ranks; local losses differed across ranks, demonstrating need for reduction |
| Per-token global weighting (`GlobalTokenTracker` + `AveragedGradientEngine`) on 2 CPU ranks, variable padding, 2 micro-batches/step | Final weights matched single-process full-batch reference with max diff `1.49e-8`; reported loss matched both ranks |
| FSDP2 `fully_shard` (per-layer + root) + FLINT `Trainer`, `grad_clip_norm`, early stopping restore on 2 CPU ranks | Trained; early stopping saved/restored best sharded state without error |
| DCP `get_state_dict`/`dcp.save`/`dcp.load`/`set_state_dict` with FSDP2 on 2 CPU ranks | Saved and loaded; local DTensor shards matched after reload |
| HSDP 2D `DeviceMesh` with explicit non-contiguous rank map `[[0,2],[1,3]]` + FLINT `Trainer` on 4 CPU ranks | Trained; replicated shard pairs `{0,1}` and `{2,3}` had identical local shard sums |
| Tensor parallel `parallelize_module` (`ColwiseParallel`/`RowwiseParallel`) + FSDP2 on 4 CPU ranks `(2 dp, 2 tp)` with FLINT `Trainer` | Trained; TP peers shared DP rank/input and losses; script completed without error |
| Pipeline parallel `PipelineStage` + `Schedule1F1B` on 2 CPU ranks | Ran 3 training steps; losses printed and optimizer stepped |
| Topology parser/planner | Parsed synthetic `nvidia-smi topo -m` output (`NV12`, `NV2`, `PIX`), detected components `(0,1)` and `(2,3)`; verified plans for single NVLink domain, two 4-GPU domains, pairs+singletons, no NVLink, TP+FSDP and 70B pipeline fallback |
| CUDA/NCCL execution on real GPUs | **Not executed** (no GPU/NVML available in this environment); APIs verified against installed torch 2.15.0 signatures/source and official docs |

Environment limitation to keep in mind: no actual NVLink/PCIe benchmark was possible here, so quantitative performance claims should be re-measured on the target hardware before setting production thresholds.

---

## 10. References

Official documentation inspected for this note:

- PyTorch FSDP2 API — <https://docs.pytorch.org/docs/2.16/distributed/fsdp.fully_shard.html> (PyTorch 2.16 docs; local 2.15.0 signature also checked)
- Getting Started with FSDP2 — <https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>
- Getting Started with DeviceMesh (HSDP 2D mesh) — <https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html>
- Large Scale Transformer training with Tensor Parallel — <https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html>
- Official PyTorch 2D TP+FSDP example — <https://github.com/pytorch/examples/blob/main/distributed/tensor_parallelism/fsdp_tp_example.py>
- Pipeline Parallelism — <https://docs.pytorch.org/docs/2.16/distributed/pipelining.html>
- Distributed Data Parallel design notes — <https://docs.pytorch.org/docs/2.16/notes/ddp.html>
- `torch.utils.data` / `DistributedSampler` — <https://docs.pytorch.org/docs/2.16/utils/data.html#torch.utils.data.distributed.DistributedSampler>
- `torchrun` (Elastic Launch) — <https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html>
- Getting Started with Distributed Checkpoint (DCP) — <https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>
- NVIDIA NCCL Environment Variables (NCCL 2.32.3) — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- NVIDIA NCCL documentation index (NCCL 2.32.3) — <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html>
- NVIDIA NVLink & NVLink Switch — <https://www.nvidia.com/en-us/data-center/nvlink/>
- NVIDIA-SMI documentation (`nvidia-smi topo -m` legend, PCI-only and P2P options) — <https://docs.nvidia.com/deploy/nvidia-smi/index.html>

Local PyTorch 2.15.0 source used to verify signatures/reduction behavior:

- `torch/distributed/fsdp/_fully_shard/_fully_shard.py` (`fully_shard`, `FSDPModule.set_is_last_backward`, `set_requires_gradient_sync`, `set_gradient_divide_factor`)
- `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py` (`_get_gradient_divide_factors`; default `ReduceOp.AVG`)
- `torch/distributed/device_mesh.py` (`DeviceMesh.__init__` explicit rank map)
- `torch/nn/parallel/distributed.py` (`DistributedDataParallel.no_sync` warning)

FLINT files analyzed:

- `src/flint/engine/trainer/trainer.py`
- `src/flint/engine/trainer/optimization.py`
- `src/flint/engine/trainer/loss_tracker.py`
- `src/flint/engine/trainer/online_metrics.py`
- `src/flint/engine/trainer/state_store.py`
- `src/flint/engine/trainer/checkpointer.py`
- `src/flint/engine/trainer/schedule.py`
- `src/flint/engine/trainer/early_stopping.py`
- `src/flint/data/bucket_batch_sampler.py`
- `src/flint/losses/token.py`
