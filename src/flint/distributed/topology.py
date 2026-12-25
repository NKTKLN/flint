"""Detect fast rank groups without relying on CUDA's logical device order."""

import re
import shutil
import subprocess

import torch
import torch.distributed as dist

from flint.distributed.plan import Domains


def _peers(uuid: str, inventory: str, matrix: str) -> set[str]:
    """Match visible devices to the physical indices in nvidia-smi topo."""
    devices = {}
    for line in inventory.splitlines():
        index, name = line.split(",", 1)
        devices[f"GPU{index.strip()}"] = name.strip().lower().removeprefix("gpu-")

    # Some driver versions underline the header even when stdout is piped.
    matrix = re.sub(r"\x1b\[[0-9;]*m", "", matrix)
    rows = [line.split() for line in matrix.splitlines() if line.strip()]
    for row in rows[1:]:
        if devices.get(row[0]) == uuid:
            return {
                devices[name]
                for name, link in zip(rows[0], row[1:], strict=False)
                if name in devices
                and link.startswith("NV")
                and link[2:].isdigit()
                and int(link[2:]) > 0
            }
    return set()


def _neighbors(uuid: str) -> set[str]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return set()

    def query(*args: str) -> str:
        return subprocess.check_output(  # noqa: S603
            [executable, *args], text=True, timeout=5, stderr=subprocess.DEVNULL
        )

    try:
        inventory = query("--query-gpu=index,uuid", "--format=csv,noheader")
        return _peers(uuid, inventory, query("topo", "-m"))
    except (OSError, ValueError, subprocess.SubprocessError):
        return set()


def detect_domains(device: torch.device) -> Domains:
    """Group ranks connected by NVLink, falling back to isolated devices."""
    props = torch.cuda.get_device_properties(device)
    uuid = str(getattr(props, "uuid", "")).lower().removeprefix("gpu-")
    devices: list[tuple[str, set[str]]] = [
        ("", set()) for _ in range(dist.get_world_size())
    ]
    dist.all_gather_object(devices, (uuid, _neighbors(uuid)))

    remaining = set(range(len(devices)))
    groups = []
    while remaining:
        pending = [min(remaining)]
        group = []
        while pending:
            rank = pending.pop()
            if rank in remaining:
                remaining.remove(rank)
                group.append(rank)
                pending.extend(
                    i for i in remaining if devices[i][0] in devices[rank][1]
                )
        groups.append(tuple(sorted(group)))
    return tuple(groups)
