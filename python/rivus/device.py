"""Minimal accelerator-agnostic device helpers for CUDA and Ascend NPU."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import subprocess
import threading
from datetime import timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

logger = logging.getLogger(__name__)

ACCELERATOR_TYPES: frozenset[str] = frozenset({"cuda", "npu"})
_DIST_BACKENDS: dict[str, str] = {"cuda": "nccl", "npu": "hccl"}
_DEFAULT_MULTI_PROCESSOR_COUNT = 64
_NPU_SMI_TIMEOUT_S = 3.0
_NPU_TOPO_ROW_RE = re.compile(r"^\s*NPU\s*(\d+)\b")
_CPU_LIST_RE = re.compile(r"\s(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)\s*$")

# Accelerator event and stream handles (torch.cuda.* or torch.npu.*).
DeviceEvent = Any
DeviceStream = Any

_NPU_TOPO_LOCK = threading.Lock()
_NPU_TOPO_CACHE: dict[int, int] | None = None
_RAILS_PER_NUMA_LOCK = threading.Lock()
_RAILS_PER_NUMA_CACHE: dict[str, dict[int, int]] = {}
_PKG_NUMA_LOCK = threading.Lock()
_PKG_NUMA_CACHE: dict[int, list[int]] | None = None


def is_accelerator(device: torch.device) -> bool:
    """Return True for supported accelerators (checks ``device.type``, safe under transfer_to_npu)."""
    return device.type in ACCELERATOR_TYPES


def require_accelerator(device: torch.device, owner: str) -> torch.device:
    """Validate that ``device`` is a supported accelerator and return it."""
    if device.type not in ACCELERATOR_TYPES:
        raise ValueError(f"{owner} requires a CUDA or NPU device, got {device}")
    return device


def device_module(device: torch.device) -> ModuleType:
    """Return the PyTorch backend module (``torch.cuda`` or ``torch.npu``) for ``device``."""
    require_accelerator(device, "device_module")
    if hasattr(torch, "get_device_module"):
        return torch.get_device_module(device)
    mod = getattr(torch, device.type, None)
    if mod is None:
        raise RuntimeError(f"PyTorch backend module torch.{device.type} is not available")
    return mod


def infer_active_device(device_index: int | None = None) -> torch.device | None:
    """Infer the active accelerator device, checking NPU before CUDA for transfer_to_npu safety."""
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is not None and npu_mod.is_available():
        idx = int(npu_mod.current_device()) if device_index is None else int(device_index)
        return torch.device("npu", idx)
    if torch.cuda.is_available():
        idx = int(torch.cuda.current_device()) if device_index is None else int(device_index)
        return torch.device("cuda", idx)
    return None


def stream_handle(stream: DeviceStream) -> int:
    """Extract the native stream handle (``cuda_stream`` or ``npu_stream``) from ``stream``."""
    dev_type = stream.device.type
    if dev_type == "npu":
        handle = getattr(stream, "npu_stream", None)
        if not handle:
            raise RuntimeError(f"failed to extract native stream handle for {stream.device}")
        return int(handle)
    if dev_type == "cuda":
        handle = getattr(stream, "cuda_stream", None)
        # CUDA default stream legitimately has cudaStream_t == 0; reject only missing/None handles.
        if handle is None:
            raise RuntimeError(f"failed to extract native stream handle for {stream.device}")
        return int(handle)
    raise ValueError(f"unsupported stream device {stream.device}")


def dist_backend(device: torch.device) -> str:
    """Return the ``torch.distributed`` collective backend (``nccl`` or ``hccl``) for ``device``."""
    require_accelerator(device, "dist_backend")
    return _DIST_BACKENDS[device.type]


def create_gather_group(
    tp_group: Any, device: torch.device, timeout_s: float
) -> tuple[Any, bool]:
    """Create a dedicated collective communicator so AllGather never serializes with forward."""
    if (
        tp_group is None
        or not (torch.distributed.is_available() and torch.distributed.is_initialized())
        or not isinstance(tp_group, torch.distributed.ProcessGroup)
    ):
        return tp_group, False

    ranks = list(torch.distributed.get_process_group_ranks(tp_group))
    if len(ranks) <= 1:
        return tp_group, False

    timeout = timedelta(seconds=max(30.0, float(timeout_s)))
    world_size = torch.distributed.get_world_size()
    backend = dist_backend(device)
    dedicated: Any = None
    if len(ranks) == world_size:
        dedicated = torch.distributed.new_group(ranks=ranks, backend=backend, timeout=timeout)
    elif hasattr(torch.distributed, "split_group"):
        try:
            dedicated = torch.distributed.split_group(
                parent_pg=tp_group,
                split_ranks=[list(range(len(ranks)))],
                timeout=timeout,
                backend=backend,
            )
        except Exception as exc:
            logger.debug("Rivus: split_group fallback to world new_group: %s", exc)
            dedicated = None

    if dedicated is None:
        all_groups: list[tuple[int, ...] | None] = [None] * world_size
        my_ranks = tuple(ranks)
        torch.distributed.all_gather_object(all_groups, my_ranks)
        unique_groups = sorted({g for g in all_groups if g is not None})
        for grp_ranks in unique_groups:
            pg = torch.distributed.new_group(
                ranks=list(grp_ranks), backend=backend, timeout=timeout
            )
            if grp_ranks == my_ranks:
                dedicated = pg

    if dedicated is None:
        return tp_group, False

    # Eagerly initialize the collective communicator outside the first request's critical path.
    dev_mod = device_module(device)
    try:
        with dev_mod.device(device):
            probe_out = torch.empty(len(ranks), dtype=torch.uint8, device=device)
            probe_in = torch.zeros(1, dtype=torch.uint8, device=device)
            torch.distributed.all_gather_into_tensor(probe_out, probe_in, group=dedicated)
            dev_mod.synchronize(device)
    except BaseException:
        torch.distributed.destroy_process_group(dedicated)
        raise
    return dedicated, True


def multi_processor_count(device: torch.device) -> int:
    """Return the device's SM / vector-core count with safe fallbacks across PyTorch/NPU versions."""
    props = device_module(device).get_device_properties(device)
    for attr in ("multi_processor_count", "vector_core_num", "cube_core_num"):
        val = getattr(props, attr, 0)
        if val and int(val) > 0:
            return int(val)
    return _DEFAULT_MULTI_PROCESSOR_COUNT


def probe_device_numa_node(
    device: torch.device | None = None,
    *,
    device_index: int | None = None,
    device_type: str | None = None,
) -> int:
    """Best-effort NUMA node lookup for a CUDA GPU or Ascend NPU (returns ``-1`` if unavailable)."""
    if device is None and device_type is not None:
        if device_type not in ACCELERATOR_TYPES:
            return -1
        idx = 0 if device_index is None else int(device_index)
        return _probe_npu_numa_node(idx) if device_type == "npu" else _probe_cuda_numa_node(idx)

    target = device if device is not None else infer_active_device(device_index)
    if target is None or not is_accelerator(target):
        return -1
    idx = target.index if target.index is not None else device_index
    if idx is None:
        try:
            mod = device_module(target)
            if not mod.is_available():
                return -1
            idx = int(mod.current_device())
        except (AttributeError, AssertionError, RuntimeError):
            return -1
    if target.type == "npu":
        return _probe_npu_numa_node(int(idx))
    return _probe_cuda_numa_node(int(idx))


def detect_rails_per_numa(device_type: str | None = None) -> dict[int, int]:
    """Count visible accelerators per NUMA node (cached, best-effort fallback for non-IB hosts)."""
    if device_type is None:
        active = infer_active_device()
        if active is None:
            return {}
        device_type = active.type
    if device_type not in ACCELERATOR_TYPES:
        return {}
    with _RAILS_PER_NUMA_LOCK:
        cached = _RAILS_PER_NUMA_CACHE.get(device_type)
        if cached is not None:
            return dict(cached)
    counts: dict[int, int] = {}
    cacheable = False
    try:
        mod = device_module(torch.device(device_type, 0))
        if mod.is_available():
            n_dev = int(mod.device_count())
            for idx in range(n_dev):
                node = probe_device_numa_node(device_index=idx, device_type=device_type)
                if node >= 0:
                    counts[node] = counts.get(node, 0) + 1
            # Do not cache empty results when devices exist (e.g. transient npu-smi timeout).
            cacheable = bool(counts) or n_dev == 0
    except Exception as exc:
        logger.debug("Rivus accelerator NUMA count unavailable for %s: %s", device_type, exc)
    if cacheable:
        with _RAILS_PER_NUMA_LOCK:
            _RAILS_PER_NUMA_CACHE[device_type] = dict(counts)
    return counts


def _probe_cuda_numa_node(device_index: int) -> int:
    try:
        libcudart = ctypes.CDLL("libcudart.so")
        buf = ctypes.create_string_buffer(64)
        if libcudart.cudaDeviceGetPCIBusId(buf, 64, ctypes.c_int(device_index)) != 0:
            return -1
        bus_id = buf.value.decode().lower()
        node = int(Path(f"/sys/bus/pci/devices/{bus_id}/numa_node").read_text().strip())
        return node if node >= 0 else -1
    except (OSError, RuntimeError, ValueError) as exc:
        logger.debug("Rivus CUDA NUMA probe unavailable for gpu %d: %s", device_index, exc)
        return -1


def _probe_npu_numa_node(logical_index: int) -> int:
    physical_id = _resolve_physical_npu_id(logical_index)
    if physical_id is None:
        return -1
    topo = _load_npu_topo_affinity()
    if physical_id not in topo:
        return -1
    raw_numa = {dev: _cpu_to_numa_node(cpu) for dev, cpu in topo.items()}
    balanced = _balance_socket_numa_map(raw_numa, _detect_package_numa_nodes())
    return balanced.get(physical_id, -1)


def _resolve_physical_npu_id(logical_index: int) -> int | None:
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not visible:
        return logical_index
    parts = [p.strip() for p in visible.split(",") if p.strip()]
    if logical_index < 0 or logical_index >= len(parts):
        return None
    try:
        return int(parts[logical_index])
    except ValueError:
        return None


def _load_npu_topo_affinity() -> dict[int, int]:
    global _NPU_TOPO_CACHE
    with _NPU_TOPO_LOCK:
        if _NPU_TOPO_CACHE is not None:
            return _NPU_TOPO_CACHE
        npu_smi = shutil.which("npu-smi") or (
            "/usr/local/sbin/npu-smi" if Path("/usr/local/sbin/npu-smi").is_file() else None
        )
        if npu_smi is None:
            _NPU_TOPO_CACHE = {}
            return _NPU_TOPO_CACHE
        try:
            proc = subprocess.run(
                [npu_smi, "info", "-t", "topo"],
                capture_output=True,
                text=True,
                timeout=_NPU_SMI_TIMEOUT_S,
                check=False,
            )
            if proc.returncode != 0:
                return {}
            parsed = _parse_npu_topo_affinity(proc.stdout)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("Rivus NPU NUMA probe via npu-smi unavailable: %s", exc)
            return {}
        _NPU_TOPO_CACHE = parsed
        return _NPU_TOPO_CACHE


def _parse_npu_topo_affinity(stdout: str) -> dict[int, int]:
    """Parse ``npu-smi info -t topo`` rows into ``{physical_npu_id: first_cpu_id}``."""
    result: dict[int, int] = {}
    for line in stdout.splitlines():
        m = _NPU_TOPO_ROW_RE.match(line)
        if not m:
            continue
        npu_id = int(m.group(1))
        tail = line[m.end() :]
        cpu_match = _CPU_LIST_RE.search(tail)
        if not cpu_match:
            continue
        first_cpu = _first_cpu_from_cpulist(cpu_match.group(1))
        if first_cpu is not None:
            result[npu_id] = first_cpu
    return result


def _first_cpu_from_cpulist(cpulist: str) -> int | None:
    token = cpulist.split(",", 1)[0].strip()
    if not token:
        return None
    head = token.split("-", 1)[0].strip()
    try:
        return int(head)
    except ValueError:
        return None


def _sysfs_cpu_numa_node(cpu_dir: Path) -> int:
    try:
        entries = sorted(cpu_dir.iterdir())
    except OSError:
        return -1
    for entry in entries:
        name = entry.name
        if name.startswith("node") and name[4:].isdigit():
            return int(name[4:])
    return -1


def _cpu_to_numa_node(cpu_id: int) -> int:
    return _sysfs_cpu_numa_node(Path(f"/sys/devices/system/cpu/cpu{cpu_id}"))


def _detect_package_numa_nodes(cpu_root: Path | None = None) -> dict[int, list[int]]:
    """Map each CPU physical_package_id to its sorted NUMA node IDs via Linux sysfs."""
    global _PKG_NUMA_CACHE
    use_cache = cpu_root is None
    if use_cache:
        with _PKG_NUMA_LOCK:
            if _PKG_NUMA_CACHE is not None:
                return {pkg: list(nodes) for pkg, nodes in _PKG_NUMA_CACHE.items()}
    root = Path("/sys/devices/system/cpu") if cpu_root is None else cpu_root
    pkg_sets: dict[int, set[int]] = {}
    try:
        entries = list(root.iterdir()) if root.is_dir() else []
    except OSError:
        entries = []
    for entry in entries:
        name = entry.name
        if not (name.startswith("cpu") and name[3:].isdigit()):
            continue
        pkg_file = entry / "topology" / "physical_package_id"
        try:
            pkg = int(pkg_file.read_text().strip())
        except (OSError, ValueError):
            continue
        if pkg < 0:
            continue
        node = _sysfs_cpu_numa_node(entry)
        if node >= 0:
            pkg_sets.setdefault(pkg, set()).add(node)
    result = {pkg: sorted(nodes) for pkg, nodes in pkg_sets.items()}
    if use_cache:
        with _PKG_NUMA_LOCK:
            _PKG_NUMA_CACHE = result
    return {pkg: list(nodes) for pkg, nodes in result.items()}


def _balance_socket_numa_map(
    raw_numa: dict[int, int], pkg_to_nodes: dict[int, list[int]]
) -> dict[int, int]:
    """Spread same-socket devices across idle intra-socket NUMA nodes.

    Works around SNC-2/Kunpeng hosts where fabric tools report all socket NPUs on one node.
    """
    if not raw_numa or not pkg_to_nodes:
        return dict(raw_numa)
    node_to_pkg = {node: pkg for pkg, nodes in pkg_to_nodes.items() for node in nodes}
    devs_by_pkg: dict[int, list[int]] = {}
    for dev, node in sorted(raw_numa.items()):
        if node < 0:
            continue
        pkg = node_to_pkg.get(node)
        if pkg is not None:
            devs_by_pkg.setdefault(pkg, []).append(dev)

    balanced = dict(raw_numa)
    for pkg, devs in devs_by_pkg.items():
        nodes = pkg_to_nodes.get(pkg, [])
        if len(nodes) <= 1 or len(devs) < len(nodes):
            continue
        used_nodes = {raw_numa[d] for d in devs}
        if len(used_nodes) >= len(nodes):
            continue
        n_nodes = len(nodes)
        for idx, dev in enumerate(devs):
            balanced[dev] = nodes[(idx * n_nodes) // len(devs)]
    return balanced
