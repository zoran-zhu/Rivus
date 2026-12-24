"""Shared helpers for Rivus standalone benchmarks (platform-, topology-, and model-agnostic)."""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from rivus import KVBuffer, KVPoolSpec, LoadSource, _C, create_ascend_urma_backend
from rivus.device import device_module, dist_backend, infer_active_device, probe_device_numa_node

TILE_BYTES: int = 256


def resolve_device_type(requested: str) -> str:
    """Resolve ``'auto'`` / ``'cuda'`` / ``'npu'`` safely without misdetecting Ascend."""
    if requested in ("cuda", "npu"):
        return requested
    active = infer_active_device()
    if active is None:
        raise RuntimeError("No supported accelerator found (requires CUDA GPU or Ascend NPU)")
    return active.type


def detect_device_count(device_type: str) -> int:
    """Return the number of visible accelerators on this host."""
    mod = device_module(torch.device(device_type, 0))
    count = int(mod.device_count())
    if count <= 0:
        raise RuntimeError(f"No {device_type} devices available")
    return count


def device_display_name(device_type: str) -> str:
    """Return a concise human-readable accelerator label (e.g. ``H200`` or ``Ascend NPU``)."""
    try:
        mod = device_module(torch.device(device_type, 0))
        raw = str(mod.get_device_name(0))
        for short in ("B300", "B200", "H200", "H100", "H800", "A100", "A800", "L40S"):
            if short in raw:
                return short
        return raw.replace("NVIDIA ", "").strip() or device_type.upper()
    except Exception:
        return "Ascend NPU" if device_type == "npu" else device_type.upper()


def detect_local_ip(remote_ip: str) -> str:
    """Best-effort detect the local routable IPv4 address used to reach ``remote_ip``."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((remote_ip, 80))
            return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def resolve_nics(raw: str, world_size: int) -> list[str]:
    """Expand a comma-separated NIC list to ``world_size`` per-rank entries."""
    if not raw.strip():
        return [""] * world_size
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) == 1:
        return parts * world_size
    if len(parts) < world_size:
        raise ValueError(f"--nics has {len(parts)} entries, but {world_size} devices are active")
    return parts[:world_size]


def set_numa_affinity(
    rank: int, world_size: int, device: torch.device | None = None
) -> None:
    """Bind a rank worker to its accelerator's local NUMA node CPUs (fallback: socket halves)."""
    try:
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) < 2:
            return
        numa_node = probe_device_numa_node(device, device_index=rank)
        if numa_node >= 0:
            cpulist_path = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
            if cpulist_path.is_file():
                allowed_set = set(allowed)
                node_cpus = [c for c in _parse_cpulist(cpulist_path.read_text()) if c in allowed_set]
                if node_cpus:
                    os.sched_setaffinity(0, node_cpus)
                    return
        if world_size <= 1:
            return
        half = len(allowed) // 2
        target = allowed[:half] if rank < (world_size + 1) // 2 else allowed[half:]
        if target:
            os.sched_setaffinity(0, target)
    except (OSError, ValueError):
        pass


def create_backend_kwargs(
    device_type: str,
    local_ip: str,
    nic: str,
    protocol: str,
    device_id: int,
) -> dict[str, Any]:
    """Build platform-appropriate backend kwargs for ``RivusTransport``."""
    if device_type == "npu":
        backend = create_ascend_urma_backend(
            device_id,
            rail_name=nic or None,
            advertise_host=local_ip or None,
        )
        return {"backend": backend, "nic": nic}

    from mooncake.engine import TransferEngine

    eng = TransferEngine()
    rc = eng.initialize(local_ip, "P2PHANDSHAKE", protocol, nic if protocol == "rdma" else "")
    if rc != 0:
        raise RuntimeError(
            f"TransferEngine.initialize({local_ip!r}, protocol={protocol!r}, nic={nic!r}) "
            f"failed with rc={rc}"
        )
    return {"transfer_engine": eng, "nic": nic}


def init_dist_group(
    rank: int, world_size: int, device: torch.device, dist_port: int
) -> Any:
    """Initialize a multi-rank collective group with device binding when supported."""
    if world_size <= 1:
        return None
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(dist_port)
    backend = dist_backend(device)
    if device.type == "cuda":
        try:
            dist.init_process_group(
                backend=backend, rank=rank, world_size=world_size, device_id=device
            )
            return dist.group.WORLD
        except (TypeError, ValueError):
            pass
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return dist.group.WORLD


def destroy_dist_group() -> None:
    """Synchronize all ranks before tearing down the process group to avoid TCPStore warnings."""
    if not dist.is_initialized():
        return
    try:
        dist.barrier()
    except Exception:
        pass
    dist.destroy_process_group()


def send_json(conn: socket.socket, obj: dict[str, Any]) -> None:
    conn.sendall((json.dumps(obj) + "\n").encode("utf-8"))


def recv_json(conn: socket.socket) -> dict[str, Any]:
    buf = bytearray()
    while True:
        chunk = conn.recv(4096)
        if not chunk:
            raise EOFError("peer closed coordination socket")
        nl = chunk.find(b"\n")
        if nl != -1:
            buf.extend(chunk[:nl])
            return json.loads(buf.decode("utf-8"))
        buf.extend(chunk)


def query_coord(
    host: str, port: int, payload: dict[str, Any], retries: int = 600
) -> dict[str, Any]:
    last_err: Exception | None = None
    for _ in range(retries):
        try:
            with socket.create_connection((host, port), timeout=10.0) as conn:
                send_json(conn, payload)
                return recv_json(conn)
        except OSError as exc:
            last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"failed to reach source server {host}:{port}: {last_err}")


def fill_deterministic_pages(
    num_pages: int,
    num_layers: int,
    shard_bytes: int,
    shard_offset: int,
    rank_salt: int,
) -> torch.Tensor:
    """Allocate pinned ``[num_pages, num_layers, shard_bytes]`` uint8 with deterministic bytes.

    Each byte at ``(page p, layer l, full-page offset o)`` equals
    ``((p * 37 + l * 13 + o + rank_salt * 7) % 63) + 1`` (since ``256 ≡ 4 (mod 63)``,
    computing ``(o // 256) * 4 + (o % 256)`` gives the exact same byte in ``[1..63]``).
    Keeping bytes in ``0x01..0x3F`` guarantees every 2-byte pair viewed as ``bfloat16``
    is a finite, normal, bounded value in ``(0, 2)`` (no NaN/Inf/subnormal) during SDPA.
    """
    if shard_bytes % TILE_BYTES != 0 or shard_offset % TILE_BYTES != 0:
        raise ValueError(
            f"shard_bytes ({shard_bytes}) and shard_offset ({shard_offset}) "
            f"must be multiples of {TILE_BYTES}"
        )
    reps = shard_bytes // TILE_BYTES
    blk_start = shard_offset // TILE_BYTES
    buf = torch.empty((num_pages, num_layers, shard_bytes), dtype=torch.uint8, pin_memory=True)

    p_idx = torch.arange(num_pages, dtype=torch.int32).view(num_pages, 1, 1) * 37
    blk_idx = torch.arange(blk_start, blk_start + reps, dtype=torch.int32).view(1, reps, 1) * 4
    b_ramp = torch.arange(TILE_BYTES, dtype=torch.int32).view(1, 1, TILE_BYTES)
    blk_b = blk_idx + b_ramp + (rank_salt * 7)
    for layer_idx in range(num_layers):
        layer_term = p_idx + (layer_idx * 13)
        buf[:, layer_idx, :].view(num_pages, reps, TILE_BYTES).copy_(
            ((layer_term + blk_b) % 63 + 1).to(torch.uint8)
        )
    return buf


def verify_layers_on_device(
    layers: list[torch.Tensor],
    num_pages: int,
    page_bytes: int,
    rank_salt: int,
    device: torch.device,
) -> None:
    """Verify every byte of every layer (including sharded AllGather order) bit-exact on device."""
    if page_bytes % TILE_BYTES != 0:
        raise ValueError(f"page_bytes ({page_bytes}) must be a multiple of {TILE_BYTES}")
    reps = page_bytes // TILE_BYTES
    p_idx = torch.arange(num_pages, dtype=torch.int32, device=device).view(num_pages, 1, 1) * 37
    blk_idx = torch.arange(reps, dtype=torch.int32, device=device).view(1, reps, 1) * 4
    b_ramp = torch.arange(TILE_BYTES, dtype=torch.int32, device=device).view(1, 1, TILE_BYTES)
    blk_b = blk_idx + b_ramp + (rank_salt * 7)

    for layer_idx, tensor in enumerate(layers):
        rows_per_page = page_bytes // tensor.size(1)
        expected = ((p_idx + (layer_idx * 13) + blk_b) % 63 + 1).to(torch.uint8)
        actual = tensor[: num_pages * rows_per_page].view(num_pages, reps, TILE_BYTES)
        if not torch.equal(actual, expected):
            mismatch = (actual != expected).nonzero()
            pos = mismatch[0].tolist()
            raise AssertionError(
                f"bit-exact mismatch at layer={layer_idx} pos={pos}: "
                f"actual={int(actual[pos[0], pos[1], pos[2]].item())} "
                f"expected={int(expected[pos[0], pos[1], pos[2]].item())}"
            )


def make_kv_pool(
    num_layers: int,
    num_pages: int,
    page_tokens: int,
    row_bytes: int,
    device: torch.device,
    sharding_mode: str,
) -> tuple[KVPoolSpec, list[torch.Tensor]]:
    """Allocate a zeroed single-buffer paged KV pool on ``device``."""
    total_rows = num_pages * page_tokens
    layers = [
        torch.zeros((total_rows, row_bytes), dtype=torch.uint8, device=device)
        for _ in range(num_layers)
    ]
    pool = KVPoolSpec(
        name="kv",
        buffers=[KVBuffer(layers, {i: i for i in range(num_layers)}, page_tokens)],
        page_tokens=page_tokens,
        num_layers=num_layers,
        rank_replicated=(sharding_mode == "sharded"),
        sharding_mode=sharding_mode,  # type: ignore[arg-type]
    )
    return pool, layers


def build_load_source(
    rpc_addr: str,
    epoch_hi: int,
    epoch_lo: int,
    page_addrs: Sequence[int],
    num_layers: int,
    shard_bytes: int,
    layer_stride_bytes: int | None = None,
) -> LoadSource:
    """Build a ``LoadSource`` pointing at ``num_layers`` slices per page address."""
    stride = shard_bytes if layer_stride_bytes is None else layer_stride_bytes
    layout = _C.GatherLayout()
    cp = _C.ComponentPages()
    cp.addrs = list(page_addrs)
    cp.object_bytes = num_layers * stride
    layout.components = [cp]

    layer_layouts = []
    for layer_idx in range(num_layers):
        ll = _C.KVLayerLayout()
        cs = _C.ComponentSlice()
        cs.component = 0
        cs.source_offset_bytes = layer_idx * stride
        cs.slice_bytes = shard_bytes
        cs.row_bytes = shard_bytes
        cs.source_stride_bytes = shard_bytes
        ll.slices = [cs]
        layer_layouts.append(ll)
    layout.layer_layouts = layer_layouts

    sp = _C.SourcePages()
    sp.source_rpc_addr = rpc_addr
    sp.expected_epoch = _C.Epoch(epoch_hi, epoch_lo)
    sp.layout = layout
    return LoadSource(pages=sp)


def parse_byte_size(spec: str) -> int:
    """Parse human byte strings like ``4KB``, ``64K``, ``1MB``, ``2GB``."""
    s = spec.strip().upper()
    suffixes = (
        ("GIB", 1024**3),
        ("GB", 1024**3),
        ("G", 1024**3),
        ("MIB", 1024**2),
        ("MB", 1024**2),
        ("M", 1024**2),
        ("KIB", 1024),
        ("KB", 1024),
        ("K", 1024),
        ("B", 1),
    )
    for suf, mult in suffixes:
        if s.endswith(suf):
            return int(float(s[: -len(suf)].strip()) * mult)
    return int(s)


def format_bytes(nbytes: int) -> str:
    """Format an exact power-of-two or human-readable byte count cleanly."""
    if nbytes >= 1024**3 and nbytes % (1024**3) == 0:
        return f"{nbytes // (1024**3)} GB"
    if nbytes >= 1024**2 and nbytes % (1024**2) == 0:
        return f"{nbytes // (1024**2)} MB"
    if nbytes >= 1024 and nbytes % 1024 == 0:
        return f"{nbytes // 1024} KB"
    if nbytes >= 1024**3:
        return f"{nbytes / (1024**3):.2f} GB"
    if nbytes >= 1024**2:
        return f"{nbytes / (1024**2):.1f} MB"
    return f"{nbytes} B"


def _parse_cpulist(raw: str) -> list[int]:
    cpus: list[int] = []
    for part in raw.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return cpus
