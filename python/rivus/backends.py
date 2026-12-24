"""Optional transfer-backend factories (mirrors ``include/rivus/backends/``)."""

from __future__ import annotations

from typing import Any

import torch


def create_ascend_urma_backend(
    device: torch.device | int = 0,
    *,
    rail_name: str | None = None,
    numa_node: int | None = None,
    bind_host: str | None = None,
    listen_port: int | None = None,
    advertise_host: str | None = None,
    connect_timeout_ms: int | None = None,
    set_device_retry_ms: int | None = None,
    jfs_depth: int | None = None,
    jfr_depth: int | None = None,
    jfc_depth: int | None = None,
) -> Any:
    """Create a pure user-space URMA ``TransferBackend`` bound to an Ascend 950DT NPU.

    Optional keyword arguments mirror ``rivus._C.AscendUrmaBackendConfig``; leaving any
    parameter as ``None`` inherits the C++ default.
    """
    if isinstance(device, bool):
        raise ValueError(f"device must be an NPU torch.device or non-negative int, got {device!r}")
    if isinstance(device, torch.device):
        if device.type != "npu":
            raise ValueError(f"create_ascend_urma_backend requires an NPU device, got {device}")
        device_id = 0 if device.index is None else int(device.index)
    elif isinstance(device, int):
        device_id = int(device)
    else:
        raise ValueError(f"device must be an NPU torch.device or non-negative int, got {device!r}")
    if device_id < 0:
        raise ValueError(f"device must be non-negative, got {device}")

    from rivus import _C

    if not hasattr(_C, "create_ascend_urma_backend"):
        raise RuntimeError(
            "rivus._C was built without Ascend URMA support (RIVUS_WITH_ASCEND_URMA=OFF)"
        )

    cfg = _C.AscendUrmaBackendConfig()
    cfg.device_id = device_id
    if rail_name is not None:
        cfg.rail_name = rail_name
    resolved_numa = numa_node
    if resolved_numa is None:
        from rivus.device import probe_device_numa_node

        probed = probe_device_numa_node(device_index=device_id, device_type="npu")
        if probed >= 0:
            resolved_numa = probed
    if resolved_numa is not None:
        cfg.numa_node = int(resolved_numa)
    if bind_host is not None:
        cfg.bind_host = bind_host
    if listen_port is not None:
        cfg.listen_port = int(listen_port)
    if advertise_host is not None:
        cfg.advertise_host = advertise_host
    if connect_timeout_ms is not None:
        cfg.connect_timeout_ms = int(connect_timeout_ms)
    if set_device_retry_ms is not None:
        cfg.set_device_retry_ms = int(set_device_retry_ms)
    if jfs_depth is not None:
        cfg.jfs_depth = int(jfs_depth)
    if jfr_depth is not None:
        cfg.jfr_depth = int(jfr_depth)
    if jfc_depth is not None:
        cfg.jfc_depth = int(jfc_depth)
    return _C.create_ascend_urma_backend(cfg)
