"""Device fragmented-page packer into pre-allocated device or pinned host staging buffers."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import torch

from rivus.device import DeviceEvent, device_module, require_accelerator
from rivus.kernels import load_kernels
from rivus.kv_spec import (
    KVPoolSpec,
    RegisterFn,
    UnregisterFn,
    compute_shard_bytes,
    normalize_pool_map,
    validate_packed_buffer,
)


_DEFAULT_MAX_STAGING_BYTES: int = 256 * 1024 * 1024


@dataclass(frozen=True)
class PackedPageLayout:
    """Byte layout of one packed page object produced by ``PagePacker``."""

    page_object_bytes: int
    # Per logical layer: tuple of (source_offset_bytes, slice_bytes) in buffer order.
    layer_slices: tuple[tuple[tuple[int, int], ...], ...]


class PagePacker:
    """Packs scattered device KV pages into lazily allocated, MR-registered staging.

    By default ``pack_pages`` exports device staging pointers (for GPU-direct RDMA offload).
    With ``host_staging=True``, packed pages are copied asynchronously into a pinned host
    staging buffer on the pack stream before returning host pointers (used when the offload
    store is decoupled from the accelerator transport backend, e.g. Ascend URMA + Mooncake Store).

    Each pool reuses one staging buffer; finish reading returned pointers before
    calling ``pack_pages`` again on the same pool or calling ``close()``.
    """

    def __init__(
        self,
        pools: list[KVPoolSpec],
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        max_pages: int | dict[str, int] = 64,
        max_staging_bytes: int | None = _DEFAULT_MAX_STAGING_BYTES,
        host_staging: bool = False,
        register_memory: RegisterFn | None = None,
        unregister_memory: UnregisterFn | None = None,
    ) -> None:
        if not pools:
            raise ValueError("PagePacker requires at least one KVPoolSpec")
        if tp_size <= 0 or not (0 <= tp_rank < tp_size):
            raise ValueError(f"invalid tp_rank={tp_rank} for tp_size={tp_size}")
        if max_staging_bytes is not None and max_staging_bytes <= 0:
            raise ValueError(f"max_staging_bytes must be positive, got {max_staging_bytes}")

        device = require_accelerator(pools[0].device, "PagePacker")

        pool_names = tuple(pool.name for pool in pools)
        if len(set(pool_names)) != len(pool_names):
            raise ValueError("duplicate pool name in PagePacker")
        resolved_max_pages = (
            normalize_pool_map(pool_names, max_pages, context="PagePacker max_pages")
            if isinstance(max_pages, dict)
            else max_pages
        )

        self._pool_specs: dict[str, KVPoolSpec] = {}
        self._pool_max_pages: dict[str, int] = {}
        for pool in pools:
            if pool.device != device:
                raise ValueError(f"pool {pool.name!r} is on {pool.device}, expected {device}")
            self._pool_specs[pool.name] = pool
            self._pool_max_pages[pool.name] = resolve_pool_pack_pages(
                pool, tp_size, resolved_max_pages, max_staging_bytes=max_staging_bytes
            )

        self._tp_size = tp_size
        self._tp_rank = tp_rank
        self._max_pages = max(self._pool_max_pages.values())
        self._host_staging = bool(host_staging)
        self._register_memory = register_memory
        self._unregister_memory = unregister_memory
        self._device = device
        self._dev_mod = device_module(device)
        self._stream = self._dev_mod.Stream(device=device)
        self._lock = threading.Lock()
        self._closed = False
        self._staging: dict[str, _KVPoolStaging] = {}

    @property
    def max_pages(self) -> int:
        return self._max_pages

    def pool_max_pages(self, pool_name: str) -> int:
        """Maximum pages accepted in a single ``pack_pages`` call for ``pool_name``."""
        if pool_name not in self._pool_max_pages:
            raise KeyError(f"unknown pool {pool_name!r}")
        return self._pool_max_pages[pool_name]

    def page_object_bytes(self, pool_name: str) -> int:
        """Pure metadata query returning the packed byte size of one page (no allocation)."""
        pool = self._pool_specs.get(pool_name)
        if pool is None:
            raise KeyError(f"unknown pool {pool_name!r}")
        return compute_packed_page_layout(pool, self._tp_size).page_object_bytes

    def pack_pages(
        self,
        pool_name: str,
        src_page_ids: torch.Tensor,
        ready_event: DeviceEvent | None = None,
    ) -> tuple[list[int], list[int]]:
        """Pack scattered device page IDs into the pool's registered staging buffer."""
        if src_page_ids.ndim != 1 or src_page_ids.dtype != torch.int64:
            raise ValueError("src_page_ids must be a 1D int64 tensor of page IDs")
        num_pages = int(src_page_ids.numel())

        with self._lock:
            if self._closed:
                raise RuntimeError("PagePacker is closed")
            if pool_name not in self._pool_specs:
                raise KeyError(f"unknown pool {pool_name!r}")
            if num_pages == 0:
                return [], []
            pool_cap = self._pool_max_pages[pool_name]
            if num_pages > pool_cap:
                raise ValueError(
                    f"num_pages ({num_pages}) exceeds PagePacker capacity ({pool_cap}) "
                    f"for pool {pool_name!r}"
                )

            state = self._get_or_allocate_staging(pool_name)
            kernels = load_kernels(self._device.type)
            caller_stream = self._dev_mod.current_stream(self._device)
            with self._dev_mod.stream(self._stream):
                if ready_event is not None:
                    self._stream.wait_event(ready_event)
                else:
                    self._stream.wait_stream(caller_stream)
                page_ids = (
                    src_page_ids
                    if src_page_ids.device == self._device and src_page_ids.is_contiguous()
                    else src_page_ids.to(device=self._device, non_blocking=True).contiguous()
                )
                for ptrs, full_bytes, staging in zip(
                    state.buf_ptrs, state.full_page_bytes, state.buf_staging
                ):
                    kernels.gather_paged_to_contiguous(
                        ptrs,
                        page_ids,
                        staging[:num_pages],
                        full_bytes,
                        state.shard_index,
                    )
                if state.unified_staging is not None:
                    offset = 0
                    dst = state.unified_staging[:num_pages]
                    for staging in state.buf_staging:
                        buf_bytes = staging.size(1) * staging.size(2)
                        dst[:, offset : offset + buf_bytes].copy_(
                            staging[:num_pages].view(num_pages, buf_bytes)
                        )
                        offset += buf_bytes
                if state.host_staging is not None:
                    src = (
                        state.unified_staging[:num_pages]
                        if state.unified_staging is not None
                        else state.buf_staging[0][:num_pages].view(
                            num_pages, state.page_object_bytes
                        )
                    )
                    state.host_staging[:num_pages].copy_(src, non_blocking=True)

            # Ensure device writes (and optional D2H copy) are visible before handing raw pointers.
            self._stream.synchronize()

            base_ptr = state.registered_ptr
            obj_bytes = state.page_object_bytes

        ptrs = [base_ptr + idx * obj_bytes for idx in range(num_pages)]
        sizes = [obj_bytes] * num_pages
        return ptrs, sizes

    def close(self) -> None:
        """Drain pack stream and unregister all allocated staging memory regions."""
        first_error: Exception | None = None
        with self._lock:
            if self._closed:
                return
            self._closed = True
            allocated = list(self._staging.values())
            self._staging.clear()
            try:
                self._stream.synchronize()
            except Exception as exc:
                first_error = exc

        if self._unregister_memory is not None:
            for state in allocated:
                try:
                    self._unregister_memory(state.registered_ptr)
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self) -> PagePacker:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _get_or_allocate_staging(self, pool_name: str) -> _KVPoolStaging:
        """Requires ``self._lock``."""
        state = self._staging.get(pool_name)
        if state is None:
            state = self._allocate_pool_staging(self._pool_specs[pool_name])
            self._staging[pool_name] = state
        return state

    def _allocate_pool_staging(self, pool: KVPoolSpec) -> _KVPoolStaging:
        is_sharded, num_shards = pool.resolve_sharding(self._tp_size)
        shard_index = self._tp_rank if is_sharded else 0
        pool_cap = self._pool_max_pages[pool.name]

        buf_ptrs: list[torch.Tensor] = []
        full_page_bytes_list: list[int] = []
        buf_staging: list[torch.Tensor] = []
        page_object_bytes = 0

        with self._dev_mod.stream(self._stream):
            for idx, buf in enumerate(pool.buffers):
                validate_packed_buffer(pool.name, idx, buf, "PagePacker")
                full_bytes = buf.full_page_bytes
                shard_bytes = compute_shard_bytes(full_bytes, num_shards)
                ptrs = torch.tensor(
                    [t.data_ptr() for t in buf.layer_tensors],
                    dtype=torch.int64,
                    device=self._device,
                )
                staging = torch.empty(
                    (pool_cap, buf.num_physical_layers, shard_bytes),
                    dtype=torch.uint8,
                    device=self._device,
                )
                buf_ptrs.append(ptrs)
                full_page_bytes_list.append(full_bytes)
                buf_staging.append(staging)
                page_object_bytes += buf.num_physical_layers * shard_bytes

        if len(pool.buffers) == 1:
            unified_staging = None
            device_export = buf_staging[0]
        else:
            unified_staging = torch.empty(
                (pool_cap, page_object_bytes),
                dtype=torch.uint8,
                device=self._device,
            )
            device_export = unified_staging

        if self._host_staging:
            with self._dev_mod.device(self._device):
                host_staging = torch.empty(
                    (pool_cap, page_object_bytes),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
            export_tensor = host_staging
        else:
            host_staging = None
            export_tensor = device_export

        registered_ptr = export_tensor.data_ptr()
        if self._register_memory is not None:
            self._register_memory(registered_ptr, export_tensor.numel())

        return _KVPoolStaging(
            shard_index=shard_index,
            buf_ptrs=buf_ptrs,
            full_page_bytes=full_page_bytes_list,
            buf_staging=buf_staging,
            unified_staging=unified_staging,
            host_staging=host_staging,
            page_object_bytes=page_object_bytes,
            registered_ptr=registered_ptr,
        )


def resolve_pool_pack_pages(
    pool: KVPoolSpec,
    tp_size: int,
    max_pages: int | dict[str, int],
    *,
    max_staging_bytes: int | None = _DEFAULT_MAX_STAGING_BYTES,
) -> int:
    """Resolve per-pool staging page count; explicit dict caps bypass ``max_staging_bytes``."""
    if isinstance(max_pages, dict):
        if pool.name not in max_pages:
            raise KeyError(f"missing pool {pool.name!r} in max_pages")
        cap = int(max_pages[pool.name])
        if cap <= 0:
            raise ValueError(f"max_pages[{pool.name!r}] must be positive, got {cap}")
        return cap
    cap = int(max_pages)
    if cap <= 0:
        raise ValueError(f"max_pages must be positive, got {cap}")
    if max_staging_bytes is None:
        return cap
    obj_bytes = compute_packed_page_layout(pool, tp_size).page_object_bytes
    return max(1, min(cap, max_staging_bytes // obj_bytes))


def compute_packed_page_layout(pool: KVPoolSpec, tp_size: int) -> PackedPageLayout:
    """Compute per-layer byte offsets inside one packed page object (matches ``PagePacker``)."""
    _, num_shards = pool.resolve_sharding(tp_size)

    buf_offsets: list[int] = []
    buf_shard_bytes: list[int] = []
    offset = 0
    for buf in pool.buffers:
        sb = compute_shard_bytes(buf.full_page_bytes, num_shards)
        buf_offsets.append(offset)
        buf_shard_bytes.append(sb)
        offset += buf.num_physical_layers * sb

    layer_slices: list[tuple[tuple[int, int], ...]] = []
    for layer in range(pool.num_layers):
        slices = []
        for b_idx, buf in enumerate(pool.buffers):
            phys = buf.layer_mapping.get(layer)
            if phys is not None:
                sb = buf_shard_bytes[b_idx]
                slices.append((buf_offsets[b_idx] + phys * sb, sb))
        layer_slices.append(tuple(slices))

    return PackedPageLayout(page_object_bytes=offset, layer_slices=tuple(layer_slices))


@dataclass
class _KVPoolStaging:
    shard_index: int
    buf_ptrs: list[torch.Tensor]  # [num_buffers], each int64 device [num_phys_layers]
    full_page_bytes: list[int]
    buf_staging: list[torch.Tensor]  # each uint8 device [max_pages, num_phys_layers, shard_bytes]
    unified_staging: torch.Tensor | None  # non-None when len(buffers) > 1
    host_staging: torch.Tensor | None  # non-None when host_staging=True
    page_object_bytes: int
    registered_ptr: int
