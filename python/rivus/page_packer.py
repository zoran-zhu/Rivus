"""GPU fragmented-page packer into pre-allocated RDMA-registered staging buffers."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import torch

from rivus.kernels import load_kernels
from rivus.kv_spec import (
    SHARD_ALIGNMENT_BYTES,
    KVPoolSpec,
    RegisterFn,
    UnregisterFn,
    compute_shard_bytes,
)


@dataclass
class _KVPoolStaging:
    device: torch.device
    shard_index: int
    buf_ptrs: list[torch.Tensor]  # [num_buffers], each int64 CUDA [num_phys_layers]
    full_page_bytes: list[int]
    buf_staging: list[torch.Tensor]  # each uint8 CUDA [max_pages, num_phys_layers, shard_bytes]
    unified_staging: torch.Tensor | None  # non-None when len(buffers) > 1
    page_object_bytes: int
    registered_ptr: int


class PagePacker:
    """Packs scattered GPU KV pages into lazily allocated, MR-registered GPU staging.

    Each pool reuses one staging buffer; finish reading returned pointers before
    calling ``pack_pages`` again on the same pool or calling ``close()``.
    """

    def __init__(
        self,
        pools: list[KVPoolSpec],
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        max_pages: int = 64,
        register_memory: RegisterFn | None = None,
        unregister_memory: UnregisterFn | None = None,
    ) -> None:
        if not pools:
            raise ValueError("PagePacker requires at least one KVPoolSpec")
        if tp_size <= 0 or not (0 <= tp_rank < tp_size):
            raise ValueError(f"invalid tp_rank={tp_rank} for tp_size={tp_size}")
        if max_pages <= 0:
            raise ValueError(f"max_pages must be positive, got {max_pages}")

        device = pools[0].device
        if device.type != "cuda":
            raise ValueError(f"PagePacker requires CUDA tensors, got device {device}")

        self._pool_specs: dict[str, KVPoolSpec] = {}
        for pool in pools:
            if pool.name in self._pool_specs:
                raise ValueError(f"duplicate pool name {pool.name!r}")
            if pool.device != device:
                raise ValueError(f"pool {pool.name!r} is on {pool.device}, expected {device}")
            self._pool_specs[pool.name] = pool

        self._tp_size = tp_size
        self._tp_rank = tp_rank
        self._max_pages = max_pages
        self._register_memory = register_memory
        self._unregister_memory = unregister_memory
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._lock = threading.Lock()
        self._closed = False
        self._staging: dict[str, _KVPoolStaging] = {}

    def _allocate_pool_staging(self, pool: KVPoolSpec) -> _KVPoolStaging:
        is_sharded, num_shards = pool.resolve_sharding(self._tp_size)
        shard_index = self._tp_rank if is_sharded else 0

        buf_ptrs: list[torch.Tensor] = []
        full_page_bytes_list: list[int] = []
        buf_staging: list[torch.Tensor] = []
        page_object_bytes = 0

        for idx, buf in enumerate(pool.buffers):
            if not buf.is_packed_contiguous:
                raise ValueError(
                    f"pool {pool.name!r} buffer {idx} must be tightly packed "
                    f"(row_stride_bytes == row_bytes) for PagePacker"
                )
            full_bytes = buf.full_page_bytes
            if full_bytes % SHARD_ALIGNMENT_BYTES != 0:
                raise ValueError(
                    f"pool {pool.name!r} buffer {idx} full_page_bytes ({full_bytes}) "
                    f"must be a multiple of {SHARD_ALIGNMENT_BYTES}"
                )
            shard_bytes = compute_shard_bytes(full_bytes, num_shards)
            ptrs = torch.tensor(
                [t.data_ptr() for t in buf.layer_tensors],
                dtype=torch.int64,
                device=pool.device,
            )
            staging = torch.empty(
                (self._max_pages, buf.num_physical_layers, shard_bytes),
                dtype=torch.uint8,
                device=pool.device,
            )
            buf_ptrs.append(ptrs)
            full_page_bytes_list.append(full_bytes)
            buf_staging.append(staging)
            page_object_bytes += buf.num_physical_layers * shard_bytes

        if len(pool.buffers) == 1:
            unified_staging = None
            export_tensor = buf_staging[0]
        else:
            unified_staging = torch.empty(
                (self._max_pages, page_object_bytes),
                dtype=torch.uint8,
                device=pool.device,
            )
            export_tensor = unified_staging

        registered_ptr = export_tensor.data_ptr()
        if self._register_memory is not None:
            self._register_memory(registered_ptr, export_tensor.numel())

        return _KVPoolStaging(
            device=pool.device,
            shard_index=shard_index,
            buf_ptrs=buf_ptrs,
            full_page_bytes=full_page_bytes_list,
            buf_staging=buf_staging,
            unified_staging=unified_staging,
            page_object_bytes=page_object_bytes,
            registered_ptr=registered_ptr,
        )

    def _get_or_allocate_staging(self, pool_name: str) -> _KVPoolStaging:
        """Requires ``self._lock``."""
        state = self._staging.get(pool_name)
        if state is None:
            state = self._allocate_pool_staging(self._pool_specs[pool_name])
            self._staging[pool_name] = state
        return state

    def max_pages(self, pool_name: str) -> int:
        if pool_name not in self._pool_specs:
            raise KeyError(f"unknown pool {pool_name!r}")
        return self._max_pages

    def page_object_bytes(self, pool_name: str) -> int:
        """Pure metadata query returning the packed byte size of one page (no allocation)."""
        pool = self._pool_specs.get(pool_name)
        if pool is None:
            raise KeyError(f"unknown pool {pool_name!r}")
        _, num_shards = pool.resolve_sharding(self._tp_size)
        return sum(
            buf.num_physical_layers * compute_shard_bytes(buf.full_page_bytes, num_shards)
            for buf in pool.buffers
        )

    def pack_pages(
        self,
        pool_name: str,
        src_page_ids: torch.Tensor,
        ready_event: torch.cuda.Event | None = None,
    ) -> tuple[list[int], list[int]]:
        """Pack scattered GPU page IDs into the pool's registered staging buffer."""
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
            if num_pages > self._max_pages:
                raise ValueError(
                    f"num_pages ({num_pages}) exceeds PagePacker capacity ({self._max_pages}) "
                    f"for pool {pool_name!r}"
                )

            state = self._get_or_allocate_staging(pool_name)
            kernels = load_kernels()
            with torch.cuda.stream(self._stream):
                if ready_event is not None:
                    self._stream.wait_event(ready_event)
                page_ids = (
                    src_page_ids
                    if src_page_ids.device == state.device and src_page_ids.is_contiguous()
                    else src_page_ids.to(device=state.device, dtype=torch.int64, non_blocking=True)
                    .contiguous()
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

            # Ensure GPU writes are visible before handing raw pointers to RDMA / Mooncake.
            self._stream.synchronize()

            base_ptr = state.registered_ptr
            obj_bytes = state.page_object_bytes

        ptrs = [base_ptr + idx * obj_bytes for idx in range(num_pages)]
        sizes = [obj_bytes] * num_pages
        return ptrs, sizes

    def close(self) -> None:
        """Drain pack stream and unregister all allocated GPU staging memory regions."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            allocated = list(self._staging.values())
            self._staging.clear()
            self._stream.synchronize()

        first_error: Exception | None = None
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
