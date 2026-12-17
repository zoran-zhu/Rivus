"""Layer-wise GPU-direct prefix receiver with ring-slot credit flow control."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rivus.kernels import load_kernels
from rivus.kv_spec import (
    SHARD_ALIGNMENT_BYTES,
    KVBuffer,
    KVPoolSpec,
    RegisterFn,
    UnregisterFn,
    align_up,
    compute_shard_bytes,
)
from rivus.policy import ForwardBatchMeta, RatePolicy, UnlimitedRatePolicy

logger = logging.getLogger(__name__)

DOORBELL_ERROR: int = 0xFFFFFFFFFFFFFFFF
# Cap scatter CTAs on small loads to avoid contending with concurrent forward kernels.
_TOKENS_PER_SCATTER_BLOCK: int = 64

# Pin undrained buffers in memory so GC never frees physical pages under live RDMA writes.
_QUARANTINED_BUFFERS: list[torch.Tensor] = []


@dataclass(frozen=True)
class PrefixSource:
    """Pairs ``SourcePages`` with optional per-component destination page ordinals."""

    pages: Any
    dst_page_positions: dict[int, list[int]] | None = None


@dataclass(frozen=True)
class PrefixRingConfig:
    """Sizing and flow-control tuning for ``PrefixReceiver``'s GPU receive ring."""

    ring_bytes: int = 64 * 1024 * 1024
    ring_slots: int = 4
    max_sources: int = 16
    max_pages: int = 4096
    scatter_blocks: int = 32
    transfer_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if self.ring_slots <= 0:
            raise ValueError(f"ring_slots must be positive, got {self.ring_slots}")
        if self.ring_bytes < self.ring_slots * SHARD_ALIGNMENT_BYTES:
            raise ValueError(
                f"ring_bytes ({self.ring_bytes}) is too small for {self.ring_slots} slots"
            )
        if self.max_sources <= 0 or self.max_pages <= 0 or self.scatter_blocks <= 0:
            raise ValueError("max_sources, max_pages, and scatter_blocks must be positive")
        if self.transfer_timeout_s <= 0:
            raise ValueError(
                f"transfer_timeout_s must be positive, got {self.transfer_timeout_s}"
            )


@dataclass(frozen=True)
class _RegionInfo:
    region_index: int
    pool_name: str
    buffer: KVBuffer
    index_divisor: int
    shard_page_bytes: int


@dataclass
class _OpenedSession:
    source_rpc_addr: str
    session_id: int
    layer_offsets: list[int]
    layer_bytes: list[int]


def _is_drained_end_session_error(exc: BaseException) -> bool:
    """True when C++ EndSession drained the session before returning its terminal failure."""
    code = getattr(exc, "code", None)
    if code is None:
        return False
    try:
        from rivus import _C

        return code in (
            _C.ErrorCode.CANCELLED,
            _C.ErrorCode.TRANSFER_FAILED,
            _C.ErrorCode.NOT_FOUND,
        )
    except ImportError:
        return False


class PrefixLoadHandle:
    """Opaque handle tracking one in-flight layer-wise prefix load."""

    def __init__(
        self,
        *,
        num_layers: int,
        sources: list[Any],
        dst_page_positions: list[dict[int, list[int]] | None],
        dst_token_indices: dict[str, torch.Tensor],
        batch_meta: ForwardBatchMeta | None,
        indices_ready_event: torch.cuda.Event,
        num_pages_by_pool: dict[str, int],
        max_num_pages: int,
    ) -> None:
        self._num_layers = num_layers
        self._sources = sources
        self._dst_page_positions = dst_page_positions
        self._dst_token_indices = dst_token_indices
        self._batch_meta = batch_meta
        self._indices_ready_event = indices_ready_event
        self._num_pages_by_pool = num_pages_by_pool
        self._max_num_pages = max_num_pages

        self._layer_ready = [threading.Event() for _ in range(num_layers)]
        self._layer_events: list[torch.cuda.Event | None] = [None] * num_layers
        self._layer_arrived = [threading.Event() for _ in range(num_layers)]
        self._layer_consumed = [threading.Event() for _ in range(num_layers)]
        self._done = threading.Event()
        self._cancelled = threading.Event()
        self._error: BaseException | None = None
        self._sessions: list[_OpenedSession] = []
        self._slot_tables: list[tuple[torch.Tensor, ...]] = []
        self._page_table_tensors: tuple[torch.Tensor, ...] = ()
        self._page_tables_ready: torch.cuda.Event | None = None
        self._scatter_blocks = 1
        self._layer_bytes: list[int] = []
        self._ring_slot_bytes = 0
        self._next_sharded_layer = 0
        self._first_layer_begin_ns = 0
        self._first_layer_end_ns = 0
        self._first_layer_recorded = threading.Event()
        self._rate_applied = False
        self._layer0_start_event: torch.cuda.Event | None = None
        self._restore_ms = 0.0
        self._startup_wait_ms = 0.0

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def error(self) -> BaseException | None:
        return self._error


class PrefixReceiver:
    """Layer-wise prefix receive ring, credit flow control, and GPU scatter worker."""

    def __init__(
        self,
        pools: list[KVPoolSpec],
        *,
        receiver_endpoint: str,
        rail_hint: str = "",
        local_runtime: Any = None,
        local_rpc_addr: str = "",
        rpc_client_factory: Callable[[str], Any] | None = None,
        tp_group: Any = None,
        rate_policy: RatePolicy | None = None,
        ring_config: PrefixRingConfig | None = None,
        register_gpu_memory: RegisterFn | None = None,
        unregister_gpu_memory: UnregisterFn | None = None,
        register_host_memory: RegisterFn | None = None,
        unregister_host_memory: UnregisterFn | None = None,
    ) -> None:
        if not pools:
            raise ValueError("PrefixReceiver requires at least one KVPoolSpec")

        self._cfg = ring_config if ring_config is not None else PrefixRingConfig()
        self._pools = list(pools)
        self._receiver_endpoint = receiver_endpoint
        self._rail_hint = rail_hint
        self._local_runtime = local_runtime
        self._local_rpc_addr = local_rpc_addr
        self._rpc_client_factory = rpc_client_factory
        self._tp_group = tp_group
        self._rate_policy: RatePolicy = rate_policy or UnlimitedRatePolicy()
        self._register_gpu_memory = register_gpu_memory
        self._unregister_gpu_memory = unregister_gpu_memory
        self._register_host_memory = register_host_memory
        self._unregister_host_memory = unregister_host_memory

        first = pools[0]
        self._device = first.device
        if self._device.type != "cuda":
            raise ValueError(f"PrefixReceiver requires CUDA tensors, got {self._device}")
        self._num_layers = first.num_layers
        self._page_tokens = first.page_tokens

        self._init_regions(pools, tp_group)
        self._allocate_buffers()

        self._prepare_stream = torch.cuda.Stream(device=self._device)
        self._load_stream = torch.cuda.Stream(device=self._device)
        self._load_queue: queue.Queue[PrefixLoadHandle | None] = queue.Queue()
        self._queue_lock = threading.Lock()
        self._active_handle: PrefixLoadHandle | None = None
        self._active_lock = threading.Lock()
        self._restore_lock = threading.Lock()
        self._rpc_clients: dict[str, Any] = {}
        self._rpc_lock = threading.Lock()
        self._quarantined = False
        self._closed = False
        self._stopped = False
        self._ring_registered = False
        self._flags_registered = False

        self._register_all_mrs()
        self._start_worker()

    def _init_regions(self, pools: list[KVPoolSpec], tp_group: Any) -> None:
        tp_size = 1 if tp_group is None else int(torch.distributed.get_world_size(group=tp_group))
        seen_names: set[str] = set()
        resolved_shards: set[int] = set()
        for pool in pools:
            if pool.name in seen_names:
                raise ValueError(f"duplicate pool name {pool.name!r}")
            if pool.device != self._device:
                raise ValueError(f"pool {pool.name!r} device mismatch: {pool.device}")
            if pool.num_layers != self._num_layers:
                raise ValueError(
                    f"pool {pool.name!r} num_layers ({pool.num_layers}) != {self._num_layers}"
                )
            if pool.page_tokens != self._page_tokens:
                raise ValueError(
                    f"pool {pool.name!r} page_tokens ({pool.page_tokens}) != {self._page_tokens}"
                )
            _, num_shards = pool.resolve_sharding(tp_size)
            resolved_shards.add(num_shards)
            seen_names.add(pool.name)

        if len(resolved_shards) != 1:
            raise ValueError(
                "all pools in a PrefixReceiver must resolve to the same num_shards; "
                f"got {sorted(resolved_shards)}"
            )
        self._num_shards = next(iter(resolved_shards))

        self._regions: list[_RegionInfo] = []
        for pool in pools:
            for b_idx, buf in enumerate(pool.buffers):
                shard_bytes = compute_shard_bytes(buf.full_page_bytes, self._num_shards)
                if self._num_shards > 1 and buf.full_page_bytes % SHARD_ALIGNMENT_BYTES != 0:
                    raise ValueError(
                        f"tp_sharded pool {pool.name!r} buffer {b_idx} full_page_bytes "
                        f"({buf.full_page_bytes}) must be a multiple of {SHARD_ALIGNMENT_BYTES}"
                    )
                self._regions.append(
                    _RegionInfo(
                        region_index=len(self._regions),
                        pool_name=pool.name,
                        buffer=buf,
                        index_divisor=self._page_tokens // buf.rows_per_page,
                        shard_page_bytes=shard_bytes,
                    )
                )

        self._num_regions = len(self._regions)
        self._active_regions_by_layer: list[tuple[int, ...]] = [
            tuple(r.region_index for r in self._regions if layer in r.buffer.layer_mapping)
            for layer in range(self._num_layers)
        ]

        self._region_meta: list[torch.Tensor] = []
        for layer in range(self._num_layers):
            rows = []
            for r in self._regions:
                phys = r.buffer.layer_mapping.get(layer)
                if phys is None:
                    rows.append([0, 0, 0, 0, 1])
                else:
                    tensor = r.buffer.layer_tensors[phys]
                    rows.append(
                        [
                            tensor.data_ptr(),
                            r.buffer.row_stride_bytes,
                            r.buffer.row_bytes,
                            r.buffer.rows_per_page,
                            r.index_divisor,
                        ]
                    )
            self._region_meta.append(torch.tensor(rows, dtype=torch.int64, device=self._device))

    def _allocate_buffers(self) -> None:
        ring_slots = self._cfg.ring_slots
        self._slot_capacity_bytes = (
            (self._cfg.ring_bytes // ring_slots) // SHARD_ALIGNMENT_BYTES
        ) * SHARD_ALIGNMENT_BYTES
        if self._slot_capacity_bytes == 0:
            raise ValueError("ring_bytes per slot is zero after 16-byte alignment")
        self._ring = torch.empty(
            self._slot_capacity_bytes * ring_slots,
            dtype=torch.uint8,
            device=self._device,
        )
        self._gather_ring: torch.Tensor | None = (
            torch.empty(
                self._slot_capacity_bytes * ring_slots * self._num_shards,
                dtype=torch.uint8,
                device=self._device,
            )
            if self._num_shards > 1
            else None
        )

        # Pinned host flags: [max_sources, num_layers + ring_slots] + 64B warmup slot.
        self._flag_stride = self._num_layers + ring_slots
        max_sources = self._cfg.max_sources
        total_flag_u64 = max_sources * self._flag_stride + 8
        self._flags_backing = torch.zeros(total_flag_u64, dtype=torch.int64, pin_memory=True)
        self._flags_u64 = (
            self._flags_backing[: max_sources * self._flag_stride]
            .numpy()
            .view(np.uint64)
            .reshape(max_sources, self._flag_stride)
        )
        self._flags_base_ptr = self._flags_backing.data_ptr()
        self._warmup_addr = self._flags_base_ptr + max_sources * self._flag_stride * 8

        # Pre-allocate CPU/GPU page tables and destination index tables (zero per-load alloc).
        distinct_patterns = max(1, len(set(self._active_regions_by_layer)))
        table_entries = ring_slots * self._cfg.max_pages * self._num_regions
        self._page_tables_cpu = torch.zeros(
            (distinct_patterns, table_entries), dtype=torch.int64, pin_memory=True
        )
        self._page_tables_gpu = torch.zeros(
            (distinct_patterns, table_entries), dtype=torch.int64, device=self._device
        )
        self._dst_index_tables_cpu = torch.zeros(
            (self._num_regions, 2), dtype=torch.int64, pin_memory=True
        )
        self._dst_index_tables_gpu = torch.zeros(
            (self._num_regions, 2), dtype=torch.int64, device=self._device
        )

    def _register_all_mrs(self) -> None:
        try:
            if self._register_gpu_memory is not None:
                self._register_gpu_memory(self._ring.data_ptr(), self._ring.numel())
                self._ring_registered = True
            if self._register_host_memory is not None:
                self._register_host_memory(
                    self._flags_base_ptr, self._flags_backing.numel() * 8
                )
                self._flags_registered = True
        except Exception:
            self._unregister_all_mrs()
            raise

    def _start_worker(self) -> None:
        self._worker_ready = threading.Event()
        self._worker_error: BaseException | None = None
        self._worker = threading.Thread(
            target=self._load_loop,
            name="rivus-prefix-load",
            daemon=True,
        )
        self._worker.start()
        while not self._worker_ready.wait(0.05):
            if not self._worker.is_alive():
                err = self._worker_error
                self._unregister_all_mrs()
                raise RuntimeError("Rivus prefix load worker failed during startup") from err

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_shards(self) -> int:
        return self._num_shards

    @property
    def ring_slots(self) -> int:
        return self._cfg.ring_slots

    @property
    def ring_base_addr(self) -> int:
        return self._ring.data_ptr()

    @property
    def flags_base_addr(self) -> int:
        return self._flags_base_ptr

    @property
    def quarantined(self) -> bool:
        return self._quarantined

    def check_health(self) -> None:
        if self._closed:
            raise RuntimeError("PrefixReceiver is closed")
        if self._quarantined:
            raise RuntimeError("PrefixReceiver is quarantined due to undrained source DMA")
        if not self._worker.is_alive():
            raise RuntimeError("Rivus prefix load worker thread is not running")

    def _wait_event(
        self, event: threading.Event, handle: PrefixLoadHandle, *, break_on_done: bool = True
    ) -> None:
        while not event.wait(0.05):
            if break_on_done and handle._done.is_set():
                return
            if not self._worker.is_alive():
                raise RuntimeError("Rivus prefix load worker stopped unexpectedly")

    def start_load(
        self,
        sources: Sequence[Any],
        dst_token_indices: dict[str, torch.Tensor],
        batch_meta: ForwardBatchMeta | None = None,
    ) -> PrefixLoadHandle:
        """Enqueue a layer-wise prefix load accepting ``SourcePages`` or ``PrefixSource``."""
        self.check_health()
        if not sources:
            raise ValueError("sources must not be empty")
        if len(sources) > self._cfg.max_sources:
            raise ValueError(
                f"len(sources) ({len(sources)}) exceeds max_sources ({self._cfg.max_sources})"
            )

        raw_sources: list[Any] = []
        dst_positions: list[dict[int, list[int]] | None] = []
        for src_idx, item in enumerate(sources):
            src = item.pages if isinstance(item, PrefixSource) else item
            pos = item.dst_page_positions if isinstance(item, PrefixSource) else None
            if src.layout.num_layers != self._num_layers:
                raise ValueError(
                    f"source[{src_idx}] num_layers ({src.layout.num_layers}) != "
                    f"receiver num_layers ({self._num_layers})"
                )
            raw_sources.append(src)
            dst_positions.append(pos)

        num_pages_by_pool: dict[str, int] = {}
        prepared_indices: dict[str, torch.Tensor] = {}
        for pool in self._pools:
            if pool.name not in dst_token_indices:
                raise KeyError(f"missing dst_token_indices for pool {pool.name!r}")
            idx_tensor = dst_token_indices[pool.name]
            if idx_tensor.ndim != 1 or idx_tensor.dtype != torch.int64:
                raise ValueError(f"dst_token_indices[{pool.name!r}] must be a 1D int64 tensor")
            if int(idx_tensor.numel()) % self._page_tokens != 0:
                raise ValueError(
                    f"dst_token_indices[{pool.name!r}] length ({idx_tensor.numel()}) "
                    f"must be a multiple of page_tokens ({self._page_tokens})"
                )
            n_pages = int(idx_tensor.numel()) // self._page_tokens
            if n_pages > self._cfg.max_pages:
                raise ValueError(
                    f"pool {pool.name!r} num_pages ({n_pages}) exceeds "
                    f"max_pages ({self._cfg.max_pages})"
                )
            num_pages_by_pool[pool.name] = n_pages
            prepared_indices[pool.name] = (
                idx_tensor
                if idx_tensor.device == self._device and idx_tensor.is_contiguous()
                else idx_tensor.to(device=self._device, dtype=torch.int64, non_blocking=True)
                .contiguous()
            )

        indices_ready = torch.cuda.Event()
        indices_ready.record(torch.cuda.current_stream(self._device))

        handle = PrefixLoadHandle(
            num_layers=self._num_layers,
            sources=raw_sources,
            dst_page_positions=dst_positions,
            dst_token_indices=prepared_indices,
            batch_meta=batch_meta,
            indices_ready_event=indices_ready,
            num_pages_by_pool=num_pages_by_pool,
            max_num_pages=max(num_pages_by_pool.values(), default=0),
        )
        with self._queue_lock:
            self.check_health()
            self._load_queue.put(handle)
        return handle

    def wait_layer(self, handle: PrefixLoadHandle, layer: int) -> None:
        """Order the current CUDA stream after ``layer`` has been scattered into KV pools."""
        if not (0 <= layer < handle.num_layers):
            raise ValueError(f"layer {layer} out of range [0, {handle.num_layers})")

        if self._num_shards == 1:
            self._wait_event(handle._layer_ready[layer], handle)
            if handle._error is not None:
                raise handle._error
            event = handle._layer_events[layer]
            if event is not None:
                torch.cuda.current_stream(self._device).wait_event(event)
            return

        # Submit on the forward thread so NCCL collectives stay ordered with forward.
        while handle._next_sharded_layer <= layer:
            cur = handle._next_sharded_layer
            self._wait_event(handle._layer_arrived[cur], handle)
            if handle._error is not None:
                raise handle._error
            if handle._cancelled.is_set():
                raise RuntimeError(f"Rivus load cancelled before layer {cur}")

            with self._restore_lock:
                if self._closed:
                    self.cancel_load(handle)
                    raise RuntimeError("PrefixReceiver closed during wait_layer")
                try:
                    event = self._restore_layer_on_stream(handle, cur)
                except BaseException:
                    self.cancel_load(handle)
                    raise
                handle._layer_events[cur] = event
                handle._layer_consumed[cur].set()
                handle._next_sharded_layer = cur + 1

        event = handle._layer_events[layer]
        if event is not None:
            torch.cuda.current_stream(self._device).wait_event(event)

    def cancel_load(self, handle: PrefixLoadHandle) -> None:
        """Request early cancellation of an in-flight prefix load."""
        handle._cancelled.set()
        for ev in handle._layer_consumed:
            ev.set()

    def finish_load(self, handle: PrefixLoadHandle) -> None:
        """Wait for all remote sessions and GPU scatter work for ``handle`` to drain."""
        if self._num_shards > 1 and not handle._done.is_set():
            if handle._next_sharded_layer < handle.num_layers:
                self.cancel_load(handle)
        self._wait_event(handle._done, handle, break_on_done=False)
        if handle._error is not None and not handle._cancelled.is_set():
            raise handle._error

    def on_first_layer_begin(
        self, handle: PrefixLoadHandle, batch_meta: ForwardBatchMeta
    ) -> None:
        """Optional timing hook used when a compute-aware ``RatePolicy`` is active."""
        handle._batch_meta = batch_meta
        handle._first_layer_begin_ns = time.perf_counter_ns()

    def on_first_layer_end(self, handle: PrefixLoadHandle) -> None:
        """Optional timing hook used when a compute-aware ``RatePolicy`` is active."""
        handle._first_layer_end_ns = time.perf_counter_ns()
        handle._first_layer_recorded.set()

    def _is_local_source(self, source_rpc_addr: str) -> bool:
        if self._local_runtime is None:
            return False
        return (
            source_rpc_addr == ""
            or source_rpc_addr == "local"
            or (self._local_rpc_addr != "" and source_rpc_addr == self._local_rpc_addr)
        )

    def _source_client(self, source_rpc_addr: str) -> Any:
        if self._is_local_source(source_rpc_addr):
            return self._local_runtime
        with self._rpc_lock:
            client = self._rpc_clients.get(source_rpc_addr)
            if client is not None:
                return client
            if self._rpc_client_factory is not None:
                client = self._rpc_client_factory(source_rpc_addr)
            else:
                from rivus import _C

                client = _C.RpcClient(source_rpc_addr)
            self._rpc_clients[source_rpc_addr] = client
            return client

    def _end_source_session(self, source_rpc_addr: str, session_id: int) -> bool:
        try:
            self._source_client(source_rpc_addr).end_session(session_id)
            return True
        except Exception as exc:
            if _is_drained_end_session_error(exc):
                logger.info(
                    "Rivus: end_session(%s, sid=%d) drained with terminal status: %s",
                    source_rpc_addr,
                    session_id,
                    exc,
                )
                return True
            logger.error(
                "Rivus: end_session(%s, sid=%d) failed to confirm drain: %s",
                source_rpc_addr,
                session_id,
                exc,
            )
            return False

    def _load_loop(self) -> None:
        try:
            torch.cuda.set_device(self._device)
            self._warmup_scatter_kernel()
        except BaseException as exc:
            self._worker_error = exc
            self._worker_ready.set()
            return

        self._worker_ready.set()
        while True:
            handle = self._load_queue.get()
            if handle is None:
                break
            with self._active_lock:
                self._active_handle = handle
            try:
                self._run_load_task(handle)
            finally:
                with self._active_lock:
                    self._active_handle = None
        self._stopped = True

    def _warmup_scatter_kernel(self) -> None:
        kernels = load_kernels()
        with torch.cuda.stream(self._load_stream):
            src = torch.zeros((self._num_regions, 16), dtype=torch.uint8, device=self._device)
            dst = torch.zeros_like(src)
            ptrs = torch.tensor(
                [[src[i].data_ptr() for i in range(self._num_regions)]],
                dtype=torch.int64,
                device=self._device,
            )
            indices = torch.zeros(1, dtype=torch.int64, device=self._device)
            dst_tables = torch.tensor(
                [[indices.data_ptr(), 1]] * self._num_regions,
                dtype=torch.int64,
                device=self._device,
            )
            meta = torch.tensor(
                [[dst[i].data_ptr(), 16, 16, 1, 1] for i in range(self._num_regions)],
                dtype=torch.int64,
                device=self._device,
            )
            kernels.scatter_strided_to_paged(ptrs, dst_tables, meta, 1, 1, 1, 0)
        self._load_stream.synchronize()

    def _compute_source_layout(
        self, handle: PrefixLoadHandle
    ) -> tuple[list[list[int]], list[list[int]], list[int], int]:
        num_sources = len(handle._sources)
        source_layer_bytes: list[list[int]] = [
            [0] * self._num_layers for _ in range(num_sources)
        ]
        source_offsets: list[list[int]] = [[0] * self._num_layers for _ in range(num_sources)]
        total_layer_bytes: list[int] = [0] * self._num_layers

        for layer in range(self._num_layers):
            offset = 0
            for src_idx, source in enumerate(handle._sources):
                n_bytes = sum(
                    len(source.layout.components[slc.component].addrs) * slc.slice_bytes
                    for slc in source.layout.layer_layouts[layer].slices
                )
                source_offsets[src_idx][layer] = offset
                source_layer_bytes[src_idx][layer] = n_bytes
                offset = align_up(offset + n_bytes, SHARD_ALIGNMENT_BYTES)
            total_layer_bytes[layer] = offset

        slot_bytes = max(
            SHARD_ALIGNMENT_BYTES,
            align_up(max(total_layer_bytes, default=0), SHARD_ALIGNMENT_BYTES),
        )
        if slot_bytes > self._slot_capacity_bytes:
            raise ValueError(
                f"required ring slot_bytes ({slot_bytes}) exceeds receiver capacity "
                f"({self._slot_capacity_bytes})"
            )
        return source_offsets, source_layer_bytes, total_layer_bytes, slot_bytes

    @staticmethod
    def _resolve_source_positions(handle: PrefixLoadHandle) -> list[dict[int, list[int]]]:
        positions: list[dict[int, list[int]]] = []
        comp_cursors: dict[int, int] = {}
        for source, explicit in zip(handle._sources, handle._dst_page_positions):
            if explicit is not None:
                positions.append(explicit)
                for comp_idx, pos_list in explicit.items():
                    if pos_list:
                        comp_cursors[comp_idx] = max(
                            comp_cursors.get(comp_idx, 0), max(pos_list) + 1
                        )
                continue
            pos_map: dict[int, list[int]] = {}
            for comp_idx, comp_pages in enumerate(source.layout.components):
                start = comp_cursors.get(comp_idx, 0)
                count = len(comp_pages.addrs)
                pos_map[comp_idx] = list(range(start, start + count))
                comp_cursors[comp_idx] = start + count
            positions.append(pos_map)
        return positions

    def _build_pattern_table(
        self,
        handle: PrefixLoadHandle,
        layer: int,
        pat_idx: int,
        positions_by_source: list[dict[int, list[int]]],
        ring_base: int,
        slot_offsets: np.ndarray,
    ) -> torch.Tensor:
        if pat_idx >= self._page_tables_cpu.size(0):
            self._grow_page_table_patterns(pat_idx + 1)

        ring_slots = self._cfg.ring_slots
        shape = (ring_slots, handle._max_num_pages, self._num_regions)
        entries = ring_slots * handle._max_num_pages * self._num_regions
        cpu_table = self._page_tables_cpu[pat_idx, :entries].view(shape)
        gpu_table = self._page_tables_gpu[pat_idx, :entries].view(shape)
        pointers = cpu_table.numpy()
        pointers.fill(0)

        active_regions = self._active_regions_by_layer[layer]
        covered: dict[int, np.ndarray] = {
            r_idx: np.zeros(
                handle._num_pages_by_pool[self._regions[r_idx].pool_name], dtype=bool
            )
            for r_idx in active_regions
        }

        for src_idx, (source, session) in enumerate(zip(handle._sources, handle._sessions)):
            slices = source.layout.layer_layouts[layer].slices
            if len(slices) != len(active_regions):
                raise ValueError(
                    f"source[{src_idx}] layer {layer} has {len(slices)} slices, "
                    f"expected {len(active_regions)} active regions"
                )
            src_base = ring_base + session.layer_offsets[layer]
            slice_offset = 0
            for region_idx, slc in zip(active_regions, slices):
                region = self._regions[region_idx]
                if slc.slice_bytes != region.shard_page_bytes:
                    raise ValueError(
                        f"source[{src_idx}] layer {layer} region {region_idx} "
                        f"slice_bytes ({slc.slice_bytes}) != expected "
                        f"shard_page_bytes ({region.shard_page_bytes})"
                    )
                count = len(source.layout.components[slc.component].addrs)
                if count == 0:
                    continue
                raw_pos = positions_by_source[src_idx].get(slc.component)
                if raw_pos is None or len(raw_pos) != count:
                    raise ValueError(
                        f"source[{src_idx}] component {slc.component} "
                        f"dst_page_positions count does not match addr count ({count})"
                    )
                dst_pos = np.asarray(raw_pos, dtype=np.int64)
                pool_pages = handle._num_pages_by_pool[region.pool_name]
                if np.any(dst_pos < 0) or np.any(dst_pos >= pool_pages):
                    raise ValueError(
                        f"source[{src_idx}] component {slc.component} "
                        f"dst_page_positions out of range [0, {pool_pages})"
                    )
                page_offsets = np.arange(count, dtype=np.int64)[None, :] * slc.slice_bytes
                pointers[:, dst_pos, region_idx] = (
                    src_base + slice_offset + page_offsets + slot_offsets
                )
                covered[region_idx][dst_pos] = True
                slice_offset += count * slc.slice_bytes

        for region_idx, mask in covered.items():
            if mask.size > 0 and not np.all(mask):
                missing = int(np.count_nonzero(~mask))
                raise ValueError(
                    f"layer {layer} region {region_idx} is missing {missing} "
                    f"destination page(s) in source coverage"
                )

        gpu_table.copy_(cpu_table, non_blocking=True)
        return gpu_table

    def _prepare_page_tables(self, handle: PrefixLoadHandle) -> None:
        if handle._max_num_pages == 0:
            handle._page_tables_ready = torch.cuda.Event()
            handle._page_tables_ready.record(self._prepare_stream)
            return

        ring_base = (
            self._gather_ring.data_ptr()
            if self._gather_ring is not None
            else self._ring.data_ptr()
        )
        slot_stride = (
            handle._ring_slot_bytes * self._num_shards
            if self._num_shards > 1
            else handle._ring_slot_bytes
        )
        slot_offsets = np.arange(self._cfg.ring_slots, dtype=np.int64)[:, None] * slot_stride
        positions_by_source = self._resolve_source_positions(handle)

        patterns: dict[Any, torch.Tensor] = {}
        layer_tables: list[torch.Tensor] = []

        with torch.cuda.stream(self._prepare_stream):
            for layer in range(self._num_layers):
                pattern_key = (
                    self._active_regions_by_layer[layer],
                    tuple(
                        (
                            session.layer_offsets[layer],
                            tuple(
                                (slc.component, slc.slice_bytes)
                                for slc in source.layout.layer_layouts[layer].slices
                            ),
                        )
                        for source, session in zip(handle._sources, handle._sessions)
                    ),
                )
                if pattern_key not in patterns:
                    patterns[pattern_key] = self._build_pattern_table(
                        handle,
                        layer,
                        len(patterns),
                        positions_by_source,
                        ring_base,
                        slot_offsets,
                    )
                layer_tables.append(patterns[pattern_key])

            ready = torch.cuda.Event()
            ready.record(self._prepare_stream)

        unique_tables = tuple(patterns.values())
        views = {id(tbl): tuple(tbl.unbind(0)) for tbl in unique_tables}
        handle._page_table_tensors = unique_tables
        handle._slot_tables = [views[id(tbl)] for tbl in layer_tables]
        handle._page_tables_ready = ready

    def _grow_page_table_patterns(self, needed_patterns: int) -> None:
        self._prepare_stream.synchronize()
        self._load_stream.synchronize()
        entries = self._page_tables_cpu.size(1)
        new_cpu = torch.zeros((needed_patterns, entries), dtype=torch.int64, pin_memory=True)
        new_gpu = torch.zeros(
            (needed_patterns, entries), dtype=torch.int64, device=self._device
        )
        old_rows = self._page_tables_cpu.size(0)
        new_cpu[:old_rows].copy_(self._page_tables_cpu)
        new_gpu[:old_rows].copy_(self._page_tables_gpu)
        self._page_tables_cpu = new_cpu
        self._page_tables_gpu = new_gpu

    def _run_load_task(self, handle: PrefixLoadHandle) -> None:
        from rivus import _C

        transferred = False
        try:
            source_offsets, source_layer_bytes, layer_bytes, slot_bytes = (
                self._compute_source_layout(handle)
            )
            handle._layer_bytes = layer_bytes
            handle._ring_slot_bytes = slot_bytes

            num_sources = len(handle._sources)
            self._flags_u64[:num_sources].fill(0)
            initial_rate = self._rate_policy.initial_bytes_per_sec()

            started = time.perf_counter()
            for src_idx, source in enumerate(handle._sources):
                ring_desc = _C.ReceiveRing()
                ring_desc.receiver_endpoint = self._receiver_endpoint
                ring_desc.ring_base_addr = self._ring.data_ptr()
                ring_desc.warmup_addr = self._warmup_addr
                ring_desc.doorbell_base_addr = (
                    self._flags_base_ptr + src_idx * self._flag_stride * 8
                )
                ring_desc.ring_slots = self._cfg.ring_slots
                ring_desc.slot_bytes = slot_bytes
                ring_desc.layer_offsets = source_offsets[src_idx]

                req = _C.GatherPushRequest()
                req.source = source
                req.target_ring = ring_desc
                req.rail_hint = self._rail_hint
                req.requested_bytes_per_sec = initial_rate

                reply = self._source_client(source.source_rpc_addr).start_gather_push_session(req)
                handle._sessions.append(
                    _OpenedSession(
                        source_rpc_addr=source.source_rpc_addr,
                        session_id=reply.session_id,
                        layer_offsets=source_offsets[src_idx],
                        layer_bytes=source_layer_bytes[src_idx],
                    )
                )

            self._prepare_page_tables(handle)
            self._wait_and_scatter(handle, started)
            self._load_stream.synchronize()
            transferred = True
        except BaseException as exc:
            handle._error = exc
        finally:
            if not transferred and handle._sessions:
                num_s = len(handle._sessions)
                self._flags_u64[:num_s, self._num_layers :] = DOORBELL_ERROR

            drained = self._end_all_sessions(handle)
            if not transferred:
                self._prepare_stream.synchronize()
                self._load_stream.synchronize()
            if not drained:
                err = RuntimeError("Rivus source session drain failed; receive ring quarantined")
                if handle._error is None:
                    handle._error = err
            for ev in handle._layer_arrived:
                ev.set()
            for ev in handle._layer_ready:
                ev.set()
            handle._done.set()

    def _end_all_sessions(self, handle: PrefixLoadHandle) -> bool:
        if not handle._sessions:
            return True
        self._quarantined = True
        results = [
            self._end_source_session(sess.source_rpc_addr, sess.session_id)
            for sess in handle._sessions
        ]
        drained = all(results)
        self._quarantined = not drained
        return drained

    def _maybe_apply_rate_policy(self, handle: PrefixLoadHandle, current_layer: int) -> None:
        if (
            handle._rate_applied
            or handle._batch_meta is None
            or not handle._first_layer_recorded.is_set()
        ):
            return
        handle._rate_applied = True
        remaining = [sess.layer_bytes[current_layer:] for sess in handle._sessions]
        first_layer_ms = max(
            0.0, (handle._first_layer_end_ns - handle._first_layer_begin_ns) * 1e-6
        )
        rates = self._rate_policy.compute_prefix_rates(
            handle._batch_meta,
            remaining,
            first_layer_ms,
            handle._startup_wait_ms,
            self._cfg.ring_slots,
            handle._restore_ms,
        )
        if rates is None:
            return
        for sess, rate in zip(handle._sessions, rates):
            if rate > 0:
                try:
                    self._source_client(sess.source_rpc_addr).set_session_rate(
                        sess.session_id, rate
                    )
                except Exception as exc:
                    logger.warning(
                        "Rivus: set_session_rate(%s, sid=%d, rate=%d) failed: %s",
                        sess.source_rpc_addr,
                        sess.session_id,
                        rate,
                        exc,
                    )

    def _wait_for_layer_doorbells(
        self,
        handle: PrefixLoadHandle,
        source_flags: np.ndarray,
        layer: int,
        transfer_started: float,
    ) -> None:
        expected_doorbell = layer + 1
        while True:
            if handle._cancelled.is_set():
                raise RuntimeError(f"Rivus load cancelled before layer {layer}")
            if time.perf_counter() - transfer_started > self._cfg.transfer_timeout_s:
                raise TimeoutError(f"Rivus transfer timed out at layer {layer}")

            vals = source_flags[:, layer].copy()
            if np.any(vals == DOORBELL_ERROR) or np.any(
                source_flags[:, self._num_layers - 1] == DOORBELL_ERROR
            ):
                raise RuntimeError(f"Rivus source aborted transfer at layer {layer}")
            if layer > 0:
                self._maybe_apply_rate_policy(handle, layer)
            if np.all(vals == expected_doorbell):
                return
            time.sleep(0.0005)

    def _wait_and_scatter(self, handle: PrefixLoadHandle, transfer_started: float) -> None:
        num_sources = len(handle._sessions)
        source_flags = self._flags_u64[:num_sources]

        self._load_stream.wait_event(handle._indices_ready_event)
        if handle._page_tables_ready is not None:
            self._load_stream.wait_event(handle._page_tables_ready)
        for tbl in handle._page_table_tensors:
            tbl.record_stream(self._load_stream)

        dst_cpu = self._dst_index_tables_cpu.numpy()
        for r in self._regions:
            dst_cpu[r.region_index, 0] = handle._dst_token_indices[r.pool_name].data_ptr()
            dst_cpu[r.region_index, 1] = handle._num_pages_by_pool[r.pool_name]
        with torch.cuda.stream(self._load_stream):
            self._dst_index_tables_gpu.copy_(self._dst_index_tables_cpu, non_blocking=True)

        history_tokens = max(
            (int(t.numel()) for t in handle._dst_token_indices.values()), default=0
        )
        handle._scatter_blocks = min(
            self._cfg.scatter_blocks, max(1, history_tokens // _TOKENS_PER_SCATTER_BLOCK)
        )

        ring_slots = self._cfg.ring_slots
        for layer in range(self._num_layers):
            self._wait_for_layer_doorbells(handle, source_flags, layer, transfer_started)
            if layer == 0:
                handle._startup_wait_ms = (time.perf_counter() - transfer_started) * 1e3

            if self._num_shards == 1:
                event = self._restore_layer_on_stream(handle, layer)
                handle._layer_events[layer] = event
                handle._layer_ready[layer].set()
            else:
                handle._layer_arrived[layer].set()
                while not handle._layer_consumed[layer].wait(0.05):
                    if handle._cancelled.is_set():
                        raise RuntimeError(f"Rivus load cancelled at layer {layer}")
                if handle._cancelled.is_set():
                    raise RuntimeError(f"Rivus load cancelled at layer {layer}")
                event = handle._layer_events[layer]

            if event is not None:
                event.synchronize()
                if layer == 0 and handle._layer0_start_event is not None:
                    handle._restore_ms = float(handle._layer0_start_event.elapsed_time(event))

            source_flags[:, self._num_layers + (layer % ring_slots)] = layer + 1

    def _restore_layer_on_stream(
        self, handle: PrefixLoadHandle, layer: int
    ) -> torch.cuda.Event:
        kernels = load_kernels()
        event = torch.cuda.Event(enable_timing=(layer == 0))
        slot = layer % self._cfg.ring_slots
        layer_bytes = handle._layer_bytes[layer]

        with torch.cuda.stream(self._load_stream):
            start_ev = torch.cuda.Event(enable_timing=True) if layer == 0 else None
            if start_ev is not None:
                start_ev.record(self._load_stream)

            if layer_bytes > 0 and handle._max_num_pages > 0:
                if self._num_shards > 1:
                    assert self._gather_ring is not None
                    local_start = slot * handle._ring_slot_bytes
                    local_slice = self._ring[local_start : local_start + layer_bytes]
                    gather_start = slot * handle._ring_slot_bytes * self._num_shards
                    gather_slice = self._gather_ring[
                        gather_start : gather_start + layer_bytes * self._num_shards
                    ]
                    torch.distributed.all_gather_into_tensor(
                        gather_slice, local_slice, group=self._tp_group
                    )
                    rank_stride = layer_bytes
                else:
                    rank_stride = 0

                kernels.scatter_strided_to_paged(
                    handle._slot_tables[layer][slot],
                    self._dst_index_tables_gpu,
                    self._region_meta[layer],
                    self._page_tokens,
                    handle._scatter_blocks,
                    self._num_shards,
                    rank_stride,
                )
            event.record(self._load_stream)

        if layer == 0 and start_ev is not None:
            handle._layer0_start_event = start_ev
        return event

    def _unregister_all_mrs(self) -> Exception | None:
        first_error: Exception | None = None
        if self._ring_registered and self._unregister_gpu_memory is not None:
            try:
                self._unregister_gpu_memory(self._ring.data_ptr())
            except Exception as exc:
                first_error = exc
            self._ring_registered = False
        if self._flags_registered and self._unregister_host_memory is not None:
            try:
                self._unregister_host_memory(self._flags_base_ptr)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
            self._flags_registered = False
        return first_error

    def close(self) -> None:
        """Stop worker, drain CUDA streams, close RPC clients, and unregister MRs."""
        with self._restore_lock, self._queue_lock:
            if self._closed:
                return
            self._closed = True
            self._load_queue.put(None)

        with self._active_lock:
            active = self._active_handle
        if active is not None:
            self.cancel_load(active)
        self._worker.join()
        self._prepare_stream.synchronize()
        self._load_stream.synchronize()

        with self._rpc_lock:
            clients = list(self._rpc_clients.values())
            self._rpc_clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception:
                pass

        if self._quarantined:
            _QUARANTINED_BUFFERS.append(self._ring)
            _QUARANTINED_BUFFERS.append(self._flags_backing)
            raise RuntimeError("PrefixReceiver closed while source DMA remained undrained")

        mr_error = self._unregister_all_mrs()
        if not self._stopped:
            raise RuntimeError("Rivus prefix load worker stopped before draining its queue")
        if mr_error is not None:
            raise mr_error

    def __enter__(self) -> PrefixReceiver:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
