"""Layer-wise GPU-direct prefix receiver with ring-slot credit flow control."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

import numpy as np
import torch

from rivus.device import (
    DeviceEvent,
    device_module,
    dist_backend,
    multi_processor_count,
    require_accelerator,
    stream_handle,
)
from rivus.kernels import load_kernels
from rivus.kv_spec import (
    SHARD_ALIGNMENT_BYTES,
    KVBuffer,
    KVPoolSpec,
    RegisterFn,
    UnregisterFn,
    align_up,
    compute_shard_bytes,
    normalize_pool_map,
)
from rivus.rate_policy import ForwardBatchMeta, RatePolicy, UnlimitedRatePolicy

logger = logging.getLogger(__name__)

DOORBELL_ERROR: int = 0xFFFFFFFFFFFFFFFF
_DOORBELL_ERROR_I64: int = -1
DoorbellMode = Literal["auto", "host", "device"]
ResolvedDoorbellMode = Literal["host", "device"]
# Cap scatter CTAs on small loads to avoid contending with concurrent forward kernels.
_TOKENS_PER_SCATTER_BLOCK: int = 64

# Pin undrained buffers in memory so GC never frees physical pages under live RDMA writes.
_QUARANTINED_BUFFERS: list[torch.Tensor] = []


@dataclass(frozen=True)
class LoadSource:
    """Pairs ``SourcePages`` with optional per-component destination page ordinals."""

    pages: Any
    dst_page_positions: dict[int, list[int]] | None = None


@dataclass(frozen=True)
class RingConfig:
    """Sizing and flow-control tuning for ``LoadReceiver``'s GPU receive ring."""

    ring_bytes: int = 64 * 1024 * 1024
    ring_slots: int = 4
    max_sources: int = 16
    max_pages: int = 4096
    scatter_blocks: int | None = None
    transfer_timeout_s: float = 30.0
    doorbell_mode: DoorbellMode = "auto"

    def __post_init__(self) -> None:
        if self.ring_slots <= 0:
            raise ValueError(f"ring_slots must be positive, got {self.ring_slots}")
        if self.ring_bytes < self.ring_slots * SHARD_ALIGNMENT_BYTES:
            raise ValueError(
                f"ring_bytes ({self.ring_bytes}) is too small for {self.ring_slots} slots"
            )
        if self.max_sources <= 0 or self.max_pages <= 0:
            raise ValueError("max_sources and max_pages must be positive")
        if self.scatter_blocks is not None and self.scatter_blocks <= 0:
            raise ValueError(f"scatter_blocks must be positive, got {self.scatter_blocks}")
        if not math.isfinite(self.transfer_timeout_s) or self.transfer_timeout_s <= 0:
            raise ValueError(
                f"transfer_timeout_s must be finite and positive, got {self.transfer_timeout_s}"
            )
        if self.doorbell_mode not in ("auto", "host", "device"):
            raise ValueError(
                f"doorbell_mode must be 'auto', 'host', or 'device', got {self.doorbell_mode!r}"
            )


class LoadHandle:
    """Opaque handle tracking one in-flight layer-wise prefix load."""

    def __init__(
        self,
        *,
        num_layers: int,
        sharded: bool = False,
        sources: list[Any],
        dst_page_positions: list[dict[int, list[int]] | None],
        dst_token_indices: dict[str, torch.Tensor],
        batch_meta: ForwardBatchMeta | None,
        indices_ready_event: DeviceEvent,
        num_pages_by_pool: dict[str, int],
        max_num_pages: int,
    ) -> None:
        self._num_layers = num_layers
        self._sources: list[Any] = sources
        self._dst_page_positions: list[dict[int, list[int]] | None] = dst_page_positions
        self._dst_token_indices: dict[str, torch.Tensor] = dst_token_indices
        self._batch_meta = batch_meta
        self._indices_ready_event: DeviceEvent | None = indices_ready_event
        self._num_pages_by_pool = num_pages_by_pool
        self._max_num_pages = max_num_pages

        self._layer_ready = [threading.Event() for _ in range(num_layers)]
        self._layer_events: list[DeviceEvent | None] = [None] * num_layers
        self._layer_consumed: tuple[threading.Event, ...] = (
            tuple(threading.Event() for _ in range(num_layers)) if sharded else ()
        )
        self._done = threading.Event()
        self._cancelled = threading.Event()
        self._error: BaseException | None = None
        self._sessions: list[_OpenedSession] = []
        self._slot_tables: list[tuple[torch.Tensor, ...]] = []
        self._canonical_layer_bytes: list[int] = []
        self._canonical_slot_bytes = 0
        self._canonical_indices_gpu: torch.Tensor | None = None
        self._canonical_index_tables_gpu: torch.Tensor | None = None
        self._canonical_meta: list[torch.Tensor] = []
        self._canonical_gather_tables: list[tuple[torch.Tensor, ...]] = []
        self._scatter_blocks = 1
        self._layer_bytes: list[int] = []
        self._ring_slot_bytes = 0
        self._next_sharded_layer = 0
        self._first_layer_begin_ns = 0
        self._first_layer_end_ns = 0
        self._first_layer_recorded = threading.Event()
        self._rate_applied = False
        self._layer0_start_event: DeviceEvent | None = None
        self._layer0_wait_start_event: DeviceEvent | None = None
        self._restore_ms = 0.0
        self._startup_wait_ms = 0.0

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def ok(self) -> bool:
        return self._done.is_set() and self._error is None and not self._cancelled.is_set()

    @property
    def error(self) -> BaseException | None:
        return None if isinstance(self._error, _LoadCancelled) else self._error

    def _release_runtime_refs(self) -> None:
        """Drop GPU tensor, C++ source, and temporary event references once transfer drains."""
        self._sources = []
        self._dst_page_positions = []
        self._dst_token_indices = {}
        self._batch_meta = None
        self._indices_ready_event = None
        self._sessions = []
        self._slot_tables = []
        self._canonical_indices_gpu = None
        self._canonical_index_tables_gpu = None
        self._canonical_meta = []
        self._canonical_gather_tables = []
        self._layer0_start_event = None
        self._layer0_wait_start_event = None


class LoadReceiver:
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
        ring_config: RingConfig | None = None,
        register_gpu_memory: RegisterFn | None = None,
        unregister_gpu_memory: UnregisterFn | None = None,
        register_host_memory: RegisterFn | None = None,
        unregister_host_memory: UnregisterFn | None = None,
    ) -> None:
        if not pools:
            raise ValueError("LoadReceiver requires at least one KVPoolSpec")

        self._cfg = ring_config if ring_config is not None else RingConfig()
        self._pools = list(pools)
        self._pool_names = tuple(p.name for p in self._pools)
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
        self._device = require_accelerator(first.device, "LoadReceiver")
        self._dev_mod = device_module(self._device)
        resolved_mode: ResolvedDoorbellMode = (
            ("device" if self._device.type == "npu" else "host")
            if self._cfg.doorbell_mode == "auto"
            else self._cfg.doorbell_mode
        )
        if resolved_mode == "device" and self._device.type != "npu":
            raise ValueError(
                "doorbell_mode='device' is currently supported only on Ascend NPU "
                f"(got {self._device.type!r})"
            )
        self._num_layers = first.num_layers
        self._page_tokens = first.page_tokens
        self._scatter_blocks = (
            self._cfg.scatter_blocks
            if self._cfg.scatter_blocks is not None
            else 16 * multi_processor_count(self._device)
        )

        self._init_regions(pools, tp_group)
        self._gather_group, self._owns_gather_group = (
            _create_gather_group(tp_group, self._device, self._cfg.transfer_timeout_s)
            if self._num_shards > 1
            else (tp_group, False)
        )
        try:
            self._doorbell: _DoorbellChannel = (
                _DeviceDoorbell(
                    self._device,
                    self._dev_mod,
                    max_sources=self._cfg.max_sources,
                    num_layers=self._num_layers,
                    ring_slots=self._cfg.ring_slots,
                )
                if resolved_mode == "device"
                else _HostDoorbell(
                    self._device,
                    self._dev_mod,
                    max_sources=self._cfg.max_sources,
                    num_layers=self._num_layers,
                    ring_slots=self._cfg.ring_slots,
                )
            )
            self._allocate_buffers()

            self._prepare_stream = self._dev_mod.Stream(device=self._device)
            self._load_stream = self._dev_mod.Stream(device=self._device)
            self._load_queue: queue.Queue[LoadHandle | None] = queue.Queue()
            self._queue_lock = threading.Lock()
            self._active_handle: LoadHandle | None = None
            self._active_lock = threading.Lock()
            self._restore_lock = threading.Lock()
            self._rpc_clients: dict[str, Any] = {}
            self._rpc_lock = threading.Lock()
            self._quarantined = False
            self._closed = False
            self._stopped = False
            self._registered_mrs: list[tuple[UnregisterFn, int]] = []

            self._register_all_mrs()
            self._start_worker()
        except BaseException:
            self._destroy_gather_group()
            raise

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
        return self._doorbell.base_ptr

    @property
    def doorbell_mode(self) -> ResolvedDoorbellMode:
        return self._doorbell.mode

    @property
    def quarantined(self) -> bool:
        return self._quarantined

    def check_health(self) -> None:
        if self._closed:
            raise RuntimeError("LoadReceiver is closed")
        if self._quarantined:
            raise RuntimeError("LoadReceiver is quarantined due to undrained source DMA")
        if not self._worker.is_alive():
            raise RuntimeError("Rivus prefix load worker thread is not running")

    def start_load(
        self,
        sources: Sequence[LoadSource | Any],
        dst_token_indices: torch.Tensor | dict[str, torch.Tensor],
        batch_meta: ForwardBatchMeta | None = None,
    ) -> LoadHandle:
        """Enqueue a layer-wise prefix load accepting ``SourcePages`` or ``LoadSource``."""
        self.check_health()
        if not sources:
            raise ValueError("sources must not be empty")
        if len(sources) > self._cfg.max_sources:
            raise ValueError(
                f"len(sources) ({len(sources)}) exceeds max_sources ({self._cfg.max_sources})"
            )

        dst_indices_map = normalize_pool_map(
            self._pool_names, dst_token_indices, context="dst_token_indices"
        )

        raw_sources: list[Any] = []
        dst_positions: list[dict[int, list[int]] | None] = []
        for src_idx, item in enumerate(sources):
            src = item.pages if isinstance(item, LoadSource) else item
            pos = item.dst_page_positions if isinstance(item, LoadSource) else None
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
            idx_tensor = dst_indices_map[pool.name]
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
                else idx_tensor.to(device=self._device, non_blocking=True).contiguous()
            )

        canonical_layer_bytes: list[int] = []
        canonical_slot_bytes = 0
        if self._num_shards > 1:
            canonical_layer_bytes, canonical_slot_bytes, _ = self._compute_canonical_sharded_layout(
                num_pages_by_pool
            )
            if canonical_slot_bytes > self._slot_capacity_bytes:
                raise ValueError(
                    f"required canonical sharded slot_bytes ({canonical_slot_bytes}) exceeds "
                    f"receiver capacity ({self._slot_capacity_bytes})"
                )

        indices_ready = self._dev_mod.Event()
        indices_ready.record(self._dev_mod.current_stream(self._device))

        handle = LoadHandle(
            num_layers=self._num_layers,
            sharded=(self._num_shards > 1),
            sources=raw_sources,
            dst_page_positions=dst_positions,
            dst_token_indices=prepared_indices,
            batch_meta=batch_meta,
            indices_ready_event=indices_ready,
            num_pages_by_pool=num_pages_by_pool,
            max_num_pages=max(num_pages_by_pool.values(), default=0),
        )
        handle._canonical_layer_bytes = canonical_layer_bytes
        handle._canonical_slot_bytes = canonical_slot_bytes
        with self._queue_lock:
            self.check_health()
            self._load_queue.put(handle)
        return handle

    def wait_layer(self, handle: LoadHandle, layer: int) -> None:
        """Order the current device stream after ``layer`` has been scattered into KV pools.

        In ``tp_sharded`` mode (``num_shards > 1``), transfer failures participate in a dummy
        ``all_gather_into_tensor`` (skipping KV scatter) so sibling TP ranks never deadlock on
        the collective communicator; the underlying error is then raised by ``finish_load(handle)``.
        """
        if not (0 <= layer < handle.num_layers):
            raise ValueError(f"layer {layer} out of range [0, {handle.num_layers})")

        if self._num_shards == 1:
            self._wait_event(handle._layer_ready[layer], handle)
            if handle._error is not None:
                raise handle._error
        else:
            # Submit on the forward thread so NCCL collectives stay ordered with forward.
            while handle._next_sharded_layer <= layer:
                cur = handle._next_sharded_layer
                self._wait_event(handle._layer_ready[cur], handle)
                if handle._cancelled.is_set():
                    raise RuntimeError(f"Rivus load cancelled before layer {cur}")

                with self._restore_lock:
                    if self._closed:
                        self.cancel_load(handle)
                        raise RuntimeError("LoadReceiver closed during wait_layer")
                    if handle._cancelled.is_set():
                        raise RuntimeError(f"Rivus load cancelled before layer {cur}")
                    if handle._error is not None:
                        if isinstance(handle._error, _LoadCancelled):
                            raise RuntimeError(f"Rivus load cancelled before layer {cur}")
                        # A sibling shard rank may have succeeded on layer `cur` and enqueued
                        # `all_gather_into_tensor` on `_gather_group`. Participate with a dummy
                        # slice (skipping KV scatter) so NCCL never deadlocks; `finish_load`
                        # still drains `_load_stream` and raises `handle._error`.
                        event = self._dummy_sharded_allgather_on_stream(handle, cur)
                        handle._layer_events[cur] = event
                        handle._layer_consumed[cur].set()
                        handle._next_sharded_layer = cur + 1
                        continue
                    if handle._done.is_set():
                        raise RuntimeError(f"Rivus load cancelled before layer {cur}")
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
            self._dev_mod.current_stream(self._device).wait_event(event)

    def cancel_load(self, handle: LoadHandle) -> None:
        """Request early cancellation of an in-flight prefix load."""
        handle._cancelled.set()
        for ev in handle._layer_consumed:
            ev.set()

    def finish_load(self, handle: LoadHandle) -> None:
        """Wait for all remote sessions and GPU scatter work for ``handle`` to drain."""
        if self._num_shards > 1 and not handle._done.is_set():
            if handle._next_sharded_layer < handle.num_layers:
                self.cancel_load(handle)
        self._wait_event(handle._done, handle, break_on_done=False)
        if (
            self._num_shards > 1
            and handle._error is not None
            and not isinstance(handle._error, _LoadCancelled)
        ):
            # Drain any dummy AllGather collectives enqueued by `wait_layer` after `_done`.
            self._load_stream.synchronize()
        handle._layer_events = [None] * handle._num_layers
        if handle._error is not None and not isinstance(handle._error, _LoadCancelled):
            raise handle._error

    def on_first_layer_begin(
        self, handle: LoadHandle, batch_meta: ForwardBatchMeta | None = None
    ) -> None:
        """Optional timing hook used when a compute-aware ``RatePolicy`` is active."""
        if batch_meta is not None:
            handle._batch_meta = batch_meta
        handle._first_layer_begin_ns = time.perf_counter_ns()

    def on_first_layer_end(self, handle: LoadHandle) -> None:
        """Optional timing hook used when a compute-aware ``RatePolicy`` is active."""
        handle._first_layer_end_ns = time.perf_counter_ns()
        handle._first_layer_recorded.set()

    def evict_rpc_client(self, source_rpc_addr: str) -> None:
        """Close and remove a cached ``RpcClient`` (e.g. after a peer restarts on a new port)."""
        with self._rpc_lock:
            client = self._rpc_clients.pop(source_rpc_addr, None)
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                logger.warning(
                    "Rivus: close evicted RpcClient(%s) failed: %s", source_rpc_addr, exc
                )

    def close(self) -> None:
        """Stop worker, drain device streams, close RPC clients, and unregister MRs."""
        drained_handles: list[LoadHandle] = []
        with self._restore_lock, self._queue_lock:
            if self._closed:
                return
            self._closed = True
            while True:
                try:
                    item = self._load_queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    drained_handles.append(item)
            self._load_queue.put(None)

        for queued in drained_handles:
            self._abort_queued_handle(queued)

        with self._active_lock:
            active = self._active_handle
        if active is not None:
            self.cancel_load(active)
        self._worker.join()

        first_error: Exception | None = None

        def _run(step: Callable[[], Any]) -> None:
            nonlocal first_error
            try:
                step()
            except Exception as exc:
                if first_error is None:
                    first_error = exc

        _run(self._prepare_stream.synchronize)
        _run(self._load_stream.synchronize)
        _run(self._doorbell.close)
        _run(self._destroy_gather_group)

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
            _QUARANTINED_BUFFERS.extend(self._doorbell.quarantine_buffers())
            raise RuntimeError("LoadReceiver closed while source DMA remained undrained")

        mr_error = self._unregister_all_mrs()
        if first_error is None and mr_error is not None:
            first_error = mr_error
        if not self._stopped and first_error is None:
            first_error = RuntimeError("Rivus prefix load worker stopped before draining its queue")
        if first_error is not None:
            raise first_error

    def __enter__(self) -> LoadReceiver:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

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
                "all pools in a LoadReceiver must resolve to the same num_shards; "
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
        self._canonical_slot_buf: torch.Tensor | None = None

        with self._dev_mod.device(self._device):
            # Pre-allocate CPU/GPU page tables and destination index tables (zero per-load alloc).
            distinct_patterns = max(1, len(set(self._active_regions_by_layer)))
            table_entries = ring_slots * self._cfg.max_pages * self._num_regions
            self._page_tables_cpu = torch.zeros(
                (distinct_patterns, table_entries), dtype=torch.int64, pin_memory=True
            )
            self._dst_index_tables_cpu = torch.zeros(
                (self._num_regions, 2), dtype=torch.int64, pin_memory=True
            )

        self._page_tables_gpu = torch.zeros(
            (distinct_patterns, table_entries), dtype=torch.int64, device=self._device
        )
        self._dst_index_tables_gpu = torch.zeros(
            (self._num_regions, 2), dtype=torch.int64, device=self._device
        )

    def _register_all_mrs(self) -> None:
        try:
            if self._register_gpu_memory is not None:
                ptr = self._ring.data_ptr()
                self._register_gpu_memory(ptr, self._ring.numel())
                if self._unregister_gpu_memory is not None:
                    self._registered_mrs.append((self._unregister_gpu_memory, ptr))
            entry = self._doorbell.register(
                self._register_gpu_memory,
                self._unregister_gpu_memory,
                self._register_host_memory,
                self._unregister_host_memory,
            )
            if entry is not None:
                self._registered_mrs.append(entry)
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
                break
        if self._worker_error is not None or not self._worker.is_alive():
            err = self._worker_error
            self._unregister_all_mrs()
            raise RuntimeError("Rivus prefix load worker failed during startup") from err

    def _wait_event(
        self, event: threading.Event, handle: LoadHandle, *, break_on_done: bool = True
    ) -> None:
        while not event.wait(0.05):
            if break_on_done and handle._done.is_set():
                return
            if not self._worker.is_alive():
                raise RuntimeError("Rivus prefix load worker stopped unexpectedly")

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
            self._dev_mod.set_device(self._device)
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
                closed = self._closed
                if not closed:
                    self._active_handle = handle
            if closed:
                self._abort_queued_handle(handle)
                continue
            try:
                self._run_load_task(handle)
            finally:
                with self._active_lock:
                    self._active_handle = None
        self._stopped = True

    def _abort_queued_handle(self, handle: LoadHandle) -> None:
        """Cancel and complete a handle that was never started because the receiver is closing."""
        handle._cancelled.set()
        if handle._error is None:
            handle._error = _LoadCancelled("LoadReceiver closed before load started")
        with self._restore_lock:
            handle._release_runtime_refs()
        for ev in handle._layer_ready:
            ev.set()
        for ev in handle._layer_consumed:
            ev.set()
        handle._done.set()

    def _warmup_scatter_kernel(self) -> None:
        kernels = load_kernels(self._device.type)
        with self._dev_mod.stream(self._load_stream):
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
        self, handle: LoadHandle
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

        slot_bytes = max(SHARD_ALIGNMENT_BYTES, max(total_layer_bytes, default=0))
        if slot_bytes > self._slot_capacity_bytes:
            raise ValueError(
                f"required ring slot_bytes ({slot_bytes}) exceeds receiver capacity "
                f"({self._slot_capacity_bytes})"
            )
        return source_offsets, source_layer_bytes, total_layer_bytes, slot_bytes

    @staticmethod
    def _resolve_source_positions(handle: LoadHandle) -> list[dict[int, np.ndarray]]:
        positions: list[dict[int, np.ndarray]] = []
        comp_cursors: dict[int, int] = {}
        for source, explicit in zip(handle._sources, handle._dst_page_positions):
            if explicit is not None:
                pos_map = {
                    comp_idx: np.asarray(pos_list, dtype=np.int64)
                    for comp_idx, pos_list in explicit.items()
                }
                positions.append(pos_map)
                for comp_idx, arr in pos_map.items():
                    if arr.size > 0:
                        comp_cursors[comp_idx] = max(
                            comp_cursors.get(comp_idx, 0), int(arr.max()) + 1
                        )
                continue
            pos_map = {}
            for comp_idx, comp_pages in enumerate(source.layout.components):
                start = comp_cursors.get(comp_idx, 0)
                count = len(comp_pages.addrs)
                pos_map[comp_idx] = np.arange(start, start + count, dtype=np.int64)
                comp_cursors[comp_idx] = start + count
            positions.append(pos_map)
        return positions

    def _build_pattern_table(
        self,
        handle: LoadHandle,
        layer: int,
        pat_idx: int,
        positions_by_source: list[dict[int, np.ndarray]],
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
                dst_pos = positions_by_source[src_idx].get(slc.component)
                if dst_pos is None or dst_pos.size != count:
                    raise ValueError(
                        f"source[{src_idx}] component {slc.component} "
                        f"dst_page_positions count does not match addr count ({count})"
                    )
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

    def _prepare_page_tables(self, handle: LoadHandle) -> None:
        if handle._max_num_pages == 0:
            for src_idx, source in enumerate(handle._sources):
                for comp_idx, comp in enumerate(source.layout.components):
                    if len(comp.addrs) > 0:
                        raise ValueError(
                            f"source[{src_idx}] component {comp_idx} has {len(comp.addrs)} pages "
                            "but destination token indices are empty"
                        )
            return

        positions_by_source = self._resolve_source_positions(handle)
        is_canonical_sharded = self._num_shards > 1 and self._is_canonical_ring_layout(
            handle, positions_by_source
        )
        patterns: dict[Any, tuple[torch.Tensor, ...]] = {}
        slot_tables: list[tuple[torch.Tensor, ...]] = []

        with self._dev_mod.stream(self._prepare_stream):
            if self._num_shards > 1:
                self._prepare_canonical_sharded(handle, is_canonical_ring=is_canonical_sharded)

            if self._num_shards > 1 and is_canonical_sharded:
                assert self._gather_ring is not None
                ring_base = self._gather_ring.data_ptr()
                slot_stride = handle._canonical_slot_bytes * self._num_shards
            else:
                ring_base = self._ring.data_ptr()
                slot_stride = handle._ring_slot_bytes
            slot_offsets = np.arange(self._cfg.ring_slots, dtype=np.int64)[:, None] * slot_stride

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
                views = patterns.get(pattern_key)
                if views is None:
                    tbl = self._build_pattern_table(
                        handle,
                        layer,
                        len(patterns),
                        positions_by_source,
                        ring_base,
                        slot_offsets,
                    )
                    tbl.record_stream(self._load_stream)
                    views = tuple(tbl.unbind(0))
                    patterns[pattern_key] = views
                slot_tables.append(views)

            ready = self._dev_mod.Event()
            ready.record(self._prepare_stream)

        handle._slot_tables = slot_tables
        self._load_stream.wait_event(ready)

    def _is_canonical_ring_layout(
        self, handle: LoadHandle, positions_by_source: list[dict[int, np.ndarray]]
    ) -> bool:
        """True when ``self._ring`` already matches canonical ``(region, page)`` byte order."""
        if len(handle._sources) != 1:
            return False
        pos_map = positions_by_source[0]
        for arr in pos_map.values():
            if arr.size > 0 and not np.array_equal(arr, np.arange(arr.size, dtype=np.int64)):
                return False
        return True

    def _compute_canonical_sharded_layout(
        self, num_pages_by_pool: dict[str, int]
    ) -> tuple[list[int], int, list[dict[int, int]]]:
        canonical_layer_bytes: list[int] = [0] * self._num_layers
        region_offsets_by_layer: list[dict[int, int]] = []
        for layer in range(self._num_layers):
            offset = 0
            reg_offsets: dict[int, int] = {}
            for r_idx in self._active_regions_by_layer[layer]:
                region = self._regions[r_idx]
                reg_offsets[r_idx] = offset
                offset += num_pages_by_pool[region.pool_name] * region.shard_page_bytes
            canonical_layer_bytes[layer] = offset
            region_offsets_by_layer.append(reg_offsets)
        canonical_slot_bytes = max(SHARD_ALIGNMENT_BYTES, max(canonical_layer_bytes, default=0))
        return canonical_layer_bytes, canonical_slot_bytes, region_offsets_by_layer

    def _prepare_canonical_sharded(
        self, handle: LoadHandle, *, is_canonical_ring: bool
    ) -> None:
        """Build rank-invariant canonical sharded layout so multi-source AllGather aligns."""
        assert self._gather_ring is not None
        if is_canonical_ring:
            return

        _, canonical_slot_bytes, region_offsets_by_layer = self._compute_canonical_sharded_layout(
            handle._num_pages_by_pool
        )

        if self._canonical_slot_buf is None:
            self._canonical_slot_buf = torch.empty(
                self._slot_capacity_bytes, dtype=torch.uint8, device=self._device
            )
        canon_base = self._canonical_slot_buf.data_ptr()
        gather_base = self._gather_ring.data_ptr()
        gather_slot_stride = canonical_slot_bytes * self._num_shards
        slot_offsets = np.arange(self._cfg.ring_slots, dtype=np.int64)[:, None] * gather_slot_stride

        indices_gpu = torch.arange(handle._max_num_pages, dtype=torch.int64, device=self._device)
        indices_ptr = indices_gpu.data_ptr()
        index_rows = [
            [indices_ptr, handle._num_pages_by_pool[r.pool_name]] for r in self._regions
        ]
        index_tables_gpu = torch.tensor(index_rows, dtype=torch.int64, device=self._device)

        canonical_meta: list[torch.Tensor] = []
        gather_tables_by_pattern: dict[tuple[int, ...], tuple[torch.Tensor, ...]] = {}
        canonical_gather_tables: list[tuple[torch.Tensor, ...]] = []

        for layer in range(self._num_layers):
            active = self._active_regions_by_layer[layer]
            reg_offsets = region_offsets_by_layer[layer]
            meta_rows = []
            for r in self._regions:
                off = reg_offsets.get(r.region_index)
                if off is None:
                    meta_rows.append([0, 0, 0, 0, 1])
                else:
                    meta_rows.append(
                        [canon_base + off, r.shard_page_bytes, r.shard_page_bytes, 1, 1]
                    )
            canonical_meta.append(torch.tensor(meta_rows, dtype=torch.int64, device=self._device))

            views = gather_tables_by_pattern.get(active)
            if views is None:
                tbl_np = np.zeros(
                    (self._cfg.ring_slots, handle._max_num_pages, self._num_regions),
                    dtype=np.int64,
                )
                for r_idx in active:
                    r = self._regions[r_idx]
                    count = handle._num_pages_by_pool[r.pool_name]
                    if count == 0:
                        continue
                    page_offsets = np.arange(count, dtype=np.int64)[None, :] * r.shard_page_bytes
                    tbl_np[:, :count, r_idx] = (
                        gather_base + reg_offsets[r_idx] + page_offsets + slot_offsets
                    )
                tbl_gpu = torch.from_numpy(tbl_np).to(device=self._device)
                views = tuple(tbl_gpu.unbind(0))
                gather_tables_by_pattern[active] = views
            canonical_gather_tables.append(views)

        handle._canonical_indices_gpu = indices_gpu
        handle._canonical_index_tables_gpu = index_tables_gpu
        handle._canonical_meta = canonical_meta
        handle._canonical_gather_tables = canonical_gather_tables

    def _grow_page_table_patterns(self, needed_patterns: int) -> None:
        # Drain pending H2D copies from the old pinned CPU staging before replacing it.
        self._prepare_stream.synchronize()
        old_rows = self._page_tables_cpu.size(0)
        new_rows = min(self._num_layers, max(needed_patterns, old_rows * 2))
        entries = self._page_tables_cpu.size(1)
        with self._dev_mod.device(self._device):
            self._page_tables_cpu = torch.zeros(
                (new_rows, entries), dtype=torch.int64, pin_memory=True
            )
        self._page_tables_gpu = torch.zeros(
            (new_rows, entries), dtype=torch.int64, device=self._device
        )

    def _run_load_task(self, handle: LoadHandle) -> None:
        from rivus import _C

        transferred = False
        try:
            source_offsets, source_layer_bytes, layer_bytes, slot_bytes = (
                self._compute_source_layout(handle)
            )
            handle._layer_bytes = layer_bytes
            handle._ring_slot_bytes = slot_bytes

            if handle._max_num_pages == 0:
                self._prepare_page_tables(handle)
                transferred = True
                return

            num_sources = len(handle._sources)
            self._doorbell.reset(num_sources, self._load_stream)
            initial_rate = self._rate_policy.initial_bytes_per_sec()

            started = time.perf_counter()
            for src_idx, source in enumerate(handle._sources):
                ring_desc = _C.ReceiveRing()
                ring_desc.receiver_endpoint = self._receiver_endpoint
                ring_desc.ring_base_addr = self._ring.data_ptr()
                ring_desc.warmup_addr = self._doorbell.warmup_addr
                ring_desc.doorbell_base_addr = self._doorbell.source_doorbell_addr(src_idx)
                ring_desc.ring_slots = self._cfg.ring_slots
                ring_desc.slot_bytes = slot_bytes
                ring_desc.layer_offsets = source_offsets[src_idx]

                req = _C.GatherPushRequest()
                req.source = source
                req.target_ring = ring_desc
                # Remote peers own their own NIC/rail; sending the receiver's local rail_hint
                # fails when a cross-rank source runs on a different NIC (e.g. mlx5_0 -> mlx5_1).
                req.rail_hint = self._rail_hint if source.source_rpc_addr == "local" else ""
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
            if isinstance(self._doorbell, _DeviceDoorbell):
                self._wait_and_scatter_device(handle, started, self._doorbell)
            else:
                assert isinstance(self._doorbell, _HostDoorbell)
                self._wait_and_scatter_host(handle, started, self._doorbell)
            self._load_stream.synchronize()
            transferred = True
        except BaseException as exc:
            with self._restore_lock:
                if handle._error is None or isinstance(handle._error, _LoadCancelled):
                    handle._error = exc
        finally:
            if not transferred and handle._sessions:
                try:
                    self._doorbell.abort(len(handle._sessions))
                except Exception as abort_exc:
                    logger.error("Rivus: doorbell abort failed during teardown: %s", abort_exc)
                    with self._restore_lock:
                        if handle._error is None or isinstance(handle._error, _LoadCancelled):
                            handle._error = abort_exc

            drained = self._end_all_sessions(handle)
            if not drained:
                err = RuntimeError("Rivus source session drain failed; receive ring quarantined")
                if handle._error is None or isinstance(handle._error, _LoadCancelled):
                    handle._error = err
            # Synchronize under _restore_lock so any in-flight sharded wait_layer finishes
            # enqueuing on _load_stream before GPU streams drain and runtime refs are released.
            with self._restore_lock:
                if not transferred:
                    for stream in (self._prepare_stream, self._load_stream):
                        try:
                            stream.synchronize()
                        except Exception as sync_exc:
                            if handle._error is None or isinstance(handle._error, _LoadCancelled):
                                handle._error = sync_exc
                handle._release_runtime_refs()
                handle._done.set()
            for ev in handle._layer_ready:
                ev.set()

    def _end_all_sessions(self, handle: LoadHandle) -> bool:
        if not handle._sessions:
            return True
        drained = False
        try:
            results = [
                self._end_source_session(sess.source_rpc_addr, sess.session_id)
                for sess in handle._sessions
            ]
            drained = all(results)
            return drained
        finally:
            if not drained:
                self._quarantined = True

    def _maybe_apply_rate_policy(self, handle: LoadHandle, current_layer: int) -> None:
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
        rates = self._rate_policy.compute_load_rates(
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
        handle: LoadHandle,
        source_flags: np.ndarray,
        layer: int,
        transfer_started: float,
        pending_credits: deque[tuple[int, DeviceEvent]],
    ) -> None:
        expected_doorbell = layer + 1
        while True:
            self._drain_ready_credits(pending_credits, handle, source_flags)
            if handle._cancelled.is_set():
                raise _LoadCancelled(f"Rivus load cancelled before layer {layer}")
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

    def _drain_ready_credits(
        self,
        pending_credits: deque[tuple[int, DeviceEvent]],
        handle: LoadHandle,
        source_flags: np.ndarray,
        *,
        block_one: bool = False,
    ) -> None:
        ring_slots = self._cfg.ring_slots
        while pending_credits:
            done_layer, ev = pending_credits[0]
            if not ev.query():
                if not block_one:
                    return
                ev.synchronize()
                block_one = False
            pending_credits.popleft()
            if done_layer == 0 and handle._layer0_start_event is not None:
                handle._restore_ms = float(handle._layer0_start_event.elapsed_time(ev))
            source_flags[:, self._num_layers + (done_layer % ring_slots)] = done_layer + 1

    def _maybe_apply_device_rate_policy(self, handle: LoadHandle) -> None:
        if (
            handle._rate_applied
            or handle._batch_meta is None
            or not handle._first_layer_recorded.is_set()
        ):
            return
        ev0 = handle._layer_events[0]
        if ev0 is None or not ev0.query():
            # Wait until layer 0 actually completes on device so elapsed_time is real, not 0.0.
            return
        if handle._layer0_start_event is not None:
            handle._restore_ms = float(handle._layer0_start_event.elapsed_time(ev0))
        if (
            handle._layer0_wait_start_event is not None
            and handle._layer0_start_event is not None
        ):
            handle._startup_wait_ms = float(
                handle._layer0_wait_start_event.elapsed_time(handle._layer0_start_event)
            )
        current_layer = self._num_layers
        for idx in range(1, self._num_layers):
            ev = handle._layer_events[idx]
            if ev is None or not ev.query():
                current_layer = idx
                break
        self._maybe_apply_rate_policy(handle, current_layer)

    def _prepare_load_stream_tables(self, handle: LoadHandle) -> None:
        if handle._indices_ready_event is not None:
            self._load_stream.wait_event(handle._indices_ready_event)

        dst_cpu = self._dst_index_tables_cpu.numpy()
        for r in self._regions:
            dst_cpu[r.region_index, 0] = handle._dst_token_indices[r.pool_name].data_ptr()
            dst_cpu[r.region_index, 1] = handle._num_pages_by_pool[r.pool_name]
        with self._dev_mod.stream(self._load_stream):
            self._dst_index_tables_gpu.copy_(self._dst_index_tables_cpu, non_blocking=True)

        history_tokens = max(
            (int(t.numel()) for t in handle._dst_token_indices.values()), default=0
        )
        handle._scatter_blocks = min(
            self._scatter_blocks, max(1, history_tokens // _TOKENS_PER_SCATTER_BLOCK)
        )

    def _wait_and_scatter_host(
        self, handle: LoadHandle, transfer_started: float, doorbell: _HostDoorbell
    ) -> None:
        num_sources = len(handle._sessions)
        source_flags = doorbell.flags_u64[:num_sources]
        self._prepare_load_stream_tables(handle)

        ring_slots = self._cfg.ring_slots
        pending_credits: deque[tuple[int, DeviceEvent]] = deque()
        for layer in range(self._num_layers):
            if len(pending_credits) >= ring_slots:
                self._drain_ready_credits(
                    pending_credits, handle, source_flags, block_one=True
                )
            self._wait_for_layer_doorbells(
                handle, source_flags, layer, transfer_started, pending_credits
            )
            if layer == 0:
                handle._startup_wait_ms = (time.perf_counter() - transfer_started) * 1e3

            if self._num_shards == 1:
                event = self._restore_layer_on_stream(handle, layer)
                handle._layer_events[layer] = event
                handle._layer_ready[layer].set()
            else:
                handle._layer_ready[layer].set()
                handle._layer_consumed[layer].wait()
                if handle._cancelled.is_set():
                    raise _LoadCancelled(f"Rivus load cancelled at layer {layer}")
                event = handle._layer_events[layer]

            if event is not None:
                pending_credits.append((layer, event))
                self._drain_ready_credits(pending_credits, handle, source_flags)
            else:
                source_flags[:, self._num_layers + (layer % ring_slots)] = layer + 1

        while pending_credits:
            self._drain_ready_credits(pending_credits, handle, source_flags, block_one=True)

    def _wait_and_scatter_device(
        self, handle: LoadHandle, transfer_started: float, doorbell: _DeviceDoorbell
    ) -> None:
        """Zero-host-sync device doorbell pipeline with unified watchdog and dynamic RatePolicy."""
        num_sources = len(handle._sessions)
        self._prepare_load_stream_tables(handle)

        if self._num_shards == 1:
            for layer in range(self._num_layers):
                event = self._restore_layer_on_stream(handle, layer)
                handle._layer_events[layer] = event
                handle._layer_ready[layer].set()
            done_event = handle._layer_events[self._num_layers - 1]
            is_complete = lambda: done_event is None or done_event.query()
        else:
            for layer in range(self._num_layers):
                handle._layer_ready[layer].set()
            last_consumed = handle._layer_consumed[self._num_layers - 1]

            def is_complete() -> bool:
                if not last_consumed.is_set():
                    return False
                last_ev = handle._layer_events[self._num_layers - 1]
                return last_ev is None or last_ev.query()

        while not is_complete():
            self._maybe_apply_device_rate_policy(handle)
            if handle._cancelled.is_set():
                raise _LoadCancelled("Rivus load cancelled during device-doorbell transfer")
            if time.perf_counter() - transfer_started > self._cfg.transfer_timeout_s:
                err = TimeoutError("Rivus transfer timed out in device-doorbell mode")
                with self._restore_lock:
                    if handle._error is None:
                        handle._error = err
                raise err
            time.sleep(0.001)
        self._maybe_apply_device_rate_policy(handle)

        # Single post-load check catches mid-transfer DOORBELL_ERROR published by a source.
        if doorbell.has_source_error(num_sources):
            raise RuntimeError("Rivus source aborted transfer (DOORBELL_ERROR)")

    def _dummy_sharded_allgather_on_stream(
        self, handle: LoadHandle, layer: int
    ) -> DeviceEvent:
        assert self._gather_ring is not None
        event = self._dev_mod.Event(blocking=True)
        slot = layer % self._cfg.ring_slots
        canon_bytes = handle._canonical_layer_bytes[layer]
        with self._dev_mod.stream(self._load_stream):
            if canon_bytes > 0 and handle._max_num_pages > 0:
                local_start = slot * handle._canonical_slot_bytes
                local_slice = self._ring[local_start : local_start + canon_bytes]
                gather_start = slot * handle._canonical_slot_bytes * self._num_shards
                gather_slice = self._gather_ring[
                    gather_start : gather_start + canon_bytes * self._num_shards
                ]
                torch.distributed.all_gather_into_tensor(
                    gather_slice, local_slice, group=self._gather_group
                )
            event.record(self._load_stream)
        return event

    def _restore_layer_on_stream(
        self, handle: LoadHandle, layer: int
    ) -> DeviceEvent:
        kernels = load_kernels(self._device.type)
        event = self._dev_mod.Event(blocking=True, enable_timing=(layer == 0))
        slot = layer % self._cfg.ring_slots
        layer_bytes = handle._layer_bytes[layer]
        dev_db = self._doorbell if isinstance(self._doorbell, _DeviceDoorbell) else None
        num_sources = len(handle._sessions)

        with self._dev_mod.stream(self._load_stream):
            load_sh = stream_handle(self._load_stream) if dev_db is not None else None
            wait_start_ev = (
                self._dev_mod.Event(enable_timing=True)
                if (layer == 0 and dev_db is not None)
                else None
            )
            if wait_start_ev is not None:
                wait_start_ev.record(self._load_stream)

            if dev_db is not None:
                dev_db.enqueue_layer_wait(kernels, num_sources, layer, load_sh)

            start_ev = self._dev_mod.Event(enable_timing=True) if layer == 0 else None
            if start_ev is not None:
                start_ev.record(self._load_stream)

            if layer_bytes > 0 and handle._max_num_pages > 0:
                if self._num_shards > 1:
                    assert self._gather_ring is not None
                    canon_bytes = handle._canonical_layer_bytes[layer]
                    if handle._canonical_gather_tables:
                        assert self._canonical_slot_buf is not None
                        assert handle._canonical_index_tables_gpu is not None
                        kernels.scatter_strided_to_paged(
                            handle._slot_tables[layer][slot],
                            handle._canonical_index_tables_gpu,
                            handle._canonical_meta[layer],
                            1,
                            handle._scatter_blocks,
                            1,
                            0,
                        )
                        local_slice = self._canonical_slot_buf[:canon_bytes]
                        scatter_table = handle._canonical_gather_tables[layer][slot]
                    else:
                        local_start = slot * handle._ring_slot_bytes
                        local_slice = self._ring[local_start : local_start + canon_bytes]
                        scatter_table = handle._slot_tables[layer][slot]
                    gather_start = slot * handle._canonical_slot_bytes * self._num_shards
                    gather_slice = self._gather_ring[
                        gather_start : gather_start + canon_bytes * self._num_shards
                    ]
                    torch.distributed.all_gather_into_tensor(
                        gather_slice, local_slice, group=self._gather_group
                    )
                    rank_stride = canon_bytes
                else:
                    scatter_table = handle._slot_tables[layer][slot]
                    rank_stride = 0

                if dev_db is not None:
                    kernels.scatter_strided_to_paged(
                        scatter_table,
                        self._dst_index_tables_gpu,
                        self._region_meta[layer],
                        self._page_tokens,
                        handle._scatter_blocks,
                        self._num_shards,
                        rank_stride,
                        abort_flag=dev_db.abort_flag,
                    )
                else:
                    kernels.scatter_strided_to_paged(
                        scatter_table,
                        self._dst_index_tables_gpu,
                        self._region_meta[layer],
                        self._page_tokens,
                        handle._scatter_blocks,
                        self._num_shards,
                        rank_stride,
                    )

            if dev_db is not None and layer < self._num_layers - self._cfg.ring_slots:
                dev_db.enqueue_layer_credit(kernels, num_sources, layer, slot, load_sh)
            event.record(self._load_stream)

        if layer == 0:
            if start_ev is not None:
                handle._layer0_start_event = start_ev
            if wait_start_ev is not None:
                handle._layer0_wait_start_event = wait_start_ev
        return event

    def _destroy_gather_group(self) -> None:
        if not self._owns_gather_group:
            return
        self._owns_gather_group = False
        group = self._gather_group
        self._gather_group = self._tp_group
        if (
            group is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.destroy_process_group(group)

    def _unregister_all_mrs(self) -> Exception | None:
        first_error: Exception | None = None
        registered = self._registered_mrs
        self._registered_mrs = []
        for unregister_fn, ptr in registered:
            try:
                unregister_fn(ptr)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        return first_error


class _LoadCancelled(RuntimeError):
    """Internal sentinel distinguishing intentional cancellation from transfer failures."""


class _DoorbellChannel:
    """Internal owner for doorbell, credit, warmup, and optional device-side abort buffers."""

    mode: ResolvedDoorbellMode
    _backing: torch.Tensor
    _flag_stride: int
    _num_layers: int
    _max_sources: int
    _base_ptr: int
    _warmup_addr: int

    @property
    def base_ptr(self) -> int:
        return self._base_ptr

    @property
    def warmup_addr(self) -> int:
        return self._warmup_addr

    def source_doorbell_addr(self, src_idx: int) -> int:
        return self._base_ptr + src_idx * self._flag_stride * 8

    def quarantine_buffers(self) -> list[torch.Tensor]:
        return [self._backing]

    def register(
        self,
        reg_gpu: RegisterFn | None,
        unreg_gpu: UnregisterFn | None,
        reg_host: RegisterFn | None,
        unreg_host: UnregisterFn | None,
    ) -> tuple[UnregisterFn, int] | None:
        raise NotImplementedError

    def reset(self, num_sources: int, load_stream: Any) -> None:
        raise NotImplementedError

    def abort(self, num_sources: int) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _HostDoorbell(_DoorbellChannel):
    """Pinned host-memory doorbell and credit channel polled by the worker thread."""

    mode: ResolvedDoorbellMode = "host"

    def __init__(
        self,
        device: torch.device,
        dev_mod: Any,
        *,
        max_sources: int,
        num_layers: int,
        ring_slots: int,
    ) -> None:
        self._max_sources = max_sources
        self._num_layers = num_layers
        self._flag_stride = num_layers + ring_slots
        total_u64 = max_sources * self._flag_stride + 8
        with dev_mod.device(device):
            self._backing = torch.zeros(total_u64, dtype=torch.int64, pin_memory=True)
        self.flags_u64 = (
            self._backing[: max_sources * self._flag_stride]
            .numpy()
            .view(np.uint64)
            .reshape(max_sources, self._flag_stride)
        )
        self._base_ptr = self._backing.data_ptr()
        self._warmup_addr = self._base_ptr + max_sources * self._flag_stride * 8

    def register(
        self,
        reg_gpu: RegisterFn | None,
        unreg_gpu: UnregisterFn | None,
        reg_host: RegisterFn | None,
        unreg_host: UnregisterFn | None,
    ) -> tuple[UnregisterFn, int] | None:
        if reg_host is None:
            return None
        reg_host(self._base_ptr, self._backing.numel() * 8)
        return (unreg_host, self._base_ptr) if unreg_host is not None else None

    def reset(self, num_sources: int, load_stream: Any) -> None:
        _ = load_stream
        self.flags_u64[:num_sources].fill(0)

    def abort(self, num_sources: int) -> None:
        self.flags_u64[:num_sources, self._num_layers :] = DOORBELL_ERROR


class _DeviceDoorbell(_DoorbellChannel):
    """Device HBM doorbell, credit, and abort-flag channel for zero-host-sync pipelines."""

    mode: ResolvedDoorbellMode = "device"

    def __init__(
        self,
        device: torch.device,
        dev_mod: Any,
        *,
        max_sources: int,
        num_layers: int,
        ring_slots: int,
    ) -> None:
        self._dev_mod = dev_mod
        self._max_sources = max_sources
        self._num_layers = num_layers
        # Align each source row to 4 uint64s (32B) so every row is 32B-aligned for wait_doorbell.
        self._flag_stride = align_up(num_layers + ring_slots, 4)
        flags_u64 = max_sources * self._flag_stride
        warmup_u64 = 8  # 64B warmup tail (multiple of 32B)
        abort_u64 = 4  # 32B-aligned abort_flag block for device kernels
        with dev_mod.device(device):
            self._backing = torch.zeros(
                flags_u64 + warmup_u64 + abort_u64, dtype=torch.int64, device=device
            )
            self._abort_stream = dev_mod.Stream(device=device)
        self.flags_device = self._backing[:flags_u64].view(max_sources, self._flag_stride)
        self.abort_flag = self._backing[flags_u64 + warmup_u64 :]
        self._base_ptr = self._backing.data_ptr()
        self._warmup_addr = self._base_ptr + flags_u64 * 8

    def register(
        self,
        reg_gpu: RegisterFn | None,
        unreg_gpu: UnregisterFn | None,
        reg_host: RegisterFn | None,
        unreg_host: UnregisterFn | None,
    ) -> tuple[UnregisterFn, int] | None:
        if reg_gpu is None:
            return None
        reg_gpu(self._base_ptr, self._backing.numel() * 8)
        return (unreg_gpu, self._base_ptr) if unreg_gpu is not None else None

    def reset(self, num_sources: int, load_stream: Any) -> None:
        with self._dev_mod.stream(load_stream):
            self.flags_device[:num_sources].zero_()
            self.abort_flag.zero_()
        load_stream.synchronize()

    def abort(self, num_sources: int) -> None:
        with self._dev_mod.stream(self._abort_stream):
            # Mark abort_flag first so downstream scatter/credit kernels skip immediately once
            # wait_doorbell unblocks on DOORBELL_ERROR (_DOORBELL_ERROR_I64 == UINT64_MAX).
            self.abort_flag.fill_(1)
            self.flags_device[:num_sources].fill_(_DOORBELL_ERROR_I64)
        self._abort_stream.synchronize()

    def enqueue_layer_wait(
        self, kernels: Any, num_sources: int, layer: int, stream_ptr: int | None
    ) -> None:
        for src_idx in range(num_sources):
            kernels.wait_doorbell(
                self.flags_device[src_idx],
                layer,
                layer + 1,
                stream=stream_ptr,
                abort_flag=self.abort_flag,
            )

    def enqueue_layer_credit(
        self, kernels: Any, num_sources: int, layer: int, slot: int, stream_ptr: int | None
    ) -> None:
        if num_sources <= 0:
            return
        kernels.write_u64_strided(
            self._backing,
            self._flag_stride,
            self._num_layers + slot,
            num_sources,
            layer + 1,
            stream=stream_ptr,
            abort_flag=self.abort_flag,
        )

    def has_source_error(self, num_sources: int) -> bool:
        if int(self.abort_flag[0].item()) != 0:
            return True
        flags_cpu = self.flags_device[:num_sources, : self._num_layers].cpu()
        return bool((flags_cpu == _DOORBELL_ERROR_I64).any().item())

    def close(self) -> None:
        self._abort_stream.synchronize()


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


def _create_gather_group(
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
