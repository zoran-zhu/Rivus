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
from typing import Any

import torch

from rivus.device import (
    DeviceEvent,
    create_gather_group,
    device_module,
    multi_processor_count,
    require_accelerator,
    stream_handle,
)
from rivus.kernels import load_kernels
from rivus.kv_spec import (
    SHARD_ALIGNMENT_BYTES,
    KVPoolSpec,
    RegisterFn,
    UnregisterFn,
    align_up,
    normalize_pool_map,
)
from rivus.prefix_ring import PrefixRingPlanner, ScatterPlan
from rivus.rate_policy import ForwardBatchMeta, RatePolicy, UnlimitedRatePolicy

logger = logging.getLogger(__name__)

# Terminal error sentinel matching C++ rivus::kDoorbellError (INT64_MAX).
# Satisfies unsigned >= target (Ascend) and CUDA cuStreamWaitValue64 GEQ cyclic signed diff.
DOORBELL_ERROR: int = (1 << 63) - 1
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
    """Sizing and flow-control settings for Rivus's device receive ring buffer.

    Typical fields:
        ring_bytes: Total device receive ring capacity in bytes (divided across ``ring_slots``).
        ring_slots: Number of pipelined ring slots (controls in-flight layer lookahead).
        max_sources: Maximum concurrent source peers per prefix load.
        max_pages: Maximum KV pages loaded in a single request.
        transfer_timeout_s: Per-load timeout in seconds before aborting stalled transfers.

    Advanced overrides (leave at defaults unless tuning hardware):
        scatter_blocks: Override GPU/NPU block count for the paged-KV scatter kernel.
    """

    ring_bytes: int = 64 * 1024 * 1024
    ring_slots: int = 4
    max_sources: int = 16
    max_pages: int = 4096
    scatter_blocks: int | None = None
    transfer_timeout_s: float = 30.0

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
        self._event_bank: list[DeviceEvent] | None = None
        self._layer_consumed: tuple[threading.Event, ...] = (
            tuple(threading.Event() for _ in range(num_layers)) if sharded else ()
        )
        self._done = threading.Event()
        self._cancelled = threading.Event()
        self._error: BaseException | None = None
        self._sessions: list[_OpenedSession] = []
        self._plan: ScatterPlan | None = None
        self._canonical_layer_bytes: list[int] = []
        self._canonical_slot_bytes = 0
        self._scatter_blocks = 1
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
        self._plan = None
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

        first = pools[0]
        self._device = require_accelerator(first.device, "LoadReceiver")
        self._dev_mod = device_module(self._device)
        self._num_layers = first.num_layers
        self._max_page_tokens = max(p.page_tokens for p in self._pools)
        # Reserve half of NPU AIV cores for concurrent forward overlap and stay within SyncAll cap.
        self._scatter_blocks = (
            self._cfg.scatter_blocks
            if self._cfg.scatter_blocks is not None
            else (
                max(1, multi_processor_count(self._device) // 2)
                if self._device.type == "npu"
                else 16 * multi_processor_count(self._device)
            )
        )

        self._ring_planner = PrefixRingPlanner(
            pools,
            device=self._device,
            dev_mod=self._dev_mod,
            tp_group=tp_group,
            ring_bytes=self._cfg.ring_bytes,
            ring_slots=self._cfg.ring_slots,
            max_pages=self._cfg.max_pages,
        )
        self._ring = self._ring_planner.ring
        self._num_shards = self._ring_planner.num_shards
        self._gather_group, self._owns_gather_group = (
            create_gather_group(tp_group, self._device, self._cfg.transfer_timeout_s)
            if self._num_shards > 1
            else (tp_group, False)
        )
        try:
            self._doorbell = _DeviceDoorbell(
                self._device,
                self._dev_mod,
                max_sources=self._cfg.max_sources,
                num_layers=self._num_layers,
                ring_slots=self._cfg.ring_slots,
            )
            with self._dev_mod.device(self._device):
                self._dst_index_tables_cpu = torch.zeros(
                    (self._ring_planner.num_regions, 2), dtype=torch.int64, pin_memory=True
                )
            self._dst_index_tables_gpu = torch.zeros(
                (self._ring_planner.num_regions, 2), dtype=torch.int64, device=self._device
            )

            with self._dev_mod.device(self._device):
                self._load_stream = self._dev_mod.Stream(device=self._device)
                self._layer0_start_event = self._dev_mod.Event(enable_timing=True)
                self._layer0_wait_start_event = self._dev_mod.Event(enable_timing=True)
                initial_bank = [
                    self._dev_mod.Event(enable_timing=(i == 0)) for i in range(self._num_layers)
                ]
            self._event_bank_lock = threading.Lock()
            self._event_banks: deque[list[DeviceEvent]] = deque([initial_bank])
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
            if int(idx_tensor.numel()) % pool.page_tokens != 0:
                raise ValueError(
                    f"dst_token_indices[{pool.name!r}] length ({idx_tensor.numel()}) "
                    f"must be a multiple of page_tokens ({pool.page_tokens})"
                )
            n_pages = int(idx_tensor.numel()) // pool.page_tokens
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
            canonical_layer_bytes, canonical_slot_bytes, _ = (
                self._ring_planner.compute_canonical_layout(num_pages_by_pool)
            )
            if canonical_slot_bytes > self._ring_planner.slot_capacity_bytes:
                raise ValueError(
                    f"per-layer receive buffer requirement ({canonical_slot_bytes} B) exceeds "
                    f"RingConfig slot capacity ({self._ring_planner.slot_capacity_bytes} B); "
                    "increase RingConfig.ring_bytes or reduce ring_slots / prefix length"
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

        In ``sharded`` transfer mode (``num_shards > 1``), transfer failures participate in a
        dummy ``all_gather_into_tensor`` (skipping KV scatter) so sibling ranks never deadlock on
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
        self._release_event_bank(handle)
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

        _run(self._ring_planner.synchronize)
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
        num_regions = self._ring_planner.num_regions
        with self._dev_mod.stream(self._load_stream):
            src = torch.zeros((num_regions, 16), dtype=torch.uint8, device=self._device)
            dst = torch.zeros_like(src)
            ptrs = torch.tensor(
                [[src[i].data_ptr() for i in range(num_regions)]],
                dtype=torch.int64,
                device=self._device,
            )
            indices = torch.zeros(1, dtype=torch.int64, device=self._device)
            dst_tables = torch.tensor(
                [[indices.data_ptr(), 1]] * num_regions,
                dtype=torch.int64,
                device=self._device,
            )
            meta = torch.tensor(
                [[dst[i].data_ptr(), 16, 16, 1, 1] for i in range(num_regions)],
                dtype=torch.int64,
                device=self._device,
            )
            kernels.scatter_strided_to_paged(ptrs, dst_tables, meta, 1, 1, 1, 0)
        self._load_stream.synchronize()

    def _acquire_event_bank(self) -> list[DeviceEvent]:
        with self._event_bank_lock:
            if self._event_banks:
                return self._event_banks.popleft()
        with self._dev_mod.device(self._device):
            return [self._dev_mod.Event(enable_timing=(i == 0)) for i in range(self._num_layers)]

    def _release_event_bank(self, handle: LoadHandle) -> None:
        bank = handle._event_bank
        handle._event_bank = None
        handle._layer_events = [None] * handle._num_layers
        if bank is None:
            return
        with self._event_bank_lock:
            if len(self._event_banks) < 4:
                self._event_banks.append(bank)

    def _run_load_task(self, handle: LoadHandle) -> None:
        from rivus import _C

        transferred = False
        try:
            handle._event_bank = self._acquire_event_bank()
            ring_layout = self._ring_planner.compute_source_layout(handle._sources)

            if handle._max_num_pages == 0:
                handle._plan = self._ring_planner.prepare_plan(
                    sources=handle._sources,
                    dst_page_positions=handle._dst_page_positions,
                    num_pages_by_pool=handle._num_pages_by_pool,
                    max_num_pages=handle._max_num_pages,
                    ring_layout=ring_layout,
                    canonical_layer_bytes=handle._canonical_layer_bytes,
                    canonical_slot_bytes=handle._canonical_slot_bytes,
                    load_stream=self._load_stream,
                )
                transferred = True
                return

            num_sources = len(handle._sources)
            self._doorbell.reset(num_sources, self._load_stream)
            initial_rate = self._rate_policy.initial_bytes_per_sec()

            started = time.perf_counter()
            for src_idx, source in enumerate(handle._sources):
                ring_desc = _C.ReceiveRing()
                ring_desc.receiver_endpoint = self._receiver_endpoint
                ring_desc.ring_base_addr = self._ring_planner.ring_base_addr
                ring_desc.warmup_addr = self._doorbell.warmup_addr
                ring_desc.doorbell_base_addr = self._doorbell.source_doorbell_addr(src_idx)
                ring_desc.ring_slots = self._cfg.ring_slots
                ring_desc.slot_bytes = ring_layout.slot_bytes
                ring_desc.layer_offsets = ring_layout.source_offsets[src_idx]

                req = _C.GatherPushRequest()
                req.source = source
                req.target_ring = ring_desc
                # Remote peers own their own NIC/rail; sending the receiver's local rail_hint
                # fails when a cross-rank source runs on a different NIC (e.g. mlx5_0 -> mlx5_1).
                req.rail_hint = (
                    self._rail_hint if self._is_local_source(source.source_rpc_addr) else ""
                )
                req.requested_bytes_per_sec = initial_rate

                reply = self._source_client(source.source_rpc_addr).start_gather_push_session(req)
                handle._sessions.append(
                    _OpenedSession(
                        source_rpc_addr=source.source_rpc_addr,
                        session_id=reply.session_id,
                        layer_offsets=ring_layout.source_offsets[src_idx],
                        layer_bytes=ring_layout.source_layer_bytes[src_idx],
                    )
                )

            handle._plan = self._ring_planner.prepare_plan(
                sources=handle._sources,
                dst_page_positions=handle._dst_page_positions,
                num_pages_by_pool=handle._num_pages_by_pool,
                max_num_pages=handle._max_num_pages,
                ring_layout=ring_layout,
                canonical_layer_bytes=handle._canonical_layer_bytes,
                canonical_slot_bytes=handle._canonical_slot_bytes,
                load_stream=self._load_stream,
            )
            self._wait_and_scatter(handle, started)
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
            # Synchronize under _restore_lock so any in-flight sharded wait_layer finishes
            # enqueuing on _load_stream before GPU streams drain and runtime refs are released.
            with self._restore_lock:
                if not drained:
                    err = RuntimeError("Rivus source session drain failed; receive ring quarantined")
                    if handle._error is None or isinstance(handle._error, _LoadCancelled):
                        handle._error = err
                if not transferred:
                    for sync_fn in (self._ring_planner.synchronize, self._load_stream.synchronize):
                        try:
                            sync_fn()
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
        for r in self._ring_planner.regions:
            dst_cpu[r.region_index, 0] = handle._dst_token_indices[r.pool_name].data_ptr()
            dst_cpu[r.region_index, 1] = handle._num_pages_by_pool[r.pool_name]
        with self._dev_mod.stream(self._load_stream):
            self._dst_index_tables_gpu.copy_(self._dst_index_tables_cpu, non_blocking=True)
            check_contig = getattr(load_kernels(self._device.type), "check_contiguous", None)
            if check_contig is not None and handle._max_num_pages > 0:
                check_contig(
                    self._dst_index_tables_gpu,
                    self._ring_planner.region_geometry,
                    handle._max_num_pages,
                    self._max_page_tokens,
                    self._doorbell.contig_flag,
                    stream=stream_handle(self._load_stream),
                )

        history_tokens = max(
            (int(t.numel()) for t in handle._dst_token_indices.values()), default=0
        )
        handle._scatter_blocks = min(
            self._scatter_blocks, max(1, history_tokens // _TOKENS_PER_SCATTER_BLOCK)
        )

    def _wait_and_scatter(self, handle: LoadHandle, transfer_started: float) -> None:
        """Zero-host-sync device doorbell pipeline with watchdog and dynamic RatePolicy."""
        self._prepare_load_stream_tables(handle)

        if self._num_shards == 1:
            for layer in range(self._num_layers):
                event = self._restore_layer_on_stream(handle, layer)
                handle._layer_events[layer] = event
                handle._layer_ready[layer].set()
            done_event = handle._layer_events[self._num_layers - 1]
            assert done_event is not None

            def is_complete() -> bool:
                return bool(done_event.query())
        else:
            for layer in range(self._num_layers):
                handle._layer_ready[layer].set()
            last_consumed = handle._layer_consumed[self._num_layers - 1]

            def is_complete() -> bool:
                if handle._cancelled.is_set() or not last_consumed.is_set():
                    return False
                last_ev = handle._layer_events[self._num_layers - 1]
                return last_ev is not None and bool(last_ev.query())

        while not is_complete():
            self._maybe_apply_device_rate_policy(handle)
            if handle._cancelled.is_set():
                raise _LoadCancelled("Rivus load cancelled during transfer")
            if time.perf_counter() - transfer_started > self._cfg.transfer_timeout_s:
                err = TimeoutError("Rivus transfer timed out")
                with self._restore_lock:
                    if handle._error is None:
                        handle._error = err
                raise err
            time.sleep(0.0002)
        if handle._cancelled.is_set():
            raise _LoadCancelled("Rivus load cancelled during transfer")
        self._maybe_apply_device_rate_policy(handle)

        # Single post-load check catches mid-transfer DOORBELL_ERROR published by a source.
        if self._doorbell.has_source_error():
            raise RuntimeError("Rivus source aborted transfer (DOORBELL_ERROR)")

    def _dummy_sharded_allgather_on_stream(
        self, handle: LoadHandle, layer: int
    ) -> DeviceEvent:
        gather_ring = self._ring_planner.gather_ring
        assert gather_ring is not None
        event = (
            handle._event_bank[layer]
            if handle._event_bank is not None
            else self._dev_mod.Event(enable_timing=False)
        )
        slot = layer % self._cfg.ring_slots
        canon_bytes = handle._canonical_layer_bytes[layer]
        with self._dev_mod.stream(self._load_stream):
            if canon_bytes > 0 and handle._max_num_pages > 0:
                local_start = slot * handle._canonical_slot_bytes
                local_slice = self._ring[local_start : local_start + canon_bytes]
                gather_start = slot * handle._canonical_slot_bytes * self._num_shards
                gather_slice = gather_ring[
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
        plan = handle._plan
        assert plan is not None
        assert handle._event_bank is not None
        kernels = load_kernels(self._device.type)
        event = handle._event_bank[layer]
        slot = layer % self._cfg.ring_slots
        layer_bytes = plan.layer_bytes[layer]
        num_sources = len(handle._sessions)

        with self._dev_mod.stream(self._load_stream):
            load_sh = stream_handle(self._load_stream)
            wait_start_ev = self._layer0_wait_start_event if layer == 0 else None
            if wait_start_ev is not None:
                wait_start_ev.record(self._load_stream)

            write_credit = layer < self._num_layers - self._cfg.ring_slots
            has_fused = self._num_shards == 1 and hasattr(kernels, "wait_scatter_credit")
            # Keep layer 0 split under compute-aware rate policies (even if batch_meta arrives
            # late via on_first_layer_begin) so startup_wait_ms and restore_ms stay separate.
            use_fused = has_fused and (
                layer > 0 or isinstance(self._rate_policy, UnlimitedRatePolicy)
            )
            if use_fused:
                start_ev = self._layer0_start_event if layer == 0 else None
                if start_ev is not None:
                    start_ev.record(self._load_stream)
                has_data = layer_bytes > 0 and handle._max_num_pages > 0
                self._doorbell.enqueue_fused_layer_restore(
                    kernels,
                    num_sources,
                    layer,
                    slot,
                    write_credit=write_credit,
                    src_page_ptrs=plan.slot_tables[layer][slot] if has_data else None,
                    dst_index_tables=self._dst_index_tables_gpu,
                    region_meta=self._ring_planner.region_meta[layer],
                    page_tokens=self._max_page_tokens,
                    block_quota=handle._scatter_blocks if has_data else 1,
                    stream_ptr=load_sh,
                )
            else:
                self._doorbell.enqueue_layer_wait(kernels, num_sources, layer, load_sh)

                start_ev = self._layer0_start_event if layer == 0 else None
                if start_ev is not None:
                    start_ev.record(self._load_stream)

                if layer_bytes > 0 and handle._max_num_pages > 0:
                    layer_shards = self._ring_planner.layer_num_shards[layer]
                    if layer_shards > 1:
                        gather_ring = self._ring_planner.gather_ring
                        assert gather_ring is not None
                        canon_bytes = plan.canonical_layer_bytes[layer]
                        if plan.canonical_gather_tables:
                            canon_buf = self._ring_planner.canonical_slot_buf
                            assert canon_buf is not None
                            assert plan.canonical_index_tables_gpu is not None
                            kernels.scatter_strided_to_paged(
                                plan.slot_tables[layer][slot],
                                plan.canonical_index_tables_gpu,
                                plan.canonical_meta[layer],
                                1,
                                handle._scatter_blocks,
                                1,
                                0,
                                abort_flag=self._doorbell.abort_flag,
                            )
                            local_slice = canon_buf[:canon_bytes]
                            scatter_table = plan.canonical_gather_tables[layer][slot]
                        else:
                            local_start = slot * plan.ring_slot_bytes
                            local_slice = self._ring[local_start : local_start + canon_bytes]
                            scatter_table = plan.slot_tables[layer][slot]
                        gather_start = slot * plan.canonical_slot_bytes * self._num_shards
                        gather_slice = gather_ring[
                            gather_start : gather_start + canon_bytes * layer_shards
                        ]
                        torch.distributed.all_gather_into_tensor(
                            gather_slice, local_slice, group=self._gather_group
                        )
                        rank_stride = canon_bytes
                    else:
                        scatter_table = plan.slot_tables[layer][slot]
                        rank_stride = 0

                    scatter_kwargs: dict[str, Any] = {"abort_flag": self._doorbell.abort_flag}
                    if getattr(kernels, "check_contiguous", None) is not None:
                        scatter_kwargs["contig_flag"] = self._doorbell.contig_flag
                    kernels.scatter_strided_to_paged(
                        scatter_table,
                        self._dst_index_tables_gpu,
                        self._ring_planner.region_meta[layer],
                        self._max_page_tokens,
                        handle._scatter_blocks,
                        layer_shards,
                        rank_stride,
                        **scatter_kwargs,
                    )

                if write_credit:
                    self._doorbell.enqueue_layer_credit(kernels, num_sources, layer, slot, load_sh)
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


class _DeviceDoorbell:
    """Device HBM doorbell, credit, and abort-flag channel for zero-host-sync pipelines."""

    def __init__(
        self,
        device: torch.device,
        dev_mod: Any,
        *,
        max_sources: int,
        num_layers: int,
        ring_slots: int,
    ) -> None:
        self._device = device
        self._dev_mod = dev_mod
        self._max_sources = max_sources
        self._num_layers = num_layers
        # Align each source row to 4 uint64s (32B) so every row is 32B-aligned for wait_doorbell.
        self._flag_stride = align_up(num_layers + ring_slots, 4)
        flags_u64 = max_sources * self._flag_stride
        warmup_u64 = 8  # 64B warmup tail (multiple of 32B)
        abort_u64 = 4  # 32B-aligned abort_flag block for device kernels
        contig_u64 = 4  # 32B-aligned contig_flag block for once-per-load contiguity check
        total_u64 = flags_u64 + warmup_u64 + abort_u64 + contig_u64
        with dev_mod.device(device):
            dev_idx = int(device.index) if device.index is not None else 0
            self._backing = load_kernels(device.type).alloc_doorbell_u64(total_u64, dev_idx)
            self._abort_stream = dev_mod.Stream(device=device)
        self.flags_device = self._backing[:flags_u64].view(max_sources, self._flag_stride)
        self._abort_off = flags_u64 + warmup_u64
        self.abort_flag = self._backing[self._abort_off : self._abort_off + abort_u64]
        self.contig_flag = self._backing[self._abort_off + abort_u64 :]
        self._base_ptr = self._backing.data_ptr()
        self._warmup_addr = self._base_ptr + flags_u64 * 8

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
    ) -> tuple[UnregisterFn, int] | None:
        if reg_gpu is None:
            return None
        reg_gpu(self._base_ptr, self._backing.numel() * 8)
        return (unreg_gpu, self._base_ptr) if unreg_gpu is not None else None

    def reset(self, num_sources: int, load_stream: Any) -> None:
        with self._dev_mod.stream(load_stream):
            self.flags_device[:num_sources].zero_()
            self._backing[self._abort_off :].zero_()
        load_stream.synchronize()

    def abort(self, num_sources: int) -> None:
        kernels = load_kernels(self._device.type)
        with self._dev_mod.stream(self._abort_stream):
            abort_sh = stream_handle(self._abort_stream)
            # Mark abort_flag first using preloaded system-scope kernels (never ATen fill_,
            # which can trigger lazy CUDA module loading against a blocked cuStreamWaitValue64).
            kernels.write_u64_strided(self.abort_flag, 1, 0, 1, 1, stream=abort_sh)
            kernels.write_u64_strided(
                self._backing,
                1,
                0,
                num_sources * self._flag_stride,
                DOORBELL_ERROR,
                stream=abort_sh,
            )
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
        # When abort_flag is set (e.g. one source aborted in a multi-source load), write
        # DOORBELL_ERROR into every credit slot so healthy sources abort instead of stalling.
        kernels.write_u64_strided(
            self._backing,
            self._flag_stride,
            self._num_layers + slot,
            num_sources,
            layer + 1,
            stream=stream_ptr,
            abort_flag=self.abort_flag,
            abort_value=DOORBELL_ERROR,
        )

    def enqueue_fused_layer_restore(
        self,
        kernels: Any,
        num_sources: int,
        layer: int,
        slot: int,
        *,
        write_credit: bool,
        src_page_ptrs: torch.Tensor | None,
        dst_index_tables: torch.Tensor,
        region_meta: torch.Tensor,
        page_tokens: int,
        block_quota: int,
        stream_ptr: int | None,
    ) -> None:
        kernels.wait_scatter_credit(
            self._backing,
            self._flag_stride,
            num_sources,
            layer,
            self._num_layers + slot,
            write_credit,
            src_page_ptrs,
            dst_index_tables,
            region_meta,
            page_tokens,
            block_quota,
            abort_flag=self.abort_flag,
            contig_flag=self.contig_flag,
            stream=stream_ptr,
        )

    def has_source_error(self) -> bool:
        return int(self.abort_flag[0].item()) != 0

    def close(self) -> None:
        self._abort_stream.synchronize()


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
