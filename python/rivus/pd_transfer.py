"""PD disaggregation sender, layer signaling, and GPU receive/restore pool."""

from __future__ import annotations

import logging
import math
import threading
import time
from bisect import bisect_left
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch

from rivus.device import (
    DeviceEvent,
    DeviceStream,
    device_module,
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
    compute_shard_bytes,
    validate_packed_buffer,
)
from rivus.rate_policy import UNLIMITED_RATE

logger = logging.getLogger(__name__)

_MAX_PENDING_PD_CANCELS = 1024


@dataclass(frozen=True)
class PDReservedSlice:
    """Allocated contiguous receive slice for one target KV buffer."""

    name: str
    start_page: int
    num_pages: int
    addr: int
    size_bytes: int


@dataclass(frozen=True)
class PDReservation:
    """Immutable public handle for one reserved PD receive allocation."""

    request_id: str
    slices: dict[str, PDReservedSlice]


class PDSession:
    """Request-scoped PD push session sharing one rail reservation across layers."""

    def __init__(self, sender: PDSender, runtime: Any, request_id: str, sid: int) -> None:
        self._sender = sender
        self._runtime = runtime
        self._request_id = request_id
        self._sid = sid
        self._lock = threading.Lock()
        self._closed = False

    @property
    def request_id(self) -> str:
        return self._request_id

    @property
    def closed(self) -> bool:
        return self._closed

    def push(
        self,
        src_addrs: Sequence[int],
        dst_addrs: Sequence[int],
        sizes: Sequence[int],
        *,
        timeout_s: float = 30.0,
    ) -> None:
        """Push one batch of contiguous PD KV ranges (e.g. one layer) on this session."""
        if not (len(src_addrs) == len(dst_addrs) == len(sizes)):
            raise ValueError(
                f"src_addrs ({len(src_addrs)}), dst_addrs ({len(dst_addrs)}), and sizes "
                f"({len(sizes)}) must have equal length"
            )
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be finite and positive, got {timeout_s}")
        with self._lock:
            if self._closed:
                raise RuntimeError(f"PDSession {self._request_id!r} is closed")
        if not src_addrs:
            return
        timeout_ms = max(1, int(round(timeout_s * 1000.0)))
        self._runtime.push_ranges(
            self._sid, list(src_addrs), list(dst_addrs), list(sizes), timeout_ms
        )

    def set_rate(self, rate_bytes_per_sec: int) -> None:
        """Update the target rate (bytes/s) for subsequent pushes on this session."""
        if not (0 < rate_bytes_per_sec <= UNLIMITED_RATE):
            raise ValueError(f"rate_bytes_per_sec out of range: {rate_bytes_per_sec}")
        with self._lock:
            if self._closed:
                raise RuntimeError(f"PDSession {self._request_id!r} is closed")
        self._runtime.set_session_rate(self._sid, int(rate_bytes_per_sec))

    def close(self) -> None:
        """End the underlying ``DirectPush`` session (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._sender._release_session(self._request_id, self._sid)

    def __enter__(self) -> PDSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.close()
        except Exception as end_exc:
            if exc_type is None:
                raise
            logger.error(
                "Rivus: PDSession(%r).close() failed after error: %s",
                self._request_id,
                end_exc,
            )


class PDSender:
    """Manages PD ``DirectPush`` sessions and request-scoped cancellation on one rail."""

    def __init__(self, runtime: Any, rail_hint: str) -> None:
        self._runtime = runtime
        self._rail_hint = rail_hint
        self._lock = threading.Lock()
        self._closed = False
        self._sessions: dict[str, int] = {}
        self._cancelled_ids: dict[str, None] = {}
        self._cancel_executor: ThreadPoolExecutor | None = None

    def open_session(
        self,
        peer_endpoint: str,
        request_id: str,
        *,
        rate_bytes_per_sec: int = UNLIMITED_RATE,
        background: bool = False,
    ) -> PDSession:
        """Open a request-scoped ``PDSession`` for multi-layer or multi-chunk pushes."""
        from rivus import _C

        if not request_id:
            raise ValueError("request_id must not be empty")
        if not (0 < rate_bytes_per_sec <= UNLIMITED_RATE):
            raise ValueError(f"rate_bytes_per_sec out of range: {rate_bytes_per_sec}")

        with self._lock:
            if self._closed:
                raise RuntimeError("PDSender is closed")
            if request_id in self._sessions:
                raise ValueError(f"PD request {request_id!r} is already active")
            if request_id in self._cancelled_ids:
                del self._cancelled_ids[request_id]
                raise RuntimeError(f"PD request {request_id!r} was cancelled before send")

        cfg = _C.DirectPushConfig()
        cfg.peer_endpoint = peer_endpoint
        cfg.rail_hint = self._rail_hint
        cfg.priority = (
            _C.TrafficPriority.BACKGROUND if background else _C.TrafficPriority.FOREGROUND
        )
        cfg.requested_bytes_per_sec = rate_bytes_per_sec

        reply = self._runtime.start_direct_push_session(cfg)
        sid = reply.session_id

        abort_reason: str | None = None
        with self._lock:
            if self._closed:
                abort_reason = "PDSender closed while starting send"
            elif request_id in self._cancelled_ids:
                del self._cancelled_ids[request_id]
                abort_reason = f"PD request {request_id!r} was cancelled"
            elif request_id in self._sessions:
                abort_reason = f"PD request {request_id!r} is already active"
            else:
                self._sessions[request_id] = sid

        if abort_reason is not None:
            try:
                self._runtime.end_session(sid)
            except Exception as end_exc:
                logger.error(
                    "Rivus: end_session(sid=%d) failed during open abort: %s", sid, end_exc
                )
            raise RuntimeError(abort_reason)

        return PDSession(self, self._runtime, request_id, sid)

    def send(
        self,
        peer_endpoint: str,
        src_addrs: Sequence[int],
        dst_addrs: Sequence[int],
        sizes: Sequence[int],
        request_id: str,
        *,
        rate_bytes_per_sec: int = UNLIMITED_RATE,
        timeout_s: float = 30.0,
        background: bool = False,
    ) -> None:
        """Push contiguous PD KV ranges over the shared rail ``RateController``."""
        if not (len(src_addrs) == len(dst_addrs) == len(sizes)):
            raise ValueError(
                f"src_addrs ({len(src_addrs)}), dst_addrs ({len(dst_addrs)}), and sizes "
                f"({len(sizes)}) must have equal length"
            )
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be finite and positive, got {timeout_s}")
        with self.open_session(
            peer_endpoint,
            request_id,
            rate_bytes_per_sec=rate_bytes_per_sec,
            background=background,
        ) as session:
            session.push(src_addrs, dst_addrs, sizes, timeout_s=timeout_s)

    def cancel(self, request_id: str, wait: bool = False) -> None:
        """Cancel an active (or racing) PD send session by ``request_id``."""
        with self._lock:
            if self._closed:
                return
            sid = self._sessions.get(request_id)
            if sid is None:
                self._cancelled_ids[request_id] = None
                if len(self._cancelled_ids) > _MAX_PENDING_PD_CANCELS:
                    del self._cancelled_ids[next(iter(self._cancelled_ids))]
                return
            if not wait:
                if self._cancel_executor is None:
                    self._cancel_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="rivus-cancel-pd"
                    )

                def _cancel_async() -> None:
                    try:
                        self._runtime.end_session(sid)
                    except Exception as exc:
                        logger.warning(
                            "Rivus: async PDSender.cancel(%r) failed: %s", request_id, exc
                        )

                # Submit under _lock so close() cannot shut down the executor concurrently.
                self._cancel_executor.submit(_cancel_async)
                return

        self._runtime.end_session(sid)

    def close(self) -> None:
        """Reject new sends, end active sessions, and drain async cancellations."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            active_sids = list(self._sessions.values())
            self._sessions.clear()
            self._cancelled_ids.clear()
            executor = self._cancel_executor
            self._cancel_executor = None
        for sid in active_sids:
            try:
                self._runtime.end_session(sid)
            except Exception as exc:
                logger.warning("Rivus: close() end_session(sid=%d) failed: %s", sid, exc)
        if executor is not None:
            executor.shutdown(wait=True)

    def __enter__(self) -> PDSender:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _release_session(self, request_id: str, sid: int) -> None:
        with self._lock:
            if self._sessions.get(request_id) == sid:
                del self._sessions[request_id]
            self._cancelled_ids.pop(request_id, None)
        self._runtime.end_session(sid)


class PDLayerSignal:
    """Stream-ordered layer completion counter in pinned mapped host memory."""

    def __init__(self, num_layers: int, *, device: torch.device | None = None) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self._num_layers = num_layers
        self._device = (
            require_accelerator(device, "PDLayerSignal") if device is not None else None
        )
        if self._device is not None:
            with device_module(self._device).device(self._device):
                self._tensor = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        else:
            self._tensor = torch.zeros(1, dtype=torch.int32, pin_memory=True)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def tensor(self) -> torch.Tensor:
        return self._tensor

    def publish(self, layer: int, stream: DeviceStream | None = None) -> None:
        """Record completion of 0-based ``layer`` on ``stream`` (default current stream)."""
        if not (0 <= layer < self._num_layers):
            raise ValueError(f"layer {layer} out of range [0, {self._num_layers})")
        dev_type = (
            stream.device.type
            if stream is not None
            else (self._device.type if self._device is not None else None)
        )
        kernels = load_kernels(dev_type)
        if stream is not None:
            with device_module(stream.device).device(stream.device):
                kernels.signal_layer_pd_transfer_ready(
                    self._tensor, layer + 1, stream_handle(stream)
                )
        elif self._device is not None:
            with device_module(self._device).device(self._device):
                kernels.signal_layer_pd_transfer_ready(self._tensor, layer + 1, None)
        else:
            kernels.signal_layer_pd_transfer_ready(self._tensor, layer + 1, None)

    def completed_layers(self) -> int:
        """Return count of completed layers (0 means none yet; ``L`` means 0..L-1 done)."""
        return int(self._tensor.item())

    def wait(
        self,
        layer: int,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.0001,
    ) -> None:
        """Spin-poll until 0-based ``layer`` has been published."""
        if not (0 <= layer < self._num_layers):
            raise ValueError(f"layer {layer} out of range [0, {self._num_layers})")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be finite and positive, got {timeout_s}")
        target = layer + 1
        deadline = time.perf_counter() + timeout_s
        while self.completed_layers() < target:
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"timed out waiting for PD layer {layer} "
                    f"(completed={self.completed_layers()})"
                )
            time.sleep(poll_interval_s)

    def reset(self) -> None:
        """Reset completion counter back to 0 before reusing for a new request."""
        self._tensor.zero_()


class PDReceivePool:
    """Single-rank contiguous GPU receive pool for PD transfers with optional TP AllGather."""

    def __init__(
        self,
        pools: list[KVPoolSpec],
        capacity_pages: dict[str, int],
        *,
        tp_group: Any = None,
        pool_alignment_bytes: int = 256,
        register_memory: RegisterFn | None = None,
        unregister_memory: UnregisterFn | None = None,
    ) -> None:
        if not pools:
            raise ValueError("PDReceivePool requires at least one KVPoolSpec")
        if pool_alignment_bytes <= 0 or pool_alignment_bytes % SHARD_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"pool_alignment_bytes must be a positive multiple of {SHARD_ALIGNMENT_BYTES}"
            )

        self._tp_group = tp_group
        self._register_memory = register_memory
        self._unregister_memory = unregister_memory
        self._lock = threading.Lock()
        self._closed = False

        tp_size = 1 if tp_group is None else int(torch.distributed.get_world_size(group=tp_group))
        resolved_shards = {pool.resolve_sharding(tp_size)[1] for pool in pools}
        if len(resolved_shards) != 1:
            raise ValueError(
                "all pools in a PDReceivePool must resolve to the same num_shards; "
                f"got {sorted(resolved_shards)}"
            )
        self._num_shards = next(iter(resolved_shards))

        device = require_accelerator(pools[0].device, "PDReceivePool")
        self._device = device
        self._dev_mod = device_module(device)

        self._pool_targets: dict[str, tuple[str, ...]] = {}
        raw_targets = self._build_raw_targets(pools, capacity_pages)
        self._allocate_backing(raw_targets, pool_alignment_bytes)
        self._reservations: dict[str, _ActiveReservation] = {}
        self._in_flight_events: dict[int, threading.Event] = {}

        if self._register_memory is not None:
            try:
                self._register_memory(self._base_addr, self._total_bytes)
            except Exception:
                self._closed = True
                self._targets.clear()
                raise

    @property
    def num_shards(self) -> int:
        return self._num_shards

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(self._targets.keys())

    @property
    def base_addr(self) -> int:
        return self._base_addr

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def target_names_for(self, pool_name: str) -> tuple[str, ...]:
        """Return target keys for ``pool_name`` (``(pool_name,)`` or ``f'{pool_name}:{i}'``)."""
        if pool_name not in self._pool_targets:
            raise KeyError(f"unknown pool {pool_name!r}")
        return self._pool_targets[pool_name]

    def free_pages(self, target_name: str) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("PDReceivePool is closed")
            state = self._targets[target_name]
            return sum(end - start for start, end in state.free_ranges)

    def reserve(self, request_id: str, page_counts: dict[str, int]) -> PDReservation:
        """Atomically reserve contiguous slices keyed by target name (``target_names_for``)."""
        if not request_id:
            raise ValueError("request_id must not be empty")
        with self._lock:
            if self._closed:
                raise RuntimeError("PDReceivePool is closed")
            if request_id in self._reservations:
                raise ValueError(f"request_id {request_id!r} is already reserved")
            allocated: list[tuple[_TargetState, int, int]] = []
            slices: dict[str, PDReservedSlice] = {}
            try:
                for name, count in page_counts.items():
                    if name not in self._targets:
                        raise KeyError(f"unknown PD target {name!r}")
                    if count < 0:
                        raise ValueError(f"negative page count {count} for target {name!r}")
                    state = self._targets[name]
                    start = self._alloc_range(state, count)
                    allocated.append((state, start, count))
                    stride = state.page_stride_bytes
                    slices[name] = PDReservedSlice(
                        name=name,
                        start_page=start,
                        num_pages=count,
                        addr=state.base_addr + start * stride,
                        size_bytes=count * stride,
                    )
            except Exception:
                for state, start, count in allocated:
                    self._free_range(state, start, count)
                raise

            res = PDReservation(request_id=request_id, slices=slices)
            self._reservations[request_id] = _ActiveReservation(reservation=res)
            return res

    def bind_pages(
        self, request: str | PDReservation, dst_page_ids: dict[str, torch.Tensor]
    ) -> None:
        """Bind destination GPU page IDs (1D ``int64``) keyed by target name."""
        request_id = self._resolve_request_id(request)
        with self._lock:
            if self._closed:
                raise RuntimeError("PDReceivePool is closed")
            active = self._reservations.get(request_id)
            if active is None:
                raise KeyError(f"unknown PD reservation {request_id!r}")
            bound: dict[str, torch.Tensor] = {}
            for name, slc in active.reservation.slices.items():
                if name not in dst_page_ids:
                    raise KeyError(f"missing dst_page_ids entry for target {name!r}")
                ids = dst_page_ids[name]
                if ids.ndim != 1 or ids.dtype != torch.int64:
                    raise ValueError(f"dst_page_ids[{name!r}] must be a 1D int64 tensor")
                if int(ids.numel()) != slc.num_pages:
                    raise ValueError(
                        f"dst_page_ids[{name!r}] length {ids.numel()} != "
                        f"reserved num_pages {slc.num_pages}"
                    )
                bound[name] = (
                    ids
                    if ids.device == self._device and ids.is_contiguous()
                    else ids.to(device=self._device, non_blocking=True).contiguous()
                )
            active.dst_page_ids = bound
            # Order restore stream after current-stream writes to dst_page_ids.
            ev = self._dev_mod.Event()
            ev.record(self._dev_mod.current_stream(self._device))
            active.indices_event = ev

    def restore(
        self,
        request: str | PDReservation,
        stream: DeviceStream | None = None,
    ) -> DeviceEvent:
        """Restore received shards (with TP AllGather if sharded) into paged KV tensors."""
        request_id = self._resolve_request_id(request)
        with self._lock:
            if self._closed:
                raise RuntimeError("PDReceivePool is closed")
            active = self._reservations.get(request_id)
            if active is None:
                raise KeyError(f"unknown PD reservation {request_id!r}")
            slices = active.reservation.slices
            if not active.dst_page_ids and any(s.num_pages > 0 for s in slices.values()):
                raise RuntimeError(
                    f"bind_pages must be called before restore for {request_id!r}"
                )
            active.restore_submitted.clear()
            restore_key = id(active)
            self._in_flight_events[restore_key] = active.restore_submitted
            slices_snapshot = list(slices.items())
            dst_ids_snapshot = dict(active.dst_page_ids)
            indices_event = active.indices_event

        exec_stream = (
            stream if stream is not None else self._dev_mod.current_stream(self._device)
        )
        kernels = load_kernels(self._device.type)
        done_event = self._dev_mod.Event()
        launched_any = False

        try:
            with self._dev_mod.stream(exec_stream):
                if indices_event is not None:
                    exec_stream.wait_event(indices_event)
                for name, slc in slices_snapshot:
                    if slc.num_pages == 0:
                        continue
                    state = self._targets[name]
                    local_slice = state.recv_view[
                        slc.start_page : slc.start_page + slc.num_pages
                    ]
                    dst_ids = dst_ids_snapshot[name]
                    if self._num_shards == 1:
                        launched_any = True
                        kernels.scatter_contiguous_to_paged(
                            state.dst_buf_ptrs,
                            dst_ids,
                            local_slice.unsqueeze(0),
                            state.full_page_bytes,
                        )
                        continue
                    launched_any = True
                    self._restore_sharded_slice(state, local_slice, dst_ids, exec_stream, kernels)
        finally:
            if launched_any:
                done_event.record(exec_stream)
            with self._lock:
                if launched_any:
                    active.restore_event = done_event
                self._in_flight_events.pop(restore_key, None)
            active.restore_submitted.set()

        if not launched_any:
            done_event.record(exec_stream)
        return done_event

    def release(self, request: str | PDReservation) -> None:
        """Drain any pending GPU restore and return the reservation's slices to the pool."""
        request_id = self._resolve_request_id(request)
        with self._lock:
            active = self._reservations.pop(request_id, None)
        if active is None:
            return
        active.restore_submitted.wait()
        if active.restore_event is not None:
            active.restore_event.synchronize()
        with self._lock:
            if self._closed:
                return
            for name, slc in active.reservation.slices.items():
                state = self._targets.get(name)
                if state is not None:
                    self._free_range(state, slc.start_page, slc.num_pages)

    def close(self) -> None:
        """Drain active restore events, release all reservations, and unregister MR."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending_events = [active.restore_submitted for active in self._reservations.values()]
            pending_events.extend(self._in_flight_events.values())
            self._reservations.clear()

        for ev in pending_events:
            ev.wait()

        first_error: Exception | None = None
        try:
            self._dev_mod.synchronize(self._device)
        except Exception as exc:
            first_error = exc

        try:
            if self._unregister_memory is not None:
                self._unregister_memory(self._base_addr)
        except Exception as exc:
            if first_error is None:
                first_error = exc
        finally:
            self._targets.clear()

        if first_error is not None:
            raise first_error

    def __enter__(self) -> PDReceivePool:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _release_session(self, request_id: str, sid: int) -> None:
        with self._lock:
            if self._sessions.get(request_id) == sid:
                del self._sessions[request_id]
            self._cancelled_ids.pop(request_id, None)
        self._runtime.end_session(sid)

    def _build_raw_targets(
        self, pools: list[KVPoolSpec], capacity_pages: dict[str, int]
    ) -> list[_RawTarget]:
        pool_names = {pool.name for pool in pools}
        unknown_caps = set(capacity_pages) - pool_names
        if unknown_caps:
            raise KeyError(f"unknown pool(s) in capacity_pages: {sorted(unknown_caps)}")
        raw_targets: list[_RawTarget] = []
        seen_names: set[str] = set()
        for pool in pools:
            if pool.device != self._device:
                raise ValueError(
                    f"pool {pool.name!r} is on {pool.device}, expected {self._device}"
                )
            if pool.name not in capacity_pages:
                raise KeyError(f"missing capacity_pages entry for pool {pool.name!r}")
            cap = capacity_pages[pool.name]
            if cap <= 0:
                raise ValueError(f"capacity_pages[{pool.name!r}] must be positive, got {cap}")
            pool_target_names: list[str] = []
            for idx, buf in enumerate(pool.buffers):
                validate_packed_buffer(pool.name, idx, buf, "PDReceivePool")
                full_bytes = buf.full_page_bytes
                shard_bytes = compute_shard_bytes(full_bytes, self._num_shards)
                target_name = pool.name if len(pool.buffers) == 1 else f"{pool.name}:{idx}"
                if target_name in seen_names:
                    raise ValueError(f"duplicate PD target name {target_name!r}")
                seen_names.add(target_name)
                pool_target_names.append(target_name)
                raw_targets.append(
                    _RawTarget(
                        name=target_name,
                        layer_tensors=buf.layer_tensors,
                        full_page_bytes=full_bytes,
                        shard_page_bytes=shard_bytes,
                        capacity_pages=cap,
                    )
                )
            self._pool_targets[pool.name] = tuple(pool_target_names)
        return raw_targets

    def _allocate_backing(
        self, raw_targets: list[_RawTarget], pool_alignment_bytes: int
    ) -> None:
        offsets: list[int] = []
        total_bytes = 0
        for target in raw_targets:
            offsets.append(total_bytes)
            target_bytes = (
                target.capacity_pages * len(target.layer_tensors) * target.shard_page_bytes
            )
            total_bytes = align_up(total_bytes + target_bytes, pool_alignment_bytes)

        self._backing = torch.empty(total_bytes, dtype=torch.uint8, device=self._device)
        self._base_addr = self._backing.data_ptr()
        self._total_bytes = total_bytes

        self._targets: dict[str, _TargetState] = {}
        for target, offset in zip(raw_targets, offsets):
            num_layers = len(target.layer_tensors)
            page_stride = num_layers * target.shard_page_bytes
            target_bytes = target.capacity_pages * page_stride
            view = self._backing[offset : offset + target_bytes].view(
                target.capacity_pages, num_layers, target.shard_page_bytes
            )
            dst_buf_ptrs = torch.tensor(
                [t.data_ptr() for t in target.layer_tensors],
                dtype=torch.int64,
                device=self._device,
            )
            self._targets[target.name] = _TargetState(
                name=target.name,
                num_layers=num_layers,
                full_page_bytes=target.full_page_bytes,
                shard_page_bytes=target.shard_page_bytes,
                page_stride_bytes=page_stride,
                capacity_pages=target.capacity_pages,
                base_addr=self._base_addr + offset,
                recv_view=view,
                dst_buf_ptrs=dst_buf_ptrs,
                free_ranges=[(0, target.capacity_pages)],
            )

    def _restore_sharded_slice(
        self,
        state: _TargetState,
        local_slice: torch.Tensor,
        dst_ids: torch.Tensor,
        exec_stream: DeviceStream,
        kernels: Any,
    ) -> None:
        with state.gather_lock:
            if state.gather_event is not None:
                exec_stream.wait_event(state.gather_event)
            src_4d = self._ensure_gather_scratch(state, local_slice.size(0))
            try:
                torch.distributed.all_gather_into_tensor(
                    src_4d, local_slice, group=self._tp_group
                )
                kernels.scatter_contiguous_to_paged(
                    state.dst_buf_ptrs,
                    dst_ids,
                    src_4d,
                    state.full_page_bytes,
                )
            finally:
                gather_ev = self._dev_mod.Event()
                gather_ev.record(exec_stream)
                state.gather_event = gather_ev

    def _ensure_gather_scratch(self, state: _TargetState, num_pages: int) -> torch.Tensor:
        """Return a contiguous 4D ``[num_shards, num_pages, num_layers, shard_bytes]`` buffer."""
        if state.gather_scratch is None:
            cap_bytes = self._num_shards * state.capacity_pages * state.page_stride_bytes
            state.gather_scratch = torch.empty(cap_bytes, dtype=torch.uint8, device=self._device)
        needed_bytes = self._num_shards * num_pages * state.page_stride_bytes
        return state.gather_scratch[:needed_bytes].view(
            self._num_shards, num_pages, state.num_layers, state.shard_page_bytes
        )

    @staticmethod
    def _resolve_request_id(request: str | PDReservation) -> str:
        return request.request_id if isinstance(request, PDReservation) else request

    def _alloc_range(self, state: _TargetState, num_pages: int) -> int:
        """First-fit allocation of ``num_pages`` contiguous pages (requires ``self._lock``)."""
        if num_pages == 0:
            return 0
        for idx, (start, end) in enumerate(state.free_ranges):
            if end - start >= num_pages:
                state.free_ranges[idx : idx + 1] = (
                    [(start + num_pages, end)] if start + num_pages < end else []
                )
                return start
        raise RuntimeError(
            f"PDReceivePool out of contiguous capacity for target {state.name!r}: "
            f"requested={num_pages}, free_ranges={state.free_ranges}"
        )

    @staticmethod
    def _free_range(state: _TargetState, start: int, num_pages: int) -> None:
        """Return ``[start, start + num_pages)`` and coalesce adjacent free ranges."""
        if num_pages == 0:
            return
        end = start + num_pages
        ranges = state.free_ranges
        idx = bisect_left(ranges, (start, end))
        if idx > 0 and ranges[idx - 1][1] == start:
            idx -= 1
            start = ranges[idx][0]
            del ranges[idx]
        if idx < len(ranges) and end == ranges[idx][0]:
            end = ranges[idx][1]
            del ranges[idx]
        ranges.insert(idx, (start, end))


@dataclass
class _ActiveReservation:
    reservation: PDReservation
    dst_page_ids: dict[str, torch.Tensor] = field(default_factory=dict)
    indices_event: DeviceEvent | None = None
    restore_event: DeviceEvent | None = None
    restore_submitted: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        self.restore_submitted.set()


@dataclass(frozen=True)
class _RawTarget:
    name: str
    layer_tensors: list[torch.Tensor]
    full_page_bytes: int
    shard_page_bytes: int
    capacity_pages: int


@dataclass
class _TargetState:
    name: str
    num_layers: int
    full_page_bytes: int
    shard_page_bytes: int
    page_stride_bytes: int
    capacity_pages: int
    base_addr: int
    recv_view: torch.Tensor  # [capacity_pages, num_layers, shard_page_bytes] uint8 CUDA
    dst_buf_ptrs: torch.Tensor  # [num_layers] int64 CUDA
    free_ranges: list[tuple[int, int]]  # sorted disjoint half-open [start, end) page ranges
    gather_lock: threading.Lock = field(default_factory=threading.Lock)
    gather_scratch: torch.Tensor | None = None  # 1D uint8 CUDA for contiguous AllGather output
    gather_event: DeviceEvent | None = None  # orders cross-stream reuse of gather_scratch
