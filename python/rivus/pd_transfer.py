"""PD disaggregation sender, layer signaling, and GPU receive/restore pool."""

from __future__ import annotations

import logging
import threading
import time
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch

from rivus.kernels import load_kernels
from rivus.kv_spec import (
    SHARD_ALIGNMENT_BYTES,
    KVPoolSpec,
    RegisterFn,
    UnregisterFn,
    align_up,
    compute_shard_bytes,
)
from rivus.policy import UNLIMITED_RATE

logger = logging.getLogger(__name__)

_MAX_PENDING_PD_CANCELS = 1024


class PDSender:
    """Manages PD ``DirectPush`` sessions and request-scoped cancellation on one rail."""

    def __init__(self, runtime: Any, rail_hint: str) -> None:
        self._runtime = runtime
        self._rail_hint = rail_hint
        self._lock = threading.Lock()
        self._closed = False
        self._sessions: dict[int | str, int] = {}
        self._cancelled_ids: dict[int | str, None] = {}
        self._cancel_executor: ThreadPoolExecutor | None = None

    def send(
        self,
        peer_endpoint: str,
        src_addrs: list[int],
        dst_addrs: list[int],
        sizes: list[int],
        request_id: int | str,
        rate_bytes_per_sec: int = UNLIMITED_RATE,
        timeout_ms: int = 30_000,
        *,
        background: bool = False,
    ) -> None:
        """Push contiguous PD KV ranges over the shared rail ``RateController``."""
        from rivus import _C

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

        primary_error: BaseException | None = None
        try:
            if abort_reason is not None:
                raise RuntimeError(abort_reason)
            self._runtime.push_ranges(sid, src_addrs, dst_addrs, sizes, timeout_ms)
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            with self._lock:
                if self._sessions.get(request_id) == sid:
                    del self._sessions[request_id]
                self._cancelled_ids.pop(request_id, None)
            try:
                self._runtime.end_session(sid)
            except Exception as end_exc:
                if primary_error is None:
                    raise
                logger.error(
                    "Rivus: end_session(sid=%d) failed after send_pd error: %s", sid, end_exc
                )

    def cancel(self, request_id: int | str, wait: bool = False) -> None:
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
            if not wait and self._cancel_executor is None:
                self._cancel_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="rivus-cancel-pd"
                )
            executor = self._cancel_executor

        if wait:
            self._runtime.end_session(sid)
        else:
            assert executor is not None

            def _cancel_async() -> None:
                try:
                    self._runtime.end_session(sid)
                except Exception as exc:
                    logger.warning("Rivus: async cancel_pd(%r) failed: %s", request_id, exc)

            executor.submit(_cancel_async)

    def close(self) -> None:
        """Reject new sends, end active sessions, and drain async cancellations."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            active_sids = list(self._sessions.values())
            executor = self._cancel_executor
            self._cancel_executor = None
        for sid in active_sids:
            try:
                self._runtime.end_session(sid)
            except Exception as exc:
                logger.warning("Rivus: close() end_session(sid=%d) failed: %s", sid, exc)
        if executor is not None:
            executor.shutdown(wait=True)


class PDLayerSignal:
    """Stream-ordered layer completion counter in pinned mapped host memory."""

    def __init__(self, num_layers: int) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self._num_layers = num_layers
        self._tensor = torch.zeros(1, dtype=torch.int32, pin_memory=True)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def tensor(self) -> torch.Tensor:
        return self._tensor

    def publish(self, layer: int, stream: torch.cuda.Stream | None = None) -> None:
        """Record completion of 0-based ``layer`` on ``stream`` (default current stream)."""
        if not (0 <= layer < self._num_layers):
            raise ValueError(f"layer {layer} out of range [0, {self._num_layers})")
        kernels = load_kernels()
        if stream is not None:
            with torch.cuda.device(stream.device):
                kernels.signal_layer_pd_transfer_ready(
                    self._tensor, layer + 1, stream.cuda_stream
                )
        else:
            kernels.signal_layer_pd_transfer_ready(self._tensor, layer + 1, None)

    def completed_layers(self) -> int:
        """Return count of completed layers (0 means none yet; ``L`` means 0..L-1 done)."""
        return int(self._tensor.item())

    def wait_layer(
        self,
        layer: int,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.0001,
    ) -> None:
        """Spin-poll until 0-based ``layer`` has been published."""
        if not (0 <= layer < self._num_layers):
            raise ValueError(f"layer {layer} out of range [0, {self._num_layers})")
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


@dataclass
class _ActiveReservation:
    reservation: PDReservation
    dst_page_ids: dict[str, torch.Tensor] = field(default_factory=dict)
    indices_event: torch.cuda.Event | None = None
    restore_event: torch.cuda.Event | None = None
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
    gather_event: torch.cuda.Event | None = None  # orders cross-stream reuse of gather_scratch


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
        if self._num_shards > 1 and tp_group is None:
            raise ValueError("tp_group is required when num_shards > 1")

        device = pools[0].device
        if device.type != "cuda":
            raise ValueError(f"PDReceivePool requires CUDA tensors, got {device}")
        self._device = device

        raw_targets = self._build_raw_targets(pools, capacity_pages)
        self._allocate_backing(raw_targets, pool_alignment_bytes)
        self._reservations: dict[str, _ActiveReservation] = {}

        if self._register_memory is not None:
            try:
                self._register_memory(self._base_addr, self._total_bytes)
            except Exception:
                self._closed = True
                self._targets.clear()
                raise

    def _build_raw_targets(
        self, pools: list[KVPoolSpec], capacity_pages: dict[str, int]
    ) -> list[_RawTarget]:
        raw_targets: list[_RawTarget] = []
        seen_names: set[str] = set()
        for pool in pools:
            if pool.device != self._device:
                raise ValueError(
                    f"pool {pool.name!r} is on {pool.device}, expected {self._device}"
                )
            if pool.name not in capacity_pages:
                raise ValueError(f"missing capacity_pages entry for pool {pool.name!r}")
            cap = capacity_pages[pool.name]
            if cap <= 0:
                raise ValueError(f"capacity_pages[{pool.name!r}] must be positive, got {cap}")
            for idx, buf in enumerate(pool.buffers):
                if not buf.is_packed_contiguous:
                    raise ValueError(
                        f"pool {pool.name!r} buffer {idx} must be tightly packed for PDReceivePool"
                    )
                full_bytes = buf.full_page_bytes
                if full_bytes % SHARD_ALIGNMENT_BYTES != 0:
                    raise ValueError(
                        f"pool {pool.name!r} buffer {idx} full_page_bytes ({full_bytes}) "
                        f"must be a multiple of {SHARD_ALIGNMENT_BYTES}"
                    )
                shard_bytes = compute_shard_bytes(full_bytes, self._num_shards)
                target_name = pool.name if len(pool.buffers) == 1 else f"{pool.name}:{idx}"
                if target_name in seen_names:
                    raise ValueError(f"duplicate PD target name {target_name!r}")
                seen_names.add(target_name)
                raw_targets.append(
                    _RawTarget(
                        name=target_name,
                        layer_tensors=buf.layer_tensors,
                        full_page_bytes=full_bytes,
                        shard_page_bytes=shard_bytes,
                        capacity_pages=cap,
                    )
                )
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

    def free_pages(self, target_name: str) -> int:
        with self._lock:
            state = self._targets[target_name]
            return sum(end - start for start, end in state.free_ranges)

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

    def reserve(self, request_id: str, page_counts: dict[str, int]) -> PDReservation:
        """Atomically reserve contiguous receive slices for ``request_id``."""
        if not request_id:
            raise ValueError("request_id must not be empty")
        with self._lock:
            if self._closed:
                raise RuntimeError("PDReceivePool is closed")
            if request_id in self._reservations:
                raise ValueError(f"request_id {request_id!r} is already reserved")
            for name, count in page_counts.items():
                if name not in self._targets:
                    raise KeyError(f"unknown PD target {name!r}")
                if count < 0:
                    raise ValueError(f"negative page count {count} for target {name!r}")

            allocated: list[tuple[_TargetState, int, int]] = []
            slices: dict[str, PDReservedSlice] = {}
            try:
                for name, count in page_counts.items():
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

    def bind_pages(self, request_id: str, dst_page_ids: dict[str, torch.Tensor]) -> None:
        """Bind destination GPU page IDs (1D ``int64`` tensors) for ``request_id``."""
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
                    else ids.to(device=self._device, dtype=torch.int64, non_blocking=True)
                    .contiguous()
                )
            active.dst_page_ids = bound
            # Order forward_stream after current-stream writes to dst_page_ids.
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self._device))
            active.indices_event = ev

    def restore(
        self,
        request_id: str,
        forward_stream: torch.cuda.Stream | None = None,
    ) -> torch.cuda.Event:
        """Restore received shards (with TP AllGather if sharded) into paged KV tensors."""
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
            slices_snapshot = list(slices.items())
            dst_ids_snapshot = dict(active.dst_page_ids)
            indices_event = active.indices_event

        stream = (
            forward_stream
            if forward_stream is not None
            else torch.cuda.current_stream(self._device)
        )
        kernels = load_kernels()
        done_event = torch.cuda.Event()
        launched_any = False

        try:
            with torch.cuda.stream(stream):
                if indices_event is not None:
                    stream.wait_event(indices_event)
                for name, slc in slices_snapshot:
                    if slc.num_pages == 0:
                        continue
                    state = self._targets[name]
                    local_slice = state.recv_view[
                        slc.start_page : slc.start_page + slc.num_pages
                    ]
                    if self._num_shards == 1:
                        launched_any = True
                        kernels.scatter_contiguous_to_paged(
                            state.dst_buf_ptrs,
                            dst_ids_snapshot[name],
                            local_slice.unsqueeze(0),
                            state.full_page_bytes,
                        )
                    else:
                        with state.gather_lock:
                            if state.gather_event is not None:
                                stream.wait_event(state.gather_event)
                            src_4d = self._ensure_gather_scratch(state, slc.num_pages)
                            launched_any = True
                            try:
                                torch.distributed.all_gather_into_tensor(
                                    src_4d, local_slice, group=self._tp_group
                                )
                                kernels.scatter_contiguous_to_paged(
                                    state.dst_buf_ptrs,
                                    dst_ids_snapshot[name],
                                    src_4d,
                                    state.full_page_bytes,
                                )
                            finally:
                                gather_ev = torch.cuda.Event()
                                gather_ev.record(stream)
                                state.gather_event = gather_ev
        finally:
            if launched_any:
                done_event.record(stream)
                with self._lock:
                    active.restore_event = done_event
            active.restore_submitted.set()

        if not launched_any:
            done_event.record(stream)
        return done_event

    def _ensure_gather_scratch(self, state: _TargetState, num_pages: int) -> torch.Tensor:
        """Return a contiguous 4D ``[num_shards, num_pages, num_layers, shard_bytes]`` buffer."""
        needed_bytes = self._num_shards * num_pages * state.page_stride_bytes
        scratch = state.gather_scratch
        if scratch is None or scratch.numel() < needed_bytes:
            cap_bytes = self._num_shards * max(num_pages, state.capacity_pages) * (
                state.page_stride_bytes
            )
            scratch = torch.empty(cap_bytes, dtype=torch.uint8, device=self._device)
            state.gather_scratch = scratch
        return scratch[:needed_bytes].view(
            self._num_shards, num_pages, state.num_layers, state.shard_page_bytes
        )

    def release(self, request_id: str) -> None:
        """Drain any pending GPU restore and return the reservation's slices to the pool."""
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
            pending = list(self._reservations.values())
            self._reservations.clear()

        for active in pending:
            active.restore_submitted.wait()
            if active.restore_event is not None:
                active.restore_event.synchronize()

        torch.cuda.synchronize(self._device)
        first_error: Exception | None = None
        if self._unregister_memory is not None:
            try:
                self._unregister_memory(self._base_addr)
            except Exception as exc:
                first_error = exc
        self._targets.clear()
        if first_error is not None:
            raise first_error

    def __enter__(self) -> PDReceivePool:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
