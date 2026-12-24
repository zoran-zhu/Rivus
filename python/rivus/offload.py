"""Asynchronous chunked GPU-to-Store page offload worker and completion handle."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from rivus.device import DeviceEvent, device_module, is_accelerator
from rivus.kv_spec import normalize_pool_map
from rivus.rate_policy import UNLIMITED_RATE

logger = logging.getLogger(__name__)

PackPagesFn = Callable[
    [str, torch.Tensor, DeviceEvent | None], tuple[list[int], list[int]]
]
PutPagesFn = Callable[[str, list[str], list[int], list[int]], list[int]]
AvailableBandwidthFn = Callable[[], int]


class OffloadHandle:
    """Explicit completion handle returned by ``RivusCache.offload``."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._ok = False
        self._error: BaseException | None = None

    @property
    def done(self) -> bool:
        return self._event.is_set()

    @property
    def ok(self) -> bool:
        return self._event.is_set() and self._ok

    @property
    def error(self) -> BaseException | None:
        return self._error

    def wait(self, timeout_s: float | None = None) -> bool:
        """Block until offload finishes (or ``timeout_s`` elapses) and return ``ok``."""
        if not self._event.wait(timeout_s):
            return False
        return self._ok

    def _complete(self, ok: bool, error: BaseException | None = None) -> None:
        self._ok = ok
        self._error = error
        self._event.set()


class PageOffloader:
    """Single-worker background offloader with chunked GPU packing and bandwidth pacing."""

    def __init__(
        self,
        pool_devices: dict[str, torch.device],
        *,
        pack_pages: PackPagesFn,
        put_pages: PutPagesFn,
        available_bytes_per_sec: AvailableBandwidthFn,
        max_pages_per_chunk: int | dict[str, int],
        max_queued_offloads: int = 64,
    ) -> None:
        if not pool_devices:
            raise ValueError("PageOffloader requires at least one pool device")
        if max_queued_offloads <= 0:
            raise ValueError("max_queued_offloads must be positive")

        self._pool_devices = dict(pool_devices)
        self._pack_pages = pack_pages
        self._put_pages = put_pages
        self._available_bytes_per_sec = available_bytes_per_sec
        if isinstance(max_pages_per_chunk, dict):
            raw_caps = normalize_pool_map(
                tuple(self._pool_devices),
                max_pages_per_chunk,
                context="max_pages_per_chunk",
            )
            self._max_pages_per_pool = {name: int(cap) for name, cap in raw_caps.items()}
        else:
            cap_i = int(max_pages_per_chunk)
            self._max_pages_per_pool = {name: cap_i for name in self._pool_devices}
        for name, cap in self._max_pages_per_pool.items():
            if cap <= 0:
                raise ValueError(
                    f"max_pages_per_chunk for pool {name!r} must be positive, got {cap}"
                )

        self._lock = threading.Lock()
        self._closed = False
        self._queue: queue.Queue[_OffloadTask | None] = queue.Queue(maxsize=max_queued_offloads)
        self._worker_ready = threading.Event()
        self._worker_error: BaseException | None = None
        self._worker = threading.Thread(
            target=self._offload_loop,
            name="rivus-offload",
            daemon=True,
        )
        self._worker.start()
        while not self._worker_ready.wait(0.05):
            if not self._worker.is_alive():
                break
        if self._worker_error is not None or not self._worker.is_alive():
            self._closed = True
            raise RuntimeError("Rivus offload worker failed during startup") from self._worker_error

    def submit(
        self,
        pool_name: str,
        scoped_keys: Sequence[str],
        src_page_ids: torch.Tensor,
        ready_event: DeviceEvent | None = None,
    ) -> OffloadHandle:
        """Enqueue one asynchronous chunked offload and return its completion handle."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PageOffloader is closed")
        if pool_name not in self._pool_devices:
            raise KeyError(f"unknown pool {pool_name!r}")
        if src_page_ids.ndim != 1 or src_page_ids.dtype != torch.int64:
            raise ValueError("src_page_ids must be a 1D int64 tensor of page IDs")
        if len(scoped_keys) != int(src_page_ids.numel()):
            raise ValueError(
                f"len(keys) ({len(scoped_keys)}) != src_page_ids length ({src_page_ids.numel()})"
            )

        handle = OffloadHandle()
        if not scoped_keys:
            handle._complete(True)
            return handle

        # Clone page IDs before recording events so the worker sees both KV and ID writes.
        cloned_ids = src_page_ids.detach().clone()
        pool_device = self._pool_devices[pool_name]
        caller_event = ready_event is not None
        if not caller_event and is_accelerator(pool_device):
            dev_mod = device_module(pool_device)
            ready_event = dev_mod.Event()
            ready_event.record(dev_mod.current_stream(pool_device))
        ids_ready_event: DeviceEvent | None = None
        if is_accelerator(cloned_ids.device) and (
            caller_event or cloned_ids.device != pool_device
        ):
            ids_mod = device_module(cloned_ids.device)
            ids_ready_event = ids_mod.Event()
            ids_ready_event.record(ids_mod.current_stream(cloned_ids.device))

        task = _OffloadTask(
            pool_name=pool_name,
            scoped_keys=list(scoped_keys),
            src_page_ids=cloned_ids,
            ready_event=ready_event,
            ids_ready_event=ids_ready_event,
            handle=handle,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("PageOffloader is closed")
            if not self._worker.is_alive():
                raise RuntimeError("Rivus offload worker is not running")
            try:
                self._queue.put_nowait(task)
            except queue.Full:
                handle._complete(False, RuntimeError("Rivus offload queue is full"))
        return handle

    def close(self) -> None:
        """Drain queued offload tasks and join the background worker thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        while self._worker.is_alive():
            try:
                self._queue.put(None, timeout=0.05)
                break
            except queue.Full:
                pass
        self._worker.join()

    def __enter__(self) -> PageOffloader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _offload_loop(self) -> None:
        try:
            accel_device = next(
                (dev for dev in self._pool_devices.values() if is_accelerator(dev)), None
            )
            if accel_device is not None:
                device_module(accel_device).set_device(accel_device)
        except BaseException as exc:
            self._worker_error = exc
            self._worker_ready.set()
            return

        self._worker_ready.set()
        try:
            while True:
                task = self._queue.get()
                if task is None:
                    break
                try:
                    self._run_offload_task(task)
                finally:
                    # Drop tensor/event references before blocking on the next queue.get().
                    task = None
        finally:
            # Fail any tasks left in the queue if the worker exits abnormally so wait() never hangs.
            exit_err = RuntimeError("Rivus offload worker stopped before completing task")
            while True:
                try:
                    pending = self._queue.get_nowait()
                except queue.Empty:
                    break
                if pending is not None and not pending.handle.done:
                    pending.handle._complete(False, exit_err)

    def _run_offload_task(self, task: _OffloadTask) -> None:
        try:
            if task.ids_ready_event is not None:
                task.ids_ready_event.synchronize()
            total = len(task.scoped_keys)
            chunk_pages = self._max_pages_per_pool[task.pool_name]
            for start in range(0, total, chunk_pages):
                end = min(start + chunk_pages, total)
                chunk_keys = task.scoped_keys[start:end]
                chunk_ids = task.src_page_ids[start:end]
                ptrs, sizes = self._pack_pages(
                    task.pool_name,
                    chunk_ids,
                    task.ready_event if start == 0 else None,
                )
                chunk_bytes = sum(sizes)
                t0 = time.perf_counter()
                results = self._put_pages(task.pool_name, chunk_keys, ptrs, sizes)
                if len(results) != len(chunk_keys) or any(rc != 0 for rc in results):
                    raise RuntimeError(
                        f"store batch_put_from failed for pool {task.pool_name!r}: {results}"
                    )
                if end < total and not self._closed:
                    self._pace_background(chunk_bytes, time.perf_counter() - t0)
            task.handle._complete(True)
        except BaseException as exc:
            logger.warning("Rivus offload failed for pool %r: %s", task.pool_name, exc)
            task.handle._complete(False, exc)

    def _pace_background(self, chunk_bytes: int, elapsed_s: float) -> None:
        avail_bps = self._available_bytes_per_sec()
        # <= 0 means foreground traffic currently claims all rail bandwidth; pause briefly.
        if avail_bps <= 0:
            time.sleep(0.002)
            return
        if chunk_bytes <= 0 or avail_bps >= UNLIMITED_RATE:
            return
        target_s = chunk_bytes / float(avail_bps)
        if target_s > elapsed_s:
            time.sleep(min(target_s - elapsed_s, 0.05))


@dataclass
class _OffloadTask:
    pool_name: str
    scoped_keys: list[str]
    src_page_ids: torch.Tensor
    ready_event: DeviceEvent | None
    ids_ready_event: DeviceEvent | None
    handle: OffloadHandle
