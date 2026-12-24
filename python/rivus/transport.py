"""Single-rank pure KV data-plane facade (``RivusTransport``)."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import torch

from rivus.device import DeviceEvent, detect_rails_per_numa
from rivus.kv_spec import KVPoolSpec, RegisterFn, UnregisterFn
from rivus.page_packer import PagePacker, resolve_pool_pack_pages
from rivus.pd_transfer import PDReceivePool, PDSender, PDSession
from rivus.prefix_load import LoadHandle, LoadReceiver, LoadSource, RingConfig
from rivus.rate_policy import UNLIMITED_RATE, ForwardBatchMeta, RatePolicy, UnlimitedRatePolicy


class RivusTransport:
    """Single-rank KV data-plane facade over C++ TransportRuntime, Prefix, Packer, and PD.

    Typical arguments:
        pools: Device KV pool specifications managed by this rank.
        nic: Local RDMA/URMA NIC or rail name (optional; auto-inferred when omitted).
        transfer_engine / backend: Underlying transfer backend (Mooncake ``TransferEngine`` or
            a Rivus ``TransferBackend`` such as ``create_ascend_urma_backend``).
        tp_group: Optional collective group (TP, CP, etc.) used only for data-plane ``AllGather``
            in ``sharded`` transfer mode.
        rate_policy: Optional dynamic rate controller (defaults to unlimited).
        ring_config: Optional device receive ring sizing (``RingConfig``).

    Remaining keyword arguments are advanced overrides (RPC binding, hardware profile YAML,
    custom memory registration hooks, or injected test runtimes).
    """

    def __init__(
        self,
        pools: list[KVPoolSpec],
        nic: str = "",
        transfer_engine: Any = None,
        *,
        rpc_host: str = "0.0.0.0",
        rpc_port: int = 0,
        start_rpc_server: bool = True,
        tp_group: Any = None,
        rate_policy: RatePolicy | None = None,
        ring_config: RingConfig | None = None,
        runtime: Any = None,
        backend: Any = None,
        runtime_config: Any = None,
        hardware_profile_path: str | None = None,
        receiver_endpoint: str | None = None,
        rpc_client_factory: Callable[[str], Any] | None = None,
        register_gpu_memory: RegisterFn | None = None,
        unregister_gpu_memory: UnregisterFn | None = None,
        register_host_memory: RegisterFn | None = None,
        unregister_host_memory: UnregisterFn | None = None,
        packer_max_pages: int = 64,
    ) -> None:
        if not pools:
            raise ValueError("RivusTransport requires at least one KVPoolSpec")
        if packer_max_pages <= 0:
            raise ValueError(f"packer_max_pages must be positive, got {packer_max_pages}")

        self._pools = list(pools)
        self._pool_by_name = {pool.name: pool for pool in self._pools}
        self._nic = nic
        # Keep transfer_engine alive while C++ backend holds its raw engine_ptr.
        self._transfer_engine = transfer_engine
        self._tp_group = tp_group
        self._rate_policy: RatePolicy = rate_policy or UnlimitedRatePolicy()
        self._packer_max_pages = packer_max_pages
        self._close_lock = threading.Lock()
        self._closed = False

        self._tp_size = (
            1 if tp_group is None else int(torch.distributed.get_world_size(group=tp_group))
        )
        self._tp_rank = (
            0 if tp_group is None else int(torch.distributed.get_rank(group=tp_group))
        )

        self._owns_runtime = runtime is None
        self._runtime, self._backend = self._resolve_runtime(
            runtime=runtime,
            backend=backend,
            transfer_engine=transfer_engine,
            runtime_config=runtime_config,
            hardware_profile_path=hardware_profile_path,
            pool_device=self._pools[0].device,
        )
        if not self._nic and self._backend is not None:
            self._nic = _infer_local_nic(self._backend)
        (
            self._register_gpu_memory,
            self._unregister_gpu_memory,
            self._register_host_memory,
            self._unregister_host_memory,
        ) = self._resolve_memory_hooks(
            backend=self._backend,
            pool_device=self._pools[0].device,
            keepalive=self._transfer_engine,
            register_gpu_memory=register_gpu_memory,
            unregister_gpu_memory=unregister_gpu_memory,
            register_host_memory=register_host_memory,
            unregister_host_memory=unregister_host_memory,
        )
        self._receiver_endpoint = (
            receiver_endpoint
            if receiver_endpoint is not None
            else _infer_receiver_endpoint(self._backend)
        )

        self._rpc_server: Any = None
        self._rpc_addr: str = ""
        self._receiver: LoadReceiver | None = None
        self._packer: PagePacker | None = None
        self._packer_lock = threading.Lock()
        self._pd_sender = PDSender(self._runtime, self._nic)
        self._pd_pools: weakref.WeakSet[PDReceivePool] = weakref.WeakSet()
        self._pd_pools_lock = threading.Lock()
        self._user_mrs: dict[int, tuple[int, bool]] = {}
        self._user_mrs_lock = threading.Lock()

        try:
            if start_rpc_server:
                from rivus import _C

                self._rpc_server = _C.RpcServer(self._runtime, rpc_host, rpc_port)
                self._rpc_server.start()
                self._rpc_addr = self._rpc_server.address

            self._receiver = LoadReceiver(
                self._pools,
                receiver_endpoint=self._receiver_endpoint,
                rail_hint=self._nic,
                local_runtime=self._runtime,
                local_rpc_addr=self._rpc_addr,
                rpc_client_factory=rpc_client_factory,
                tp_group=self._tp_group,
                rate_policy=self._rate_policy,
                ring_config=ring_config,
                register_gpu_memory=self._register_gpu_memory,
                unregister_gpu_memory=self._unregister_gpu_memory,
            )
        except Exception:
            self.close()
            raise

    @property
    def runtime(self) -> Any:
        return self._runtime

    @property
    def rpc_addr(self) -> str:
        return self._rpc_addr

    @property
    def source_epoch(self) -> Any:
        return self._runtime.source_epoch

    @property
    def receiver_endpoint(self) -> str:
        return self._receiver_endpoint

    @property
    def nic(self) -> str:
        return self._nic

    @property
    def receiver(self) -> LoadReceiver:
        assert self._receiver is not None
        return self._receiver

    @property
    def packer_max_pages(self) -> int:
        return self._packer_max_pages

    def packer_pool_max_pages(self, pool_name: str) -> int:
        """Maximum pages packed per chunk for ``pool_name`` under the staging budget."""
        with self._packer_lock:
            if self._packer is not None:
                return self._packer.pool_max_pages(pool_name)
        for pool in self._pools:
            if pool.name == pool_name:
                return resolve_pool_pack_pages(pool, self._tp_size, self._packer_max_pages)
        raise KeyError(f"unknown pool {pool_name!r}")

    @property
    def tp_size(self) -> int:
        return self._tp_size

    @property
    def tp_rank(self) -> int:
        return self._tp_rank

    @property
    def rpc_bind_host(self) -> str:
        """Bind host configured on this transport's RPC server (or empty if disabled)."""
        return self._rpc_server.bind_host if self._rpc_server is not None else ""

    def evict_rpc_client(self, source_rpc_addr: str) -> None:
        """Close and remove a cached peer ``RpcClient`` after peer restart/recovery."""
        if self._receiver is not None:
            self._receiver.evict_rpc_client(source_rpc_addr)

    def start_load(
        self,
        sources: Sequence[LoadSource | Any],
        dst_token_indices: torch.Tensor | dict[str, torch.Tensor],
        batch_meta: ForwardBatchMeta | None = None,
    ) -> LoadHandle:
        """Start a raw-address layer-wise load (accepts ``LoadSource`` or ``_C.SourcePages``)."""
        self._ensure_open()
        assert self._receiver is not None
        return self._receiver.start_load(sources, dst_token_indices, batch_meta)

    def wait_layer(self, handle: LoadHandle, layer: int) -> None:
        """Order the current device stream after ``layer`` has been scattered into KV pools."""
        self._ensure_open()
        assert self._receiver is not None
        self._receiver.wait_layer(handle, layer)

    def cancel_load(self, handle: LoadHandle) -> None:
        """Request early cancellation of an in-flight load (safe to call after ``close()``)."""
        if self._receiver is not None:
            self._receiver.cancel_load(handle)

    def finish_load(self, handle: LoadHandle) -> None:
        """Drain remote sessions and GPU scatter work for ``handle`` (safe after ``close()``)."""
        if self._receiver is not None:
            self._receiver.finish_load(handle)

    def on_first_layer_begin(
        self, handle: LoadHandle, batch_meta: ForwardBatchMeta | None = None
    ) -> None:
        """Optional timing hook marking layer-0 compute start for a custom ``RatePolicy``."""
        if self._receiver is not None:
            self._receiver.on_first_layer_begin(handle, batch_meta)

    def on_first_layer_end(self, handle: LoadHandle) -> None:
        """Optional timing hook marking layer-0 compute end for a custom ``RatePolicy``."""
        if self._receiver is not None:
            self._receiver.on_first_layer_end(handle)

    def pack_pages(
        self,
        pool_name: str,
        src_page_ids: torch.Tensor,
        ready_event: DeviceEvent | None = None,
    ) -> tuple[list[int], list[int]]:
        """Pack scattered GPU pages into registered contiguous staging buffers."""
        return self._ensure_packer().pack_pages(pool_name, src_page_ids, ready_event)

    def remaining_bandwidth(self) -> int:
        """Return remaining rail bandwidth (bytes/s) not claimed by active foreground traffic."""
        self._ensure_open()
        return int(self._runtime.remaining_bandwidth(self._nic))

    def create_pd_receive_pool(self, capacity_pages: dict[str, int]) -> PDReceivePool:
        """Allocate and register a Decode-side ``PDReceivePool`` tracked by this transport."""
        self._ensure_open()
        if not capacity_pages:
            raise ValueError("capacity_pages must not be empty")
        for name in capacity_pages:
            if name not in self._pool_by_name:
                raise KeyError(f"unknown pool {name!r} in capacity_pages")
        selected_pools = [p for p in self._pools if p.name in capacity_pages]
        pool = PDReceivePool(
            selected_pools,
            capacity_pages,
            tp_group=self._tp_group,
            register_memory=self._register_gpu_memory,
            unregister_memory=self._unregister_gpu_memory,
        )
        with self._pd_pools_lock:
            if self._closed:
                closed_during_create = True
            else:
                closed_during_create = False
                self._pd_pools.add(pool)
        if closed_during_create:
            pool.close()
            raise RuntimeError("RivusTransport is closed")
        return pool

    def register_memory(
        self, addr: int, size_bytes: int, *, is_host: bool = False
    ) -> None:
        """Register an external device or host memory range for RDMA (idempotent on exact match)."""
        self._ensure_open()
        if addr <= 0 or size_bytes <= 0:
            raise ValueError(f"addr ({addr}) and size_bytes ({size_bytes}) must be positive")
        reg_fn = self._register_host_memory if is_host else self._register_gpu_memory
        with self._user_mrs_lock:
            self._ensure_open()
            prev = self._user_mrs.get(addr)
            if prev is not None:
                prev_size, prev_is_host = prev
                if prev_size != size_bytes or prev_is_host != is_host:
                    raise ValueError(
                        f"memory addr 0x{addr:x} already registered with "
                        f"({prev_size} bytes, is_host={prev_is_host}), "
                        f"got ({size_bytes} bytes, is_host={is_host})"
                    )
                return
            if reg_fn is None:
                return
            reg_fn(addr, size_bytes)
            self._user_mrs[addr] = (size_bytes, is_host)

    def unregister_memory(self, addr: int) -> None:
        """Unregister a memory range previously registered via ``register_memory``."""
        with self._user_mrs_lock:
            entry = self._user_mrs.get(addr)
            if entry is None:
                return
            _, is_host = entry
            unreg_fn = self._unregister_host_memory if is_host else self._unregister_gpu_memory
            try:
                if unreg_fn is not None:
                    unreg_fn(addr)
            finally:
                self._user_mrs.pop(addr, None)

    def open_pd_session(
        self,
        peer_endpoint: str,
        request_id: str,
        *,
        rate_bytes_per_sec: int = UNLIMITED_RATE,
        background: bool = False,
    ) -> PDSession:
        """Open a request-scoped ``PDSession`` sharing one rail reservation across layers."""
        self._ensure_open()
        return self._pd_sender.open_session(
            peer_endpoint,
            request_id,
            rate_bytes_per_sec=rate_bytes_per_sec,
            background=background,
        )

    def send_pd(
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
        """Synchronously push contiguous PD KV ranges over the shared rail ``RateController``."""
        self._ensure_open()
        self._pd_sender.send(
            peer_endpoint,
            src_addrs,
            dst_addrs,
            sizes,
            request_id,
            rate_bytes_per_sec=rate_bytes_per_sec,
            timeout_s=timeout_s,
            background=background,
        )

    def cancel_pd(self, request_id: str, wait: bool = False) -> None:
        """Cancel an active (or racing) PD send session by ``request_id``."""
        self._pd_sender.cancel(request_id, wait=wait)

    def close(self) -> None:
        """Stop RPC server, drain sessions, close receiver & packer, and release MRs."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True

        first_error: Exception | None = None

        def _run(step: Callable[[], Any]) -> None:
            nonlocal first_error
            try:
                step()
            except Exception as exc:
                if first_error is None:
                    first_error = exc

        if self._rpc_server is not None:
            rpc_server = self._rpc_server
            self._rpc_server = None
            _run(rpc_server.stop)

        _run(self._pd_sender.close)

        # Keep self._receiver reference so post-close finish_load/cancel_load drain cleanly.
        if self._receiver is not None:
            _run(self._receiver.close)

        if self._owns_runtime and self._runtime is not None:
            close_rt = getattr(self._runtime, "close", None)
            if callable(close_rt):
                _run(close_rt)
            else:
                _run(self._runtime.drain_all_sessions)

        with self._pd_pools_lock:
            pd_pools = list(self._pd_pools)
            self._pd_pools.clear()
        for pd_pool in pd_pools:
            _run(pd_pool.close)

        with self._packer_lock:
            packer = self._packer
            self._packer = None
        if packer is not None:
            _run(packer.close)

        with self._user_mrs_lock:
            user_mrs = list(self._user_mrs.items())
            self._user_mrs.clear()
        for addr, (_, is_host) in user_mrs:
            unreg_fn = self._unregister_host_memory if is_host else self._unregister_gpu_memory
            if unreg_fn is not None:
                _run(lambda a=addr, fn=unreg_fn: fn(a))

        if first_error is not None:
            raise first_error

    def __enter__(self) -> RivusTransport:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _resolve_runtime(
        *,
        runtime: Any,
        backend: Any,
        transfer_engine: Any,
        runtime_config: Any,
        hardware_profile_path: str | None,
        pool_device: torch.device | None = None,
    ) -> tuple[Any, Any]:
        provided = sum(x is not None for x in (transfer_engine, backend, runtime))
        if provided != 1:
            raise ValueError(
                "RivusTransport requires exactly one of transfer_engine, backend, or runtime"
            )
        if runtime is not None:
            return runtime, getattr(runtime, "backend", None)
        from rivus import _C

        if runtime_config is None:
            if hardware_profile_path is not None:
                profile = _C.load_hardware_profile(hardware_profile_path)
            else:
                dev_type = pool_device.type if pool_device is not None else None
                profile = _C.auto_tune_hardware_profile(detect_rails_per_numa(dev_type))
            runtime_config = profile.runtime

        if backend is None:
            if not hasattr(_C, "create_mooncake_transfer_backend_from_ptr"):
                raise RuntimeError(
                    "rivus._C was built without Mooncake TransferEngine support "
                    "(RIVUS_WITH_MOONCAKE_TRANSFER=OFF); rebuild with Mooncake TransferEngine "
                    "or pass an explicit TransferBackend/TransportRuntime"
                )
            backend = _C.create_mooncake_transfer_backend_from_ptr(
                int(transfer_engine.get_engine_ptr())
            )

        return _C.TransportRuntime(backend, runtime_config), backend

    @staticmethod
    def _resolve_memory_hooks(
        *,
        backend: Any,
        pool_device: torch.device,
        keepalive: Any = None,
        register_gpu_memory: RegisterFn | None,
        unregister_gpu_memory: UnregisterFn | None,
        register_host_memory: RegisterFn | None,
        unregister_host_memory: UnregisterFn | None,
    ) -> tuple[
        RegisterFn | None, UnregisterFn | None, RegisterFn | None, UnregisterFn | None
    ]:
        if backend is not None and callable(getattr(backend, "register_memory", None)):
            dev_loc = (
                f"{pool_device.type}:{pool_device.index}"
                if pool_device.index is not None
                else pool_device.type
            )
            dev_reg, host_reg, backend_unreg = _make_backend_memory_hooks(
                backend, dev_loc, keepalive=keepalive
            )
            register_gpu_memory = register_gpu_memory or dev_reg
            unregister_gpu_memory = unregister_gpu_memory or backend_unreg
            register_host_memory = register_host_memory or host_reg
            unregister_host_memory = unregister_host_memory or backend_unreg
        return (
            register_gpu_memory,
            unregister_gpu_memory,
            register_host_memory,
            unregister_host_memory,
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RivusTransport is closed")

    def _ensure_packer(self) -> PagePacker:
        with self._packer_lock:
            self._ensure_open()
            if self._packer is None:
                self._packer = PagePacker(
                    self._pools,
                    tp_size=self._tp_size,
                    tp_rank=self._tp_rank,
                    max_pages=self._packer_max_pages,
                    register_memory=self._register_gpu_memory,
                    unregister_memory=self._unregister_gpu_memory,
                )
            return self._packer


def _make_backend_memory_hooks(
    backend: Any,
    device_location: str,
    *,
    keepalive: Any = None,
) -> tuple[RegisterFn, RegisterFn, UnregisterFn]:
    """Wrap C++ ``TransferBackend`` register/unregister APIs with separate device and host locations."""

    def register_device(ptr: int, size_bytes: int) -> None:
        _ = keepalive
        backend.register_memory(ptr, size_bytes, device_location, True)

    def register_host(ptr: int, size_bytes: int) -> None:
        _ = keepalive
        backend.register_memory(ptr, size_bytes, "cpu", True)

    def unregister(ptr: int) -> None:
        _ = keepalive
        backend.unregister_memory(ptr)

    return register_device, register_host, unregister


def _infer_local_nic(backend: Any) -> str:
    list_nics = getattr(backend, "list_local_nics", None)
    if callable(list_nics):
        nics = list_nics()
        if len(nics) == 1:
            return str(nics[0].name)
    return ""


def _infer_receiver_endpoint(backend: Any) -> str:
    if backend is None:
        return "local"
    raw_endpoint = getattr(backend, "local_endpoint", "")
    if not raw_endpoint:
        raise ValueError(
            "cannot infer receiver_endpoint from backend; pass receiver_endpoint explicitly"
        )
    return str(raw_endpoint)
