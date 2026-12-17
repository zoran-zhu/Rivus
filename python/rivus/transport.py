"""Single-rank pure KV data-plane facade (``RivusTransport``)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any

import torch

from rivus.kv_spec import KVPoolSpec, RegisterFn, UnregisterFn
from rivus.page_packer import PagePacker
from rivus.pd_transfer import PDLayerSignal, PDReceivePool, PDSender
from rivus.policy import UNLIMITED_RATE, ForwardBatchMeta, RatePolicy, UnlimitedRatePolicy
from rivus.prefix_load import PrefixLoadHandle, PrefixReceiver, PrefixRingConfig


def _make_engine_memory_hooks(
    transfer_engine: Any,
) -> tuple[RegisterFn, UnregisterFn]:
    """Wrap official Mooncake ``TransferEngine`` register/unregister memory APIs."""

    def register(ptr: int, size_bytes: int) -> None:
        rc = transfer_engine.register_memory(ptr, size_bytes)
        if rc != 0:
            raise RuntimeError(
                f"TransferEngine.register_memory(0x{ptr:x}, {size_bytes}) failed with rc={rc}"
            )

    def unregister(ptr: int) -> None:
        rc = transfer_engine.unregister_memory(ptr)
        if rc != 0:
            raise RuntimeError(
                f"TransferEngine.unregister_memory(0x{ptr:x}) failed with rc={rc}"
            )

    return register, unregister


def _infer_engine_endpoint(transfer_engine: Any) -> str:
    if transfer_engine is None:
        return "local"
    get_host = getattr(transfer_engine, "get_hostname", None)
    get_port = getattr(transfer_engine, "get_rpc_port", None)
    if callable(get_host) and callable(get_port):
        host = get_host()
        port = get_port()
        if host and port:
            return f"{host}:{port}"
    return "local"


class RivusTransport:
    """Single-rank KV data-plane facade over C++ TransportRuntime, Prefix, Packer, and PD."""

    def __init__(
        self,
        pools: list[KVPoolSpec],
        nic: str,
        transfer_engine: Any = None,
        *,
        rpc_host: str = "0.0.0.0",
        rpc_port: int = 23000,
        start_rpc_server: bool = True,
        tp_group: Any = None,
        rate_policy: RatePolicy | None = None,
        ring_config: PrefixRingConfig | None = None,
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

        self._pools = list(pools)
        self._pool_by_name = {pool.name: pool for pool in self._pools}
        self._nic = nic
        # Keep transfer_engine alive while C++ backend holds its raw engine_ptr.
        self._transfer_engine = transfer_engine
        self._tp_group = tp_group
        self._rate_policy: RatePolicy = rate_policy or UnlimitedRatePolicy()
        self._packer_max_pages = packer_max_pages
        self._closed = False

        self._tp_size = (
            1 if tp_group is None else int(torch.distributed.get_world_size(group=tp_group))
        )
        self._tp_rank = (
            0 if tp_group is None else int(torch.distributed.get_rank(group=tp_group))
        )

        self._owns_runtime = runtime is None
        self._runtime = self._resolve_runtime(
            runtime=runtime,
            backend=backend,
            transfer_engine=transfer_engine,
            runtime_config=runtime_config,
            hardware_profile_path=hardware_profile_path,
        )
        (
            self._register_gpu_memory,
            self._unregister_gpu_memory,
            self._register_host_memory,
            self._unregister_host_memory,
        ) = self._resolve_memory_hooks(
            transfer_engine=transfer_engine,
            register_gpu_memory=register_gpu_memory,
            unregister_gpu_memory=unregister_gpu_memory,
            register_host_memory=register_host_memory,
            unregister_host_memory=unregister_host_memory,
        )
        self._receiver_endpoint = (
            receiver_endpoint
            if receiver_endpoint is not None
            else _infer_engine_endpoint(transfer_engine)
        )

        self._rpc_server: Any = None
        self._rpc_addr: str = ""
        self._receiver: PrefixReceiver | None = None
        self._packer: PagePacker | None = None
        self._packer_lock = threading.Lock()
        self._pd_sender = PDSender(self._runtime, self._nic)

        try:
            if start_rpc_server:
                from rivus import _C

                self._rpc_server = _C.RpcServer(self._runtime, rpc_host, rpc_port)
                self._rpc_server.start()
                self._rpc_addr = self._rpc_server.address

            self._receiver = PrefixReceiver(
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
                register_host_memory=self._register_host_memory,
                unregister_host_memory=self._unregister_host_memory,
            )
        except Exception:
            self.close()
            raise

    @staticmethod
    def _resolve_runtime(
        *,
        runtime: Any,
        backend: Any,
        transfer_engine: Any,
        runtime_config: Any,
        hardware_profile_path: str | None,
    ) -> Any:
        if runtime is not None:
            return runtime
        from rivus import _C

        if runtime_config is None:
            if hardware_profile_path is not None:
                profile = _C.load_hardware_profile(hardware_profile_path)
                runtime_config = profile.runtime
            else:
                runtime_config = _C.TransportRuntimeConfig()

        if backend is None:
            if transfer_engine is None:
                raise ValueError(
                    "RivusTransport requires one of transfer_engine, backend, or runtime"
                )
            if not hasattr(_C, "create_mooncake_backend_from_ptr"):
                raise RuntimeError(
                    "rivus._C was built without Mooncake support (RIVUS_WITH_MOONCAKE=OFF); "
                    "rebuild with Mooncake or pass an explicit RdmaBackend/TransportRuntime"
                )
            backend = _C.create_mooncake_backend_from_ptr(int(transfer_engine.get_engine_ptr()))

        return _C.TransportRuntime(backend, runtime_config)

    @staticmethod
    def _resolve_memory_hooks(
        *,
        transfer_engine: Any,
        register_gpu_memory: RegisterFn | None,
        unregister_gpu_memory: UnregisterFn | None,
        register_host_memory: RegisterFn | None,
        unregister_host_memory: UnregisterFn | None,
    ) -> tuple[
        RegisterFn | None, UnregisterFn | None, RegisterFn | None, UnregisterFn | None
    ]:
        if transfer_engine is not None:
            eng_reg, eng_unreg = _make_engine_memory_hooks(transfer_engine)
            register_gpu_memory = register_gpu_memory or eng_reg
            unregister_gpu_memory = unregister_gpu_memory or eng_unreg
            register_host_memory = register_host_memory or eng_reg
            unregister_host_memory = unregister_host_memory or eng_unreg
        return (
            register_gpu_memory,
            unregister_gpu_memory,
            register_host_memory,
            unregister_host_memory,
        )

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
    def receiver(self) -> PrefixReceiver:
        assert self._receiver is not None
        return self._receiver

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

    def start_load(
        self,
        sources: Sequence[Any],
        dst_token_indices: dict[str, torch.Tensor],
        batch_meta: ForwardBatchMeta | None = None,
    ) -> PrefixLoadHandle:
        self._ensure_open()
        assert self._receiver is not None
        return self._receiver.start_load(sources, dst_token_indices, batch_meta)

    def wait_layer(self, handle: PrefixLoadHandle, layer: int) -> None:
        self._ensure_open()
        assert self._receiver is not None
        self._receiver.wait_layer(handle, layer)

    def cancel_load(self, handle: PrefixLoadHandle) -> None:
        if self._receiver is not None:
            self._receiver.cancel_load(handle)

    def finish_load(self, handle: PrefixLoadHandle) -> None:
        assert self._receiver is not None
        self._receiver.finish_load(handle)

    def on_first_layer_begin(
        self, handle: PrefixLoadHandle, batch_meta: ForwardBatchMeta
    ) -> None:
        if self._receiver is not None:
            self._receiver.on_first_layer_begin(handle, batch_meta)

    def on_first_layer_end(self, handle: PrefixLoadHandle) -> None:
        if self._receiver is not None:
            self._receiver.on_first_layer_end(handle)

    def pack_pages(
        self,
        pool_name: str,
        src_page_ids: torch.Tensor,
        ready_event: torch.cuda.Event | None = None,
    ) -> tuple[list[int], list[int]]:
        self._ensure_open()
        return self._ensure_packer().pack_pages(pool_name, src_page_ids, ready_event)

    def available_background_bytes_per_sec(self) -> int:
        self._ensure_open()
        return int(self._runtime.remaining_bandwidth(self._nic))

    def create_pd_layer_signal(self, num_layers: int) -> PDLayerSignal:
        self._ensure_open()
        return PDLayerSignal(num_layers)

    def create_pd_receive_pool(self, capacity_pages: dict[str, int]) -> PDReceivePool:
        self._ensure_open()
        if not capacity_pages:
            raise ValueError("capacity_pages must not be empty")
        for name in capacity_pages:
            if name not in self._pool_by_name:
                raise KeyError(f"unknown pool {name!r} in capacity_pages")
        selected_pools = [p for p in self._pools if p.name in capacity_pages]
        return PDReceivePool(
            selected_pools,
            capacity_pages,
            tp_group=self._tp_group,
            register_memory=self._register_gpu_memory,
            unregister_memory=self._unregister_gpu_memory,
        )

    def send_pd(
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
        self._ensure_open()
        self._pd_sender.send(
            peer_endpoint,
            src_addrs,
            dst_addrs,
            sizes,
            request_id,
            rate_bytes_per_sec,
            timeout_ms,
            background=background,
        )

    def cancel_pd(self, request_id: int | str, wait: bool = False) -> None:
        self._pd_sender.cancel(request_id, wait=wait)

    def close(self) -> None:
        """Stop RPC server, drain sessions, close receiver & packer, and release MRs."""
        if self._closed:
            return
        self._closed = True
        errors: list[Exception] = []

        if self._rpc_server is not None:
            try:
                self._rpc_server.stop()
            except Exception as exc:
                errors.append(exc)
            self._rpc_server = None

        try:
            self._pd_sender.close()
        except Exception as exc:
            errors.append(exc)

        if self._receiver is not None:
            try:
                self._receiver.close()
            except Exception as exc:
                errors.append(exc)
            self._receiver = None

        if self._owns_runtime and self._runtime is not None:
            try:
                self._runtime.drain_all_sessions()
            except Exception as exc:
                errors.append(exc)

        with self._packer_lock:
            packer = self._packer
            self._packer = None
        if packer is not None:
            try:
                packer.close()
            except Exception as exc:
                errors.append(exc)

        if errors:
            raise errors[0]

    def __enter__(self) -> RivusTransport:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
