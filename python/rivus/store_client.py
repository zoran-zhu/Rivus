"""Store-agnostic control-plane contract and DTOs for ``RivusCache``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class PeerEndpoint:
    """Resolved Rivus RPC endpoint, process epoch, and data-plane endpoint for one store peer."""

    transport_endpoint: str
    rpc_addr: str
    epoch_hi: int
    epoch_lo: int
    data_endpoint: str = ""

    def __post_init__(self) -> None:
        if not self.data_endpoint:
            object.__setattr__(self, "data_endpoint", self.transport_endpoint)


@dataclass(frozen=True)
class ReplicaLocation:
    """One complete in-memory store replica (peer endpoint + host virtual address)."""

    transport_endpoint: str
    buffer_address: int
    size_bytes: int


@runtime_checkable
class ReplicaLease(Protocol):
    """Read lease pinning store replicas from ``lookup`` until ``finish_load`` or cancellation."""

    def release(self) -> None: ...


@runtime_checkable
class StoreClient(Protocol):
    """Control-plane contract satisfied by ``MooncakeStoreClient`` and custom external KV stores.

    Optional extension hooks recognized by ``RivusCache`` when present on an implementation:
    - ``acquire_replicas(keys) -> tuple[dict[str, ReplicaLocation], ReplicaLease | None]``:
      return replica locations together with a read lease pinned until load drain/cancellation.
    - ``unpublish_peer() -> None``: remove this node's peer metadata on ``RivusCache.close()``
      when an externally owned ``store_client`` was injected.
    - ``list_local_memory_regions() -> list[tuple[int, int]]``: enumerate local host CPU segments
      for decoupled-backend GatherPush bounds checks.
    - ``register_host_buffer(addr, size_bytes) -> None`` and ``unregister_host_buffer(addr)``:
      register/unregister pinned host staging buffers for decoupled-backend offload.
    """

    @property
    def transport_endpoint(self) -> str: ...

    def batch_exists(self, keys: Sequence[str]) -> list[bool]: ...

    def lookup_replicas(self, keys: Sequence[str]) -> dict[str, ReplicaLocation]: ...

    def batch_put_from(
        self,
        keys: Sequence[str],
        buffer_ptrs: Sequence[int],
        sizes: Sequence[int],
        *,
        prefer_local: bool | None = None,
    ) -> list[int]: ...

    def publish_peer(
        self,
        rpc_addr: str,
        epoch_hi: int,
        epoch_lo: int,
        *,
        data_endpoint: str = "",
    ) -> None: ...

    def resolve_peer(
        self, transport_endpoint: str, *, refresh: bool = False
    ) -> PeerEndpoint | None: ...

    def invalidate_peer(self, transport_endpoint: str) -> None: ...

    def close(self) -> None: ...
