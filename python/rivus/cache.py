"""Turnkey single-rank KV cache facade over RivusTransport and a pluggable StoreClient."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import weakref
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from rivus.device import DeviceEvent, is_accelerator
from rivus.kv_spec import KVPoolSpec, compute_shard_bytes, normalize_pool_map
from rivus.mooncake_store import (
    MooncakeStoreClient,
    MooncakeStoreConfig,
    format_host_port,
    split_host_port,
)
from rivus.offload import OffloadHandle, PageOffloader
from rivus.page_packer import (
    PackedPageLayout,
    PagePacker,
    compute_packed_page_layout,
    resolve_pool_pack_pages,
)
from rivus.prefix_load import LoadHandle, LoadSource, RingConfig
from rivus.rate_policy import ForwardBatchMeta, RatePolicy
from rivus.store_client import ReplicaLease, ReplicaLocation, StoreClient
from rivus.transport import RivusTransport

logger = logging.getLogger(__name__)

HitPolicy = Literal["all_pages", "trailing_pages"]
_VALID_HIT_POLICIES: frozenset[str] = frozenset({"all_pages", "trailing_pages"})


@dataclass(frozen=True)
class LoadRequest:
    """One prefix-load request specifying either contiguous ``hit_pages`` or exact per-pool ``keys``."""

    request_id: str
    hit_pages: int | None = None
    dst_token_indices: torch.Tensor | dict[str, torch.Tensor] = field(default_factory=dict)
    keys: Sequence[str] | dict[str, Sequence[str]] | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("LoadRequest.request_id must not be empty")
        if (self.hit_pages is None) == (self.keys is None):
            raise ValueError("LoadRequest requires exactly one of hit_pages or keys")
        if self.hit_pages is not None and self.hit_pages < 0:
            raise ValueError(f"LoadRequest.hit_pages must be non-negative, got {self.hit_pages}")

    @classmethod
    def from_keys(
        cls,
        request_id: str,
        keys: Sequence[str] | dict[str, Sequence[str]],
        dst_token_indices: torch.Tensor | dict[str, torch.Tensor],
    ) -> LoadRequest:
        """Build a ``LoadRequest`` from explicit per-pool keys (hybrid or sparse loads)."""
        return cls(
            request_id=request_id,
            hit_pages=None,
            dst_token_indices=dst_token_indices,
            keys=keys,
        )


class RivusCache:
    """Single-rank Prefix KV cache facade over ``RivusTransport`` and a pluggable ``StoreClient``."""

    def __init__(
        self,
        pools: list[KVPoolSpec],
        store_config: MooncakeStoreConfig | None = None,
        nic: str = "",
        *,
        namespace: str = "",
        backend: Any = None,
        source_regions: Sequence[tuple[int, int]] = (),
        tp_group: Any = None,
        rate_policy: RatePolicy | None = None,
        ring_config: RingConfig | None = None,
        hardware_profile_path: str | None = None,
        rpc_host: str = "0.0.0.0",
        rpc_port: int = 0,
        packer_max_pages: int = 64,
        max_queued_offloads: int = 64,
        store_client: StoreClient | None = None,
        transport: RivusTransport | None = None,
    ) -> None:
        if not pools:
            raise ValueError("RivusCache requires at least one KVPoolSpec")
        if store_client is None and store_config is None:
            raise ValueError("RivusCache requires store_config when store_client is not provided")
        if packer_max_pages <= 0 or max_queued_offloads <= 0:
            raise ValueError("packer_max_pages and max_queued_offloads must be positive")
        if backend is not None and transport is not None:
            raise ValueError("RivusCache cannot accept both backend and transport")

        validated_regions: list[tuple[int, int]] = []
        for base, size in source_regions:
            base_i, size_i = int(base), int(size)
            if base_i <= 0 or size_i <= 0:
                raise ValueError(
                    f"source_regions entries must have positive (base, size), got ({base}, {size})"
                )
            validated_regions.append((base_i, size_i))

        self._pools = list(pools)
        self._pool_names = tuple(p.name for p in self._pools)
        self._num_layers = pools[0].num_layers
        for pool in self._pools[1:]:
            if pool.num_layers != self._num_layers:
                raise ValueError(
                    f"pool {pool.name!r} num_layers ({pool.num_layers}) != {self._num_layers}"
                )
        self._packer_max_pages = (
            min(packer_max_pages, transport.packer_max_pages)
            if transport is not None
            else packer_max_pages
        )
        if transport is not None and tp_group is None:
            self._tp_size = transport.tp_size
            self._tp_rank = transport.tp_rank
        else:
            self._tp_size = (
                1 if tp_group is None else int(torch.distributed.get_world_size(group=tp_group))
            )
            self._tp_rank = (
                0 if tp_group is None else int(torch.distributed.get_rank(group=tp_group))
            )
            if transport is not None and (
                transport.tp_size != self._tp_size or transport.tp_rank != self._tp_rank
            ):
                raise ValueError(
                    f"injected transport TP ({transport.tp_rank}/{transport.tp_size}) does not "
                    f"match RivusCache tp_group ({self._tp_rank}/{self._tp_size})"
                )
        self._namespace = _compute_layout_namespace(self._pools, self._tp_size, namespace)

        self._store_config = getattr(store_client, "config", None) or store_config
        prefer_local_setting: bool | Literal["auto"] = (
            getattr(self._store_config, "prefer_local", "auto")
            if self._store_config is not None
            else "auto"
        )
        self._pool_meta: dict[str, _PoolLayoutMeta] = {}
        for idx, pool in enumerate(self._pools):
            if pool.name in self._pool_meta:
                raise ValueError(f"duplicate pool name {pool.name!r}")
            self._pool_meta[pool.name] = _build_pool_layout_meta(
                idx, pool, self._tp_size, self._tp_rank, prefer_local_setting
            )

        self._owns_store_client = store_client is None
        self._owns_transport = transport is None
        self._decoupled_backend = backend is not None
        self._published_peer = False
        self._closed = False
        self._close_lock = threading.Lock()
        self._store_client: StoreClient | None = None
        self._transport: RivusTransport | None = None
        self._offload_packer: PagePacker | None = None
        self._offloader: PageOffloader | None = None
        self._registered_source_regions: list[int] = []
        self._cached_layer_layouts: list[Any] | None = None
        self._lookup_lock = threading.Lock()
        self._lookup_executor: ThreadPoolExecutor | None = None
        self._pending_lookups: dict[str, _PendingLookup] = {}
        self._handle_endpoints: weakref.WeakKeyDictionary[
            LoadHandle, list[tuple[str, str, str]]
        ] = weakref.WeakKeyDictionary()
        # Strong refs keep in-flight handles/leases reachable by close() even if LoadHandle is dropped.
        self._active_handles: set[LoadHandle] = set()
        self._handle_leases: dict[LoadHandle, list[ReplicaLease]] = {}

        try:
            self._lookup_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rivus-lookup"
            )
            runtime_config = None
            if hardware_profile_path is not None and transport is None:
                from rivus import _C

                profile = _C.load_hardware_profile(hardware_profile_path)
                # Apply Mooncake TransferEngine env vars only when Mooncake is the data plane.
                if backend is None:
                    _C.apply_mooncake_transfer_env(profile)
                runtime_config = profile.runtime

            pool_device = pools[0].device if is_accelerator(pools[0].device) else None
            if store_client is not None:
                self._store_client = store_client
            else:
                assert store_config is not None
                self._store_client = MooncakeStoreClient(store_config, device=pool_device)
            self._transport = (
                transport
                if transport is not None
                else RivusTransport(
                    self._pools,
                    nic=nic,
                    backend=backend,
                    transfer_engine=(
                        None
                        if backend is not None
                        else getattr(self._store_client, "transfer_engine", None)
                    ),
                    rpc_host=rpc_host,
                    rpc_port=rpc_port,
                    tp_group=tp_group,
                    rate_policy=rate_policy,
                    ring_config=ring_config,
                    runtime_config=runtime_config,
                    receiver_endpoint=(
                        None if backend is not None else self._store_client.transport_endpoint
                    ),
                    packer_max_pages=packer_max_pages,
                )
            )
            # Detect decoupling for both explicit backend= and injected decoupled transport=.
            self._decoupled_backend = backend is not None or (
                self._transport.receiver_endpoint != self._store_client.transport_endpoint
            )

            self._register_source_regions(
                validated_regions,
                discover_from_store=self._decoupled_backend,
            )

            epoch = self._transport.source_epoch
            if self._transport.rpc_addr:
                data_host = (
                    split_host_port(self._transport.receiver_endpoint)[0]
                    if self._decoupled_backend
                    else ""
                )
                if data_host in ("", "0.0.0.0", "::", "local"):
                    data_host = ""
                advertised_host = (
                    data_host
                    or split_host_port(self._store_client.transport_endpoint)[0]
                    or (
                        getattr(self._store_config, "local_hostname", "")
                        if self._store_config is not None
                        else ""
                    )
                )
                rewrite_loopback = self._transport.rpc_bind_host in ("", "0.0.0.0", "::")
                advertised_addr = self._advertised_rpc_addr(
                    self._transport.rpc_addr,
                    advertised_host,
                    rewrite_loopback=rewrite_loopback,
                )
                self._store_client.publish_peer(
                    advertised_addr,
                    epoch.hi,
                    epoch.lo,
                    data_endpoint=self._transport.receiver_endpoint,
                )
                self._published_peer = True

            if self._decoupled_backend:
                reg_host = getattr(self._store_client, "register_host_buffer", None)
                unreg_host = getattr(self._store_client, "unregister_host_buffer", None)
                self._offload_packer = PagePacker(
                    self._pools,
                    tp_size=self._tp_size,
                    tp_rank=self._tp_rank,
                    max_pages=self._packer_max_pages,
                    host_staging=True,
                    register_memory=reg_host if callable(reg_host) else None,
                    unregister_memory=unreg_host if callable(unreg_host) else None,
                )
                pack_pages_fn = self._offload_packer.pack_pages
                max_pages_per_pool = {
                    pool.name: self._offload_packer.pool_max_pages(pool.name)
                    for pool in self._pools
                }
            else:
                pack_pages_fn = self._transport.pack_pages
                tx_pool_cap = getattr(self._transport, "packer_pool_max_pages", None)
                max_pages_per_pool = {
                    pool.name: (
                        min(self._packer_max_pages, tx_pool_cap(pool.name))
                        if callable(tx_pool_cap)
                        else resolve_pool_pack_pages(pool, self._tp_size, self._packer_max_pages)
                    )
                    for pool in self._pools
                }
            self._offloader = PageOffloader(
                {pool.name: pool.device for pool in self._pools},
                pack_pages=pack_pages_fn,
                put_pages=self._put_pages,
                available_bytes_per_sec=self._transport.remaining_bandwidth,
                max_pages_per_chunk=max_pages_per_pool,
                max_queued_offloads=max_queued_offloads,
            )
        except Exception:
            self.close()
            raise

    @property
    def transport(self) -> RivusTransport:
        assert self._transport is not None
        return self._transport

    @property
    def store_client(self) -> StoreClient:
        assert self._store_client is not None
        return self._store_client

    @property
    def namespace(self) -> str:
        return self._namespace

    def format_key(self, pool_name: str, page_key: str) -> str:
        """Build the scoped store object key for one page."""
        meta = self._pool_meta.get(pool_name)
        if meta is None:
            raise KeyError(f"unknown pool {pool_name!r}")
        return f"{self._namespace}:{pool_name}:s{meta.shard_id}:{page_key}"

    def lookup(
        self,
        request_id: str,
        keys: Sequence[str] | dict[str, Sequence[str]],
        *,
        hit_policies: dict[str, HitPolicy] | None = None,
        trailing_windows: dict[str, int] | None = None,
    ) -> list[int]:
        """Return sorted 1-indexed restorable prefix boundaries and prefetch hit replicas.

        Pools default to ``"all_pages"`` (contiguous ``[0, L)`` must exist). Setting a pool to
        ``"trailing_pages"`` requires only its trailing window at boundary ``L`` (or all supplied
        keys at the full prefix end when fewer keys than the prefix length are provided); requests
        looked up with ``"trailing_pages"`` must pass explicit ``LoadRequest.keys`` to ``start_load``.
        """
        self._ensure_open()
        if not request_id:
            raise ValueError("request_id must not be empty")
        keys_by_pool = normalize_pool_map(self._pool_names, keys, context="lookup keys")

        valid_pools = set(self._pool_names)
        if hit_policies is not None:
            unknown = sorted(set(hit_policies) - valid_pools)
            if unknown:
                raise KeyError(f"unknown pool(s) in hit_policies: {unknown}")
        if trailing_windows is not None:
            unknown = sorted(set(trailing_windows) - valid_pools)
            if unknown:
                raise KeyError(f"unknown pool(s) in trailing_windows: {unknown}")

        policies: dict[str, HitPolicy] = {}
        windows: dict[str, int] = {}
        for pool_name in self._pool_names:
            pol = (hit_policies or {}).get(pool_name, "all_pages")
            if pol not in _VALID_HIT_POLICIES:
                raise ValueError(
                    f"invalid hit_policy {pol!r} for pool {pool_name!r}; "
                    f"expected one of {sorted(_VALID_HIT_POLICIES)}"
                )
            win = int((trailing_windows or {}).get(pool_name, 1))
            if win <= 0:
                raise ValueError(
                    f"trailing window for pool {pool_name!r} must be positive, got {win}"
                )
            policies[pool_name] = pol
            windows[pool_name] = win

        scoped_by_pool: dict[str, list[str]] = {}
        all_scoped: list[str] = []
        for pool_name in self._pool_names:
            scoped = [self.format_key(pool_name, k) for k in keys_by_pool[pool_name]]
            scoped_by_pool[pool_name] = scoped
            all_scoped.extend(scoped)

        assert self._store_client is not None
        exists_flags = self._store_client.batch_exists(all_scoped)

        flags_by_pool: dict[str, list[bool]] = {}
        offset = 0
        for pool_name in self._pool_names:
            n = len(scoped_by_pool[pool_name])
            flags_by_pool[pool_name] = exists_flags[offset : offset + n]
            offset += n

        boundaries, hit_keys_by_pool = _compute_restorable_boundaries(
            self._pool_names,
            scoped_by_pool,
            flags_by_pool,
            policies,
            windows,
        )
        max_hit = boundaries[-1] if boundaries else 0
        requires_explicit_keys = any(p == "trailing_pages" for p in policies.values())

        with self._lookup_lock:
            if self._closed or self._lookup_executor is None:
                raise RuntimeError("RivusCache is closed")
            old_pending = self._pending_lookups.pop(request_id, None)
            if old_pending is not None:
                # Cancel stale work before enqueuing so the single lookup worker skips it.
                _discard_pending_lookup(old_pending)
            if max_hit > 0:
                hit_scoped = [
                    key for pool_name in self._pool_names for key in hit_keys_by_pool[pool_name]
                ]
                fut = self._lookup_executor.submit(self._acquire_replicas, hit_scoped)
                self._pending_lookups[request_id] = _PendingLookup(
                    max_boundary=max_hit,
                    requires_explicit_keys=requires_explicit_keys,
                    hit_keys_by_pool=hit_keys_by_pool,
                    replicas_future=fut,
                )
        return boundaries

    def cancel_lookup(self, request_id: str) -> None:
        """Discard stashed lookup state (and release any acquired lease) for an aborted request."""
        with self._lookup_lock:
            pending = self._pending_lookups.pop(request_id, None)
        if pending is not None:
            _discard_pending_lookup(pending)

    def start_load(
        self,
        requests: Sequence[LoadRequest],
        batch_meta: ForwardBatchMeta | None = None,
    ) -> LoadHandle:
        """Merge stashed replicas for a batch of TP-agreed ``LoadRequest``s and start loading."""
        self._ensure_open()
        if not requests:
            raise ValueError("requests must not be empty")

        assert self._store_client is not None and self._transport is not None

        # Validate request IDs, optional exact keys, and destination indices before popping state.
        seen_ids: set[str] = set()
        active_reqs: list[
            tuple[LoadRequest, dict[str, torch.Tensor], dict[str, list[str]] | None]
        ] = []
        zero_req_ids: set[str] = set()
        pool_devices: dict[str, torch.device] = {}
        for req in requests:
            if req.request_id in seen_ids:
                raise ValueError(f"duplicate request_id {req.request_id!r} in start_load")
            seen_ids.add(req.request_id)

            scoped_req_keys: dict[str, list[str]] | None = None
            if req.keys is not None:
                raw_keys_map = normalize_pool_map(
                    self._pool_names,
                    req.keys,
                    context=f"request {req.request_id!r} keys",
                )
                scoped_req_keys = {
                    pool_name: [self.format_key(pool_name, k) for k in raw_keys_map[pool_name]]
                    for pool_name in self._pool_names
                }
                if not any(scoped_req_keys.values()):
                    zero_req_ids.add(req.request_id)
                    continue
            elif req.hit_pages == 0:
                zero_req_ids.add(req.request_id)
                continue

            norm_indices = normalize_pool_map(
                self._pool_names,
                req.dst_token_indices,
                context=f"request {req.request_id!r} dst_token_indices",
            )
            for pool in self._pools:
                idx_tensor = norm_indices[pool.name]
                if idx_tensor.ndim != 1 or idx_tensor.dtype != torch.int64:
                    raise ValueError(
                        f"request {req.request_id!r} pool {pool.name!r} dst_token_indices "
                        f"must be a 1D int64 tensor, got shape={tuple(idx_tensor.shape)} "
                        f"dtype={idx_tensor.dtype}"
                    )
                prev_dev = pool_devices.get(pool.name)
                if prev_dev is None:
                    pool_devices[pool.name] = idx_tensor.device
                elif idx_tensor.device != prev_dev:
                    raise ValueError(
                        f"request {req.request_id!r} pool {pool.name!r} dst_token_indices device "
                        f"({idx_tensor.device}) does not match earlier request device ({prev_dev})"
                    )
                expected_pages = (
                    len(scoped_req_keys[pool.name])
                    if scoped_req_keys is not None
                    else int(req.hit_pages)  # type: ignore[arg-type]
                )
                expected_tokens = expected_pages * pool.page_tokens
                if int(idx_tensor.numel()) != expected_tokens:
                    raise ValueError(
                        f"request {req.request_id!r} pool {pool.name!r} dst_token_indices length "
                        f"({idx_tensor.numel()}) != expected_pages * page_tokens "
                        f"({expected_tokens})"
                    )
            active_reqs.append((req, norm_indices, scoped_req_keys))

        # Validate lookup availability and atomically pop all requests (including 0-hit ones).
        popped_active: list[
            tuple[LoadRequest, dict[str, torch.Tensor], dict[str, list[str]] | None, _PendingLookup]
        ] = []
        discarded_pending: list[_PendingLookup] = []
        with self._lookup_lock:
            if self._closed:
                raise RuntimeError("RivusCache is closed")
            for req, norm_indices, scoped_req_keys in active_reqs:
                pending = self._pending_lookups.get(req.request_id)
                if pending is None:
                    raise KeyError(f"no stashed lookup for request_id {req.request_id!r}")
                if scoped_req_keys is None:
                    if pending.requires_explicit_keys:
                        raise ValueError(
                            f"request {req.request_id!r} used trailing_pages lookup and "
                            "requires explicit LoadRequest.keys"
                        )
                    assert req.hit_pages is not None
                    if pending.max_boundary < req.hit_pages:
                        raise ValueError(
                            f"request {req.request_id!r} hit_pages ({req.hit_pages}) exceeds "
                            f"looked-up pages ({pending.max_boundary})"
                        )
                popped_active.append((req, norm_indices, scoped_req_keys, pending))
            for req in requests:
                removed = self._pending_lookups.pop(req.request_id, None)
                if removed is not None and req.request_id in zero_req_ids:
                    discarded_pending.append(removed)

        for pending in discarded_pending:
            _discard_pending_lookup(pending)

        if not popped_active:
            raise ValueError("all LoadRequests have zero pages to load")

        stashed, acquired_leases = self._resolve_pending_replicas(popped_active)

        try:
            dst_indices_lists: dict[str, list[torch.Tensor]] = {p.name: [] for p in self._pools}
            for _, norm_indices, _ in stashed:
                for pool in self._pools:
                    dst_indices_lists[pool.name].append(norm_indices[pool.name])
            merged_dst_indices = {
                name: (tensors[0] if len(tensors) == 1 else torch.cat(tensors))
                for name, tensors in dst_indices_lists.items()
            }

            load_sources, remote_peers = self._build_load_sources(stashed)
            handle = self._transport.start_load(load_sources, merged_dst_indices, batch_meta)
        except BaseException:
            for lease in acquired_leases:
                _release_lease_best_effort(lease)
            raise

        closed_during_start = False
        with self._lookup_lock:
            if self._closed:
                closed_during_start = True
            else:
                self._active_handles.add(handle)
                if remote_peers:
                    self._handle_endpoints[handle] = remote_peers
                if acquired_leases:
                    self._handle_leases[handle] = acquired_leases
        if closed_during_start:
            _drain_handle_best_effort(self._transport, handle)
            for lease in acquired_leases:
                _release_lease_best_effort(lease)
            raise RuntimeError("RivusCache is closed")
        return handle

    def wait_layer(self, handle: LoadHandle, layer: int) -> None:
        """Block until ``layer`` is ready on device, recovering stale peer caches on peer errors.

        In ``sharded`` transfer mode, transfer failures defer raising (and peer cache recovery)
        until ``finish_load(handle)`` so sibling ranks stay aligned on collective ``AllGather``.
        """
        self._ensure_open()
        assert self._transport is not None
        try:
            self._transport.wait_layer(handle, layer)
        except BaseException as exc:
            self._recover_stale_peers(handle, exc)
            raise

    def cancel_load(self, handle: LoadHandle) -> None:
        """Request early cancellation of an in-flight load (safe to call after ``close()``)."""
        if self._transport is not None:
            self._transport.cancel_load(handle)

    def finish_load(self, handle: LoadHandle) -> None:
        """Drain an in-flight load, release leases, and recover stale peers (safe after close)."""
        if self._transport is None:
            return
        try:
            self._transport.finish_load(handle)
        except BaseException as exc:
            self._recover_stale_peers(handle, exc)
            raise
        finally:
            with self._lookup_lock:
                self._active_handles.discard(handle)
                self._handle_endpoints.pop(handle, None)
                leases = self._handle_leases.pop(handle, ())
            for lease in leases:
                _release_lease_best_effort(lease)

    def on_first_layer_begin(
        self, handle: LoadHandle, batch_meta: ForwardBatchMeta | None = None
    ) -> None:
        """Optional timing hook forwarded to ``RivusTransport`` for compute-aware rate policies."""
        if self._transport is not None:
            self._transport.on_first_layer_begin(handle, batch_meta)

    def on_first_layer_end(self, handle: LoadHandle) -> None:
        """Optional timing hook forwarded to ``RivusTransport`` for compute-aware rate policies."""
        if self._transport is not None:
            self._transport.on_first_layer_end(handle)

    def offload(
        self,
        pool_name: str,
        keys: Sequence[str],
        src_page_ids: torch.Tensor,
        ready_event: DeviceEvent | None = None,
    ) -> OffloadHandle:
        """Enqueue an asynchronous staged offload (device or pinned host) into the store."""
        self._ensure_open()
        offloader = self._offloader
        if offloader is None:
            raise RuntimeError("RivusCache is closed")
        scoped_keys = [self.format_key(pool_name, k) for k in keys]
        return offloader.submit(pool_name, scoped_keys, src_page_ids, ready_event)

    def close(self) -> None:
        """Drain queued offloads, release active leases, and close owned transport/store client."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            offloader = self._offloader
            self._offloader = None
            offload_packer = self._offload_packer
            self._offload_packer = None
            registered_regions = list(self._registered_source_regions)
            self._registered_source_regions.clear()
            published_peer = self._published_peer
            self._published_peer = False

        with self._lookup_lock:
            lookup_executor = self._lookup_executor
            self._lookup_executor = None
            pending_lookups = list(self._pending_lookups.values())
            self._pending_lookups.clear()
            self._handle_endpoints.clear()
            active_handles = list(self._active_handles)
            self._active_handles.clear()
            active_leases = [
                lease for lease_list in self._handle_leases.values() for lease in lease_list
            ]
            self._handle_leases.clear()

        for pending in pending_lookups:
            _discard_pending_lookup(pending)

        first_error: Exception | None = None
        steps = []
        if lookup_executor is not None:
            steps.append(lambda: lookup_executor.shutdown(wait=True, cancel_futures=True))
        if offloader is not None:
            steps.append(offloader.close)
        if offload_packer is not None:
            steps.append(offload_packer.close)
        needs_borrowed_drain = bool(
            active_leases or registered_regions or self._owns_store_client
        )
        if not self._owns_transport and self._transport is not None and needs_borrowed_drain:
            for handle in active_handles:
                steps.append(
                    lambda h=handle, tx=self._transport: _drain_handle_best_effort(tx, h)
                )
        if published_peer and not self._owns_store_client and self._store_client is not None:
            unpub_fn = getattr(self._store_client, "unpublish_peer", None)
            if callable(unpub_fn):
                steps.append(unpub_fn)
        if not self._owns_transport and self._transport is not None and registered_regions:
            unreg_fn = getattr(self._transport.runtime, "unregister_source_region", None)
            if callable(unreg_fn):
                for base in registered_regions:
                    steps.append(lambda b=base, fn=unreg_fn: fn(b))
        if self._owns_transport and self._transport is not None:
            steps.append(self._transport.close)
        for lease in active_leases:
            steps.append(lambda ls=lease: _release_lease_best_effort(ls))
        if self._owns_store_client and self._store_client is not None:
            steps.append(self._store_client.close)
        for step in steps:
            try:
                step()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self) -> RivusCache:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RivusCache is closed")

    @staticmethod
    def _advertised_rpc_addr(
        bound_addr: str,
        local_hostname: str,
        *,
        rewrite_loopback: bool = False,
    ) -> str:
        """Replace wildcard (or wildcard-bound loopback) host with routable host + bound port."""
        bound_host, port_str = split_host_port(bound_addr)
        is_wildcard = bound_host in ("", "0.0.0.0", "::")
        if not port_str or (
            not is_wildcard and not (rewrite_loopback and bound_host in ("127.0.0.1", "localhost"))
        ):
            return bound_addr
        host = split_host_port(local_hostname)[0]
        return format_host_port(host, port_str) if host else bound_addr

    def _register_source_regions(
        self,
        explicit_regions: Sequence[tuple[int, int]],
        *,
        discover_from_store: bool,
    ) -> None:
        assert self._store_client is not None and self._transport is not None
        candidates = list(explicit_regions)
        if discover_from_store:
            list_fn = getattr(self._store_client, "list_local_memory_regions", None)
            if callable(list_fn):
                candidates.extend(list_fn())
        if not candidates:
            if (
                discover_from_store
                and self._store_config is not None
                and getattr(self._store_config, "global_segment_size", 0) > 0
            ):
                logger.warning(
                    "RivusCache: decoupled backend discovered no local Mooncake Store CPU "
                    "segments; build with RIVUS_WITH_MOONCAKE_TRANSFER=ON or pass "
                    "source_regions=[(base, size)] so local GatherPush reads do not fail "
                    "with OUT_OF_BOUNDS"
                )
            return
        reg_fn = getattr(self._transport.runtime, "register_source_region", None)
        if not callable(reg_fn):
            return
        # Coalesce by base_addr (keeping max size) because C++ TransportRuntime requires
        # unique base addresses across explicit source regions.
        by_base: dict[int, int] = {}
        for base, size in candidates:
            base_i, size_i = int(base), int(size)
            if base_i > 0 and size_i > 0 and size_i > by_base.get(base_i, 0):
                by_base[base_i] = size_i
        for base_i, size_i in by_base.items():
            # GatherPush reads local Store CPU segments via CPU memcpy into its own
            # registered GatherBufferPool, so no extra transport MR registration is needed.
            reg_fn(base_i, size_i, False)
            self._registered_source_regions.append(base_i)

    def _put_pages(
        self,
        pool_name: str,
        keys: list[str],
        buffer_ptrs: list[int],
        sizes: list[int],
    ) -> list[int]:
        assert self._store_client is not None
        meta = self._pool_meta[pool_name]
        return self._store_client.batch_put_from(
            keys, buffer_ptrs, sizes, prefer_local=meta.prefer_local
        )

    def _get_layer_layouts(self) -> list[Any]:
        if self._cached_layer_layouts is not None:
            return self._cached_layer_layouts
        from rivus import _C

        layer_layouts = []
        for layer in range(self._num_layers):
            ll = _C.KVLayerLayout()
            cs_list = []
            for pool in self._pools:
                meta = self._pool_meta[pool.name]
                for src_offset, slice_bytes in meta.layer_slices[layer]:
                    cs = _C.ComponentSlice()
                    cs.component = meta.pool_index
                    cs.source_offset_bytes = src_offset
                    cs.slice_bytes = slice_bytes
                    cs.row_bytes = slice_bytes
                    cs.source_stride_bytes = slice_bytes
                    cs_list.append(cs)
            ll.slices = cs_list
            layer_layouts.append(ll)
        self._cached_layer_layouts = layer_layouts
        return layer_layouts

    def _acquire_replicas(
        self, scoped_keys: list[str]
    ) -> tuple[dict[str, ReplicaLocation], ReplicaLease | None]:
        assert self._store_client is not None
        acquire_fn = getattr(self._store_client, "acquire_replicas", None)
        if callable(acquire_fn):
            replicas, lease = acquire_fn(scoped_keys)
            return replicas, lease
        return self._store_client.lookup_replicas(scoped_keys), None

    def _resolve_pending_replicas(
        self,
        popped_active: list[
            tuple[LoadRequest, dict[str, torch.Tensor], dict[str, list[str]] | None, _PendingLookup]
        ],
    ) -> tuple[
        list[tuple[LoadRequest, dict[str, torch.Tensor], dict[str, list[ReplicaLocation]]]],
        list[ReplicaLease],
    ]:
        stashed: list[
            tuple[LoadRequest, dict[str, torch.Tensor], dict[str, list[ReplicaLocation]]]
        ] = []
        acquired_leases: list[ReplicaLease] = []
        resolved_count = 0
        try:
            for req, norm_indices, scoped_req_keys, pending in popped_active:
                replicas, lease = pending.replicas_future.result()
                resolved_count += 1
                if lease is not None:
                    acquired_leases.append(lease)
                locs_by_pool: dict[str, list[ReplicaLocation]] = {}
                for pool in self._pools:
                    expected_bytes = self._pool_meta[pool.name].page_object_bytes
                    pool_keys = (
                        scoped_req_keys[pool.name]
                        if scoped_req_keys is not None
                        else pending.hit_keys_by_pool[pool.name][: req.hit_pages]
                    )
                    pool_locs: list[ReplicaLocation] = []
                    for page_idx, skey in enumerate(pool_keys):
                        loc = replicas.get(skey)
                        if loc is None or loc.size_bytes != expected_bytes:
                            actual = None if loc is None else loc.size_bytes
                            raise RuntimeError(
                                f"replica unavailable or size mismatch for request "
                                f"{req.request_id!r} pool {pool.name!r} page {page_idx} "
                                f"(expected_bytes={expected_bytes}, actual={actual})"
                            )
                        pool_locs.append(loc)
                    locs_by_pool[pool.name] = pool_locs
                stashed.append((req, norm_indices, locs_by_pool))
        except BaseException:
            for lease in acquired_leases:
                _release_lease_best_effort(lease)
            for _, _, _, pending in popped_active[resolved_count:]:
                _discard_pending_lookup(pending)
            raise
        return stashed, acquired_leases

    def _build_load_sources(
        self,
        stashed: list[
            tuple[LoadRequest, dict[str, torch.Tensor], dict[str, list[ReplicaLocation]]]
        ],
    ) -> tuple[list[LoadSource], list[tuple[str, str, str]]]:
        from rivus import _C

        assert self._store_client is not None and self._transport is not None
        num_pools = len(self._pools)
        per_endpoint: dict[str, tuple[list[list[int]], dict[int, list[int]]]] = {}
        page_cursors = [0] * num_pools
        for _, _, locs in stashed:
            for comp_idx, pool in enumerate(self._pools):
                pool_locs = locs[pool.name]
                base_pos = page_cursors[comp_idx]
                for local_page, loc in enumerate(pool_locs):
                    ep = loc.transport_endpoint
                    entry = per_endpoint.get(ep)
                    if entry is None:
                        entry = ([[] for _ in range(num_pools)], {i: [] for i in range(num_pools)})
                        per_endpoint[ep] = entry
                    entry[0][comp_idx].append(loc.buffer_address)
                    entry[1][comp_idx].append(base_pos + local_page)
                page_cursors[comp_idx] = base_pos + len(pool_locs)

        layer_layouts = self._get_layer_layouts()
        load_sources: list[LoadSource] = []
        remote_peers: list[tuple[str, str, str]] = []
        local_ep = self._store_client.transport_endpoint

        for ep, (addrs_by_pool, pos_by_pool) in per_endpoint.items():
            if ep == local_ep:
                source_rpc_addr = "local"
                local_epoch = self._transport.source_epoch
                expected_epoch = _C.Epoch(int(local_epoch.hi), int(local_epoch.lo))
            else:
                peer = self._store_client.resolve_peer(ep)
                if peer is None:
                    raise RuntimeError(f"failed to resolve Rivus peer RPC endpoint for {ep!r}")
                source_rpc_addr = peer.rpc_addr
                expected_epoch = _C.Epoch(peer.epoch_hi, peer.epoch_lo)
                remote_peers.append((ep, source_rpc_addr, peer.data_endpoint))

            layout = _C.GatherLayout()
            comp_pages = []
            for pool, addrs in zip(self._pools, addrs_by_pool):
                cp = _C.ComponentPages()
                cp.addrs = addrs
                cp.object_bytes = self._pool_meta[pool.name].page_object_bytes
                comp_pages.append(cp)
            layout.components = comp_pages
            layout.layer_layouts = layer_layouts

            sp = _C.SourcePages()
            sp.source_rpc_addr = source_rpc_addr
            sp.expected_epoch = expected_epoch
            sp.layout = layout

            load_sources.append(LoadSource(pages=sp, dst_page_positions=pos_by_pool))

        return load_sources, remote_peers

    def _recover_stale_peers(self, handle: LoadHandle, exc: BaseException) -> None:
        if self._closed:
            return
        code = getattr(exc, "code", None)
        if code is None:
            return
        try:
            from rivus import _C

            if code not in (
                _C.ErrorCode.EPOCH_MISMATCH,
                _C.ErrorCode.RPC_ERROR,
                _C.ErrorCode.OUT_OF_BOUNDS,
            ):
                return
        except ImportError:
            return
        with self._lookup_lock:
            peers = self._handle_endpoints.pop(handle, ())
        if not peers or self._closed:
            return
        assert self._store_client is not None and self._transport is not None
        for ep, rpc_addr, data_ep in peers:
            self._store_client.invalidate_peer(ep)
            self._transport.evict_rpc_client(rpc_addr)
            try:
                self._transport.runtime.reset_peer(data_ep)
            except Exception as reset_exc:
                logger.warning("RivusCache: reset_peer(%s) failed: %s", data_ep, reset_exc)


@dataclass
class _PendingLookup:
    max_boundary: int
    requires_explicit_keys: bool
    hit_keys_by_pool: dict[str, list[str]]
    replicas_future: Future[tuple[dict[str, ReplicaLocation], ReplicaLease | None]]


def _release_lease_best_effort(lease: ReplicaLease | None) -> None:
    if lease is None:
        return
    try:
        lease.release()
    except Exception as exc:
        logger.warning("RivusCache: lease.release() failed: %s", exc)


def _drain_handle_best_effort(transport: Any, handle: LoadHandle) -> None:
    """Cancel and drain an in-flight handle before releasing leases or source regions."""
    cancel_fn = getattr(transport, "cancel_load", None)
    if callable(cancel_fn):
        try:
            cancel_fn(handle)
        except Exception as exc:
            logger.warning("RivusCache: cancel_load during close failed: %s", exc)
    finish_fn = getattr(transport, "finish_load", None)
    if callable(finish_fn):
        try:
            finish_fn(handle)
        except Exception as exc:
            logger.debug("RivusCache: finish_load during close ended with %s", exc)


def _discard_pending_lookup(pending: _PendingLookup) -> None:
    if pending.replicas_future.cancel():
        return

    def _release_on_done(
        fut: Future[tuple[dict[str, ReplicaLocation], ReplicaLease | None]],
    ) -> None:
        if fut.cancelled() or fut.exception() is not None:
            return
        _, lease = fut.result()
        _release_lease_best_effort(lease)

    pending.replicas_future.add_done_callback(_release_on_done)


def _compute_restorable_boundaries(
    pool_names: Sequence[str],
    scoped_by_pool: dict[str, list[str]],
    flags_by_pool: dict[str, list[bool]],
    policies: dict[str, HitPolicy],
    windows: dict[str, int],
) -> tuple[list[int], dict[str, list[str]]]:
    """Compute sorted 1-indexed restorable prefix boundaries and minimal prefetch keys per pool."""
    all_pages_pools = [p for p in pool_names if policies[p] == "all_pages"]
    trailing_pools = [p for p in pool_names if policies[p] == "trailing_pages"]

    if all_pages_pools:
        max_prefix: int | None = None
        max_full_len = max(len(scoped_by_pool[p]) for p in all_pages_pools)
        for p in all_pages_pools:
            pool_hits = 0
            for present in flags_by_pool[p]:
                if not present:
                    break
                pool_hits += 1
            max_prefix = pool_hits if max_prefix is None else min(max_prefix, pool_hits)
        max_prefix = max_prefix or 0
    else:
        max_full_len = max((len(scoped_by_pool[p]) for p in pool_names), default=0)
        max_prefix = max_full_len

    if max_prefix <= 0:
        return [], {p: [] for p in pool_names}

    candidates = list(range(1, max_prefix + 1))
    endpoint_only: set[str] = set()
    for p in trailing_pools:
        flags = flags_by_pool[p]
        win = windows[p]
        if len(flags) < max_full_len:
            # Endpoint-only lookup supplies only the trailing window keys for the full prefix end
            # (e.g. 1 key for Mamba or N trailing keys for SWA).
            endpoint_only.add(p)
            all_hit = bool(flags) and all(flags)
            candidates = [L for L in candidates if L == max_full_len and all_hit]
        else:
            candidates = [
                L for L in candidates if all(flags[max(0, L - win) : L])
            ]
        if not candidates:
            return [], {name: [] for name in pool_names}

    max_hit = candidates[-1]
    hit_keys_by_pool: dict[str, list[str]] = {}
    for p in pool_names:
        scoped = scoped_by_pool[p]
        if policies[p] == "all_pages":
            hit_keys_by_pool[p] = scoped[:max_hit]
        elif p in endpoint_only:
            hit_keys_by_pool[p] = list(scoped)
        else:
            win = windows[p]
            needed_indices: set[int] = set()
            for L in candidates:
                needed_indices.update(range(max(0, L - win), L))
            hit_keys_by_pool[p] = [scoped[i] for i in sorted(needed_indices)]
    return candidates, hit_keys_by_pool


@dataclass(frozen=True)
class _PoolLayoutMeta:
    pool_index: int
    shard_id: int
    layout: PackedPageLayout
    prefer_local: bool

    @property
    def page_object_bytes(self) -> int:
        return self.layout.page_object_bytes

    @property
    def layer_slices(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        return self.layout.layer_slices


def _compute_layout_namespace(
    pools: list[KVPoolSpec],
    tp_size: int,
    user_namespace: str,
) -> str:
    """Encode pool geometry, dtype, and sharding into a short deterministic namespace prefix."""
    desc = []
    for pool in pools:
        is_sharded, num_shards = pool.resolve_sharding(tp_size)
        buf_descs = [
            {
                "dtype": str(buf.layer_tensors[0].dtype),
                "rows": buf.rows_per_page,
                "full_bytes": buf.full_page_bytes,
                "shard_bytes": compute_shard_bytes(buf.full_page_bytes, num_shards),
                "num_physical_layers": buf.num_physical_layers,
                "mapping": sorted(buf.layer_mapping.items()),
            }
            for buf in pool.buffers
        ]
        desc.append(
            {
                "name": pool.name,
                "page_tokens": pool.page_tokens,
                "num_layers": pool.num_layers,
                "rank_replicated": pool.rank_replicated,
                "sharded": is_sharded,
                "num_shards": num_shards,
                # Shared-KV pools in direct mode stay shareable across group sizes; distinct-per-rank
                # or sharded-transfer pools bind to tp_size so mismatched ranks never collide.
                "tp_size": 1 if (pool.rank_replicated and not is_sharded) else tp_size,
                "buffers": buf_descs,
            }
        )
    digest = hashlib.sha256(
        json.dumps(desc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    return f"{user_namespace}:{digest}" if user_namespace else f"rivus:{digest}"


def _resolve_pool_prefer_local(
    pool: KVPoolSpec, tp_size: int, setting: bool | Literal["auto"]
) -> bool:
    if isinstance(setting, bool):
        return setting
    is_sharded, _ = pool.resolve_sharding(tp_size)
    # Shared-KV pools in direct mode with tp_size > 1 only offload from rank 0; spreading pages
    # across segments avoids concentrating all reads onto rank 0's single NIC.
    return not (pool.rank_replicated and not is_sharded and tp_size > 1)


def _build_pool_layout_meta(
    pool_index: int,
    pool: KVPoolSpec,
    tp_size: int,
    tp_rank: int,
    prefer_local: bool | Literal["auto"] = "auto",
) -> _PoolLayoutMeta:
    """Build pool metadata combining rank shard ID with ``PagePacker``'s packed layout."""
    is_sharded, _ = pool.resolve_sharding(tp_size)
    # Shared-KV pools in direct mode share shard_id 0; sharded transfers and distinct-per-rank
    # pools isolate keys per rank.
    shard_id = tp_rank if (is_sharded or not pool.rank_replicated) else 0
    return _PoolLayoutMeta(
        pool_index=pool_index,
        shard_id=shard_id,
        layout=compute_packed_page_layout(pool, tp_size),
        prefer_local=_resolve_pool_prefer_local(pool, tp_size, prefer_local),
    )
