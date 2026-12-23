"""Zero-patch adapter for unmodified official Mooncake Store (control plane & host segments)."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_PEER_KEY_PREFIX = "rivus:peer:"
_BYTE_UNITS = (
    ("tib", 1 << 40),
    ("gib", 1 << 30),
    ("mib", 1 << 20),
    ("kib", 1 << 10),
    ("tb", 1 << 40),
    ("gb", 1 << 30),
    ("mb", 1 << 20),
    ("kb", 1 << 10),
    ("t", 1 << 40),
    ("g", 1 << 30),
    ("m", 1 << 20),
    ("k", 1 << 10),
    ("b", 1),
)
_REPLICATE_CONFIG_CLS: type[Any] | None = None


@dataclass(frozen=True)
class MooncakeStoreConfig:
    """Connection and segment settings for official ``MooncakeDistributedStore``."""

    master_server_address: str = ""
    metadata_server: str = "P2PHANDSHAKE"
    local_hostname: str = ""
    protocol: str = "rdma"
    device_name: str = ""
    global_segment_size: int = 16 * 1024 * 1024 * 1024
    local_buffer_size: int = 16 * 1024 * 1024
    tenant_id: str = "default"
    enable_embedded_master: bool = False
    rpc_port_offset: int | None = None
    prefer_local: bool | Literal["auto"] = "auto"

    def __post_init__(self) -> None:
        if not self.enable_embedded_master and not self.master_server_address:
            raise ValueError(
                "master_server_address is required unless enable_embedded_master=True"
            )
        if not self.local_hostname:
            master_host = split_host_port(self.master_server_address)[0]
            if self.enable_embedded_master or master_host in ("127.0.0.1", "localhost", "::1"):
                object.__setattr__(self, "local_hostname", "127.0.0.1")
            else:
                raise ValueError(
                    "local_hostname is required when connecting to a remote master_server_address"
                )
        if not self.metadata_server:
            raise ValueError("metadata_server must not be empty")
        if self.global_segment_size < 0 or self.local_buffer_size < 0:
            raise ValueError("segment and buffer sizes must be non-negative")
        if not isinstance(self.prefer_local, bool) and self.prefer_local != "auto":
            raise ValueError(
                f"prefer_local must be a bool or 'auto', got {self.prefer_local!r}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MooncakeStoreConfig:
        """Build ``MooncakeStoreConfig`` from a JSON/config dictionary."""
        converters: dict[str, Any] = {
            "master_server_address": str,
            "metadata_server": str,
            "local_hostname": str,
            "protocol": str,
            "device_name": str,
            "global_segment_size": parse_byte_size,
            "local_buffer_size": parse_byte_size,
            "tenant_id": str,
            "enable_embedded_master": _parse_bool,
            "rpc_port_offset": lambda v: int(v) if v is not None else None,
            "prefer_local": _parse_prefer_local,
        }
        kwargs = {k: fn(data[k]) for k, fn in converters.items() if k in data}
        return cls(**kwargs)


@dataclass(frozen=True)
class PeerEndpoint:
    """Resolved Rivus RPC endpoint, process epoch, and data-plane endpoint for one Mooncake peer."""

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
    """One complete in-memory Mooncake replica (transport endpoint + host virtual address)."""

    transport_endpoint: str
    buffer_address: int
    size_bytes: int


class MooncakeStoreClient:
    """Zero-patch client over official ``MooncakeDistributedStore`` and its backing engine.

    Manages Mooncake Store metadata, resolves ``transport_endpoint -> (rpc_addr, epoch,
    data_endpoint)`` via small Store metadata keys, steers ``batch_put_from`` via
    ``preferred_segments``, and exposes host buffer registration and local segment discovery
    when paired with a decoupled data-plane ``TransferBackend`` (such as Ascend URMA).
    """

    def __init__(
        self,
        config: MooncakeStoreConfig,
        *,
        transfer_engine: Any = None,
        store: Any = None,
        device_index: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        self._config = config
        self._peer_lock = threading.Lock()
        self._peer_cache: dict[str, PeerEndpoint] = {}
        self._published_peer_key: str | None = None
        self._close_lock = threading.Lock()
        self._closed = False

        self._owns_store = store is None
        self._numa_node = -1
        self._transfer_engine: Any = transfer_engine
        self._store: Any = None
        try:
            if store is not None:
                self._store = store
            else:
                self._numa_node = setup_gpu_numa_hint(device_index, device=device)
                if transfer_engine is None:
                    from mooncake.engine import TransferEngine

                    te = TransferEngine()
                    rc = te.initialize(
                        config.local_hostname,
                        config.metadata_server,
                        config.protocol,
                        config.device_name,
                    )
                    if rc != 0:
                        raise RuntimeError(f"TransferEngine.initialize failed with rc={rc}")
                    self._transfer_engine = te

                from mooncake.store import MooncakeDistributedStore

                st = MooncakeDistributedStore()
                inner_engine = (
                    self._transfer_engine.get_engine()
                    if callable(getattr(self._transfer_engine, "get_engine", None))
                    else self._transfer_engine
                )
                setup_kwargs: dict[str, Any] = {
                    "engine": inner_engine,
                    "tenant_id": config.tenant_id,
                }
                if config.enable_embedded_master:
                    setup_kwargs["enable_embedded_master"] = True
                rc = st.setup(
                    config.local_hostname,
                    config.metadata_server,
                    config.global_segment_size,
                    config.local_buffer_size,
                    config.protocol,
                    config.device_name,
                    config.master_server_address,
                    **setup_kwargs,
                )
                if rc != 0:
                    raise RuntimeError(f"MooncakeDistributedStore.setup failed with rc={rc}")
                self._store = st

            # Note: segment_name (store.get_hostname) identifies this client's segment for
            # preferred_segments, whereas transport_endpoint (host:te_rpc_port) is what
            # ReplicaDescriptor.buffer_descriptor.transport_endpoint reports.
            self._segment_name: str = str(self._store.get_hostname())
            self._transport_endpoint = self._resolve_local_transport_endpoint()
        except Exception:
            self.close()
            raise

    @property
    def config(self) -> MooncakeStoreConfig:
        return self._config

    @property
    def transfer_engine(self) -> Any:
        return self._transfer_engine

    @property
    def store(self) -> Any:
        return self._store

    @property
    def segment_name(self) -> str:
        return self._segment_name

    @property
    def transport_endpoint(self) -> str:
        return self._transport_endpoint

    @property
    def numa_node(self) -> int:
        return self._numa_node

    def publish_peer(
        self,
        rpc_addr: str,
        epoch_hi: int,
        epoch_lo: int,
        *,
        data_endpoint: str = "",
    ) -> None:
        """Publish this rank's Rivus RPC address, epoch, and data-plane endpoint."""
        self._ensure_open()
        resolved_data_ep = data_endpoint or self._transport_endpoint
        key = _peer_key(self._transport_endpoint)
        payload = json.dumps(
            {
                "rpc_addr": rpc_addr,
                "epoch": [int(epoch_hi), int(epoch_lo)],
                "data_endpoint": resolved_data_ep,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        # Remove any stale record from a previous process on the same endpoint before put.
        self._remove_key_best_effort(key)
        # Pin peer metadata to this rank's own segment so remote node crashes or LRU
        # eviction never wipe a live rank's discovery record.
        has_local_segment = self._config.global_segment_size > 0 and bool(self._segment_name)
        rc = self._put_with_config(key, payload, prefer_local=has_local_segment, hard_pin=True)
        if rc != 0 and has_local_segment:
            rc = self._put_with_config(key, payload, prefer_local=False, hard_pin=True)
        if rc != 0:
            raise RuntimeError(f"Mooncake store.put({key!r}) failed with rc={rc}")
        peer = PeerEndpoint(
            transport_endpoint=self._transport_endpoint,
            rpc_addr=rpc_addr,
            epoch_hi=int(epoch_hi),
            epoch_lo=int(epoch_lo),
            data_endpoint=resolved_data_ep,
        )
        with self._peer_lock:
            self._peer_cache[self._transport_endpoint] = peer
            self._published_peer_key = key

    def resolve_peer(
        self, transport_endpoint: str, *, refresh: bool = False
    ) -> PeerEndpoint | None:
        """Look up ``(rpc_addr, epoch, data_endpoint)`` for ``transport_endpoint``."""
        self._ensure_open()
        if not refresh:
            with self._peer_lock:
                cached = self._peer_cache.get(transport_endpoint)
            if cached is not None:
                return cached

        raw = self._store.get(_peer_key(transport_endpoint))
        if raw:
            try:
                data = json.loads(bytes(raw).decode("utf-8"))
                epoch = data.get("epoch", [0, 0])
                peer = PeerEndpoint(
                    transport_endpoint=transport_endpoint,
                    rpc_addr=str(data["rpc_addr"]),
                    epoch_hi=int(epoch[0]),
                    epoch_lo=int(epoch[1]),
                    data_endpoint=str(data.get("data_endpoint") or transport_endpoint),
                )
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
            ) as exc:
                logger.warning(
                    "Rivus: ignoring malformed peer metadata for %r: %s", transport_endpoint, exc
                )
            else:
                with self._peer_lock:
                    self._peer_cache[transport_endpoint] = peer
                return peer

        if refresh:
            self.invalidate_peer(transport_endpoint)

        if self._config.rpc_port_offset is not None:
            host_part, port_str = split_host_port(transport_endpoint)
            if host_part and port_str.isdigit():
                rpc_port = int(port_str) + self._config.rpc_port_offset
                # Do not cache synthetic Epoch(0, 0) fallback so real peer metadata is picked up.
                return PeerEndpoint(
                    transport_endpoint=transport_endpoint,
                    rpc_addr=format_host_port(host_part, rpc_port),
                    epoch_hi=0,
                    epoch_lo=0,
                )

        return None

    def invalidate_peer(self, transport_endpoint: str) -> None:
        """Evict ``transport_endpoint`` from the local peer cache."""
        with self._peer_lock:
            self._peer_cache.pop(transport_endpoint, None)

    def batch_exists(self, keys: Sequence[str]) -> list[bool]:
        """Check whether each key exists in Mooncake Store without fetching descriptors."""
        self._ensure_open()
        if not keys:
            return []
        unique_keys = list(dict.fromkeys(keys))
        batch_is_exist = getattr(self._store, "batch_is_exist", None)
        if callable(batch_is_exist):
            raw = batch_is_exist(unique_keys)
            if len(raw) != len(unique_keys):
                raise RuntimeError(
                    f"Mooncake batch_is_exist returned {len(raw)} entries for "
                    f"{len(unique_keys)} keys"
                )
            err_count = 0
            first_err = 0
            exists_map: dict[str, bool] = {}
            for key, raw_val in zip(unique_keys, raw):
                code = int(raw_val)
                if code < 0:
                    if err_count == 0:
                        first_err = code
                    err_count += 1
                exists_map[key] = code == 1
            if err_count > 0:
                logger.warning(
                    "Rivus: Mooncake batch_is_exist returned negative status for %d/%d keys "
                    "(first_rc=%d); treating affected keys as misses",
                    err_count,
                    len(unique_keys),
                    first_err,
                )
            return [exists_map[k] for k in keys]
        hits = self.lookup_replicas(unique_keys)
        return [k in hits for k in keys]

    def lookup_replicas(self, keys: Sequence[str]) -> dict[str, ReplicaLocation]:
        """Resolve keys to complete in-memory replicas, preferring this rank's endpoint."""
        self._ensure_open()
        if not keys:
            return {}
        unique_keys = list(dict.fromkeys(keys))
        raw_descs = self._store.batch_get_replica_desc(unique_keys)
        hits: dict[str, ReplicaLocation] = {}
        local_ep = self._transport_endpoint
        for key, desc_list in raw_descs.items():
            chosen: ReplicaLocation | None = None
            for desc in desc_list:
                if not desc.is_memory_replica():
                    continue
                status = desc.status
                # Support both enum ReplicaStatus.COMPLETE and mock string/name checks.
                status_name = getattr(status, "name", str(status))
                if status_name != "COMPLETE":
                    continue
                buf = desc.get_memory_descriptor().buffer_descriptor
                ep = str(buf.transport_endpoint)
                addr = int(buf.buffer_address)
                size = int(buf.size)
                if not ep or addr == 0 or size <= 0:
                    continue
                loc = ReplicaLocation(
                    transport_endpoint=ep,
                    buffer_address=addr,
                    size_bytes=size,
                )
                if loc.transport_endpoint == local_ep:
                    chosen = loc
                    break
                if chosen is None:
                    chosen = loc
            if chosen is not None:
                hits[key] = chosen
        return hits

    def batch_put_from(
        self,
        keys: Sequence[str],
        buffer_ptrs: Sequence[int],
        sizes: Sequence[int],
        *,
        prefer_local: bool | None = None,
    ) -> list[int]:
        """Write objects directly from registered GPU/CPU buffers using preferred_segments."""
        self._ensure_open()
        if not (len(keys) == len(buffer_ptrs) == len(sizes)):
            raise ValueError(
                f"batch_put_from length mismatch: keys={len(keys)}, "
                f"buffer_ptrs={len(buffer_ptrs)}, sizes={len(sizes)}"
            )
        if not keys:
            return []
        use_local = (
            (self._config.prefer_local is not False)
            if prefer_local is None
            else prefer_local
        )
        cfg = self._make_replicate_config(prefer_local=use_local)
        return list(self._store.batch_put_from(list(keys), list(buffer_ptrs), list(sizes), cfg))

    def list_local_memory_regions(self) -> list[tuple[int, int]]:
        """Discover local host memory segments backing this Mooncake Store client.

        Used by ``RivusCache`` when paired with a decoupled data-plane ``TransferBackend``
        (e.g. ``AscendUrmaBackend``) so ``TransportRuntime`` allow-lists local Store CPU
        segments for GatherPush source bounds validation.
        """
        self._ensure_open()
        raw_regions: list[tuple[int, int]] = []
        for owner in (self._store, self._transfer_engine):
            list_fn = getattr(owner, "list_local_memory_regions", None)
            if callable(list_fn):
                raw_regions.extend((int(base), int(size)) for base, size in list_fn())
        if not raw_regions and self._transfer_engine is not None:
            get_ptr = getattr(self._transfer_engine, "get_engine_ptr", None)
            if callable(get_ptr):
                try:
                    from rivus import _C

                    if hasattr(_C, "create_mooncake_transfer_backend_from_ptr"):
                        ptr = int(get_ptr())
                        if ptr != 0:
                            te_backend = _C.create_mooncake_transfer_backend_from_ptr(ptr)
                            raw_regions.extend(
                                (int(base), int(size))
                                for base, size in te_backend.list_local_memory_regions()
                            )
                except Exception as exc:
                    logger.warning("Rivus: failed to inspect Mooncake local segments: %s", exc)

        by_base: dict[int, int] = {}
        for base, size in raw_regions:
            if base > 0 and size > 0:
                prev = by_base.get(base, 0)
                if size > prev:
                    by_base[base] = size
        return list(by_base.items())

    def unpublish_peer(self) -> None:
        """Remove this client's published peer metadata (best-effort, safe after close)."""
        with self._close_lock:
            if self._closed:
                return
            with self._peer_lock:
                pub_key = self._published_peer_key
                self._published_peer_key = None
                self._peer_cache.pop(self._transport_endpoint, None)
            if pub_key is not None and self._store is not None:
                self._remove_key_best_effort(pub_key)

    def register_host_buffer(self, addr: int, size_bytes: int) -> None:
        """Register a host buffer with this client's Mooncake engine/store for ``batch_put_from``."""
        self._ensure_open()
        if addr <= 0 or size_bytes <= 0:
            raise ValueError(f"addr ({addr}) and size_bytes ({size_bytes}) must be positive")
        reg_te = getattr(self._transfer_engine, "register_memory", None)
        if callable(reg_te):
            rc = int(reg_te(addr, size_bytes))
            if rc != 0:
                raise RuntimeError(
                    f"Mooncake TransferEngine.register_memory(0x{addr:x}, {size_bytes}) "
                    f"failed with rc={rc}"
                )
            return
        reg_store = getattr(self._store, "register_buffer", None)
        if callable(reg_store):
            rc = int(reg_store(addr, size_bytes))
            if rc != 0:
                raise RuntimeError(
                    f"Mooncake store.register_buffer(0x{addr:x}, {size_bytes}) failed with rc={rc}"
                )

    def unregister_host_buffer(self, addr: int) -> None:
        """Unregister a host buffer previously registered via ``register_host_buffer``."""
        with self._close_lock:
            if self._closed:
                return
            unreg_te = getattr(self._transfer_engine, "unregister_memory", None)
            if callable(unreg_te):
                rc = int(unreg_te(addr))
                if rc != 0:
                    raise RuntimeError(
                        f"Mooncake TransferEngine.unregister_memory(0x{addr:x}) failed with rc={rc}"
                    )
                return
            unreg_store = getattr(self._store, "unregister_buffer", None)
            if callable(unreg_store):
                rc = int(unreg_store(addr))
                if rc != 0:
                    raise RuntimeError(
                        f"Mooncake store.unregister_buffer(0x{addr:x}) failed with rc={rc}"
                    )

    def close(self) -> None:
        """Remove published peer metadata (best-effort) and close owned Mooncake store."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            with self._peer_lock:
                pub_key = self._published_peer_key
                self._published_peer_key = None
                self._peer_cache.clear()
            if pub_key is not None and self._store is not None:
                self._remove_key_best_effort(pub_key)
            if self._owns_store and self._store is not None:
                self._store.close()

    def __enter__(self) -> MooncakeStoreClient:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _resolve_local_transport_endpoint(self) -> str:
        fallback_host = (
            split_host_port(self._segment_name)[0]
            or split_host_port(self._config.local_hostname)[0]
        )
        endpoint = infer_engine_endpoint(self._transfer_engine, fallback_host=fallback_host)
        return endpoint if endpoint is not None else self._segment_name

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MooncakeStoreClient is closed")

    def _remove_key_best_effort(self, key: str) -> None:
        remove_fn = getattr(self._store, "remove", None)
        if callable(remove_fn):
            try:
                remove_fn(key, True)
            except Exception:
                pass

    def _put_with_config(
        self, key: str, payload: bytes, *, prefer_local: bool, hard_pin: bool = False
    ) -> int:
        cfg = self._make_replicate_config(prefer_local=prefer_local, hard_pin=hard_pin)
        try:
            return int(self._store.put(key, payload, cfg))
        except TypeError:
            return int(self._store.put(key, payload))

    def _make_replicate_config(self, *, prefer_local: bool, hard_pin: bool = False) -> Any:
        cfg = _get_replicate_config_cls()()
        cfg.replica_num = 1
        # Official RealClient::batch_put_from rejects prefer_alloc_in_same_node=True.
        cfg.prefer_alloc_in_same_node = False
        cfg.preferred_segments = [self._segment_name] if prefer_local and self._segment_name else []
        if hard_pin and hasattr(cfg, "with_hard_pin"):
            cfg.with_hard_pin = True
        return cfg


def parse_byte_size(value: int | str) -> int:
    """Parse integer bytes or suffixed strings like ``'16gb'`` / ``'512mb'``."""
    if isinstance(value, bool):
        raise ValueError(f"byte size must be an int or string, got {value!r}")
    if isinstance(value, int):
        parsed = value
    else:
        s = value.strip().lower()
        scale = 1
        for suffix, unit_scale in _BYTE_UNITS:
            if s.endswith(suffix):
                s = s[: -len(suffix)].strip()
                scale = unit_scale
                break
        parsed = int(s) * scale
    if parsed < 0:
        raise ValueError(f"byte size must be non-negative, got {value!r}")
    return parsed


def infer_engine_endpoint(transfer_engine: Any, *, fallback_host: str = "") -> str | None:
    """Extract ``host:rpc_port`` from a Mooncake ``TransferEngine`` (or return ``None``)."""
    if transfer_engine is None:
        return None
    get_port = getattr(transfer_engine, "get_rpc_port", None)
    if not callable(get_port):
        return None
    raw_port = get_port()
    if raw_port is None:
        return None
    port = int(raw_port)
    if port <= 0:
        return None
    get_host = getattr(transfer_engine, "get_hostname", None)
    raw_host = get_host() if callable(get_host) else None
    host = split_host_port(str(raw_host))[0] if raw_host else ""
    if not host:
        host = split_host_port(fallback_host)[0] if fallback_host else ""
    if not host:
        return None
    return format_host_port(host, port)


def split_host_port(endpoint: str) -> tuple[str, str]:
    """Split ``host:port`` or ``[ipv6]:port`` into ``(host, port)``; bare hosts return ``""``."""
    ep = endpoint.strip()
    if ep.startswith("["):
        end = ep.find("]")
        if end != -1:
            rest = ep[end + 1 :]
            return ep[1:end], (rest[1:] if rest.startswith(":") else "")
    if ep.count(":") == 1:
        host, port = ep.split(":", 1)
        return host, port
    return ep, ""


def format_host_port(host: str, port: int | str) -> str:
    """Format ``host`` and ``port`` as ``host:port`` (bracketing bare IPv6 hosts)."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def setup_gpu_numa_hint(
    device_index: int | None = None, *, device: torch.device | None = None
) -> int:
    """Bind NUMA preference to the active accelerator's NUMA node (best-effort)."""
    existing = os.environ.get("MOONCAKE_PREFERRED_NUMA", "")
    if existing.startswith("cpu:"):
        try:
            node = int(existing.split(":", 1)[1])
            if node >= 0:
                _try_bind_mooncake_numa(node)
                return node
        except ValueError:
            pass

    try:
        from rivus.device import probe_device_numa_node

        node = probe_device_numa_node(device=device, device_index=device_index)
        if node >= 0:
            os.environ["MOONCAKE_PREFERRED_NUMA"] = f"cpu:{node}"
            _try_bind_mooncake_numa(node)
            logger.info(
                "Rivus NUMA hint: device=%s index=%s -> cpu:%d", device, device_index, node
            )
            return node
    except (OSError, RuntimeError, ValueError) as exc:
        logger.debug("Rivus NUMA hint unavailable: %s", exc)
    return -1


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"invalid boolean value {value!r}")
    return bool(value)


def _parse_prefer_local(value: Any) -> bool | Literal["auto"]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    return _parse_bool(value)


def _peer_key(transport_endpoint: str) -> str:
    return f"{_PEER_KEY_PREFIX}{transport_endpoint}"


def _try_bind_mooncake_numa(node: int) -> None:
    try:
        from mooncake.store import bind_to_numa_node

        bind_to_numa_node(node)
    except Exception:
        pass


def _get_replicate_config_cls() -> type[Any]:
    global _REPLICATE_CONFIG_CLS
    if _REPLICATE_CONFIG_CLS is None:
        try:
            from mooncake.store import ReplicateConfig

            _REPLICATE_CONFIG_CLS = ReplicateConfig
        except ImportError:
            _REPLICATE_CONFIG_CLS = _FallbackReplicateConfig
    return _REPLICATE_CONFIG_CLS


@dataclass
class _FallbackReplicateConfig:
    replica_num: int = 1
    prefer_alloc_in_same_node: bool = False
    preferred_segments: list[str] | None = None
    with_hard_pin: bool = False
