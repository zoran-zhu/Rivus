"""Unit and GPU end-to-end tests for MooncakeStoreClient and RivusCache."""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from rivus.cache import (
    LoadRequest,
    RivusCache,
    _build_pool_layout_meta,
    _compute_layout_namespace,
)
from rivus.kv_spec import KVBuffer, KVPoolSpec
from rivus.mooncake_store import (
    MooncakeStoreConfig,
    MooncakeStoreClient,
    PeerEndpoint,
    parse_byte_size,
)
from rivus.prefix_load import RingConfig
from rivus.transport import RivusTransport


@dataclass
class _FakeBufferDesc:
    transport_endpoint: str
    buffer_address: int
    size: int


@dataclass
class _FakeMemoryDesc:
    buffer_descriptor: _FakeBufferDesc


class _FakeReplicaDesc:
    def __init__(
        self,
        endpoint: str,
        addr: int,
        size: int,
        *,
        is_memory: bool = True,
        status: str = "COMPLETE",
    ) -> None:
        self._is_memory = is_memory
        self.status = status
        self._mem = _FakeMemoryDesc(_FakeBufferDesc(endpoint, addr, size))

    def is_memory_replica(self) -> bool:
        return self._is_memory

    def get_memory_descriptor(self) -> _FakeMemoryDesc:
        return self._mem


class _InMemoryMooncakeStore:
    """In-process fake matching official MooncakeDistributedStore Python signatures."""

    def __init__(self, segment_name: str, transport_endpoint: str) -> None:
        self._segment_name = segment_name
        self._transport_endpoint = transport_endpoint
        self._lock = threading.Lock()
        self._kv_bytes: dict[str, bytes] = {}
        self._pinned_objects: dict[str, tuple[torch.Tensor, str]] = {}
        self.last_put_configs: list[Any] = []
        self.last_lookup_keys: list[str] = []
        self.last_exists_keys: list[str] = []
        self.put_gate: threading.Event | None = None
        self.put_override_rcs: list[int] | None = None
        self.closed = False

    def get_hostname(self) -> str:
        return self._segment_name

    def put(self, key: str, value: bytes, config: Any = None) -> int:
        with self._lock:
            self._kv_bytes[key] = bytes(value)
            if config is not None:
                self.last_put_configs.append(config)
        return 0

    def get(self, key: str) -> bytes:
        with self._lock:
            return self._kv_bytes.get(key, b"")

    def remove(self, key: str, force: bool = False) -> int:
        with self._lock:
            self._kv_bytes.pop(key, None)
            self._pinned_objects.pop(key, None)
        return 0

    def inject_host_object(self, key: str, tensor: torch.Tensor, endpoint: str) -> None:
        with self._lock:
            self._pinned_objects[key] = (tensor, endpoint)

    def batch_put_from(
        self,
        keys: list[str],
        buffer_ptrs: list[int],
        sizes: list[int],
        config: Any,
    ) -> list[int]:
        if self.put_gate is not None:
            self.put_gate.wait(timeout=5.0)
        self.last_put_configs.append(config)
        assert not config.prefer_alloc_in_same_node, (
            "official Mooncake batch_put_from rejects prefer_alloc_in_same_node=True"
        )
        if self.put_override_rcs is not None:
            return list(self.put_override_rcs)

        libcudart = ctypes.CDLL("libcudart.so")
        libcudart.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        libcudart.cudaMemcpy.restype = ctypes.c_int

        results = []
        for key, ptr, sz in zip(keys, buffer_ptrs, sizes):
            host_buf = torch.empty(sz, dtype=torch.uint8, pin_memory=True)
            rc = libcudart.cudaMemcpy(
                ctypes.c_void_p(host_buf.data_ptr()),
                ctypes.c_void_p(ptr),
                ctypes.c_size_t(sz),
                ctypes.c_int(2),  # cudaMemcpyDeviceToHost
            )
            if rc != 0:
                results.append(-1)
                continue
            with self._lock:
                self._pinned_objects[key] = (host_buf, self._transport_endpoint)
            results.append(0)
        return results

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        self.last_exists_keys = list(keys)
        with self._lock:
            return [1 if key in self._pinned_objects else 0 for key in keys]

    def batch_get_replica_desc(self, keys: list[str]) -> dict[str, list[_FakeReplicaDesc]]:
        self.last_lookup_keys = list(keys)
        out: dict[str, list[_FakeReplicaDesc]] = {}
        with self._lock:
            for key in keys:
                entry = self._pinned_objects.get(key)
                if entry is not None:
                    buf, ep = entry
                    out[key] = [_FakeReplicaDesc(ep, buf.data_ptr(), buf.numel())]
        return out

    def close(self) -> int:
        self.closed = True
        return 0


class _FakeTransferEngine:
    def __init__(self, rpc_port: int) -> None:
        self._port = rpc_port

    def get_rpc_port(self) -> int:
        return self._port


def test_parse_byte_size_and_mooncake_store_config():
    assert parse_byte_size(1024) == 1024
    assert parse_byte_size("16gb") == 16 * (1 << 30)
    assert parse_byte_size(" 512 MB ") == 512 * (1 << 20)
    assert parse_byte_size("64kb") == 64 * 1024
    assert parse_byte_size("2tb") == 2 * (1 << 40)
    with pytest.raises(ValueError):
        parse_byte_size(-1)
    with pytest.raises(ValueError):
        parse_byte_size("gb")

    cfg = MooncakeStoreConfig.from_dict(
        {
            "master_server_address": "10.0.0.1:50051",
            "local_hostname": "10.0.0.2",
            "global_segment_size": "8gb",
            "local_buffer_size": "32mb",
            "enable_embedded_master": "false",
            "rpc_port_offset": 1000,
        }
    )
    assert cfg.global_segment_size == 8 * (1 << 30)
    assert cfg.local_buffer_size == 32 * (1 << 20)
    assert cfg.rpc_port_offset == 1000
    assert not cfg.enable_embedded_master
    assert cfg.prefer_local == "auto"

    assert (
        MooncakeStoreConfig.from_dict(
            {"master_server_address": "127.0.0.1:50051", "prefer_local": "false"}
        ).prefer_local
        is False
    )
    assert (
        MooncakeStoreConfig.from_dict(
            {"master_server_address": "127.0.0.1:50051", "prefer_local": "AUTO"}
        ).prefer_local
        == "auto"
    )
    assert (
        MooncakeStoreConfig.from_dict(
            {"master_server_address": "127.0.0.1:50051", "prefer_local": True}
        ).prefer_local
        is True
    )
    with pytest.raises(ValueError, match="prefer_local"):
        MooncakeStoreConfig(
            master_server_address="127.0.0.1:50051",
            prefer_local=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="invalid boolean"):
        MooncakeStoreConfig.from_dict(
            {"master_server_address": "127.0.0.1:50051", "prefer_local": "bogus"}
        )

    with pytest.raises(ValueError, match="int or string"):
        parse_byte_size(True)
    with pytest.raises(ValueError, match="master_server_address"):
        MooncakeStoreConfig()
    with pytest.raises(ValueError, match="local_hostname"):
        MooncakeStoreConfig(master_server_address="10.0.0.1:50051")
    local_cfg = MooncakeStoreConfig(master_server_address="127.0.0.1:50051")
    assert local_cfg.local_hostname == "127.0.0.1"
    emb = MooncakeStoreConfig(enable_embedded_master=True)
    assert emb.enable_embedded_master
    assert emb.local_hostname == "127.0.0.1"


def test_mooncake_store_client_peer_discovery_and_replica_selection():
    fake_te = _FakeTransferEngine(rpc_port=16639)
    # Segment name host (10.0.0.1) overrides MooncakeStoreConfig.local_hostname (10.0.0.99).
    fake_store = _InMemoryMooncakeStore(
        segment_name="10.0.0.1:13795",
        transport_endpoint="10.0.0.1:16639",
    )
    cfg = MooncakeStoreConfig(
        master_server_address="10.0.0.1:50051",
        local_hostname="10.0.0.99",
        rpc_port_offset=2000,
    )

    with MooncakeStoreClient(cfg, transfer_engine=fake_te, store=fake_store) as client:
        assert client.segment_name == "10.0.0.1:13795"
        assert client.transport_endpoint == "10.0.0.1:16639"

        client.publish_peer("10.0.0.1:23000", 11, 22)
        assert fake_store.last_put_configs
        pub_cfg = fake_store.last_put_configs[-1]
        assert pub_cfg.preferred_segments == ["10.0.0.1:13795"]
        assert getattr(pub_cfg, "with_hard_pin", False) is True
        peer = client.resolve_peer("10.0.0.1:16639")
        assert peer == PeerEndpoint("10.0.0.1:16639", "10.0.0.1:23000", 11, 22)

        # Update underlying store and verify cache vs refresh=True.
        fake_store.put("rivus:peer:10.0.0.1:16639", b'{"rpc_addr":"10.0.0.1:23001","epoch":[3,4]}')
        assert client.resolve_peer("10.0.0.1:16639").rpc_addr == "10.0.0.1:23000"
        refreshed = client.resolve_peer("10.0.0.1:16639", refresh=True)
        assert refreshed == PeerEndpoint("10.0.0.1:16639", "10.0.0.1:23001", 3, 4)

        # Fallback via rpc_port_offset must not poison _peer_cache with synthetic Epoch(0, 0).
        fallback = client.resolve_peer("10.0.0.2:15000")
        assert fallback == PeerEndpoint("10.0.0.2:15000", "10.0.0.2:17000", 0, 0)
        assert "10.0.0.2:15000" not in client._peer_cache

        # Removing a peer key and calling refresh=True must evict stale cache entries.
        fake_store.remove("rivus:peer:10.0.0.1:16639", True)
        fallback_after_del = client.resolve_peer("10.0.0.1:16639", refresh=True)
        assert fallback_after_del == PeerEndpoint("10.0.0.1:16639", "10.0.0.1:18639", 0, 0)
        assert "10.0.0.1:16639" not in client._peer_cache

        # Deduplication and length validation on batch_exists / lookup / batch_put_from.
        fake_store.inject_host_object("k1", torch.zeros(16, dtype=torch.uint8), "10.0.0.1:16639")
        assert client.batch_exists(["k1", "k2", "k1"]) == [True, False, True]
        assert fake_store.last_exists_keys == ["k1", "k2"]
        orig_exists = fake_store.batch_is_exist
        fake_store.batch_is_exist = lambda keys: [1, -200]  # type: ignore[method-assign]
        assert client.batch_exists(["k1", "k_err"]) == [True, False]
        fake_store.batch_is_exist = lambda keys: [1]  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="batch_is_exist returned 1 entries"):
            client.batch_exists(["k1", "k2"])
        fake_store.batch_is_exist = orig_exists  # type: ignore[method-assign]
        client.lookup_replicas(["k1", "k2", "k1"])
        assert fake_store.last_lookup_keys == ["k1", "k2"]
        with pytest.raises(ValueError, match="length mismatch"):
            client.batch_put_from(["k1", "k2"], [0x1000], [64])

        # Replica selection ignores disk/incomplete replicas and prefers local endpoint.
        fake_store.batch_get_replica_desc = lambda keys: {  # type: ignore[method-assign]
            "k_local": [
                _FakeReplicaDesc("10.0.0.2:16639", 0x1000, 256),
                _FakeReplicaDesc("10.0.0.1:16639", 0x2000, 256),
            ],
            "k_skip": [
                _FakeReplicaDesc("10.0.0.1:16639", 0x3000, 256, is_memory=False),
                _FakeReplicaDesc("10.0.0.1:16639", 0x4000, 256, status="PROCESSING"),
            ],
        }
        hits = client.lookup_replicas(["k_local", "k_skip"])
        assert set(hits.keys()) == {"k_local"}
        assert hits["k_local"].transport_endpoint == "10.0.0.1:16639"
        assert hits["k_local"].buffer_address == 0x2000


def test_layout_namespace_tp_key_isolation_and_advertised_rpc():
    t_fp16 = [torch.empty((8, 16), dtype=torch.float16) for _ in range(2)]
    t_bf16 = [torch.empty((8, 16), dtype=torch.bfloat16) for _ in range(2)]

    gqa_fp16 = KVPoolSpec(
        "kv",
        [KVBuffer(t_fp16, {0: 0, 1: 1}, 4)],
        page_tokens=4,
        num_layers=2,
        rank_replicated=False,
    )
    gqa_bf16 = KVPoolSpec(
        "kv",
        [KVBuffer(t_bf16, {0: 0, 1: 1}, 4)],
        page_tokens=4,
        num_layers=2,
        rank_replicated=False,
    )
    mla_rep = KVPoolSpec(
        "kv",
        [KVBuffer(t_fp16, {0: 0, 1: 1}, 4)],
        page_tokens=4,
        num_layers=2,
        rank_replicated=True,
        sharding_mode="direct",
    )

    # Same byte width but different dtypes must hash to distinct namespaces.
    assert _compute_layout_namespace([gqa_fp16], 2, "ns") != _compute_layout_namespace(
        [gqa_bf16], 2, "ns"
    )
    # GQA pools bind to tp_size and isolate each rank into its own shard_id.
    assert _compute_layout_namespace([gqa_fp16], 2, "ns") != _compute_layout_namespace(
        [gqa_fp16], 4, "ns"
    )
    assert _build_pool_layout_meta(0, gqa_fp16, tp_size=4, tp_rank=0).shard_id == 0
    assert _build_pool_layout_meta(0, gqa_fp16, tp_size=4, tp_rank=2).shard_id == 2
    # Replicated MLA pools share shard_id 0 and namespace across TP sizes.
    assert _compute_layout_namespace([mla_rep], 2, "ns") == _compute_layout_namespace(
        [mla_rep], 8, "ns"
    )
    assert _build_pool_layout_meta(0, mla_rep, tp_size=8, tp_rank=5).shard_id == 0

    # Wildcard (or wildcard-bound loopback) addresses rewrite to routable host + bound port,
    # while an explicit routable IP on an injected transport is preserved untouched.
    assert (
        RivusCache._advertised_rpc_addr("127.0.0.1:41234", "10.0.0.5", rewrite_loopback=True)
        == "10.0.0.5:41234"
    )
    assert RivusCache._advertised_rpc_addr("0.0.0.0:41234", "10.0.0.5:9000") == "10.0.0.5:41234"
    assert (
        RivusCache._advertised_rpc_addr("10.0.0.9:23000", "10.0.0.5", rewrite_loopback=True)
        == "10.0.0.9:23000"
    )
    assert RivusCache._advertised_rpc_addr("127.0.0.1:41234", "10.0.0.5") == "127.0.0.1:41234"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_rivus_cache_offload_lookup_and_load_roundtrip():
    pytest.importorskip("rivus._C")
    from tests.test_transport import _SimulatedGatherRuntime

    device = torch.device("cuda")
    num_layers, page_tokens, total_pages = 6, 4, 16
    k_row_bytes, v_row_bytes, swa_row_bytes = 32, 64, 32

    src_k = [
        torch.randint(
            0, 256, (total_pages * page_tokens, k_row_bytes), dtype=torch.uint8, device=device
        )
        for _ in range(num_layers)
    ]
    src_v = [
        torch.randint(
            0, 256, (total_pages * page_tokens, v_row_bytes), dtype=torch.uint8, device=device
        )
        for _ in range(num_layers)
    ]
    src_swa = [
        torch.randint(
            0, 256, (total_pages * page_tokens, swa_row_bytes), dtype=torch.uint8, device=device
        )
        for _ in range(num_layers // 2)
    ]

    kv_pool = KVPoolSpec(
        name="kv",
        buffers=[
            KVBuffer(src_k, {i: i for i in range(num_layers)}, page_tokens),
            KVBuffer(src_v, {i: i for i in range(num_layers)}, page_tokens),
        ],
        page_tokens=page_tokens,
        num_layers=num_layers,
    )
    swa_pool = KVPoolSpec(
        name="swa",
        buffers=[
            KVBuffer(src_swa, {2 * i: i for i in range(num_layers // 2)}, page_tokens),
        ],
        page_tokens=page_tokens,
        num_layers=num_layers,
    )

    truth_k = [t.clone() for t in src_k]
    truth_v = [t.clone() for t in src_v]
    truth_swa = [t.clone() for t in src_swa]

    fake_te = _FakeTransferEngine(rpc_port=16639)
    fake_mc = _InMemoryMooncakeStore("127.0.0.1:13795", "127.0.0.1:16639")
    cfg = MooncakeStoreConfig(master_server_address="127.0.0.1:50051", local_hostname="127.0.0.1")
    control = MooncakeStoreClient(cfg, transfer_engine=fake_te, store=fake_mc)

    sim_runtime = _SimulatedGatherRuntime(remaining_bytes_per_sec=20_000_000_000)
    transport = RivusTransport(
        [kv_pool, swa_pool],
        nic="mlx5_0",
        runtime=sim_runtime,
        start_rpc_server=False,
        receiver_endpoint=control.transport_endpoint,
        ring_config=RingConfig(ring_bytes=128 * 1024, ring_slots=2, max_sources=4),
        packer_max_pages=3,
    )

    # Deliberately omit packer_max_pages on RivusCache to verify it inherits transport's cap (3).
    with RivusCache(
        [kv_pool, swa_pool],
        cfg,
        nic="mlx5_0",
        namespace="unit",
        store_client=control,
        transport=transport,
    ) as store:
        # 1) Offload 5 pages using CPU src_page_ids (most common engine call pattern) + chunking.
        offload_pages = [11, 2, 14, 5, 0]
        offload_ids_cpu = torch.tensor(offload_pages, dtype=torch.int64, device="cpu")
        page_keys = [f"p{i}" for i in range(5)]

        h_kv = store.offload("kv", page_keys, offload_ids_cpu)
        h_swa = store.offload("swa", page_keys, offload_ids_cpu)
        assert h_kv.wait(timeout_s=10.0)
        assert h_swa.wait(timeout_s=10.0)
        assert h_kv.ok and h_swa.ok
        assert all(c.preferred_segments == ["127.0.0.1:13795"] for c in fake_mc.last_put_configs)

        # Missing pool in multi-pool lookup must raise KeyError.
        with pytest.raises(KeyError, match="missing pool"):
            store.lookup("req-bad", {"kv": ["p0"]})

        # 2) Lookup contiguous prefix and stash an extra request whose TP-min truncates to 0.
        fake_mc.last_lookup_keys.clear()
        assert store.lookup("req-cold", {"kv": ["p_miss"], "swa": ["p_miss"]}) == []
        assert fake_mc.last_lookup_keys == []

        req1_keys = ["p0", "p1", "p2", "p_miss", "p3"]
        assert store.lookup("req-1", {"kv": req1_keys, "swa": req1_keys}) == [1, 2, 3]
        # Background batch_get_replica_desc must only query hit prefix keys (never p_miss/p3).
        store._pending_lookups["req-1"].replicas_future.result(timeout=5.0)
        assert store.format_key("kv", "p_miss") not in fake_mc.last_lookup_keys
        assert store.format_key("kv", "p3") not in fake_mc.last_lookup_keys
        assert store.format_key("kv", "p2") in fake_mc.last_lookup_keys
        assert store.lookup("req-2", {"kv": ["p3", "p4"], "swa": ["p3", "p4"]}) == [1, 2]
        assert store.lookup("req-zero", {"kv": ["p0"], "swa": ["p0"]}) == [1]
        assert store.lookup("req-cancel", {"kv": ["p0"], "swa": ["p0"]}) == [1]
        store.cancel_lookup("req-cancel")

        # Evicted or size-mismatched replica surfaces as RuntimeError at start_load().
        bad_key = store.format_key("kv", "p_bad_size")
        fake_mc.inject_host_object(
            bad_key, torch.zeros(4, dtype=torch.uint8), "127.0.0.1:16639"
        )
        fake_mc.inject_host_object(
            store.format_key("swa", "p_bad_size"),
            torch.zeros(4, dtype=torch.uint8),
            "127.0.0.1:16639",
        )
        assert store.lookup("req-bad-size", {"kv": ["p_bad_size"], "swa": ["p_bad_size"]}) == [1]
        bad_tokens = torch.arange(page_tokens, dtype=torch.int64, device=device)
        with pytest.raises(RuntimeError, match="replica unavailable or size mismatch"):
            store.start_load(
                [LoadRequest("req-bad-size", 1, {"kv": bad_tokens, "swa": bad_tokens})]
            )
        assert "req-bad-size" not in store._pending_lookups

        dst_pages_r1 = [8, 1]
        dst_pages_r2 = [15, 6]
        r1_tokens = torch.tensor(
            [p * page_tokens + t for p in dst_pages_r1 for t in range(page_tokens)],
            dtype=torch.int64,
            device=device,
        )
        r2_tokens = torch.tensor(
            [p * page_tokens + t for p in dst_pages_r2 for t in range(page_tokens)],
            dtype=torch.int64,
            device=device,
        )

        # Validation failures (duplicate request_id / bad indices) must not consume stashed lookups.
        with pytest.raises(ValueError, match="duplicate request_id"):
            store.start_load(
                [
                    LoadRequest("req-1", 2, {"kv": r1_tokens, "swa": r1_tokens}),
                    LoadRequest("req-1", 2, {"kv": r1_tokens, "swa": r1_tokens}),
                ]
            )
        assert "req-1" in store._pending_lookups

        for p in dst_pages_r1 + dst_pages_r2:
            for layer in range(num_layers):
                src_k[layer][p * page_tokens : (p + 1) * page_tokens].zero_()
                src_v[layer][p * page_tokens : (p + 1) * page_tokens].zero_()
            for phys in range(num_layers // 2):
                src_swa[phys][p * page_tokens : (p + 1) * page_tokens].zero_()

        handle = store.start_load(
            [
                LoadRequest(
                    "req-1", hit_pages=2, dst_token_indices={"kv": r1_tokens, "swa": r1_tokens}
                ),
                LoadRequest("req-zero", hit_pages=0, dst_token_indices={}),
                LoadRequest(
                    "req-2", hit_pages=2, dst_token_indices={"kv": r2_tokens, "swa": r2_tokens}
                ),
            ]
        )
        # TP-min=0 request must also have been evicted from _pending_lookups (no leak).
        assert not store._pending_lookups

        for layer in range(num_layers):
            store.wait_layer(handle, layer)
        store.finish_load(handle)
        assert handle.done and handle.ok and not handle.cancelled
        assert handle._dst_token_indices == {} and handle._sources == []
        torch.cuda.synchronize()

        expected_pairs = [
            (offload_pages[0], dst_pages_r1[0]),
            (offload_pages[1], dst_pages_r1[1]),
            (offload_pages[3], dst_pages_r2[0]),
            (offload_pages[4], dst_pages_r2[1]),
        ]
        for orig_p, dst_p in expected_pairs:
            for layer in range(num_layers):
                assert torch.equal(
                    src_k[layer][dst_p * page_tokens : (dst_p + 1) * page_tokens],
                    truth_k[layer][orig_p * page_tokens : (orig_p + 1) * page_tokens],
                )
                assert torch.equal(
                    src_v[layer][dst_p * page_tokens : (dst_p + 1) * page_tokens],
                    truth_v[layer][orig_p * page_tokens : (orig_p + 1) * page_tokens],
                )
            for phys in range(num_layers // 2):
                assert torch.equal(
                    src_swa[phys][dst_p * page_tokens : (dst_p + 1) * page_tokens],
                    truth_swa[phys][orig_p * page_tokens : (orig_p + 1) * page_tokens],
                )

    transport.close()
    control.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_rivus_cache_multi_source_interleaved_hybrid_load():
    """Verify multi-source load where Source A holds kv pages (0 swa) and Source B holds swa."""
    pytest.importorskip("rivus._C")
    from tests.test_transport import _make_pool, _SimulatedGatherRuntime

    device = torch.device("cuda")
    num_layers, page_tokens = 4, 4
    kv_pool, kv_tensors = _make_pool("kv", num_layers, 8, page_tokens, 32)
    swa_tensors = [
        torch.zeros((8 * page_tokens, 64), dtype=torch.uint8, device=device)
        for _ in range(num_layers // 2)
    ]
    swa_pool = KVPoolSpec(
        "swa",
        [KVBuffer(swa_tensors, {2 * i: i for i in range(num_layers // 2)}, page_tokens)],
        page_tokens=page_tokens,
        num_layers=num_layers,
    )

    fake_te = _FakeTransferEngine(rpc_port=16639)
    fake_mc = _InMemoryMooncakeStore("10.0.0.1:13795", "10.0.0.1:16639")
    cfg = MooncakeStoreConfig(master_server_address="10.0.0.1:50051", local_hostname="10.0.0.1")
    control = MooncakeStoreClient(cfg, transfer_engine=fake_te, store=fake_mc)

    # Register two distinct remote peers in Mooncake Store metadata.
    fake_mc.put("rivus:peer:10.0.0.2:16639", b'{"rpc_addr":"10.0.0.2:23000","epoch":[2,20]}')
    fake_mc.put("rivus:peer:10.0.0.3:16639", b'{"rpc_addr":"10.0.0.3:23000","epoch":[3,30]}')

    sim_remote_a = _SimulatedGatherRuntime()
    sim_remote_b = _SimulatedGatherRuntime()
    sim_local = _SimulatedGatherRuntime()

    def rpc_factory(addr: str) -> Any:
        if addr == "10.0.0.2:23000":
            return sim_remote_a
        if addr == "10.0.0.3:23000":
            return sim_remote_b
        raise AssertionError(f"unexpected rpc_addr {addr}")

    transport = RivusTransport(
        [kv_pool, swa_pool],
        nic="mlx5_0",
        runtime=sim_local,
        start_rpc_server=False,
        receiver_endpoint=control.transport_endpoint,
        rpc_client_factory=rpc_factory,
        ring_config=RingConfig(ring_bytes=128 * 1024, ring_slots=2, max_sources=4),
    )

    with RivusCache(
        [kv_pool, swa_pool],
        cfg,
        nic="mlx5_0",
        store_client=control,
        transport=transport,
    ) as store:
        kv_page_bytes = num_layers * page_tokens * 32
        swa_page_bytes = (num_layers // 2) * page_tokens * 64
        kv_pages_host = [
            torch.randint(0, 256, (kv_page_bytes,), dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        swa_pages_host = [
            torch.randint(0, 256, (swa_page_bytes,), dtype=torch.uint8, pin_memory=True)
            for _ in range(2)
        ]
        # Page 0/1 kv live on 10.0.0.2 (0 swa pages); Page 0/1 swa live on 10.0.0.3 (0 kv pages).
        for idx in range(2):
            fake_mc.inject_host_object(
                store.format_key("kv", f"p{idx}"), kv_pages_host[idx], "10.0.0.2:16639"
            )
            fake_mc.inject_host_object(
                store.format_key("swa", f"p{idx}"), swa_pages_host[idx], "10.0.0.3:16639"
            )

        assert store.lookup("r-hybrid", {"kv": ["p0", "p1"], "swa": ["p0", "p1"]}) == [1, 2]
        dst_pages = [5, 2]
        dst_tokens = torch.tensor(
            [p * page_tokens + t for p in dst_pages for t in range(page_tokens)],
            dtype=torch.int64,
            device=device,
        )
        handle = store.start_load(
            [LoadRequest("r-hybrid", 2, {"kv": dst_tokens, "swa": dst_tokens})]
        )
        for layer in range(num_layers):
            store.wait_layer(handle, layer)
        store.finish_load(handle)
        assert handle.done and handle.ok and not handle.cancelled
        assert handle._dst_token_indices == {} and handle._sources == []
        torch.cuda.synchronize()

        for page_ord, dst_p in enumerate(dst_pages):
            kv_obj = kv_pages_host[page_ord].view(num_layers, page_tokens, 32).to(device)
            for layer in range(num_layers):
                assert torch.equal(
                    kv_tensors[layer][dst_p * page_tokens : (dst_p + 1) * page_tokens],
                    kv_obj[layer],
                )
            swa_obj = swa_pages_host[page_ord].view(num_layers // 2, page_tokens, 64).to(device)
            for phys in range(num_layers // 2):
                assert torch.equal(
                    swa_tensors[phys][dst_p * page_tokens : (dst_p + 1) * page_tokens],
                    swa_obj[phys],
                )

    transport.close()
    control.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_rivus_cache_offload_errors_queue_full_and_close_drain():
    pytest.importorskip("rivus._C")
    from tests.test_transport import _make_pool, _SimulatedGatherRuntime

    pool, _ = _make_pool("kv", 2, 8, 4, 32)
    fake_te = _FakeTransferEngine(rpc_port=16639)
    fake_mc = _InMemoryMooncakeStore("127.0.0.1:13795", "127.0.0.1:16639")
    cfg = MooncakeStoreConfig(master_server_address="127.0.0.1:50051", local_hostname="127.0.0.1")
    control = MooncakeStoreClient(cfg, transfer_engine=fake_te, store=fake_mc)
    transport = RivusTransport(
        [pool],
        nic="mlx5_0",
        runtime=_SimulatedGatherRuntime(),
        start_rpc_server=False,
        receiver_endpoint=control.transport_endpoint,
        ring_config=RingConfig(ring_bytes=16 * 1024, ring_slots=2, max_sources=2),
    )

    store = RivusCache(
        [pool],
        cfg,
        nic="mlx5_0",
        max_queued_offloads=1,
        store_client=control,
        transport=transport,
    )
    ids = torch.tensor([0, 1], dtype=torch.int64)

    # 1) Short return list from batch_put_from must fail the offload handle (never silent ok).
    fake_mc.put_override_rcs = []
    h_short = store.offload("kv", ["k0", "k1"], ids)
    assert not h_short.wait(timeout_s=5.0)
    assert not h_short.ok and isinstance(h_short.error, RuntimeError)

    # 2) Non-zero rc from batch_put_from fails the offload handle.
    fake_mc.put_override_rcs = [0, -1]
    h_err = store.offload("kv", ["k0", "k1"], ids)
    assert not h_err.wait(timeout_s=5.0)
    assert not h_err.ok and isinstance(h_err.error, RuntimeError)

    # 3) Queue full fails immediately; close() drains in-flight and queued offloads cleanly.
    fake_mc.put_override_rcs = None
    gate = threading.Event()
    fake_mc.put_gate = gate
    h1 = store.offload("kv", ["q1"], torch.tensor([0], dtype=torch.int64))
    h2 = store.offload("kv", ["q2"], torch.tensor([1], dtype=torch.int64))
    h3 = store.offload("kv", ["q3"], torch.tensor([2], dtype=torch.int64))
    # One of h2/h3 overflows max_queued_offloads=1 while h1 is blocked in put_gate.
    handles = [h1, h2, h3]
    if not any(h.done and not h.ok for h in handles):
        # Worker may have already popped h1; enqueue one more to guarantee queue.Full.
        handles.append(store.offload("kv", ["q4"], torch.tensor([3], dtype=torch.int64)))
    assert any(h.done and not h.ok and "full" in str(h.error) for h in handles)

    closer = threading.Thread(target=store.close)
    closer.start()
    gate.set()
    closer.join(timeout=5.0)
    assert not closer.is_alive()
    assert h1.done and h1.ok

    transport.close()
    control.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("error_name", ["EPOCH_MISMATCH", "RPC_ERROR"])
def test_rivus_cache_peer_error_invalidates_and_resets_once(error_name: str):
    _C = pytest.importorskip("rivus._C")
    from tests.test_transport import _make_pool, _make_rivus_error

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 2, 4, 32
    page_bytes = page_tokens * row_bytes
    pool, _ = _make_pool("kv", num_layers, 4, page_tokens, row_bytes)

    remote_ep = "10.0.0.2:16639"
    fake_te = _FakeTransferEngine(rpc_port=16639)
    fake_mc = _InMemoryMooncakeStore("10.0.0.1:13795", "10.0.0.1:16639")
    fake_mc.put(f"rivus:peer:{remote_ep}", b'{"rpc_addr":"10.0.0.2:23000","epoch":[1,2]}')
    cfg = MooncakeStoreConfig(master_server_address="10.0.0.1:50051", local_hostname="10.0.0.1")
    control = MooncakeStoreClient(cfg, transfer_engine=fake_te, store=fake_mc)

    err_code = getattr(_C.ErrorCode, error_name)
    reset_peers: list[str] = []

    class _LocalRuntime:
        source_epoch = _C.Epoch(9, 9)

        def remaining_bandwidth(self, rail_hint: str = "") -> int:
            return 10_000_000_000

        def reset_peer(self, ep: str) -> None:
            reset_peers.append(ep)

        def drain_all_sessions(self) -> None:
            pass

    class _FailingRemoteRpc:
        def start_gather_push_session(self, req: Any) -> Any:
            raise _make_rivus_error(err_code, f"injected {error_name}")

        def end_session(self, sid: int) -> None:
            pass

        def close(self) -> None:
            pass

    transport = RivusTransport(
        [pool],
        nic="mlx5_0",
        runtime=_LocalRuntime(),
        start_rpc_server=False,
        receiver_endpoint=control.transport_endpoint,
        rpc_client_factory=lambda addr: _FailingRemoteRpc(),
        ring_config=RingConfig(ring_bytes=16 * 1024, ring_slots=2, max_sources=2),
    )

    with RivusCache(
        [pool],
        cfg,
        nic="mlx5_0",
        store_client=control,
        transport=transport,
    ) as store:
        host_obj = torch.zeros(num_layers * page_bytes, dtype=torch.uint8, pin_memory=True)
        fake_mc.inject_host_object(store.format_key("kv", "k0"), host_obj, remote_ep)
        assert store.lookup("r0", ["k0"]) == [1]

        dst_tokens = torch.arange(page_tokens, dtype=torch.int64, device=device)
        # Single-pool LoadRequest accepts a bare tensor shorthand (matching lookup).
        handle = store.start_load([LoadRequest("r0", 1, dst_tokens)])

        # Standard caller pattern: wait_layer fails, then finally calls finish_load.
        with pytest.raises(_C.RivusError) as exc_wait:
            store.wait_layer(handle, 0)
        assert exc_wait.value.code == err_code
        with pytest.raises(_C.RivusError) as exc_fin:
            store.finish_load(handle)
        assert exc_fin.value.code == err_code
        assert handle.done and not handle.ok and handle.error is not None

        # Invalidation and reset_peer must fire exactly once per failed handle.
        assert reset_peers == [remote_ep]
        assert remote_ep not in control._peer_cache

        # Start another failing load, close store before finish_load -> must NOT call reset_peer.
        assert store.lookup("r1", ["k0"]) == [1]
        handle2 = store.start_load([LoadRequest("r1", 1, dst_tokens)])
        store.close()
        with pytest.raises(_C.RivusError) as exc_post_close:
            store.finish_load(handle2)
        assert exc_post_close.value.code == err_code
        assert reset_peers == [remote_ep]

    transport.close()
    control.close()


def test_page_offloader_cpu_lifecycle_and_validation():
    from rivus.offload import PageOffloader

    put_batches: list[list[str]] = []

    def _pack(pool_name, ids, _ev):
        n = int(ids.numel())
        return [1000 + i for i in range(n)], [64] * n

    def _put(pool_name, keys, ptrs, sizes):
        assert pool_name == "kv"
        put_batches.append(list(keys))
        return [0] * len(keys)

    with PageOffloader(
        {"kv": torch.device("cpu")},
        pack_pages=_pack,
        put_pages=_put,
        available_bytes_per_sec=lambda: 1 << 40,
        max_pages_per_chunk=2,
    ) as offloader:
        empty = offloader.submit("kv", [], torch.empty(0, dtype=torch.int64))
        assert empty.done and empty.ok

        h = offloader.submit("kv", ["k0", "k1", "k2"], torch.tensor([0, 1, 2], dtype=torch.int64))
        assert h.wait(timeout_s=5.0) is True
        assert h.done and h.ok and h.error is None
        assert put_batches == [["k0", "k1"], ["k2"]]

        with pytest.raises(KeyError, match="unknown pool"):
            offloader.submit("bad", ["k"], torch.tensor([0], dtype=torch.int64))
        with pytest.raises(ValueError, match="1D int64"):
            offloader.submit("kv", ["k"], torch.tensor([0], dtype=torch.int32))
        with pytest.raises(ValueError, match=r"len\(keys\)"):
            offloader.submit("kv", ["k0", "k1"], torch.tensor([0], dtype=torch.int64))

    with pytest.raises(RuntimeError, match="closed"):
        offloader.submit("kv", ["k0"], torch.tensor([0], dtype=torch.int64))


def test_prefer_local_resolution_and_replicate_config():
    from rivus.cache import _resolve_pool_prefer_local

    # MooncakeStoreClient honors MooncakeStoreConfig.prefer_local and per-call overrides.
    fake_te = _FakeTransferEngine(rpc_port=16639)
    fake_store = _InMemoryMooncakeStore(
        segment_name="10.0.0.1:13795",
        transport_endpoint="10.0.0.1:16639",
    )
    fake_store.put_override_rcs = [0]

    cfg_spread = MooncakeStoreConfig(
        master_server_address="10.0.0.1:50051",
        local_hostname="10.0.0.1",
        prefer_local=False,
    )
    with MooncakeStoreClient(cfg_spread, transfer_engine=fake_te, store=fake_store) as client:
        assert client.batch_put_from(["k0"], [0x1000], [64]) == [0]
        assert fake_store.last_put_configs[-1].preferred_segments == []
        assert client.batch_put_from(["k1"], [0x1000], [64], prefer_local=True) == [0]
        assert fake_store.last_put_configs[-1].preferred_segments == ["10.0.0.1:13795"]

    cfg_auto = MooncakeStoreConfig(
        master_server_address="10.0.0.1:50051",
        local_hostname="10.0.0.1",
        prefer_local="auto",
    )
    with MooncakeStoreClient(cfg_auto, transfer_engine=fake_te, store=fake_store) as client:
        assert client.batch_put_from(["k2"], [0x1000], [64]) == [0]
        assert fake_store.last_put_configs[-1].preferred_segments == ["10.0.0.1:13795"]

    # RivusCache auto policy spreads replicated tp_size > 1 pools while preserving local affinity
    # for sharded, head-partitioned, and single-rank (DP) pools.
    t = [torch.zeros((8, 4), dtype=torch.float16)]
    buf = KVBuffer(t, {0: 0}, rows_per_page=2)
    mla_auto = KVPoolSpec("kv", [buf], page_tokens=2, num_layers=1, rank_replicated=True)
    mla_rep = KVPoolSpec(
        "kv",
        [buf],
        page_tokens=2,
        num_layers=1,
        rank_replicated=True,
        sharding_mode="direct",
    )
    gqa = KVPoolSpec("kv", [buf], page_tokens=2, num_layers=1, rank_replicated=False)

    assert _resolve_pool_prefer_local(mla_rep, tp_size=8, setting="auto") is False
    assert _resolve_pool_prefer_local(mla_rep, tp_size=1, setting="auto") is True
    assert _resolve_pool_prefer_local(mla_auto, tp_size=8, setting="auto") is True
    assert _resolve_pool_prefer_local(gqa, tp_size=8, setting="auto") is True
    assert _resolve_pool_prefer_local(mla_rep, tp_size=8, setting=True) is True
    assert _resolve_pool_prefer_local(mla_auto, tp_size=8, setting=False) is False


def test_sglang_linker_shard_topology_for_tp_and_prefill_cp():
    from examples.sglang.rivus_linker import _ParallelTopology, _select_shard_topology

    P = _ParallelTopology
    select = _select_shard_topology

    # 1) Plain non-CP: GQA and MLA both shard/partition on attn_tp_group.
    gqa_tp = select(
        P("attn_tp", 2, 8, None, 0, 1, "tp", 2, 8, 1, False, False),
        base_rank_replicated=False,
        pp_rank=0,
    )
    assert (gqa_tp.group, gqa_tp.rank, gqa_tp.size, gqa_tp.rank_replicated) == (
        "attn_tp",
        2,
        8,
        False,
    )
    assert gqa_tp.namespace_suffix == "pp0"

    mla_tp = select(
        P("attn_tp", 3, 8, None, 0, 1, "tp", 3, 8, 1, False, False),
        base_rank_replicated=True,
        pp_rank=1,
    )
    assert (mla_tp.group, mla_tp.rank, mla_tp.size, mla_tp.rank_replicated) == (
        "attn_tp",
        3,
        8,
        True,
    )
    assert mla_tp.namespace_suffix == "pp1"

    # 2) GQA + plain Prefill CP (C=4, T=2): shard across attn_cp_group, isolate heads by attn_tp.
    gqa_cp = select(
        P("attn_tp", 1, 2, "attn_cp", 2, 4, "tp", 5, 8, 1, False, False),
        base_rank_replicated=False,
        pp_rank=0,
    )
    assert (gqa_cp.group, gqa_cp.rank, gqa_cp.size, gqa_cp.rank_replicated) == (
        "attn_cp",
        2,
        4,
        True,
    )
    assert gqa_cp.namespace_suffix == "tp1of2:pp0"
    assert gqa_cp.offload_owner_eligible is True

    # 3) MLA + plain Prefill CP (C=8, T=1): shard across attn_cp_group.
    mla_cp_only = select(
        P("attn_tp", 0, 1, "attn_cp", 5, 8, "tp", 5, 8, 1, False, False),
        base_rank_replicated=True,
        pp_rank=0,
    )
    assert (mla_cp_only.group, mla_cp_only.rank, mla_cp_only.size, mla_cp_only.rank_replicated) == (
        "attn_cp",
        5,
        8,
        True,
    )
    assert mla_cp_only.namespace_suffix == "pp0"

    # 4) MLA + plain Prefill CP (C=4, T=2, D=1): shard across full tp_group (C * T = 8).
    mla_cp_tp = select(
        P("attn_tp", 1, 2, "attn_cp", 2, 4, "tp", 5, 8, 1, False, False),
        base_rank_replicated=True,
        pp_rank=0,
    )
    assert (mla_cp_tp.group, mla_cp_tp.rank, mla_cp_tp.size, mla_cp_tp.rank_replicated) == (
        "tp",
        5,
        8,
        True,
    )
    assert mla_cp_tp.namespace_suffix == "pp0"
    assert mla_cp_tp.offload_owner_eligible is True

    # 5) Three-axis MLA (D=2, C=4, T=2): shard across CP and only offload from attn_tp_rank == 0.
    mla_3d_owner = select(
        P("attn_tp", 0, 2, "attn_cp", 3, 4, "tp", 6, 16, 2, False, False),
        base_rank_replicated=True,
        pp_rank=0,
    )
    mla_3d_peer = select(
        P("attn_tp", 1, 2, "attn_cp", 3, 4, "tp", 7, 16, 2, False, False),
        base_rank_replicated=True,
        pp_rank=0,
    )
    assert (mla_3d_owner.group, mla_3d_owner.size, mla_3d_owner.offload_owner_eligible) == (
        "attn_cp",
        4,
        True,
    )
    assert (mla_3d_peer.group, mla_3d_peer.size, mla_3d_peer.offload_owner_eligible) == (
        "attn_cp",
        4,
        False,
    )
    assert mla_3d_owner.namespace_suffix == mla_3d_peer.namespace_suffix == "pp0"

    # 6) DSA layer-split CP must stay isolated per cp_rank.
    dsa_split = select(
        P("attn_tp", 1, 2, "attn_cp", 2, 4, "tp", 5, 8, 1, True, False),
        base_rank_replicated=True,
        pp_rank=0,
    )
    assert (dsa_split.group, dsa_split.rank, dsa_split.size, dsa_split.namespace_suffix) == (
        "attn_tp",
        1,
        2,
        "cp2:pp0",
    )


def test_live_official_mooncake_embedded_master_store_client():
    """Smoke test against unmodified official MooncakeDistributedStore + TransferEngine."""
    import shutil
    import socket
    import subprocess
    import time

    pytest.importorskip("mooncake.engine")
    pytest.importorskip("mooncake.store")

    def _run_smoke(cfg: MooncakeStoreConfig) -> None:
        with MooncakeStoreClient(cfg) as client:
            assert client.transfer_engine is not None
            assert client.transport_endpoint.startswith("127.0.0.1:")
            assert client.segment_name.startswith("127.0.0.1:")

            client.publish_peer("127.0.0.1:23456", 99, 100)
            resolved = client.resolve_peer(client.transport_endpoint, refresh=True)
            assert resolved == PeerEndpoint(client.transport_endpoint, "127.0.0.1:23456", 99, 100)

            buf = torch.arange(4096, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
            client.register_host_buffer(buf.data_ptr(), buf.numel())
            try:
                put_rcs = client.batch_put_from(
                    ["rivus:live:page0"], [buf.data_ptr()], [buf.numel()], prefer_local=True
                )
                assert put_rcs == [0]
                assert client.batch_exists(["rivus:live:page0", "rivus:live:missing"]) == [
                    True,
                    False,
                ]
                hits = client.lookup_replicas(["rivus:live:page0", "rivus:live:missing"])
                assert list(hits.keys()) == ["rivus:live:page0"]
                loc = hits["rivus:live:page0"]
                assert loc.transport_endpoint == client.transport_endpoint
                assert loc.size_bytes == buf.numel()
                assert loc.buffer_address != 0
                raw = ctypes.string_at(loc.buffer_address, loc.size_bytes)
                assert raw == bytes(buf.numpy().tobytes())

                # When rivus._C is built with RIVUS_WITH_MOONCAKE_TRANSFER=ON,
                # list_local_memory_regions() must cover the local Mooncake Store CPU segment.
                try:
                    from rivus import _C

                    has_mc_backend = hasattr(_C, "create_mooncake_transfer_backend_from_ptr")
                except ImportError:
                    has_mc_backend = False
                if has_mc_backend:
                    regions = client.list_local_memory_regions()
                    assert any(
                        base <= loc.buffer_address
                        and loc.buffer_address + loc.size_bytes <= base + size
                        for base, size in regions
                    ), f"replica 0x{loc.buffer_address:x} not covered by {regions}"
            finally:
                client.unregister_host_buffer(buf.data_ptr())

    emb_cfg = MooncakeStoreConfig(
        local_hostname="127.0.0.1",
        metadata_server="P2PHANDSHAKE",
        protocol="tcp",
        global_segment_size=16 * 1024 * 1024,
        local_buffer_size=4 * 1024 * 1024,
        enable_embedded_master=True,
    )
    try:
        _run_smoke(emb_cfg)
        return
    except TypeError:
        # Older Mooncake releases (e.g. 0.3.13) omit enable_embedded_master on setup().
        pass

    master_bin = shutil.which("mooncake_master")
    if master_bin is None:
        pytest.skip("Mooncake setup() lacks enable_embedded_master and mooncake_master not found")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        master_port = int(s.getsockname()[1])

    proc = subprocess.Popen(
        [master_bin, f"--port={master_port}", "--eviction_high_watermark_ratio=0.9"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", master_port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        ext_cfg = MooncakeStoreConfig(
            master_server_address=f"127.0.0.1:{master_port}",
            local_hostname="127.0.0.1",
            metadata_server="P2PHANDSHAKE",
            protocol="tcp",
            global_segment_size=16 * 1024 * 1024,
            local_buffer_size=4 * 1024 * 1024,
        )
        _run_smoke(ext_cfg)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_sglang_rivus_linker_pool_specs_and_lifecycle():
    from types import SimpleNamespace

    from examples.sglang.rivus_linker import RivusDirectLinker, build_kv_pool_specs

    # 1) MHA pool (k_buffer + v_buffer -> 2 buffers, rank_replicated=False).
    mha = SimpleNamespace(
        k_buffer=[torch.zeros((16, 32), dtype=torch.uint8) for _ in range(3)],
        v_buffer=[torch.zeros((16, 32), dtype=torch.uint8) for _ in range(3)],
    )
    mha_specs = build_kv_pool_specs(mha, page_tokens=4)
    assert len(mha_specs) == 1
    assert mha_specs[0].name == "kv"
    assert len(mha_specs[0].buffers) == 2
    assert not mha_specs[0].rank_replicated

    # 2) DSA pool (kv_buffer + sparse index_k_with_scale_buffer with skip_topk_layers).
    dsa = SimpleNamespace(
        kv_buffer=[torch.zeros((16, 64), dtype=torch.uint8) for _ in range(4)],
        index_k_with_scale_buffer=[torch.zeros((16, 16), dtype=torch.uint8) for _ in range(2)],
        skip_topk_layers=[True, False, True, False],
    )
    dsa_specs = build_kv_pool_specs(dsa, page_tokens=4)
    assert len(dsa_specs[0].buffers) == 2
    assert dsa_specs[0].rank_replicated
    assert dsa_specs[0].buffers[1].layer_mapping == {1: 0, 3: 1}

    with pytest.raises(ValueError, match="does not support KV pool"):
        build_kv_pool_specs(SimpleNamespace(), page_tokens=4)

    # 3) RivusDirectLinker lifecycle (lookup -> load -> wait -> finish -> offload).
    events: list[tuple[Any, ...]] = []

    class _FakeOffloadHandle:
        done = True
        ok = True

        def wait(self, timeout_s=None):
            return True

    class _FakeCache:
        transport = object()

        def lookup(self, rid, keys, *, hit_policies=None, trailing_windows=None):
            events.append(("lookup", rid, keys))
            return list(range(1, len(keys["kv"]) + 1))

        def cancel_lookup(self, rid):
            events.append(("cancel_lookup", rid))

        def start_load(self, requests):
            events.append(
                (
                    "start_load",
                    [
                        (
                            r.request_id,
                            len(r.keys["kv"]) if isinstance(r.keys, dict) else r.hit_pages,
                        )
                        for r in requests
                    ],
                )
            )
            return "load-handle-0"

        def wait_layer(self, handle, layer):
            events.append(("wait_layer", handle, layer))

        def finish_load(self, handle):
            events.append(("finish_load", handle))

        def offload(self, pool_name, keys, page_ids, ready_event=None):
            events.append(("offload", pool_name, list(keys), page_ids.tolist()))
            return _FakeOffloadHandle()

        def close(self):
            events.append(("close",))

    params = SimpleNamespace(
        page_size=4,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: mha),
    )
    linker = RivusDirectLinker(
        SimpleNamespace(tp_size=1, model_path="demo"),
        params,
        cache=_FakeCache(),
        extra_config={},
    )

    lookup_t = SimpleNamespace(name="kv", keys=["h0", "h1"], device_indices=None)
    assert linker.lookup("r0", [lookup_t]) == [1, 2]

    load_t = SimpleNamespace(
        name="kv",
        keys=["h0", "h1"],
        device_indices=torch.arange(8, dtype=torch.int64),
    )
    assert linker.load("r0", [load_t]) is True
    idx = linker.start_layer_wise_loading()
    assert idx == 0
    linker.layer_done_counter.set_consumer(idx)
    linker.layer_done_counter.wait_until(0)
    linker.layer_done_counter.wait_until(2)
    assert linker.finish_layer_wise_loading(idx) is True

    offload_t = SimpleNamespace(
        name="kv",
        keys=["h2"],
        device_indices=torch.tensor([8, 9, 10, 11], dtype=torch.int64),
    )
    assert linker.offload([offload_t]) is True
    assert linker.num_completed_offloads() == 1
    assert linker.pop_completed_offload() is True
    linker.close()

    assert events == [
        ("lookup", "r0", {"kv": ["h0", "h1"]}),
        ("start_load", [("r0", 2)]),
        ("wait_layer", "load-handle-0", 0),
        ("wait_layer", "load-handle-0", 2),
        ("finish_load", "load-handle-0"),
        ("offload", "kv", ["h2"], [2]),
    ]


def test_sglang_rivus_linker_online_compute_rate_policy_and_stall_subtraction():
    import time as _time
    from types import SimpleNamespace

    from examples.sglang.rivus_linker import RivusDirectLinker
    from rivus import ComputeRatePolicy, ForwardBatchMeta

    class _FakeCache:
        def __init__(self) -> None:
            self.started_metas: list[ForwardBatchMeta | None] = []
            self.first_layer_begins = 0
            self.first_layer_ends = 0
            self.wait_sleep_s = 0.0

        def start_load(self, reqs, batch_meta=None):
            self.started_metas.append(batch_meta)
            return ("handle", len(reqs))

        def wait_layer(self, _handle, _layer):
            if self.wait_sleep_s > 0:
                _time.sleep(self.wait_sleep_s)

        def finish_load(self, _handle):
            return None

        def on_first_layer_begin(self, _handle, _meta=None):
            self.first_layer_begins += 1

        def on_first_layer_end(self, _handle):
            self.first_layer_ends += 1

        def cancel_lookup(self, _rid):
            return None

        def cancel_load(self, _handle):
            return None

        def close(self):
            return None

    k_bufs = [torch.zeros((16, 4), dtype=torch.float16) for _ in range(2)]
    v_bufs = [torch.zeros((16, 4), dtype=torch.float16) for _ in range(2)]
    kvcache = SimpleNamespace(k_buffer=k_bufs, v_buffer=v_bufs)
    params = SimpleNamespace(
        page_size=4,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: kvcache),
        attn_tp_cache_group=None,
        tp_cache_group=None,
        attn_cp_rank=0,
        pp_rank=0,
    )
    server_args = SimpleNamespace(tp_size=1, model_path="test/model")
    fake_cache = _FakeCache()

    linker = RivusDirectLinker(
        server_args,
        params,
        cache=fake_cache,
        extra_config={
            "rate_policy": "compute",
            "converge_samples": 4,
            "converge_rel_err": 10.0,
            "outlier_rel_err": 10.0,
        },
    )
    assert isinstance(linker.rate_policy, ComputeRatePolicy)

    class _DummyLayer(torch.nn.Module):
        def __init__(self, idx: int, counter: Any) -> None:
            super().__init__()
            self.idx = idx
            self.counter = counter

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _time.sleep(0.002)
            self.counter.wait_until(self.idx)
            _time.sleep(0.002)
            return x

    layers = torch.nn.ModuleList([_DummyLayer(i, linker.layer_done_counter) for i in range(2)])
    linker.attach_model_layers(layers)
    assert len(linker._hook_handles) == 4

    # 1) set_next_batch_meta forwards ForwardBatchMeta into RivusCache.start_load.
    linker.set_next_batch_meta([4096], [1000])
    req_t = SimpleNamespace(name="kv", keys=["k0"], device_indices=torch.arange(4))
    assert linker.load("r1", [req_t])
    cidx = linker.start_layer_wise_loading()
    assert fake_cache.started_metas[-1] == ForwardBatchMeta(
        prefix_tokens=(4096,), extend_tokens=(1000,), total_tokens=1000
    )

    # 2) Forward with heavy simulated wait_layer stall (25 ms) subtracts stall from layer_ms.
    linker.layer_done_counter.set_consumer(cidx)
    fake_cache.wait_sleep_s = 0.025
    x = torch.zeros(1)
    linker.begin_forward([4096], [1000])
    timing = linker._active_timing
    assert timing is not None
    for layer in layers:
        x = layer(x)
    pure_ms = timing.pure_layer_ms()
    assert pure_ms is not None
    assert all(1.0 <= ms < 15.0 for ms in pure_ms), f"stall was not subtracted: {pure_ms}"
    linker.end_forward()
    assert fake_cache.first_layer_begins == 1 and fake_cache.first_layer_ends == 1
    assert linker.finish_layer_wise_loading(cidx) is True
    assert linker.rate_policy.sample_count == 1

    # 3) Feed 3 more diverse shapes to reach rank 4 and converge; subsequent in-domain skip.
    fake_cache.wait_sleep_s = 0.0
    linker.layer_done_counter.set_consumer(-1)
    for prefixes, extends in [([0], [1000]), ([0], [4000]), ([16384], [2000])]:
        linker.begin_forward(prefixes, extends)
        for layer in layers:
            x = layer(x)
        linker.end_forward()

    assert linker.rate_policy.fitted and linker.rate_policy.converged
    linker.begin_forward([4096], [1000])
    assert linker._active_timing is None
    linker.end_forward()

    # 4) close() removes all attached forward hooks cleanly and is idempotent.
    linker.close()
    assert linker._hook_handles == []
    linker.close()


def test_mooncake_store_client_decoupled_peer_and_memory_helpers():
    """Verify data_endpoint peer metadata, list_local_memory_regions, and host buffer hooks."""

    class _TrackingEngine(_FakeTransferEngine):
        def __init__(self, rpc_port: int) -> None:
            super().__init__(rpc_port)
            self.registered: list[tuple[int, int]] = []
            self.unregistered: list[int] = []
            self.fail_rc = 0

        def list_local_memory_regions(self) -> list[tuple[int, int]]:
            return [
                (0, 4096),
                (0x10000, 0),
                (0x10000, 4096),
                (0x10000, 8192),
                (0x20000, 4096),
            ]

        def register_memory(self, addr: int, size: int) -> int:
            if self.fail_rc != 0:
                return self.fail_rc
            self.registered.append((addr, size))
            return 0

        def unregister_memory(self, addr: int) -> int:
            if self.fail_rc != 0:
                return self.fail_rc
            self.unregistered.append(addr)
            return 0

    fake_te = _TrackingEngine(rpc_port=16639)
    fake_store = _InMemoryMooncakeStore("10.0.0.1:13795", "10.0.0.1:16639")
    cfg = MooncakeStoreConfig(
        master_server_address="10.0.0.1:50051",
        local_hostname="10.0.0.1",
        protocol="tcp",
    )

    with MooncakeStoreClient(cfg, transfer_engine=fake_te, store=fake_store) as client:
        # 1) Decoupled data_endpoint round-trips independently of Mooncake transport_endpoint.
        client.publish_peer("10.0.0.1:23000", 11, 22, data_endpoint="10.0.0.1:41234")
        peer = client.resolve_peer("10.0.0.1:16639", refresh=True)
        assert peer == PeerEndpoint(
            "10.0.0.1:16639", "10.0.0.1:23000", 11, 22, data_endpoint="10.0.0.1:41234"
        )

        # unpublish_peer removes the published metadata key and clears local cache entry.
        client.unpublish_peer()
        assert fake_store.get("rivus:peer:10.0.0.1:16639") == b""
        assert "10.0.0.1:16639" not in client._peer_cache

        # 2) Legacy peer JSON without data_endpoint falls back to transport_endpoint.
        fake_store.put(
            "rivus:peer:10.0.0.2:16639",
            b'{"rpc_addr":"10.0.0.2:23000","epoch":[5,6]}',
        )
        legacy = client.resolve_peer("10.0.0.2:16639")
        assert legacy == PeerEndpoint(
            "10.0.0.2:16639", "10.0.0.2:23000", 5, 6, data_endpoint="10.0.0.2:16639"
        )

        # 3) list_local_memory_regions filters non-positive entries and coalesces by base_addr.
        assert client.list_local_memory_regions() == [(0x10000, 8192), (0x20000, 4096)]

        # 4) Host buffer registration validates bounds, delegates to TE, and checks return codes.
        with pytest.raises(ValueError, match="must be positive"):
            client.register_host_buffer(0, 1024)
        with pytest.raises(ValueError, match="must be positive"):
            client.register_host_buffer(0x30000, 0)

        client.register_host_buffer(0x30000, 1024)
        client.unregister_host_buffer(0x30000)
        assert fake_te.registered == [(0x30000, 1024)]
        assert fake_te.unregistered == [0x30000]

        fake_te.fail_rc = -1
        with pytest.raises(RuntimeError, match="register_memory"):
            client.register_host_buffer(0x40000, 1024)
        with pytest.raises(RuntimeError, match="unregister_memory"):
            client.unregister_host_buffer(0x40000)

    # 5) Post-close unregister_host_buffer is a safe no-op (never calls closed store/engine).
    fake_te.fail_rc = -1
    client.unregister_host_buffer(0x30000)

    # 6) Store register_buffer / unregister_buffer fallback when transfer_engine is absent.
    store_regs: list[tuple[int, int]] = []
    store_unregs: list[int] = []
    fake_store.register_buffer = lambda addr, sz: (store_regs.append((addr, sz)), 0)[1]  # type: ignore[attr-defined]
    fake_store.unregister_buffer = lambda addr: (store_unregs.append(addr), 0)[1]  # type: ignore[attr-defined]
    with MooncakeStoreClient(cfg, store=fake_store) as store_only:
        store_only.register_host_buffer(0x50000, 2048)
        store_only.unregister_host_buffer(0x50000)
    assert store_regs == [(0x50000, 2048)]
    assert store_unregs == [0x50000]


def test_rivus_cache_decoupled_validation_and_data_endpoint_recovery():
    """Verify RivusCache validation, _build_load_sources data_endpoint, and base coalescing."""
    from types import SimpleNamespace

    _C = pytest.importorskip("rivus._C")

    k_bufs = [torch.zeros((8, 16), dtype=torch.uint8) for _ in range(2)]
    pool = KVPoolSpec(
        name="kv",
        buffers=[KVBuffer(k_bufs, {0: 0, 1: 1}, rows_per_page=4)],
        page_tokens=4,
        num_layers=2,
    )
    cfg = MooncakeStoreConfig(enable_embedded_master=True, protocol="tcp")

    with pytest.raises(ValueError, match="cannot accept both backend and transport"):
        RivusCache([pool], cfg, backend=object(), transport=object())

    with pytest.raises(ValueError, match="source_regions"):
        RivusCache([pool], cfg, source_regions=[(0, 1024)])
    with pytest.raises(ValueError, match="source_regions"):
        RivusCache([pool], cfg, source_regions=[(0x1000, 0)])

    # Verify _register_source_regions coalesces duplicate base_addr (keeping max size)
    # and _build_load_sources -> _recover_stale_peers propagates peer.data_endpoint.
    registered_regions: list[tuple[int, int, bool]] = []
    reset_calls: list[str] = []
    evicted_rpcs: list[str] = []
    invalidated_eps: list[str] = []

    remote_mc_ep = "10.0.0.2:16639"
    remote_data_ep = "10.0.0.2:41234"
    fake_store = _InMemoryMooncakeStore("10.0.0.1:13795", "10.0.0.1:16639")
    fake_store.put(
        f"rivus:peer:{remote_mc_ep}",
        (
            f'{{"rpc_addr":"10.0.0.2:23000","epoch":[1,2],"data_endpoint":"{remote_data_ep}"}}'
        ).encode("utf-8"),
    )
    fake_store.list_local_memory_regions = lambda: [(0x80000, 4096), (0x90000, 8192)]  # type: ignore[attr-defined]

    with MooncakeStoreClient(
        MooncakeStoreConfig(
            master_server_address="10.0.0.1:50051", local_hostname="10.0.0.1", protocol="tcp"
        ),
        transfer_engine=_FakeTransferEngine(16639),
        store=fake_store,
    ) as sc:
        orig_invalidate = sc.invalidate_peer
        sc.invalidate_peer = lambda ep: (invalidated_eps.append(ep), orig_invalidate(ep))[1]  # type: ignore[method-assign]

        fake_cache = RivusCache.__new__(RivusCache)
        fake_cache._pools = [pool]
        fake_cache._num_layers = 2
        fake_cache._pool_meta = {"kv": _build_pool_layout_meta(0, pool, 1, 0)}
        fake_cache._cached_layer_layouts = None
        fake_cache._store_config = sc.config
        fake_cache._registered_source_regions = []
        fake_cache._closed = False
        fake_cache._lookup_lock = threading.Lock()
        fake_cache._store_client = sc
        fake_cache._transport = SimpleNamespace(
            source_epoch=_C.Epoch(9, 9),
            evict_rpc_client=lambda addr: evicted_rpcs.append(addr),
            runtime=SimpleNamespace(
                register_source_region=lambda b, s, m: registered_regions.append((b, s, m)),
                reset_peer=lambda ep: reset_calls.append(ep),
            ),
        )

        # Duplicate base 0x80000 with larger explicit size (16384 > 4096) must coalesce to 1 call.
        fake_cache._register_source_regions([(0x80000, 16384)], discover_from_store=True)
        assert registered_regions == [(0x80000, 16384, False), (0x90000, 8192, False)]

        # Exercise real _build_load_sources -> _recover_stale_peers with data_endpoint != mc_ep.
        from rivus.mooncake_store import ReplicaLocation

        req = LoadRequest("r0", 1, torch.arange(4, dtype=torch.int64))
        locs = {"kv": [ReplicaLocation(remote_mc_ep, 0x80000, 128)]}
        sources, remote_peers = fake_cache._build_load_sources([(req, {"kv": req.dst_token_indices}, locs)])
        assert len(sources) == 1
        assert remote_peers == [(remote_mc_ep, "10.0.0.2:23000", remote_data_ep)]

        sentinel_handle = object()
        fake_cache._handle_endpoints = {sentinel_handle: remote_peers}
        exc = SimpleNamespace(code=_C.ErrorCode.EPOCH_MISMATCH)
        fake_cache._recover_stale_peers(sentinel_handle, exc)  # type: ignore[arg-type]
        assert invalidated_eps == [remote_mc_ep]
        assert evicted_rpcs == ["10.0.0.2:23000"]
        assert reset_calls == [remote_data_ep]


def test_page_packer_per_pool_staging_cap_and_offloader_chunking():
    """Large state pools auto-cap staging slots by byte budget and chunk independently."""
    from rivus.offload import PageOffloader
    from rivus.page_packer import resolve_pool_pack_pages

    kv_tensors = [torch.zeros((8, 128), dtype=torch.uint8) for _ in range(2)]
    state_tensors = [torch.zeros((4, 1024), dtype=torch.uint8) for _ in range(4)]
    kv_pool = KVPoolSpec("kv", [KVBuffer(kv_tensors, {0: 0, 2: 1}, 4)], page_tokens=4, num_layers=4)
    # 4 physical layers * 1024 B = 4096 B per state object.
    mamba_pool = KVPoolSpec(
        "mamba", [KVBuffer(state_tensors, {0: 0, 1: 1, 2: 2, 3: 3}, 1)], page_tokens=1, num_layers=4
    )

    assert resolve_pool_pack_pages(kv_pool, 1, 64, max_staging_bytes=8192) == 8
    assert resolve_pool_pack_pages(mamba_pool, 1, 64, max_staging_bytes=8192) == 2
    assert resolve_pool_pack_pages(mamba_pool, 1, 64, max_staging_bytes=1024) == 1
    assert resolve_pool_pack_pages(mamba_pool, 1, {"kv": 16, "mamba": 3}) == 3

    batches: list[tuple[str, list[str]]] = []

    def _pack(pool_name, ids, _ev):
        n = int(ids.numel())
        return [1000 + i for i in range(n)], [64] * n

    def _put(pool_name, keys, _ptrs, _sizes):
        batches.append((pool_name, list(keys)))
        return [0] * len(keys)

    with PageOffloader(
        {"kv": torch.device("cpu"), "mamba": torch.device("cpu")},
        pack_pages=_pack,
        put_pages=_put,
        available_bytes_per_sec=lambda: 1 << 40,
        max_pages_per_chunk={"kv": 3, "mamba": 1},
    ) as offloader:
        h_kv = offloader.submit("kv", ["k0", "k1", "k2", "k3"], torch.tensor([0, 1, 2, 3]))
        h_m = offloader.submit("mamba", ["m0", "m1"], torch.tensor([7, 9]))
        assert h_kv.wait(timeout_s=5.0) and h_m.wait(timeout_s=5.0)
        assert batches == [
            ("kv", ["k0", "k1", "k2"]),
            ("kv", ["k3"]),
            ("mamba", ["m0"]),
            ("mamba", ["m1"]),
        ]

    with pytest.raises(KeyError, match="unknown"):
        PageOffloader(
            {"kv": torch.device("cpu")},
            pack_pages=_pack,
            put_pages=_put,
            available_bytes_per_sec=lambda: 1 << 40,
            max_pages_per_chunk={"kv": 2, "typo": 1},
        )


def test_sglang_linker_layer_split_dsa_and_mamba_pool_support():
    """Verify LayerSplitDSA empty-layer filtering, per-entry tp_replicated, and Mamba offload."""
    from types import SimpleNamespace

    from examples.sglang.rivus_linker import (
        RivusDirectLinker,
        _bindings_from_pool_group,
        _ShardTopology,
        build_kv_pool_specs,
    )

    # 1) LayerSplitDSATokenToKVPool: layers 0..1 are 0-row placeholders, layers 2..3 are owned.
    split_dsa = SimpleNamespace(
        kv_buffer=[
            torch.zeros((0, 64), dtype=torch.uint8),
            torch.zeros((0, 64), dtype=torch.uint8),
            torch.zeros((16, 64), dtype=torch.uint8),
            torch.zeros((16, 64), dtype=torch.uint8),
        ],
        index_k_with_scale_buffer=[
            torch.zeros((0, 16), dtype=torch.uint8),
            torch.zeros((0, 16), dtype=torch.uint8),
            torch.zeros((4, 16), dtype=torch.uint8),
            torch.zeros((4, 16), dtype=torch.uint8),
        ],
    )
    specs = build_kv_pool_specs(split_dsa, page_tokens=4)
    assert len(specs) == 1
    assert specs[0].num_layers == 4
    assert specs[0].buffers[0].layer_mapping == {2: 0, 3: 1}
    assert specs[0].buffers[0].num_physical_layers == 2
    assert specs[0].buffers[1].layer_mapping == {2: 0, 3: 1}
    assert specs[0].buffers[1].rows_per_page == 1

    # 2) HybridPoolGroup with per-entry tp_replicated (MLA sharded + KDA/Mamba direct) & empty rows.
    kv_comp = [
        torch.zeros((0, 64), dtype=torch.uint8),
        torch.zeros((16, 64), dtype=torch.uint8),
    ]
    mamba_comp = [torch.zeros((8, 128), dtype=torch.uint8)]
    pool_group = SimpleNamespace(
        num_layers=2,
        entries=[
            SimpleNamespace(
                name="kv",
                components=[kv_comp],
                layer_mapping={0: 0, 1: 1},
                page_size=4,
                _row_span=4,
                indices_from_pool="kv",
                _index_mapper=None,
                tp_replicated=True,
            ),
            SimpleNamespace(
                name="mamba",
                components=[mamba_comp],
                layer_mapping={0: 0},
                page_size=1,
                _row_span=1,
                indices_from_pool="mamba",
                _index_mapper=None,
                tp_replicated=False,
            ),
        ],
    )
    topo = _ShardTopology(group=None, rank=0, size=4, rank_replicated=True, namespace_suffix="pp0")
    bindings = _bindings_from_pool_group(pool_group, shard_topo=topo, sharding_mode="auto")
    assert [b.spec.name for b in bindings] == ["kv", "mamba"]
    assert bindings[0].spec.buffers[0].layer_mapping == {1: 0}
    assert bindings[0].spec.rank_replicated is True
    assert bindings[1].spec.rank_replicated is False
    assert bindings[1].spec.page_tokens == 1

    # 3) RivusDirectLinker registers layer_done_counter on req_to_token_pool and offloads page_tokens=1.
    registered_counters: list[Any] = []
    offload_calls: list[tuple[str, list[str], list[int]]] = []

    class _FakeOffloadHandle:
        done = True
        ok = True

        def wait(self, timeout_s=None):
            return True

    class _FakeCache:
        def offload(self, pool_name, keys, page_ids, ready_event=None):
            offload_calls.append((pool_name, list(keys), page_ids.tolist()))
            return _FakeOffloadHandle()

        def close(self):
            pass

    params = SimpleNamespace(
        page_size=4,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: split_dsa),
        req_to_token_pool=SimpleNamespace(
            register_layer_transfer_counter=lambda c: registered_counters.append(c)
        ),
    )
    from unittest.mock import patch as _patch

    with _patch(
        "examples.sglang.rivus_linker._try_resolve_hybrid_pool_group", return_value=pool_group
    ):
        linker = RivusDirectLinker(
            SimpleNamespace(tp_size=1, model_path="demo"),
            params,
            components={"kv", "mamba"},
            cache=_FakeCache(),
            extra_config={},
        )
    assert registered_counters == [linker.layer_done_counter]
    mamba_transfer = SimpleNamespace(
        name="mamba", keys=["m_ck0"], device_indices=torch.tensor([5], dtype=torch.int64)
    )
    assert linker.offload([mamba_transfer]) is True
    assert offload_calls == [("mamba", ["m_ck0"], [5])]
    linker.close()


def test_compute_restorable_boundaries_and_trailing_pages_policies():
    """Verify trailing_pages windows, endpoint-only lookup, and minimal key prefetching."""
    from types import SimpleNamespace

    from rivus.cache import _compute_restorable_boundaries
    from rivus.store_client import ReplicaLocation, StoreClient

    # 1) Hybrid kv (all_pages) + mamba (trailing_pages, w=1): non-contiguous checkpoints [2, 4].
    scoped = {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m0", "m1", "m2", "m3"]}
    flags = {"kv": [True, True, True, True], "mamba": [False, True, False, True]}
    bounds, hit_keys = _compute_restorable_boundaries(
        ("kv", "mamba"),
        scoped,
        flags,
        {"kv": "all_pages", "mamba": "trailing_pages"},
        {"kv": 1, "mamba": 1},
    )
    assert bounds == [2, 4]
    assert hit_keys == {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m1", "m3"]}

    # 2) Sliding-window attention (trailing_pages, w=2): boundary 3 requires indices 1 & 2.
    swa_bounds, swa_hits = _compute_restorable_boundaries(
        ("kv", "swa"),
        {"kv": ["k0", "k1", "k2", "k3"], "swa": ["s0", "s1", "s2", "s3"]},
        {"kv": [True, True, True, True], "swa": [False, True, True, False]},
        {"kv": "all_pages", "swa": "trailing_pages"},
        {"kv": 1, "swa": 2},
    )
    assert swa_bounds == [3]
    assert swa_hits == {"kv": ["k0", "k1", "k2"], "swa": ["s1", "s2"]}

    # 3) Endpoint-only trailing_pages lookup (1 key for Mamba, N keys for SWA, and all-trailing).
    ep_bounds, ep_hits = _compute_restorable_boundaries(
        ("kv", "mamba"),
        {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m_end"]},
        {"kv": [True, True, True, True], "mamba": [True]},
        {"kv": "all_pages", "mamba": "trailing_pages"},
        {"kv": 1, "mamba": 1},
    )
    assert ep_bounds == [4]
    assert ep_hits == {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m_end"]}

    ep_swa_bounds, ep_swa_hits = _compute_restorable_boundaries(
        ("kv", "swa"),
        {"kv": ["k0", "k1", "k2", "k3"], "swa": ["s2", "s3"]},
        {"kv": [True, True, True, True], "swa": [True, True]},
        {"kv": "all_pages", "swa": "trailing_pages"},
        {"kv": 1, "swa": 2},
    )
    assert ep_swa_bounds == [4]
    assert ep_swa_hits == {"kv": ["k0", "k1", "k2", "k3"], "swa": ["s2", "s3"]}

    # All-trailing pools (SWA full + Mamba endpoint-only) must still match boundary 4.
    all_tr_bounds, all_tr_hits = _compute_restorable_boundaries(
        ("swa", "mamba"),
        {"swa": ["s0", "s1", "s2", "s3"], "mamba": ["m_end"]},
        {"swa": [False, False, True, True], "mamba": [True]},
        {"swa": "trailing_pages", "mamba": "trailing_pages"},
        {"swa": 2, "mamba": 1},
    )
    assert all_tr_bounds == [4]
    assert all_tr_hits == {"swa": ["s2", "s3"], "mamba": ["m_end"]}

    # Partial KV hit with endpoint-only Mamba key cannot restore because endpoint != partial prefix.
    partial_bounds, partial_hits = _compute_restorable_boundaries(
        ("kv", "mamba"),
        {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m_end"]},
        {"kv": [True, True, True, False], "mamba": [True]},
        {"kv": "all_pages", "mamba": "trailing_pages"},
        {"kv": 1, "mamba": 1},
    )
    assert partial_bounds == []
    assert partial_hits == {"kv": [], "mamba": []}

    # 4) RivusCache.lookup accepts a custom StoreClient without MooncakeStoreConfig
    #    and only prefetches hit candidate keys (never missed m0/m2).
    kv_pool = KVPoolSpec(
        "kv",
        [KVBuffer([torch.zeros((8, 16), dtype=torch.uint8)], {0: 0}, rows_per_page=4)],
        page_tokens=4,
        num_layers=1,
    )
    mamba_pool = KVPoolSpec(
        "mamba",
        [KVBuffer([torch.zeros((4, 32), dtype=torch.uint8)], {0: 0}, rows_per_page=1)],
        page_tokens=1,
        num_layers=1,
    )

    class _CustomStoreClient:
        transport_endpoint = "127.0.0.1:16639"

        def __init__(self) -> None:
            self.existing: set[str] = set()
            self.queried_replicas: list[list[str]] = []

        def batch_exists(self, keys):
            return [k in self.existing for k in keys]

        def lookup_replicas(self, keys):
            self.queried_replicas.append(list(keys))
            return {k: ReplicaLocation(self.transport_endpoint, 0x1000, 64) for k in keys}

        def batch_put_from(self, keys, buffer_ptrs, sizes, *, prefer_local=None):
            return [0] * len(keys)

        def publish_peer(self, rpc_addr, epoch_hi, epoch_lo, *, data_endpoint=""):
            pass

        def resolve_peer(self, transport_endpoint, *, refresh=False):
            return None

        def invalidate_peer(self, transport_endpoint):
            pass

        def close(self):
            pass

    client = _CustomStoreClient()
    assert isinstance(client, StoreClient)
    fake_transport = SimpleNamespace(
        packer_max_pages=8,
        tp_size=1,
        tp_rank=0,
        receiver_endpoint=client.transport_endpoint,
        source_epoch=SimpleNamespace(hi=1, lo=2),
        rpc_addr="",
        rpc_bind_host="0.0.0.0",
        pack_pages=lambda *_args, **_kw: ([], []),
        remaining_bandwidth=lambda: 1 << 40,
        runtime=SimpleNamespace(),
    )

    with RivusCache(
        [kv_pool, mamba_pool],
        store_client=client,
        transport=fake_transport,  # type: ignore[arg-type]
    ) as cache:
        for k in ("k0", "k1", "k2", "k3"):
            client.existing.add(cache.format_key("kv", k))
        for m in ("m1", "m3"):
            client.existing.add(cache.format_key("mamba", m))

        res = cache.lookup(
            "r-hybrid",
            {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m0", "m1", "m2", "m3"]},
            hit_policies={"kv": "all_pages", "mamba": "trailing_pages"},
            trailing_windows={"mamba": 1},
        )
        assert res == [2, 4]
        cache._pending_lookups["r-hybrid"].replicas_future.result(timeout=5.0)
        assert client.queried_replicas == [
            [
                cache.format_key("kv", "k0"),
                cache.format_key("kv", "k1"),
                cache.format_key("kv", "k2"),
                cache.format_key("kv", "k3"),
                cache.format_key("mamba", "m1"),
                cache.format_key("mamba", "m3"),
            ]
        ]

        with pytest.raises(KeyError, match="unknown pool"):
            cache.lookup(
                "r-bad",
                {"kv": ["k0"], "mamba": ["m0"]},
                hit_policies={"typo": "trailing_pages"},
            )
        with pytest.raises(KeyError, match="unknown pool"):
            cache.lookup(
                "r-bad",
                {"kv": ["k0"], "mamba": ["m0"]},
                trailing_windows={"typo": 2},
            )
        with pytest.raises(ValueError, match="invalid hit_policy"):
            cache.lookup(
                "r-bad",
                {"kv": ["k0"], "mamba": ["m0"]},
                hit_policies={"mamba": "bogus"},  # type: ignore[dict-item]
            )
        with pytest.raises(ValueError, match="trailing window"):
            cache.lookup(
                "r-bad",
                {"kv": ["k0"], "mamba": ["m0"]},
                hit_policies={"mamba": "trailing_pages"},
                trailing_windows={"mamba": 0},
            )


def test_custom_store_client_replica_leases_and_per_pool_load_keys():
    """Verify ReplicaLease release across all lifecycle/error paths and per-pool LoadRequest.keys."""
    import gc
    from types import SimpleNamespace

    from rivus.store_client import ReplicaLease, ReplicaLocation, StoreClient

    # LoadRequest enforces mutual exclusion between hit_pages and keys.
    with pytest.raises(ValueError, match="exactly one"):
        LoadRequest("r-none")
    with pytest.raises(ValueError, match="exactly one"):
        LoadRequest("r-both", hit_pages=1, dst_token_indices={}, keys={"kv": ["k0"]})

    kv_pool = KVPoolSpec(
        "kv",
        [KVBuffer([torch.zeros((16, 16), dtype=torch.uint8)], {0: 0}, rows_per_page=4)],
        page_tokens=4,
        num_layers=1,
    )
    mamba_pool = KVPoolSpec(
        "mamba",
        [KVBuffer([torch.zeros((8, 32), dtype=torch.uint8)], {0: 0}, rows_per_page=1)],
        page_tokens=1,
        num_layers=1,
    )
    kv_obj_bytes = 4 * 16
    mamba_obj_bytes = 1 * 32

    class _TrackingLease:
        def __init__(self, tag: int) -> None:
            self.tag = tag
            self.release_count = 0

        def release(self) -> None:
            self.release_count += 1

    class _LeasedStoreClient:
        transport_endpoint = "127.0.0.1:16639"

        def __init__(self) -> None:
            self.replicas: dict[str, ReplicaLocation] = {}
            self.leases: list[_TrackingLease] = []
            self.acquire_gate: threading.Event | None = None
            self.acquire_entered: threading.Event | None = None

        def batch_exists(self, keys):
            return [k in self.replicas for k in keys]

        def lookup_replicas(self, keys):
            return {k: self.replicas[k] for k in keys if k in self.replicas}

        def acquire_replicas(self, keys):
            if self.acquire_entered is not None:
                self.acquire_entered.set()
            if self.acquire_gate is not None:
                self.acquire_gate.wait(timeout=5.0)
            lease = _TrackingLease(len(self.leases))
            self.leases.append(lease)
            return self.lookup_replicas(keys), lease

        def batch_put_from(self, keys, buffer_ptrs, sizes, *, prefer_local=None):
            return [0] * len(keys)

        def publish_peer(self, rpc_addr, epoch_hi, epoch_lo, *, data_endpoint=""):
            pass

        def resolve_peer(self, transport_endpoint, *, refresh=False):
            return None

        def invalidate_peer(self, transport_endpoint):
            pass

        def close(self):
            pass

    class _FakeLoadHandle:
        pass

    started_calls: list[tuple[Any, dict[str, torch.Tensor]]] = []
    fail_next_start = False

    class _FakeTransport:
        packer_max_pages = 8
        tp_size = 1
        tp_rank = 0
        receiver_endpoint = "127.0.0.1:16639"
        source_epoch = SimpleNamespace(hi=1, lo=2)
        rpc_addr = ""
        rpc_bind_host = "0.0.0.0"
        runtime = SimpleNamespace()

        def pack_pages(self, *_args, **_kw):
            return [], []

        def remaining_bandwidth(self):
            return 1 << 40

        def start_load(self, sources, dst_indices, batch_meta=None):
            if fail_next_start:
                raise RuntimeError("injected start_load failure")
            started_calls.append((sources, dst_indices))
            return _FakeLoadHandle()

        def finish_load(self, handle):
            pass

    client = _LeasedStoreClient()
    assert isinstance(client, StoreClient)
    assert isinstance(_TrackingLease(0), ReplicaLease)
    fake_transport = _FakeTransport()

    cache = RivusCache(
        [kv_pool, mamba_pool],
        store_client=client,
        transport=fake_transport,  # type: ignore[arg-type]
    )
    # Stub _build_load_sources so lease lifecycle tests run even without rivus._C compiled.
    built_stashed: list[Any] = []

    def _stub_build_sources(stashed):
        built_stashed.append(stashed)
        return [], []

    cache._build_load_sources = _stub_build_sources  # type: ignore[method-assign]

    for idx, k in enumerate(("k0", "k1", "k2", "k3")):
        client.replicas[cache.format_key("kv", k)] = ReplicaLocation(
            client.transport_endpoint, 0x1000 + idx * 0x100, kv_obj_bytes
        )
    for idx, m in enumerate(("m1", "m3")):
        client.replicas[cache.format_key("mamba", m)] = ReplicaLocation(
            client.transport_endpoint, 0x9000 + idx * 0x100, mamba_obj_bytes
        )

    policies = {"kv": "all_pages", "mamba": "trailing_pages"}

    # 1) Normal lookup -> batched per-pool LoadRequest.from_keys -> finish_load releases leases.
    assert (
        cache.lookup(
            "r-a",
            {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m0", "m1", "m2", "m3"]},
            hit_policies=policies,
        )
        == [2, 4]
    )
    # Using hit_pages without explicit keys after a trailing_pages lookup must fail without popping.
    with pytest.raises(ValueError, match="requires explicit LoadRequest.keys"):
        cache.start_load(
            [
                LoadRequest(
                    "r-a",
                    hit_pages=2,
                    dst_token_indices={
                        "kv": torch.arange(8, dtype=torch.int64),
                        "mamba": torch.arange(2, dtype=torch.int64),
                    },
                )
            ]
        )
    assert "r-a" in cache._pending_lookups

    assert (
        cache.lookup(
            "r-b",
            {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m0", "m1", "m2", "m3"]},
            hit_policies=policies,
        )
        == [2, 4]
    )
    assert (
        cache.lookup(
            "r-zero",
            {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]},
            hit_policies=policies,
        )
        == [2]
    )
    # Wait for r-zero's lease to acquire so we prove empty keys releases it.
    cache._pending_lookups["r-zero"].replicas_future.result(timeout=5.0)

    h = cache.start_load(
        [
            LoadRequest.from_keys(
                "r-a",
                {"kv": ["k0", "k1"], "mamba": ["m1"]},
                {
                    "kv": torch.arange(8, dtype=torch.int64),
                    "mamba": torch.tensor([3], dtype=torch.int64),
                },
            ),
            LoadRequest.from_keys("r-zero", {"kv": [], "mamba": []}, {}),
            LoadRequest.from_keys(
                "r-b",
                # Sparse non-contiguous kv keys (k0, k3) + mamba checkpoint m3.
                {"kv": ["k0", "k3"], "mamba": ["m3"]},
                {
                    "kv": torch.arange(8, 16, dtype=torch.int64),
                    "mamba": torch.tensor([7], dtype=torch.int64),
                },
            ),
        ]
    )
    # r-zero's lease was released immediately; r-a and r-b leases remain pinned during load.
    assert [ls.release_count for ls in client.leases] == [0, 0, 1]
    assert started_calls[-1][1]["kv"].numel() == 16
    assert started_calls[-1][1]["mamba"].tolist() == [3, 7]

    # When rivus._C is available, verify real _build_load_sources builds independent page_cursors.
    try:
        from rivus import _C as _rivus_c
    except ImportError:
        _rivus_c = None
    if _rivus_c is not None:
        sources, _ = RivusCache._build_load_sources(cache, built_stashed[-1])
        assert len(sources) == 1
        assert sources[0].dst_page_positions == {0: [0, 1, 2, 3], 1: [0, 1]}
        assert sources[0].pages.layout.components[0].addrs == [0x1000, 0x1100, 0x1000, 0x1300]
        assert sources[0].pages.layout.components[1].addrs == [0x9000, 0x9100]

    cache.finish_load(h)
    assert [ls.release_count for ls in client.leases] == [1, 1, 1]

    # 2) cancel_lookup releases lease both after completion and while in-flight.
    assert (
        cache.lookup("r-done", {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]}, hit_policies=policies)
        == [2]
    )
    cache._pending_lookups["r-done"].replicas_future.result(timeout=5.0)
    cache.cancel_lookup("r-done")
    assert client.leases[-1].release_count == 1

    entered = threading.Event()
    gate = threading.Event()
    client.acquire_entered = entered
    client.acquire_gate = gate
    assert (
        cache.lookup(
            "r-inflight", {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]}, hit_policies=policies
        )
        == [2]
    )
    assert entered.wait(timeout=5.0)
    cache.cancel_lookup("r-inflight")
    gate.set()
    client.acquire_entered = None
    client.acquire_gate = None
    # Wait for the single-worker executor to finish the cancelled callback by submitting a barrier.
    assert (
        cache.lookup("r-sup", {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]}, hit_policies=policies)
        == [2]
    )
    cache._pending_lookups["r-sup"].replicas_future.result(timeout=5.0)
    assert client.leases[-2].release_count == 1  # r-inflight lease released via done-callback

    # 3) Superseded lookup for same request_id releases prior lease.
    prev_sup_lease = client.leases[-1]
    assert (
        cache.lookup("r-sup", {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]}, hit_policies=policies)
        == [2]
    )
    assert prev_sup_lease.release_count == 1
    cache._pending_lookups["r-sup"].replicas_future.result(timeout=5.0)

    # 4) Transport start_load failure releases acquired lease immediately.
    fail_next_start = True
    with pytest.raises(RuntimeError, match="injected start_load failure"):
        cache.start_load(
            [
                LoadRequest.from_keys(
                    "r-sup",
                    {"kv": ["k0", "k1"], "mamba": ["m1"]},
                    {
                        "kv": torch.arange(8, dtype=torch.int64),
                        "mamba": torch.tensor([1], dtype=torch.int64),
                    },
                )
            ]
        )
    fail_next_start = False
    assert client.leases[-1].release_count == 1

    # 5) close() releases dropped-handle leases (strong ref), active handles, and pending lookups.
    assert (
        cache.lookup("r-dropped", {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]}, hit_policies=policies)
        == [2]
    )
    cache.start_load(
        [
            LoadRequest.from_keys(
                "r-dropped",
                {"kv": ["k0", "k1"], "mamba": ["m1"]},
                {
                    "kv": torch.arange(8, dtype=torch.int64),
                    "mamba": torch.tensor([2], dtype=torch.int64),
                },
            )
        ]
    )
    gc.collect()
    assert (
        cache.lookup("r-active", {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]}, hit_policies=policies)
        == [2]
    )
    active_h = cache.start_load(
        [
            LoadRequest.from_keys(
                "r-active",
                {"kv": ["k0", "k1"], "mamba": ["m1"]},
                {
                    "kv": torch.arange(8, dtype=torch.int64),
                    "mamba": torch.tensor([2], dtype=torch.int64),
                },
            )
        ]
    )
    assert (
        cache.lookup("r-pending", {"kv": ["k0", "k1"], "mamba": ["m0", "m1"]}, hit_policies=policies)
        == [2]
    )
    cache._pending_lookups["r-pending"].replicas_future.result(timeout=5.0)

    cache.close()
    assert all(ls.release_count == 1 for ls in client.leases)
    # Post-close finish_load must not double-release.
    cache.finish_load(active_h)
    assert all(ls.release_count == 1 for ls in client.leases)


def test_sglang_linker_trailing_pages_lookup_and_heterogeneous_load():
    """Verify RivusDirectLinker forwards hit_policy/trailing_window and heterogeneous per-pool keys."""
    from types import SimpleNamespace
    from unittest.mock import patch as _patch

    from examples.sglang.rivus_linker import RivusDirectLinker

    kv_comp = [torch.zeros((16, 64), dtype=torch.uint8)]
    mamba_comp = [torch.zeros((8, 128), dtype=torch.uint8)]
    pool_group = SimpleNamespace(
        num_layers=1,
        entries=[
            SimpleNamespace(
                name="kv",
                components=[kv_comp],
                layer_mapping={0: 0},
                page_size=4,
                _row_span=4,
                indices_from_pool="kv",
                _index_mapper=None,
                tp_replicated=False,
            ),
            SimpleNamespace(
                name="mamba",
                components=[mamba_comp],
                layer_mapping={0: 0},
                page_size=1,
                _row_span=1,
                indices_from_pool="mamba",
                _index_mapper=None,
                tp_replicated=False,
            ),
        ],
    )

    recorded_lookups: list[tuple[str, dict[str, list[str]], dict[str, str], Any]] = []
    recorded_loads: list[list[LoadRequest]] = []

    class _FakeHybridCache:
        def lookup(self, rid, keys, *, hit_policies=None, trailing_windows=None):
            recorded_lookups.append((rid, keys, hit_policies or {}, trailing_windows))
            return [2, 4]

        def start_load(self, requests):
            recorded_loads.append(list(requests))
            return "hybrid-handle"

        def wait_layer(self, handle, layer):
            pass

        def finish_load(self, handle):
            pass

        def cancel_lookup(self, rid):
            pass

        def close(self):
            pass

    params = SimpleNamespace(
        page_size=4,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: SimpleNamespace()),
        req_to_token_pool=SimpleNamespace(register_layer_transfer_counter=lambda _c: None),
    )

    with _patch(
        "examples.sglang.rivus_linker._try_resolve_hybrid_pool_group", return_value=pool_group
    ):
        linker = RivusDirectLinker(
            SimpleNamespace(tp_size=1, model_path="qwen3.5"),
            params,
            components={"kv", "mamba"},
            cache=_FakeHybridCache(),
            extra_config={},
        )

    # 1) lookup forwards explicit trailing_pages + trailing_window to cache.lookup.
    bounds = linker.lookup(
        "req-mamba",
        [
            SimpleNamespace(name="kv", keys=["k0", "k1", "k2", "k3"], hit_policy="all_pages"),
            SimpleNamespace(
                name="mamba",
                keys=["m_end"],
                hit_policy="trailing_pages",
                trailing_window=1,
            ),
        ],
    )
    assert bounds == [2, 4]
    assert recorded_lookups == [
        (
            "req-mamba",
            {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m_end"]},
            {"kv": "all_pages", "mamba": "trailing_pages"},
            {"mamba": 1},
        )
    ]

    # 2) load accepts heterogeneous key counts (4 KV pages + 1 Mamba slot) via LoadRequest.from_keys.
    assert linker.load(
        "req-mamba",
        [
            SimpleNamespace(
                name="kv",
                keys=["k0", "k1", "k2", "k3"],
                device_indices=torch.arange(16, dtype=torch.int64),
            ),
            SimpleNamespace(
                name="mamba",
                keys=["m_end"],
                device_indices=torch.tensor([5], dtype=torch.int64),
            ),
        ],
    )
    cidx = linker.start_layer_wise_loading()
    assert cidx == 0
    assert len(recorded_loads) == 1 and len(recorded_loads[0]) == 1
    req = recorded_loads[0][0]
    assert req.request_id == "req-mamba"
    assert req.hit_pages is None
    assert req.keys == {"kv": ["k0", "k1", "k2", "k3"], "mamba": ["m_end"]}
    assert req.dst_token_indices["kv"].numel() == 16
    assert req.dst_token_indices["mamba"].tolist() == [5]
    assert linker.finish_layer_wise_loading(cidx) is True
    linker.close()

    # 3) --page-size 1 KV-only model without explicit hit_policy stays "all_pages" (not trailing).
    kv_only = SimpleNamespace(
        k_buffer=[torch.zeros((8, 16), dtype=torch.uint8)],
        v_buffer=[torch.zeros((8, 16), dtype=torch.uint8)],
    )
    ps1_lookups: list[dict[str, str]] = []

    class _PS1Cache:
        def lookup(self, rid, keys, *, hit_policies=None, trailing_windows=None):
            ps1_lookups.append(dict(hit_policies or {}))
            return [1, 2]

        def close(self):
            pass

    ps1_params = SimpleNamespace(
        page_size=1,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: kv_only),
    )
    ps1_linker = RivusDirectLinker(
        SimpleNamespace(tp_size=1, model_path="demo"),
        ps1_params,
        cache=_PS1Cache(),
        extra_config={},
    )
    assert ps1_linker.lookup("r-ps1", [SimpleNamespace(name="kv", keys=["k0", "k1"])]) == [1, 2]
    assert ps1_lookups == [{"kv": "all_pages"}]
    ps1_linker.close()

    # 4) SGLang SWA TRAILING_PAGES without trailing_window infers window from len(keys) and
    #    expands suffix keys to full kv keys so partial hits are discovered; Mamba keeps window=1.
    swa_pool_group = SimpleNamespace(
        num_layers=1,
        entries=[
            SimpleNamespace(
                name="kv",
                components=[kv_comp],
                layer_mapping={0: 0},
                page_size=4,
                _row_span=4,
                indices_from_pool="kv",
                _index_mapper=None,
                tp_replicated=False,
            ),
            SimpleNamespace(
                name="swa",
                components=[kv_comp],
                layer_mapping={0: 0},
                page_size=4,
                _row_span=4,
                indices_from_pool="swa",
                _index_mapper=None,
                tp_replicated=False,
            ),
        ],
    )
    swa_lookups: list[tuple[dict[str, list[str]], dict[str, int] | None]] = []

    class _SWACache:
        def lookup(self, rid, keys, *, hit_policies=None, trailing_windows=None):
            swa_lookups.append((keys, trailing_windows))
            return [2]

        def close(self):
            pass

    with _patch(
        "examples.sglang.rivus_linker._try_resolve_hybrid_pool_group", return_value=swa_pool_group
    ):
        swa_linker = RivusDirectLinker(
            SimpleNamespace(tp_size=1, model_path="swa-demo"),
            params,
            components={"kv", "swa"},
            cache=_SWACache(),
            extra_config={},
        )
    # Long prompt: SWA sends last 2 keys of 4-page KV tail -> expands to full 4 keys with window=2.
    swa_linker.lookup(
        "r-swa-long",
        [
            SimpleNamespace(name="kv", keys=["k0", "k1", "k2", "k3"], hit_policy="all_pages"),
            SimpleNamespace(name="swa", keys=["k2", "k3"], hit_policy="trailing_pages"),
        ],
    )
    # Short prompt: len(kv) == len(swa) == 2 <= window -> window stays 2 (not 1).
    swa_linker.lookup(
        "r-swa-short",
        [
            SimpleNamespace(name="kv", keys=["k0", "k1"], hit_policy="all_pages"),
            SimpleNamespace(name="swa", keys=["k0", "k1"], hit_policy="trailing_pages"),
        ],
    )
    assert swa_lookups == [
        ({"kv": ["k0", "k1", "k2", "k3"], "swa": ["k0", "k1", "k2", "k3"]}, {"swa": 2}),
        ({"kv": ["k0", "k1"], "swa": ["k0", "k1"]}, {"swa": 2}),
    ]
    swa_linker.close()

    # 5) Plain Prefill CP promotion (promoted_by_cp=True) promotes hybrid entry tp_replicated=False.
    from examples.sglang.rivus_linker import _bindings_from_pool_group, _ShardTopology

    cp_topo = _ShardTopology(
        group=None, rank=0, size=4, rank_replicated=True, namespace_suffix="pp0", promoted_by_cp=True
    )
    cp_bindings = _bindings_from_pool_group(swa_pool_group, shard_topo=cp_topo, sharding_mode="auto")
    assert all(b.spec.rank_replicated is True for b in cp_bindings)


def test_rivus_cache_injected_transport_close_drains_before_lease_and_clamps_packer_cap():
    """Verify drain-before-release on injected transport close, start_load/close race, and cap clamp."""
    from types import SimpleNamespace

    from rivus.store_client import ReplicaLocation

    pool = KVPoolSpec(
        "kv",
        [KVBuffer([torch.zeros((16, 16), dtype=torch.uint8)], {0: 0}, rows_per_page=4)],
        page_tokens=4,
        num_layers=1,
    )
    events: list[str] = []

    class _Lease:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def release(self) -> None:
            events.append(f"release:{self.tag}")

    class _Store:
        transport_endpoint = "127.0.0.1:16639"

        def __init__(self) -> None:
            self.counter = 0

        def batch_exists(self, keys):
            return [True] * len(keys)

        def lookup_replicas(self, keys):
            return {k: ReplicaLocation(self.transport_endpoint, 0x1000, 64) for k in keys}

        def acquire_replicas(self, keys):
            self.counter += 1
            return self.lookup_replicas(keys), _Lease(f"L{self.counter}")

        def batch_put_from(self, keys, buffer_ptrs, sizes, *, prefer_local=None):
            return [0] * len(keys)

        def publish_peer(self, rpc_addr, epoch_hi, epoch_lo, *, data_endpoint=""):
            pass

        def resolve_peer(self, transport_endpoint, *, refresh=False):
            return None

        def invalidate_peer(self, transport_endpoint):
            pass

        def close(self):
            pass

    close_during_start = False

    class _Tx:
        packer_max_pages = 16
        tp_size = 1
        tp_rank = 0
        receiver_endpoint = "127.0.0.1:16639"
        source_epoch = SimpleNamespace(hi=1, lo=2)
        rpc_addr = ""
        rpc_bind_host = "0.0.0.0"
        runtime = SimpleNamespace()
        cache_ref: Any = None

        def packer_pool_max_pages(self, _pool_name: str) -> int:
            return 16

        def pack_pages(self, *_args, **_kw):
            return [], []

        def remaining_bandwidth(self):
            return 1 << 40

        def start_load(self, _sources, _dst, _meta=None):
            h = object()
            if close_during_start and self.cache_ref is not None:
                self.cache_ref.close()
            return h

        def cancel_load(self, _handle):
            events.append("cancel_load")

        def finish_load(self, _handle):
            events.append("finish_load")

    # 1) Smaller RivusCache packer_max_pages clamps injected transport's packer_pool_max_pages,
    #    and close() cancels + drains active handles BEFORE releasing active leases.
    tx = _Tx()
    cache = RivusCache([pool], packer_max_pages=4, store_client=_Store(), transport=tx)  # type: ignore[arg-type]
    assert cache._offloader is not None
    assert cache._offloader._max_pages_per_pool == {"kv": 4}
    cache._build_load_sources = lambda _stashed: ([], [])  # type: ignore[method-assign]

    assert cache.lookup("r1", ["k0"]) == [1]
    cache.start_load([LoadRequest("r1", 1, torch.arange(4, dtype=torch.int64))])
    cache.close()
    assert events == ["cancel_load", "finish_load", "release:L1"]

    # 2) Concurrent close() during start_load drains handle, releases lease, and raises closed error.
    events.clear()
    tx2 = _Tx()
    cache2 = RivusCache([pool], store_client=_Store(), transport=tx2)  # type: ignore[arg-type]
    tx2.cache_ref = cache2
    cache2._build_load_sources = lambda _stashed: ([], [])  # type: ignore[method-assign]
    assert cache2.lookup("r2", ["k0"]) == [1]
    close_during_start = True
    with pytest.raises(RuntimeError, match="closed"):
        cache2.start_load([LoadRequest("r2", 1, torch.arange(4, dtype=torch.int64))])
    assert events == ["cancel_load", "finish_load", "release:L1"]

    # 3) Lease-less local hit with borrowed transport + owned store drains before store.close().
    events.clear()
    close_during_start = False

    class _NoLeaseOwnedStore(_Store):
        def acquire_replicas(self, keys):
            return self.lookup_replicas(keys), None

        def close(self):
            events.append("store_close")

    tx3 = _Tx()
    cache3 = RivusCache([pool], store_client=_NoLeaseOwnedStore(), transport=tx3)  # type: ignore[arg-type]
    cache3._owns_store_client = True
    cache3._build_load_sources = lambda _stashed: ([], [])  # type: ignore[method-assign]
    assert cache3.lookup("r3", ["k0"]) == [1]
    cache3.start_load([LoadRequest("r3", 1, torch.arange(4, dtype=torch.int64))])
    cache3.close()
    assert events == ["cancel_load", "finish_load", "store_close"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cache_elastic_tiny_ring_offload_and_split_load():
    """RivusCache offload + lookup + load succeeds when layer bytes exceed RingConfig slot."""
    pytest.importorskip("rivus._C")
    from tests.test_transport import _SimulatedGatherRuntime

    device = torch.device("cuda")
    num_layers, num_pages, page_tokens, row_bytes = 3, 10, 4, 128
    # Each page has 2 buffers (K+V) * 512 B = 1024 B/layer -> 10 pages = 10,240 B/layer.
    # Ring slot = 2048 B -> automatically splits each layer into 5 sub-layers of 2 pages!
    k_layers = [
        torch.randint(
            1, 250, (12 * page_tokens, row_bytes), dtype=torch.uint8, device=device
        )
        for _ in range(num_layers)
    ]
    v_layers = [
        torch.randint(
            1, 250, (12 * page_tokens, row_bytes), dtype=torch.uint8, device=device
        )
        for _ in range(num_layers)
    ]
    truth_k = [t.clone() for t in k_layers]
    truth_v = [t.clone() for t in v_layers]
    mapping = {i: i for i in range(num_layers)}
    pool = KVPoolSpec(
        name="kv",
        buffers=[KVBuffer(k_layers, mapping, page_tokens), KVBuffer(v_layers, mapping, page_tokens)],
        page_tokens=page_tokens,
        num_layers=num_layers,
    )

    fake_te = _FakeTransferEngine(rpc_port=18820)
    fake_mc = _InMemoryMooncakeStore("127.0.0.1:18821", "127.0.0.1:18820")
    cfg = MooncakeStoreConfig(master_server_address="127.0.0.1:50051", local_hostname="127.0.0.1")
    control = MooncakeStoreClient(cfg, transfer_engine=fake_te, store=fake_mc)
    sim_rt = _SimulatedGatherRuntime()

    with (
        RivusTransport(
            [pool],
            nic="mlx5_0",
            runtime=sim_rt,
            start_rpc_server=False,
            receiver_endpoint=control.transport_endpoint,
            ring_config=RingConfig(ring_bytes=4096, ring_slots=2, max_sources=2),
            packer_max_pages=4,
        ) as tx,
        RivusCache(
            [pool],
            cfg,
            nic="mlx5_0",
            namespace="elastic",
            store_client=control,
            transport=tx,
        ) as cache,
    ):
        keys = [f"elastic-p{i}" for i in range(num_pages)]
        src_ids = torch.arange(num_pages, dtype=torch.int64, device=device)
        off_h = cache.offload("kv", keys, src_ids)
        assert off_h.wait(timeout_s=10.0) and off_h.ok

        # Zero GPU KV pools, then reload through the tiny 4 KiB receive ring.
        for layer in range(num_layers):
            k_layers[layer].zero_()
            v_layers[layer].zero_()
        torch.cuda.synchronize()

        assert cache.lookup("req-elastic", keys)[-1] == num_pages
        dst_tokens = torch.arange(num_pages * page_tokens, dtype=torch.int64, device=device)
        load_h = cache.start_load([LoadRequest("req-elastic", num_pages, dst_tokens)])
        assert load_h._schedule.is_split is True
        assert load_h._schedule.num_virtual_layers == num_layers * 5
        for layer in range(num_layers):
            cache.wait_layer(load_h, layer)
        cache.finish_load(load_h)
        torch.cuda.synchronize()

    for layer in range(num_layers):
        assert torch.equal(
            k_layers[layer][: num_pages * page_tokens], truth_k[layer][: num_pages * page_tokens]
        )
        assert torch.equal(
            v_layers[layer][: num_pages * page_tokens], truth_v[layer][: num_pages * page_tokens]
        )
