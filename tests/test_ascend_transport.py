"""End-to-end Ascend 950DT RivusTransport tests (URMA + HBM doorbell + HCCL + PD)."""

from __future__ import annotations

import os
import socket
import time

import pytest
import torch
import torch.multiprocessing as mp

from rivus import (
    ForwardBatchMeta,
    KVBuffer,
    KVPoolSpec,
    PDLayerSignal,
    RatePolicy,
    RingConfig,
    RivusTransport,
    create_ascend_urma_backend,
)


def _require_ascend(min_devices: int = 1) -> None:
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU required")
    if npu_mod.device_count() < min_devices:
        pytest.skip(f"requires at least {min_devices} Ascend NPUs")
    from rivus import _C

    if not hasattr(_C, "create_ascend_urma_backend"):
        pytest.skip("rivus._C built without RIVUS_WITH_ASCEND_URMA")


class _RecordingRatePolicy(RatePolicy):
    def __init__(self, initial_bps: int, updated_bps: int) -> None:
        self._initial = initial_bps
        self._updated = updated_bps
        self.calls: list[tuple[float, float, float]] = []

    def initial_bytes_per_sec(self) -> int:
        return self._initial

    def compute_load_rates(
        self,
        batch_meta: ForwardBatchMeta,
        remaining_layer_bytes: list[list[int]],
        first_layer_ms: float,
        startup_wait_ms: float,
        ring_slots: int,
        restore_ms: float,
    ) -> list[int] | None:
        self.calls.append((first_layer_ms, startup_wait_ms, restore_ms))
        return [self._updated for _ in remaining_layer_bytes]


def _make_kv_pool(
    dev: torch.device,
    *,
    num_layers: int,
    num_pages: int,
    page_tokens: int,
    row_bytes: int,
    sharding: str = "replicated",
) -> tuple[KVPoolSpec, list[torch.Tensor]]:
    tensors = [
        torch.zeros((num_pages * page_tokens, row_bytes), dtype=torch.uint8, device=dev)
        for _ in range(num_layers)
    ]
    buf = KVBuffer(
        layer_tensors=tensors,
        layer_mapping={i: i for i in range(num_layers)},
        rows_per_page=page_tokens,
    )
    return (
        KVPoolSpec(
            name="kv",
            buffers=[buf],
            page_tokens=page_tokens,
            num_layers=num_layers,
            sharding_mode=sharding,
        ),
        tensors,
    )


def _build_local_source_pages(
    source_host_buf: torch.Tensor,
    *,
    num_layers: int,
    num_pages: int,
    page_bytes: int,
    source_rpc_addr: str = "local",
):
    from rivus import _C

    page_obj_bytes = num_layers * page_bytes
    base_ptr = source_host_buf.data_ptr()
    comp = _C.ComponentPages()
    comp.object_bytes = page_obj_bytes
    comp.addrs = [base_ptr + p * page_obj_bytes for p in range(num_pages)]

    layer_layouts = []
    for layer in range(num_layers):
        slc = _C.ComponentSlice()
        slc.component = 0
        slc.source_offset_bytes = layer * page_bytes
        slc.slice_bytes = page_bytes
        slc.row_bytes = page_bytes
        slc.source_stride_bytes = page_bytes
        ll = _C.KVLayerLayout()
        ll.slices = [slc]
        layer_layouts.append(ll)

    layout = _C.GatherLayout()
    layout.components = [comp]
    layout.layer_layouts = layer_layouts

    src = _C.SourcePages()
    src.source_rpc_addr = source_rpc_addr
    src.layout = layout
    return src


@pytest.mark.parametrize("doorbell_mode", ["device", "host"])
def test_ascend_prefix_load_credit_wrap_and_rate_policy(doorbell_mode: str):
    """Verify RivusTransport prefix load on Ascend 950DT with credit wrap and dynamic RatePolicy."""
    _require_ascend(1)
    dev = torch.device("npu", 0)
    torch.npu.set_device(dev)

    num_layers = 8
    page_tokens = 4
    row_bytes = 4096
    page_bytes = page_tokens * row_bytes  # 16 KiB/page -> 128 KiB/layer (8 pages)
    pool_pages = 16
    load_pages = 8

    pool, dst_layers = _make_kv_pool(
        dev,
        num_layers=num_layers,
        num_pages=pool_pages,
        page_tokens=page_tokens,
        row_bytes=row_bytes,
    )
    # Start throttled (2 MB/s with 64 KiB burst) so layers 1..7 remain in flight when layer 0
    # finishes, then let RatePolicy boost to 50 GB/s and verify dynamic rate control fires.
    policy = _RecordingRatePolicy(
        initial_bps=2_000_000,
        updated_bps=50_000_000_000,
    )
    from rivus import _C

    rt_cfg = _C.TransportRuntimeConfig()
    rt_cfg.rate.enabled = True
    rt_cfg.rate.burst_bytes = 64 * 1024

    backend = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")
    ring_cfg = RingConfig(
        ring_bytes=4 * 1024 * 1024,
        ring_slots=2,  # Forces multi-wrap credit flow control (2 < 8 layers).
        max_pages=64,
        doorbell_mode=doorbell_mode,
    )

    # Host source buffer registered as a GatherPush source region.
    src_host = torch.randint(0, 256, (load_pages, num_layers, page_bytes), dtype=torch.uint8)
    src_flat = src_host.contiguous()

    with RivusTransport(
        [pool],
        backend=backend,
        runtime_config=rt_cfg,
        start_rpc_server=False,
        rate_policy=policy,
        ring_config=ring_cfg,
    ) as tx:
        assert tx.nic == "npu0"
        assert tx.receiver.doorbell_mode == doorbell_mode
        tx.runtime.register_source_region(src_flat.data_ptr(), src_flat.numel(), True)
        try:
            source_pages = _build_local_source_pages(
                src_flat,
                num_layers=num_layers,
                num_pages=load_pages,
                page_bytes=page_bytes,
            )
            page_slots = [13, 2, 9, 0, 15, 5, 11, 4]
            dst_token_indices = torch.tensor(
                [p * page_tokens + t for p in page_slots for t in range(page_tokens)],
                dtype=torch.int64,
                device=dev,
            )

            meta = ForwardBatchMeta(
                prefix_tokens=(load_pages * page_tokens,),
                extend_tokens=(16,),
                total_tokens=load_pages * page_tokens + 16,
            )
            handle = tx.start_load([source_pages], dst_token_indices, batch_meta=meta)
            try:
                for layer in range(num_layers):
                    tx.wait_layer(handle, layer)
                    if layer == 0:
                        tx.on_first_layer_begin(handle, meta)
                        time.sleep(0.002)
                        tx.on_first_layer_end(handle)
            finally:
                tx.finish_load(handle)

            assert handle.ok
            assert len(policy.calls) == 1
            first_layer_ms, startup_wait_ms, restore_ms = policy.calls[0]
            assert first_layer_ms > 0.0
            assert startup_wait_ms > 0.0
            assert restore_ms > 0.0

            torch.npu.synchronize(dev)
            for layer in range(num_layers):
                layer_cpu = dst_layers[layer].cpu()
                for p_idx, slot in enumerate(page_slots):
                    actual = layer_cpu[slot * page_tokens : (slot + 1) * page_tokens].reshape(-1)
                    expected = src_host[p_idx, layer]
                    torch.testing.assert_close(actual, expected)
        finally:
            tx.runtime.unregister_source_region(src_flat.data_ptr())


def test_ascend_device_doorbell_cancel_unblocks_cleanly():
    """Verify cancelling a device-doorbell load unblocks wait_doorbell without hanging."""
    _require_ascend(1)
    dev = torch.device("npu", 0)
    torch.npu.set_device(dev)

    num_layers = 6
    page_tokens = 4
    row_bytes = 128
    page_bytes = page_tokens * row_bytes
    pool, _ = _make_kv_pool(
        dev,
        num_layers=num_layers,
        num_pages=8,
        page_tokens=page_tokens,
        row_bytes=row_bytes,
    )
    backend = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")

    # Fake RPC client that accepts start_gather_push_session but never writes any doorbells,
    # forcing NPU wait_doorbell(layer=0) to spin until cancel_load unblocks it via _abort_stream.
    class _StalledSourceClient:
        def __init__(self) -> None:
            self.ended: list[int] = []

        def start_gather_push_session(self, _req):
            return type("_Reply", (), {"session_id": 77})()

        def end_session(self, sid: int) -> None:
            self.ended.append(sid)

        def close(self) -> None:
            pass

    stalled = _StalledSourceClient()
    src_host = torch.zeros((2, num_layers, page_bytes), dtype=torch.uint8)

    with RivusTransport(
        [pool],
        backend=backend,
        start_rpc_server=False,
        ring_config=RingConfig(
            ring_bytes=1024 * 1024,
            ring_slots=2,
            max_pages=16,
            doorbell_mode="device",
            transfer_timeout_s=5.0,
        ),
        rpc_client_factory=lambda _addr: stalled,
    ) as tx:
        src = _build_local_source_pages(
            src_host,
            num_layers=num_layers,
            num_pages=2,
            page_bytes=page_bytes,
            source_rpc_addr="stalled:1",
        )
        dst_idx = torch.arange(2 * page_tokens, dtype=torch.int64, device=dev)
        handle = tx.start_load([src], dst_idx)
        tx.wait_layer(handle, 0)
        time.sleep(0.02)  # wait_doorbell(0) is actively spinning on NPU.
        tx.cancel_load(handle)
        tx.finish_load(handle)
        assert handle.cancelled
        assert handle.error is None
        assert not tx.receiver.quarantined
        assert stalled.ended == [77]


def test_ascend_device_doorbell_source_error_skips_kv_scatter():
    """Verify source-published DOORBELL_ERROR aborts cleanly without corrupting KV tensors."""
    _require_ascend(1)
    dev = torch.device("npu", 0)
    torch.npu.set_device(dev)

    num_layers = 6
    page_tokens = 4
    row_bytes = 128
    page_bytes = page_tokens * row_bytes
    pool, dst_layers = _make_kv_pool(
        dev, num_layers=num_layers, num_pages=8, page_tokens=page_tokens, row_bytes=row_bytes
    )
    backend = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")

    class _ErrorSourceClient:
        def __init__(self) -> None:
            self.ended: list[int] = []
            self._ring_desc = None

        def start_gather_push_session(self, req):
            # Simulate source aborting at layer 0 by publishing DOORBELL_ERROR (-1) into HBM.
            self._ring_desc = req.target_ring
            return type("_Reply", (), {"session_id": 88})()

        def end_session(self, sid: int) -> None:
            self.ended.append(sid)

        def close(self) -> None:
            pass

    err_client = _ErrorSourceClient()
    src_host = torch.zeros((2, num_layers, page_bytes), dtype=torch.uint8)

    with RivusTransport(
        [pool],
        backend=backend,
        start_rpc_server=False,
        ring_config=RingConfig(
            ring_bytes=1024 * 1024,
            ring_slots=2,
            max_pages=16,
            doorbell_mode="device",
            transfer_timeout_s=5.0,
        ),
        rpc_client_factory=lambda _addr: err_client,
    ) as tx:
        # Poison the receive ring with non-zero bytes so any unguarded scatter would corrupt KV.
        tx.receiver._ring.fill_(0xAB)
        torch.npu.synchronize(dev)

        src = _build_local_source_pages(
            src_host,
            num_layers=num_layers,
            num_pages=2,
            page_bytes=page_bytes,
            source_rpc_addr="errsrc:1",
        )
        dst_idx = torch.arange(2 * page_tokens, dtype=torch.int64, device=dev)
        handle = tx.start_load([src], dst_idx)
        tx.wait_layer(handle, 0)
        # Publish DOORBELL_ERROR (-1) into HBM doorbells from a side stream (simulating source
        # URMA error broadcast) without setting abort_flag from host — wait_doorbell must set it.
        side = torch.npu.Stream(device=dev)
        with torch.npu.stream(side):
            tx.receiver._doorbell.flags_device[0, :num_layers].fill_(-1)
        side.synchronize()

        with pytest.raises(RuntimeError, match="DOORBELL_ERROR"):
            tx.finish_load(handle)

        torch.npu.synchronize(dev)
        for layer in range(num_layers):
            assert torch.all(dst_layers[layer].cpu() == 0)
        assert not tx.receiver.quarantined
        assert err_client.ended == [88]


def test_ascend_device_doorbell_timeout_and_multisource():
    """Verify device-doorbell timeout recovery and multi-source (2 sources) credit wrap."""
    _require_ascend(1)
    dev = torch.device("npu", 0)
    torch.npu.set_device(dev)

    num_layers = 6
    page_tokens = 4
    row_bytes = 256
    page_bytes = page_tokens * row_bytes
    pool, dst_layers = _make_kv_pool(
        dev, num_layers=num_layers, num_pages=12, page_tokens=page_tokens, row_bytes=row_bytes
    )

    # 1. Timeout unblocks cleanly via _DeviceDoorbell.abort().
    class _SilentClient:
        def start_gather_push_session(self, _req):
            return type("_Reply", (), {"session_id": 99})()

        def end_session(self, _sid: int) -> None:
            pass

        def close(self) -> None:
            pass

    backend_t = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")
    src_zero = torch.zeros((2, num_layers, page_bytes), dtype=torch.uint8)
    with RivusTransport(
        [pool],
        backend=backend_t,
        start_rpc_server=False,
        ring_config=RingConfig(
            ring_bytes=1024 * 1024,
            ring_slots=2,
            max_pages=16,
            doorbell_mode="device",
            transfer_timeout_s=0.15,
        ),
        rpc_client_factory=lambda _addr: _SilentClient(),
    ) as tx:
        src = _build_local_source_pages(
            src_zero,
            num_layers=num_layers,
            num_pages=2,
            page_bytes=page_bytes,
            source_rpc_addr="silent:1",
        )
        handle = tx.start_load([src], torch.arange(2 * page_tokens, dtype=torch.int64, device=dev))
        with pytest.raises(TimeoutError):
            tx.finish_load(handle)
        assert not tx.receiver.quarantined

    # 2. Multi-source (2 local sources -> 6 total pages) with ring_slots=2 credit wrap.
    backend_m = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")
    src_a = torch.randint(0, 256, (3, num_layers, page_bytes), dtype=torch.uint8).contiguous()
    src_b = torch.randint(0, 256, (3, num_layers, page_bytes), dtype=torch.uint8).contiguous()
    with RivusTransport(
        [pool],
        backend=backend_m,
        start_rpc_server=False,
        ring_config=RingConfig(
            ring_bytes=2 * 1024 * 1024,
            ring_slots=2,
            max_pages=16,
            doorbell_mode="device",
        ),
    ) as tx:
        tx.runtime.register_source_region(src_a.data_ptr(), src_a.numel(), True)
        tx.runtime.register_source_region(src_b.data_ptr(), src_b.numel(), True)
        try:
            sp_a = _build_local_source_pages(
                src_a, num_layers=num_layers, num_pages=3, page_bytes=page_bytes
            )
            sp_b = _build_local_source_pages(
                src_b, num_layers=num_layers, num_pages=3, page_bytes=page_bytes
            )
            page_slots = [10, 1, 7, 3, 11, 0]
            dst_idx = torch.tensor(
                [p * page_tokens + t for p in page_slots for t in range(page_tokens)],
                dtype=torch.int64,
                device=dev,
            )
            handle = tx.start_load([sp_a, sp_b], dst_idx)
            try:
                for layer in range(num_layers):
                    tx.wait_layer(handle, layer)
            finally:
                tx.finish_load(handle)
            assert handle.ok
            torch.npu.synchronize(dev)
            expected_all = torch.cat([src_a, src_b], dim=0)
            for layer in range(num_layers):
                layer_cpu = dst_layers[layer].cpu()
                for p_idx, slot in enumerate(page_slots):
                    actual = layer_cpu[slot * page_tokens : (slot + 1) * page_tokens].reshape(-1)
                    torch.testing.assert_close(actual, expected_all[p_idx, layer])
        finally:
            tx.runtime.unregister_source_region(src_b.data_ptr())
            tx.runtime.unregister_source_region(src_a.data_ptr())


def test_ascend_cross_npu_pack_and_pd_transfer():
    """Verify PagePacker + PDReceivePool + send_pd + PDLayerSignal across 2 real 950DT NPUs."""
    _require_ascend(2)
    dev0 = torch.device("npu", 0)
    dev1 = torch.device("npu", 1)

    num_layers = 4
    page_tokens = 4
    row_bytes = 256
    pool_pages = 8
    src_page_ids_list = [5, 1, 7]
    dst_page_slots = [6, 0, 3]

    torch.npu.set_device(dev0)
    pool0, layers0 = _make_kv_pool(
        dev0, num_layers=num_layers, num_pages=pool_pages, page_tokens=page_tokens, row_bytes=row_bytes
    )
    for t in layers0:
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, device=dev0))

    torch.npu.set_device(dev1)
    pool1, layers1 = _make_kv_pool(
        dev1, num_layers=num_layers, num_pages=pool_pages, page_tokens=page_tokens, row_bytes=row_bytes
    )

    backend0 = create_ascend_urma_backend(dev0, advertise_host="127.0.0.1")
    backend1 = create_ascend_urma_backend(dev1, advertise_host="127.0.0.1")

    try:
        with (
            RivusTransport([pool0], backend=backend0, start_rpc_server=False) as tx0,
            RivusTransport([pool1], backend=backend1, start_rpc_server=False) as tx1,
        ):
            torch.npu.set_device(dev0)
            src_ids = torch.tensor(src_page_ids_list, dtype=torch.int64, device=dev0)
            src_addrs, src_sizes = tx0.pack_pages("kv", src_ids)
            assert len(src_addrs) == len(src_page_ids_list)

            torch.npu.set_device(dev1)
            pd_pool = tx1.create_pd_receive_pool({"kv": 4})
            reservation = pd_pool.reserve("req-pd-0", {"kv": len(src_page_ids_list)})
            dst_slice = reservation.slices["kv"]
            per_page_bytes = src_sizes[0]
            dst_addrs = [dst_slice.addr + i * per_page_bytes for i in range(len(src_addrs))]

            # Prefill side (NPU 0) signals ready and pushes packed pages to Decode side (NPU 1).
            sig = PDLayerSignal(num_layers, device=dev0)
            torch.npu.set_device(dev0)
            sig.publish(num_layers - 1)
            sig.wait(num_layers - 1, timeout_s=5.0)
            tx0.send_pd(tx1.receiver_endpoint, src_addrs, dst_addrs, src_sizes, "req-pd-0")

            torch.npu.set_device(dev1)
            dst_page_ids = torch.tensor(dst_page_slots, dtype=torch.int64, device=dev1)
            pd_pool.bind_pages("req-pd-0", {"kv": dst_page_ids})
            ev = pd_pool.restore("req-pd-0")
            ev.synchronize()
            pd_pool.release("req-pd-0")

            for layer in range(num_layers):
                src_cpu = layers0[layer].cpu()
                dst_cpu = layers1[layer].cpu()
                for s_pg, d_pg in zip(src_page_ids_list, dst_page_slots):
                    expected = src_cpu[s_pg * page_tokens : (s_pg + 1) * page_tokens]
                    actual = dst_cpu[d_pg * page_tokens : (d_pg + 1) * page_tokens]
                    torch.testing.assert_close(actual, expected)
    finally:
        torch.npu.set_device(dev0)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tp_sharded_worker(rank: int, world_size: int, master_port: int) -> None:
    import torch_npu  # noqa: F401
    from rivus.kv_spec import compute_shard_bytes

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ.setdefault("HCCL_OP_EXPANSION_MODE", "AIV")
    os.environ.setdefault("HCCL_SOCKET_IFNAME", "lo")
    os.environ.setdefault("HCCL_IF_IP", "127.0.0.1")
    os.environ.setdefault("HCCL_WHITELIST_DISABLE", "1")

    dev = torch.device("npu", rank)
    torch.npu.set_device(dev)
    torch.distributed.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    try:
        tp_group = torch.distributed.new_group(ranks=list(range(world_size)), backend="hccl")

        num_layers = 6
        page_tokens = 4
        row_bytes = 256
        full_page_bytes = page_tokens * row_bytes
        shard_bytes = compute_shard_bytes(full_page_bytes, world_size)
        pool_pages = 8
        load_pages = 4

        pool, dst_layers = _make_kv_pool(
            dev,
            num_layers=num_layers,
            num_pages=pool_pages,
            page_tokens=page_tokens,
            row_bytes=row_bytes,
            sharding="tp_sharded",
        )

        # Deterministic ground-truth full pages so both ranks hold identical expected truth,
        # while each rank's local host source holds only its 1/TP shard.
        gen = torch.Generator().manual_seed(12345)
        full_truth = torch.randint(
            0, 256, (load_pages, num_layers, full_page_bytes), dtype=torch.uint8, generator=gen
        )
        shard_start = rank * shard_bytes
        shard_end = min(full_page_bytes, shard_start + shard_bytes)
        src_shard = torch.zeros((load_pages, num_layers, shard_bytes), dtype=torch.uint8)
        src_shard[:, :, : shard_end - shard_start].copy_(full_truth[:, :, shard_start:shard_end])
        src_flat = src_shard.contiguous()

        backend = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")
        with RivusTransport(
            [pool],
            backend=backend,
            start_rpc_server=False,
            tp_group=tp_group,
            ring_config=RingConfig(
                ring_bytes=4 * 1024 * 1024,
                ring_slots=2,  # Credit wrap + HCCL AllGather + device doorbell!
                max_pages=32,
                doorbell_mode="device",
            ),
        ) as tx:
            tx.runtime.register_source_region(src_flat.data_ptr(), src_flat.numel(), True)
            try:
                src = _build_local_source_pages(
                    src_flat,
                    num_layers=num_layers,
                    num_pages=load_pages,
                    page_bytes=shard_bytes,
                )
                page_slots = [6, 1, 4, 0]
                dst_idx = torch.tensor(
                    [p * page_tokens + t for p in page_slots for t in range(page_tokens)],
                    dtype=torch.int64,
                    device=dev,
                )

                handle = tx.start_load([src], dst_idx)
                try:
                    for layer in range(num_layers):
                        tx.wait_layer(handle, layer)
                finally:
                    tx.finish_load(handle)

                assert handle.ok
                torch.npu.synchronize(dev)
                for layer in range(num_layers):
                    layer_cpu = dst_layers[layer].cpu()
                    for p_idx, slot in enumerate(page_slots):
                        actual = layer_cpu[slot * page_tokens : (slot + 1) * page_tokens].reshape(
                            -1
                        )
                        torch.testing.assert_close(actual, full_truth[p_idx, layer])
            finally:
                tx.runtime.unregister_source_region(src_flat.data_ptr())
    finally:
        torch.distributed.destroy_process_group()


def test_ascend_tp_sharded_hccl_prefix_load():
    """Verify 2-rank tp_sharded prefix load (device doorbell + HCCL AllGather + credit wrap)."""
    _require_ascend(2)
    port = _find_free_port()
    mp.spawn(_tp_sharded_worker, args=(2, port), nprocs=2, join=True)


def test_ascend_sglang_rivus_linker_events_and_lifecycle(monkeypatch):
    """Verify SGLang RivusDirectLinker NPU device Events, ready events, and offload/load hooks."""
    _require_ascend(1)
    from examples.sglang.rivus_linker import (
        RivusDirectLinker,
        _LayerTimingRecord,
        _record_ready_event,
    )

    dev = torch.device("npu", 0)
    torch.npu.set_device(dev)

    # 1. _record_ready_event returns a live NPU Event (previously returned None on non-CUDA).
    ev = _record_ready_event(dev)
    assert ev is not None
    ev.synchronize()

    # 2. _LayerTimingRecord uses real NPU Events (subtracting wait_layer stall bubbles).
    meta = ForwardBatchMeta(prefix_tokens=(16,), extend_tokens=(16,), total_tokens=32)
    rec = _LayerTimingRecord(meta, num_layers=2, device=dev)
    mat = torch.randn((256, 256), dtype=torch.float16, device=dev)
    for layer in range(2):
        rec.record_start(layer)
        _ = torch.matmul(mat, mat)
        rec.record_wait_begin(layer)
        rec.record_wait_end(layer)
        _ = torch.matmul(mat, mat)
        rec.record_end(layer)
    torch.npu.synchronize(dev)
    assert rec.is_complete() and rec.is_ready()
    layer_ms = rec.pure_layer_ms()
    assert layer_ms is not None and len(layer_ms) == 2 and all(t > 0.0 for t in layer_ms)

    # 3. RivusDirectLinker on NPU KV pool builds specs and records NPU ready_event on offload.
    num_layers = 4
    page_tokens = 4
    k_bufs = [torch.zeros((32, 64), dtype=torch.uint8, device=dev) for _ in range(num_layers)]
    v_bufs = [torch.zeros((32, 64), dtype=torch.uint8, device=dev) for _ in range(num_layers)]
    fake_kv = type("_FakeKV", (), {"k_buffer": k_bufs, "v_buffer": v_bufs})()
    fake_alloc = type("_FakeAlloc", (), {"get_kvcache": lambda self: fake_kv})()
    fake_params = type(
        "_FakeParams",
        (),
        {"page_size": page_tokens, "token_to_kv_pool_allocator": fake_alloc, "pp_rank": 0},
    )()
    fake_args = type("_FakeArgs", (), {"model_path": "qwen3-test", "tp_size": 1})()

    seen_events: list[object] = []

    class _FakeCache:
        def offload(self, _pool, _keys, _page_ids, ready_event=None):
            seen_events.append(ready_event)
            return type("_H", (), {"done": True, "ok": True, "wait": lambda self: None})()

        def cancel_lookup(self, _rid):
            pass

    linker = RivusDirectLinker(
        fake_args,
        fake_params,
        cache=_FakeCache(),
        extra_config={"rate_policy": "compute"},
    )
    transfer = type(
        "_T",
        (),
        {
            "name": "kv",
            "keys": ["k0", "k1"],
            "device_indices": torch.arange(8, dtype=torch.int64, device=dev),
        },
    )()
    assert linker.offload([transfer])
    assert len(seen_events) == 1 and seen_events[0] is not None
    linker.close()

    # 4. RivusDirectLinker default NPU wiring passes backend= into RivusCache with TCP Store,
    # ignores unused 'nic' dicts, and normalizes per-rank 'device_name' if provided.
    import examples.sglang.rivus_linker as linker_mod

    captured: dict[str, object] = {}
    dummy_backend = object()

    def _fake_create_backend(device, **kwargs):
        captured["backend_device"] = device
        captured["backend_kwargs"] = kwargs
        return dummy_backend

    class _CapturingCache:
        def __init__(self, pools, store_cfg, nic="", **kwargs):
            captured["store_cfg"] = store_cfg
            captured["nic"] = nic
            captured["cache_kwargs"] = kwargs

        def close(self):
            captured["cache_closed"] = True

    monkeypatch.setattr(linker_mod, "create_ascend_urma_backend", _fake_create_backend)
    monkeypatch.setattr(linker_mod, "RivusCache", _CapturingCache)
    wired = RivusDirectLinker(
        fake_args,
        fake_params,
        extra_config={
            "master_server_address": "127.0.0.1:50051",
            "nic": {"99": "mlx5_unused"},
            "device_name": "eth0,eth1",
            "urma_rail_name": "npu0_rail",
            "urma_listen_port": 41000,
        },
    )
    assert captured["backend_device"] == dev
    assert captured["backend_kwargs"]["rail_name"] == "npu0_rail"  # type: ignore[index]
    assert captured["backend_kwargs"]["listen_port"] == 41000  # type: ignore[index]
    assert captured["store_cfg"].protocol == "tcp"  # type: ignore[union-attr]
    assert captured["store_cfg"].device_name == "eth0"  # type: ignore[union-attr]
    assert captured["nic"] == "npu0_rail"
    assert captured["cache_kwargs"]["backend"] is dummy_backend  # type: ignore[index]
    wired.close()
    assert captured.get("cache_closed") is True


def test_ascend_rivus_cache_decoupled_urma_offload_and_load():
    """End-to-end RivusCache(backend=AscendUrmaBackend) with multi-buffer host-staged offload + URMA load."""
    _require_ascend(1)
    import ctypes

    from rivus import LoadRequest, MooncakeStoreConfig, RivusCache
    from rivus.mooncake_store import MooncakeStoreClient

    dev = torch.device("npu", 0)
    torch.npu.set_device(dev)

    num_layers = 4
    page_tokens = 4
    row_bytes = 256
    pool_pages = 8
    src_pages = [1, 5, 3]
    dst_pages = [6, 0, 2]

    # Use a 2-buffer (K + V) pool so PagePacker(host_staging=True) exercises unified_staging -> host_staging.
    total_rows = pool_pages * page_tokens
    k_layers = [
        torch.randint(1, 250, (total_rows, row_bytes), dtype=torch.uint8, device=dev)
        for _ in range(num_layers)
    ]
    v_layers = [
        torch.randint(1, 250, (total_rows, row_bytes), dtype=torch.uint8, device=dev)
        for _ in range(num_layers)
    ]
    mapping = {layer: layer for layer in range(num_layers)}
    pool = KVPoolSpec(
        name="kv",
        buffers=[
            KVBuffer(layer_tensors=k_layers, layer_mapping=mapping, rows_per_page=page_tokens),
            KVBuffer(layer_tensors=v_layers, layer_mapping=mapping, rows_per_page=page_tokens),
        ],
        page_tokens=page_tokens,
        num_layers=num_layers,
    )
    # Clear destination slots so load verification proves real writes occurred.
    for buf_layers in (k_layers, v_layers):
        for t in buf_layers:
            for p in dst_pages:
                t[p * page_tokens : (p + 1) * page_tokens].zero_()
    torch.npu.synchronize(dev)
    truth_k = [t.cpu().clone() for t in k_layers]
    truth_v = [t.cpu().clone() for t in v_layers]

    teardown_order: list[str] = []

    class _SlabMooncakeStore:
        """Simulates MooncakeDistributedStore's pre-allocated CPU segment + batch_put_from."""

        def __init__(self, slab_bytes: int) -> None:
            self._slab = torch.zeros(slab_bytes, dtype=torch.uint8, pin_memory=True)
            self._offset = 0
            self._kv: dict[str, bytes] = {}
            self._objects: dict[str, tuple[int, int]] = {}
            self.endpoint = "127.0.0.1:16639"

        def get_hostname(self) -> str:
            return "127.0.0.1:13795"

        def list_local_memory_regions(self) -> list[tuple[int, int]]:
            return [(self._slab.data_ptr(), self._slab.numel())]

        def put(self, key: str, value: bytes, config: object = None) -> int:
            self._kv[key] = bytes(value)
            return 0

        def get(self, key: str) -> bytes:
            return self._kv.get(key, b"")

        def remove(self, key: str, force: bool = False) -> int:
            self._kv.pop(key, None)
            if key.startswith("rivus:peer:"):
                teardown_order.append("peer_unpublish")
            return 0

        def batch_is_exist(self, keys: list[str]) -> list[int]:
            return [1 if k in self._objects else 0 for k in keys]

        def batch_get_replica_desc(self, keys: list[str]) -> dict[str, list[object]]:
            out: dict[str, list[object]] = {}
            for k in keys:
                entry = self._objects.get(k)
                if entry is None:
                    continue
                addr, sz = entry
                bdesc = type(
                    "_B", (), {"transport_endpoint": self.endpoint, "buffer_address": addr, "size": sz}
                )()
                mdesc = type("_M", (), {"buffer_descriptor": bdesc})()
                rdesc = type(
                    "_R",
                    (),
                    {
                        "status": "COMPLETE",
                        "is_memory_replica": lambda self: True,
                        "get_memory_descriptor": lambda self, m=mdesc: m,
                    },
                )()
                out[k] = [rdesc]
            return out

        def batch_put_from(
            self, keys: list[str], buffer_ptrs: list[int], sizes: list[int], config: object
        ) -> list[int]:
            rcs: list[int] = []
            for key, src_ptr, sz in zip(keys, buffer_ptrs, sizes):
                assert self._offset + sz <= self._slab.numel()
                dst_ptr = self._slab.data_ptr() + self._offset
                # Host-only memmove proves PagePacker(host_staging=True) passed a real CPU ptr!
                ctypes.memmove(dst_ptr, src_ptr, sz)
                self._objects[key] = (dst_ptr, sz)
                self._offset += sz
                rcs.append(0)
            return rcs

        def close(self) -> int:
            return 0

    class _TrackingHostTE:
        def __init__(self) -> None:
            self.registered_host_mrs: list[tuple[int, int]] = []
            self.unregistered_host_mrs: list[int] = []

        def get_rpc_port(self) -> int:
            return 16639

        def register_memory(self, ptr: int, size: int) -> int:
            self.registered_host_mrs.append((ptr, size))
            return 0

        def unregister_memory(self, ptr: int) -> int:
            self.unregistered_host_mrs.append(ptr)
            teardown_order.append("host_mr_unregister")
            return 0

    fake_store = _SlabMooncakeStore(slab_bytes=4 * 1024 * 1024)
    fake_te = _TrackingHostTE()
    store_cfg = MooncakeStoreConfig(
        enable_embedded_master=True,
        local_hostname="127.0.0.1",
        protocol="tcp",
    )
    store_client = MooncakeStoreClient(store_cfg, transfer_engine=fake_te, store=fake_store)
    backend = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")

    cache = RivusCache(
        [pool],
        store_cfg,
        backend=backend,
        store_client=store_client,
        ring_config=RingConfig(
            ring_bytes=4 * 1024 * 1024,
            ring_slots=2,
            max_pages=32,
            doorbell_mode="device",
        ),
    )
    teardown_order.clear()  # ignore initial publish_peer pre-delete
    try:
        # 1. Peer metadata publishes URMA data_endpoint distinct from Mooncake Store endpoint.
        peer = store_client.resolve_peer(store_client.transport_endpoint, refresh=True)
        assert peer is not None
        assert peer.data_endpoint == cache.transport.receiver_endpoint
        assert peer.data_endpoint != store_client.transport_endpoint

        # 2. Offload: NPU HBM (K+V) -> PagePacker(host_staging=True) -> pinned Host MR -> CPU slab.
        keys = [f"ascend-page-{i}" for i in range(len(src_pages))]
        src_ids = torch.tensor(src_pages, dtype=torch.int64, device=dev)
        off_h = cache.offload("kv", keys, src_ids)
        assert off_h.wait(timeout_s=10.0), f"offload failed: {off_h.error}"
        assert len(fake_te.registered_host_mrs) == 1

        # 3. Load: Host CPU slab -> URMA GatherPush -> NPU HBM Ring (device doorbell) -> K+V pool.
        assert cache.lookup("req-ascend", keys) == len(keys)
        dst_tokens = torch.tensor(
            [p * page_tokens + t for p in dst_pages for t in range(page_tokens)],
            dtype=torch.int64,
            device=dev,
        )
        load_h = cache.start_load([LoadRequest("req-ascend", len(keys), dst_tokens)])
        try:
            for layer in range(num_layers):
                cache.wait_layer(load_h, layer)
        finally:
            cache.finish_load(load_h)
        assert load_h.ok
        torch.npu.synchronize(dev)

        for layer in range(num_layers):
            actual_k = k_layers[layer].cpu()
            actual_v = v_layers[layer].cpu()
            for s_p, d_p in zip(src_pages, dst_pages):
                s_sl = slice(s_p * page_tokens, (s_p + 1) * page_tokens)
                d_sl = slice(d_p * page_tokens, (d_p + 1) * page_tokens)
                torch.testing.assert_close(actual_k[d_sl], truth_k[layer][s_sl])
                torch.testing.assert_close(actual_v[d_sl], truth_v[layer][s_sl])

        orig_tx_close = cache.transport.close
        cache.transport.close = lambda: (  # type: ignore[method-assign]
            teardown_order.append("transport_close"),
            orig_tx_close(),
        )
    finally:
        cache.close()

    # 4. Also verify injecting a pre-built decoupled RivusTransport detects decoupling cleanly.
    backend2 = create_ascend_urma_backend(dev, advertise_host="127.0.0.1")
    with (
        RivusTransport(
            [pool],
            backend=backend2,
            start_rpc_server=False,
            ring_config=RingConfig(
                ring_bytes=4 * 1024 * 1024,
                ring_slots=2,
                max_pages=32,
                doorbell_mode="device",
            ),
        ) as shared_tx,
        RivusCache([pool], store_cfg, store_client=store_client, transport=shared_tx) as cache2,
    ):
        assert cache2._decoupled_backend is True
        off2 = cache2.offload("kv", ["shared-k0"], torch.tensor([src_pages[0]], dtype=torch.int64, device=dev))
        assert off2.wait(timeout_s=10.0), f"injected transport offload failed: {off2.error}"
        assert cache2.lookup("req-shared", ["shared-k0"]) == 1
        dst_tok2 = torch.arange(
            dst_pages[0] * page_tokens, (dst_pages[0] + 1) * page_tokens, dtype=torch.int64, device=dev
        )
        lh2 = cache2.start_load([LoadRequest("req-shared", 1, dst_tok2)])
        try:
            for layer in range(num_layers):
                cache2.wait_layer(lh2, layer)
        finally:
            cache2.finish_load(lh2)
        assert lh2.ok

    teardown_order.append("store_client_close")
    store_client.close()

    # Teardown order for cache 1: host staging MR -> peer unpublish -> transport (then cache 2 MR -> store_client).
    assert teardown_order[:3] == ["host_mr_unregister", "peer_unpublish", "transport_close"]
    assert teardown_order[-1] == "store_client_close"
