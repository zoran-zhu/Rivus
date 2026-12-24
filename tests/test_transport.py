"""GPU end-to-end tests for PagePacker, PDReceivePool, LoadReceiver, and RivusTransport."""

from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import pytest
import torch

from rivus.kv_spec import KVBuffer, KVPoolSpec, compute_shard_bytes
from rivus.page_packer import PagePacker
from rivus.pd_transfer import PDLayerSignal, PDReceivePool
from rivus.prefix_load import (
    DOORBELL_ERROR,
    LoadReceiver,
    LoadSource,
    RingConfig,
)
from rivus.rate_policy import UNLIMITED_RATE, ForwardBatchMeta
from rivus.transport import RivusTransport

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device required for Rivus GPU data-plane tests",
)

_CUDART = None
_PIN_LOCK = threading.Lock()
_PIN_U64: torch.Tensor | None = None
_PIN_STAGING: torch.Tensor | None = None


def _get_cudart():
    global _CUDART
    if _CUDART is None:
        _CUDART = ctypes.CDLL("libcudart.so")
        _CUDART.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        _CUDART.cudaMemcpy.restype = ctypes.c_int
        _CUDART.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _CUDART.cudaMemcpyAsync.restype = ctypes.c_int
        _CUDART.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        _CUDART.cudaStreamSynchronize.restype = ctypes.c_int
    return _CUDART


def _get_pinned_staging(nbytes: int) -> torch.Tensor:
    global _PIN_STAGING
    if _PIN_STAGING is None or _PIN_STAGING.numel() < nbytes:
        _PIN_STAGING = torch.empty(max(nbytes, 64 * 1024), dtype=torch.uint8, pin_memory=True)
    return _PIN_STAGING


def _get_pinned_u64() -> torch.Tensor:
    global _PIN_U64
    if _PIN_U64 is None:
        _PIN_U64 = torch.zeros(1, dtype=torch.int64, pin_memory=True)
    return _PIN_U64


def _cuda_memcpy_sync(
    dst_ptr: Any, src_ptr: Any, nbytes: int, kind: int, stream_ptr: int = 0
) -> None:
    if nbytes == 0:
        return
    cudart = _get_cudart()
    if stream_ptr:
        rc = cudart.cudaMemcpyAsync(
            dst_ptr, src_ptr, ctypes.c_size_t(nbytes), ctypes.c_int(kind), ctypes.c_void_p(stream_ptr)
        )
        assert rc == 0, f"cudaMemcpyAsync(kind={kind}) failed with rc={rc}"
        rc = cudart.cudaStreamSynchronize(ctypes.c_void_p(stream_ptr))
        assert rc == 0, f"cudaStreamSynchronize(kind={kind}) failed with rc={rc}"
        return
    rc = cudart.cudaMemcpy(dst_ptr, src_ptr, ctypes.c_size_t(nbytes), ctypes.c_int(kind))
    assert rc == 0, f"cudaMemcpy(kind={kind}) failed with rc={rc}"


def _cuda_memcpy_h2d(dst_gpu_addr: int, src_bytes: bytes, stream_ptr: int = 0) -> None:
    if not src_bytes:
        return
    # Use pinned host staging so cudaMemcpyAsync is genuinely asynchronous and never synchronizes
    # against another stream blocked in cuStreamWaitValue64 (pageable H2D serializes on CUDA).
    with _PIN_LOCK:
        staging = _get_pinned_staging(len(src_bytes))
        ctypes.memmove(staging.data_ptr(), src_bytes, len(src_bytes))
        _cuda_memcpy_sync(
            ctypes.c_void_p(dst_gpu_addr),
            ctypes.c_void_p(staging.data_ptr()),
            len(src_bytes),
            1,  # cudaMemcpyHostToDevice
            stream_ptr,
        )


def _cuda_memcpy_d2d(dst_gpu_addr: int, src_gpu_addr: int, size_bytes: int) -> None:
    _cuda_memcpy_sync(
        ctypes.c_void_p(dst_gpu_addr),
        ctypes.c_void_p(src_gpu_addr),
        size_bytes,
        3,  # cudaMemcpyDeviceToDevice
    )


def _copy_packed_pages(ptrs: list[int], sizes: list[int], device: torch.device) -> torch.Tensor:
    """Copy packed GPU objects directly via their exported (ptrs, sizes)."""
    assert ptrs and len(set(sizes)) == 1
    out = torch.empty((len(ptrs), sizes[0]), dtype=torch.uint8, device=device)
    for idx, (ptr, sz) in enumerate(zip(ptrs, sizes)):
        _cuda_memcpy_d2d(out[idx].data_ptr(), ptr, sz)
    torch.cuda.synchronize()
    return out


def _read_device_u64(gpu_addr: int, stream_ptr: int) -> int:
    with _PIN_LOCK:
        pinned = _get_pinned_u64()
        _cuda_memcpy_sync(
            ctypes.c_void_p(pinned.data_ptr()),
            ctypes.c_void_p(gpu_addr),
            8,
            2,  # cudaMemcpyDeviceToHost
            stream_ptr,
        )
        return ctypes.c_uint64.from_address(pinned.data_ptr()).value


def _write_device_u64(gpu_addr: int, value: int, stream_ptr: int) -> None:
    with _PIN_LOCK:
        pinned = _get_pinned_u64()
        ctypes.c_uint64.from_address(pinned.data_ptr()).value = value
        _cuda_memcpy_sync(
            ctypes.c_void_p(gpu_addr),
            ctypes.c_void_p(pinned.data_ptr()),
            8,
            1,  # cudaMemcpyHostToDevice
            stream_ptr,
        )


def _make_rivus_error(code: Any, message: str):
    from rivus import _C

    exc = _C.RivusError(message)
    exc.code = code
    return exc


def _make_pool(
    name: str,
    num_layers: int,
    total_pages: int,
    page_tokens: int,
    row_bytes: int,
    *,
    random_fill: bool = False,
    rank_replicated: bool = False,
    sharding_mode: str = "auto",
    layer_mapping: dict[int, int] | None = None,
) -> tuple[KVPoolSpec, list[torch.Tensor]]:
    device = torch.device("cuda")
    phys_layers = len(layer_mapping) if layer_mapping is not None else num_layers
    mapping = layer_mapping if layer_mapping is not None else {i: i for i in range(num_layers)}
    if random_fill:
        layers = [
            torch.randint(
                0, 256, (total_pages * page_tokens, row_bytes), dtype=torch.uint8, device=device
            )
            for _ in range(phys_layers)
        ]
    else:
        layers = [
            torch.zeros((total_pages * page_tokens, row_bytes), dtype=torch.uint8, device=device)
            for _ in range(phys_layers)
        ]
    pool = KVPoolSpec(
        name=name,
        buffers=[KVBuffer(layers, mapping, page_tokens)],
        page_tokens=page_tokens,
        num_layers=num_layers,
        rank_replicated=rank_replicated,
        sharding_mode=sharding_mode,  # type: ignore[arg-type]
    )
    return pool, layers


@dataclass
class _FakeEpoch:
    hi: int = 1
    lo: int = 2


@dataclass
class _FakeReply:
    session_id: int


class _SimulatedGatherRuntime:
    """In-process gather-push & direct-push runtime backed by real cudaMemcpy(H2D/D2D)."""

    def __init__(
        self,
        *,
        abort_at_layer: int | None = None,
        abort_at_layer_by_session: dict[int, int] | None = None,
        end_session_error_code: Any = None,
        remaining_bytes_per_sec: int = 12_500_000_000,
        layer_delay_s: float = 0.0,
    ) -> None:
        self.source_epoch = _FakeEpoch()
        self.abort_at_layer = abort_at_layer
        self.abort_at_layer_by_session = dict(abort_at_layer_by_session or {})
        self.end_session_error_code = end_session_error_code
        self.remaining_bytes_per_sec = remaining_bytes_per_sec
        self.layer_delay_s = layer_delay_s
        self._lock = threading.Lock()
        self._next_sid = 1
        self._sessions: dict[int, tuple[threading.Event, threading.Thread, list[Any]]] = {}
        self._direct_cancelled: dict[int, threading.Event] = {}
        self._direct_peers: dict[int, str] = {}
        self.ended_sessions: list[int] = []
        self.credit_aborted_sessions: list[int] = []
        self.rate_updates: list[tuple[int, int]] = []
        self.pd_pushes: list[tuple[str, list[int], list[int], list[int]]] = []

    def remaining_bandwidth(self, rail_hint: str = "") -> int:
        return self.remaining_bytes_per_sec

    def start_gather_push_session(self, request: Any) -> _FakeReply:
        with self._lock:
            sid = self._next_sid
            self._next_sid += 1
        cancel_ev = threading.Event()
        terminal_code: list[Any] = [None]
        nic_stream = torch.cuda.Stream()
        thread = threading.Thread(
            target=self._run_gather_session,
            args=(sid, request, cancel_ev, terminal_code, nic_stream),
            daemon=True,
        )
        with self._lock:
            self._sessions[sid] = (cancel_ev, thread, terminal_code)
        thread.start()
        return _FakeReply(session_id=sid)

    def _run_gather_session(
        self,
        sid: int,
        request: Any,
        cancel_ev: threading.Event,
        terminal_code: list[Any],
        nic_stream: Any,
    ) -> None:
        from rivus import _C

        layout = request.source.layout
        ring = request.target_ring
        num_layers = layout.num_layers
        ring_slots = ring.ring_slots
        credited_layers = ring_slots
        nic_stream_ptr = int(nic_stream.cuda_stream)
        abort_layer = self.abort_at_layer_by_session.get(sid, self.abort_at_layer)

        for layer in range(num_layers):
            if cancel_ev.is_set():
                terminal_code[0] = _C.ErrorCode.CANCELLED
                return
            if abort_layer is not None and layer == abort_layer:
                terminal_code[0] = _C.ErrorCode.TRANSFER_FAILED
                for err_l in range(layer, num_layers):
                    _write_device_u64(
                        ring.doorbell_base_addr + err_l * 8, DOORBELL_ERROR, nic_stream_ptr
                    )
                return

            while layer >= credited_layers:
                if cancel_ev.is_set():
                    terminal_code[0] = _C.ErrorCode.CANCELLED
                    return
                slot = credited_layers % ring_slots
                credit = _read_device_u64(
                    ring.doorbell_base_addr + (num_layers + slot) * 8, nic_stream_ptr
                )
                if credit == DOORBELL_ERROR:
                    terminal_code[0] = _C.ErrorCode.CANCELLED
                    with self._lock:
                        self.credit_aborted_sessions.append(sid)
                    # Mirror C++ gather_push.cpp: broadcast DOORBELL_ERROR across unpublished
                    # layer slots so device wait_doorbell unblocks without waiting for timeout.
                    for err_l in range(layer, num_layers):
                        _write_device_u64(
                            ring.doorbell_base_addr + err_l * 8, DOORBELL_ERROR, nic_stream_ptr
                        )
                    return
                if credit >= credited_layers - ring_slots + 1:
                    credited_layers += 1
                else:
                    time.sleep(0.0005)

            if self.layer_delay_s > 0:
                time.sleep(self.layer_delay_s)

            payload = bytearray()
            for slc in layout.layer_layouts[layer].slices:
                for base_addr in layout.components[slc.component].addrs:
                    raw = ctypes.string_at(base_addr + slc.source_offset_bytes, slc.slice_bytes)
                    payload.extend(raw)

            slot = layer % ring_slots
            dst_addr = ring.ring_base_addr + slot * ring.slot_bytes + ring.layer_offsets[layer]
            _cuda_memcpy_h2d(dst_addr, bytes(payload), nic_stream_ptr)
            _write_device_u64(ring.doorbell_base_addr + layer * 8, layer + 1, nic_stream_ptr)

    def set_session_rate(self, session_id: int, rate_bytes_per_sec: int) -> None:
        with self._lock:
            self.rate_updates.append((session_id, rate_bytes_per_sec))

    def end_session(self, session_id: int) -> None:
        with self._lock:
            entry = self._sessions.pop(session_id, None)
            direct_ev = self._direct_cancelled.get(session_id)
        if direct_ev is not None:
            direct_ev.set()
            return
        terminal = None
        if entry is not None:
            cancel_ev, thread, terminal_code = entry
            cancel_ev.set()
            thread.join(timeout=5.0)
            terminal = terminal_code[0]
        self.ended_sessions.append(session_id)
        if self.end_session_error_code is not None:
            raise _make_rivus_error(self.end_session_error_code, "simulated EndSession error")
        if terminal is not None:
            raise _make_rivus_error(terminal, "drained session terminal failure")

    def start_direct_push_session(self, config: Any) -> _FakeReply:
        with self._lock:
            sid = self._next_sid
            self._next_sid += 1
            self._direct_cancelled[sid] = threading.Event()
            self._direct_peers[sid] = config.peer_endpoint
        return _FakeReply(session_id=sid)

    def push_ranges(
        self,
        session_id: int,
        src_addrs: list[int],
        dst_addrs: list[int],
        sizes: list[int],
        timeout_ms: int = 0,
    ) -> None:
        with self._lock:
            cancel_ev = self._direct_cancelled[session_id]
            peer = self._direct_peers[session_id]
        if cancel_ev.is_set():
            raise RuntimeError("direct push cancelled")
        for s, d, n in zip(src_addrs, dst_addrs, sizes):
            _cuda_memcpy_d2d(d, s, n)
        self.pd_pushes.append((peer, list(src_addrs), list(dst_addrs), list(sizes)))

    def drain_all_sessions(self) -> None:
        with self._lock:
            sids = list(self._sessions.keys())
        for sid in sids:
            try:
                self.end_session(sid)
            except Exception:
                pass


def _make_source_pages(
    source_rpc_addr: str,
    comp_objects: list[list[torch.Tensor]],
    layer_slices: list[list[tuple[int, int, int]]],
):
    from rivus import _C

    layout = _C.GatherLayout()
    components = []
    for objects in comp_objects:
        cp = _C.ComponentPages()
        cp.addrs = [obj.data_ptr() for obj in objects]
        cp.object_bytes = objects[0].numel() if objects else 0
        components.append(cp)
    layout.components = components

    layer_layouts = []
    for slices in layer_slices:
        ll = _C.KVLayerLayout()
        cs_list = []
        for comp_idx, offset_bytes, slice_bytes in slices:
            cs = _C.ComponentSlice()
            cs.component = comp_idx
            cs.source_offset_bytes = offset_bytes
            cs.slice_bytes = slice_bytes
            cs.row_bytes = slice_bytes
            cs.source_stride_bytes = slice_bytes
            cs_list.append(cs)
        ll.slices = cs_list
        layer_layouts.append(ll)
    layout.layer_layouts = layer_layouts

    sp = _C.SourcePages()
    sp.source_rpc_addr = source_rpc_addr
    sp.expected_epoch = _C.Epoch(1, 2)
    sp.layout = layout
    return sp


def test_cpp_rivus_error_carries_error_code():
    _C = pytest.importorskip("rivus._C")
    assert issubclass(_C.RivusError, RuntimeError)
    with pytest.raises(_C.RivusError) as exc_info:
        _C.load_hardware_profile("/nonexistent/rivus_profile_does_not_exist.yaml")
    assert exc_info.value.code == _C.ErrorCode.NOT_FOUND


def test_page_packer_single_sharded_multi_buffer_and_lazy():
    device = torch.device("cuda")
    num_layers, total_pages, page_tokens, row_bytes = 4, 12, 4, 40
    full_page_bytes = page_tokens * row_bytes  # 160B -> 48B/shard for 4 shards
    pool, layers = _make_pool(
        "mla",
        num_layers,
        total_pages,
        page_tokens,
        row_bytes,
        random_fill=True,
        rank_replicated=True,
        sharding_mode="sharded",
    )

    page_ids = torch.tensor([9, 2, 7, 0, 11], dtype=torch.int64, device=device)
    shard_bytes = compute_shard_bytes(full_page_bytes, 4)
    assert shard_bytes == 48

    reg_events: list[tuple[str, int]] = []
    packed_shards = []
    for rank in range(4):
        with PagePacker(
            [pool],
            tp_size=4,
            tp_rank=rank,
            max_pages=8,
            register_memory=lambda ptr, sz: reg_events.append(("reg", ptr)),
            unregister_memory=lambda ptr: reg_events.append(("unreg", ptr)),
        ) as packer:
            # Read-only query and empty pack_pages must NOT allocate staging or register MR.
            assert packer.page_object_bytes("mla") == num_layers * shard_bytes
            assert packer.pack_pages("mla", torch.empty(0, dtype=torch.int64)) == ([], [])
            assert len(reg_events) == rank * 2

            ready = torch.cuda.Event()
            ready.record()
            ptrs, sizes = packer.pack_pages("mla", page_ids.cpu(), ready)
            assert len(ptrs) == len(page_ids)
            assert all(s == num_layers * shard_bytes for s in sizes)
            packed = _copy_packed_pages(ptrs, sizes, device).view(
                len(page_ids), num_layers, shard_bytes
            )
            packed_shards.append(packed)

    assert [e[0] for e in reg_events] == ["reg", "unreg"] * 4

    rebuilt = torch.stack(packed_shards, dim=0)  # [4, num_pages, num_layers, shard_bytes]
    for p_idx, pid in enumerate(page_ids.tolist()):
        for layer in range(num_layers):
            expected = layers[layer][pid * page_tokens : (pid + 1) * page_tokens].reshape(-1)
            got = rebuilt[:, p_idx, layer, :].reshape(-1)[:full_page_bytes]
            assert torch.equal(got, expected)

    # Multi-buffer pool (separate K and V tensors) packs into one contiguous object per page.
    k_layers = [
        torch.randint(0, 256, (8 * 4, 16), dtype=torch.uint8, device=device) for _ in range(2)
    ]
    v_layers = [
        torch.randint(0, 256, (8 * 4, 32), dtype=torch.uint8, device=device) for _ in range(2)
    ]
    kv_pool = KVPoolSpec(
        name="kv",
        buffers=[
            KVBuffer(k_layers, {0: 0, 1: 1}, rows_per_page=4),
            KVBuffer(v_layers, {0: 0, 1: 1}, rows_per_page=4),
        ],
        page_tokens=4,
        num_layers=2,
    )
    with PagePacker([kv_pool], max_pages=4) as packer:
        ids = torch.tensor([5, 1], dtype=torch.int64, device=device)
        ptrs, sizes = packer.pack_pages("kv", ids)
        k_obj_bytes, v_obj_bytes = 2 * 64, 2 * 128
        assert sizes == [k_obj_bytes + v_obj_bytes] * 2
        unified = _copy_packed_pages(ptrs, sizes, device)
        for idx, pid in enumerate(ids.tolist()):
            exp_k = torch.cat(
                [k_layers[layer][pid * 4 : (pid + 1) * 4].reshape(-1) for layer in range(2)]
            )
            exp_v = torch.cat(
                [v_layers[layer][pid * 4 : (pid + 1) * 4].reshape(-1) for layer in range(2)]
            )
            assert torch.equal(unified[idx, :k_obj_bytes], exp_k)
            assert torch.equal(unified[idx, k_obj_bytes:], exp_v)


def test_pd_layer_signal_stream_ordered():
    signal = PDLayerSignal(num_layers=6)
    assert signal.completed_layers() == 0

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.ones((256, 256), device="cuda")
        for layer in range(6):
            x = x + 1.0
            signal.publish(layer, stream=stream)

    signal.wait(5, timeout_s=5.0)
    assert signal.completed_layers() == 6

    signal.reset()
    assert signal.completed_layers() == 0
    with pytest.raises(ValueError):
        signal.publish(6)


def test_pd_receive_pool_reserve_coalesce_and_restore():
    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes, total_pages = 4, 4, 32, 16
    src_pool, src_layers = _make_pool(
        "kv", num_layers, total_pages, page_tokens, row_bytes, random_fill=True
    )
    dst_pool, dst_layers = _make_pool("kv", num_layers, total_pages, page_tokens, row_bytes)

    mr_log: list[str] = []
    with (
        PagePacker([src_pool], max_pages=10) as packer,
        PDReceivePool(
            [dst_pool],
            capacity_pages={"kv": 10},
            register_memory=lambda ptr, sz: mr_log.append("reg"),
            unregister_memory=lambda ptr: mr_log.append("unreg"),
        ) as recv_pool,
    ):
        assert recv_pool.free_pages("kv") == 10

        recv_pool.reserve("r1", {"kv": 3})
        recv_pool.reserve("r2", {"kv": 4})
        recv_pool.reserve("r3", {"kv": 3})
        assert recv_pool.free_pages("kv") == 0
        with pytest.raises(RuntimeError, match="out of contiguous capacity"):
            recv_pool.reserve("oom", {"kv": 1})

        recv_pool.release("r2")
        recv_pool.release("r1")
        recv_pool.release("r3")
        assert recv_pool.free_pages("kv") == 10
        full_res = recv_pool.reserve("full", {"kv": 10})
        assert full_res.slices["kv"].start_page == 0
        # PDReservation must be immutable.
        with pytest.raises(AttributeError):
            full_res.request_id = "mutated"  # type: ignore[misc]
        recv_pool.release("full")

        src_ids = torch.tensor([12, 3, 9, 1], dtype=torch.int64, device=device)
        dst_ids = torch.tensor([14, 0, 5, 8], dtype=torch.int64, device=device)
        ptrs, sizes = packer.pack_pages("kv", src_ids)

        res = recv_pool.reserve("req-pd", {"kv": len(src_ids)})
        recv_slice = res.slices["kv"]
        assert recv_slice.size_bytes == sum(sizes)
        offset = 0
        for p, sz in zip(ptrs, sizes):
            _cuda_memcpy_d2d(recv_slice.addr + offset, p, sz)
            offset += sz

        recv_pool.bind_pages("req-pd", {"kv": dst_ids.cpu()})
        fwd_stream = torch.cuda.Stream()
        ev = recv_pool.restore("req-pd", stream=fwd_stream)
        ev.synchronize()
        recv_pool.release("req-pd")
        assert recv_pool.free_pages("kv") == 10

        for s_id, d_id in zip(src_ids.tolist(), dst_ids.tolist()):
            for layer in range(num_layers):
                expected = src_layers[layer][s_id * page_tokens : (s_id + 1) * page_tokens]
                got = dst_layers[layer][d_id * page_tokens : (d_id + 1) * page_tokens]
                assert torch.equal(got, expected)

    assert mr_log == ["reg", "unreg"]


def test_pd_receive_pool_sharded_allgather_contiguous_scratch():
    """Verify restore with num_pages < capacity_pages passes contiguous scratch across streams."""
    device = torch.device("cuda")
    num_shards, num_layers, page_tokens, row_bytes, total_pages = 4, 4, 4, 40, 12
    src_pool, src_layers = _make_pool(
        "mla",
        num_layers,
        total_pages,
        page_tokens,
        row_bytes,
        random_fill=True,
        rank_replicated=True,
        sharding_mode="sharded",
    )
    dst_pool, dst_layers = _make_pool(
        "mla",
        num_layers,
        total_pages,
        page_tokens,
        row_bytes,
        rank_replicated=True,
        sharding_mode="sharded",
    )

    src_ids = torch.tensor([10, 2, 7], dtype=torch.int64, device=device)
    dst_ids = torch.tensor([5, 11, 0], dtype=torch.int64, device=device)
    shard_bytes = compute_shard_bytes(page_tokens * row_bytes, num_shards)

    shard_tensors = []
    for rank in range(num_shards):
        with PagePacker([src_pool], tp_size=num_shards, tp_rank=rank, max_pages=8) as packer:
            ptrs, sizes = packer.pack_pages("mla", src_ids)
            shard_tensors.append(
                _copy_packed_pages(ptrs, sizes, device).view(
                    len(src_ids), num_layers, shard_bytes
                )
            )

    def fake_all_gather(output_tensor, input_tensor, group=None):
        assert output_tensor.is_contiguous(), "all_gather_into_tensor output must be contiguous"
        assert input_tensor.is_contiguous()
        for r in range(num_shards):
            output_tensor[r].copy_(shard_tensors[r])

    fake_group = object()
    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_all_gather),
        PDReceivePool([dst_pool], capacity_pages={"mla": 10}, tp_group=fake_group) as recv_pool,
    ):
        res = recv_pool.reserve("sharded-req", {"mla": len(src_ids)})
        _cuda_memcpy_d2d(
            res.slices["mla"].addr,
            shard_tensors[0].data_ptr(),
            shard_tensors[0].numel(),
        )
        recv_pool.bind_pages("sharded-req", {"mla": dst_ids})
        recv_pool.restore("sharded-req", stream=torch.cuda.Stream()).synchronize()
        recv_pool.release("sharded-req")

    for s_id, d_id in zip(src_ids.tolist(), dst_ids.tolist()):
        for layer in range(num_layers):
            expected = src_layers[layer][s_id * page_tokens : (s_id + 1) * page_tokens]
            got = dst_layers[layer][d_id * page_tokens : (d_id + 1) * page_tokens]
            assert torch.equal(got, expected)


def test_prefix_receiver_multi_source_hybrid_and_credit_wraparound():
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, ring_slots, page_tokens, total_pages = 8, 2, 4, 16
    full_row_bytes, swa_row_bytes = 64, 32
    full_pool, full_layers = _make_pool(
        "full", num_layers, total_pages, page_tokens, full_row_bytes
    )
    swa_pool, swa_phys_layers = _make_pool(
        "swa",
        num_layers,
        total_pages,
        page_tokens,
        swa_row_bytes,
        layer_mapping={2 * i: i for i in range(num_layers // 2)},
    )

    full_page_bytes = page_tokens * full_row_bytes
    swa_page_bytes = page_tokens * swa_row_bytes
    full_host_pages = [
        torch.randint(0, 256, (num_layers * full_page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(6)
    ]
    swa_host_pages = [
        torch.randint(
            0, 256, ((num_layers // 2) * swa_page_bytes,), dtype=torch.uint8, pin_memory=True
        )
        for _ in range(4)
    ]

    slices = [
        [(0, layer * full_page_bytes, full_page_bytes)]
        + ([(1, (layer // 2) * swa_page_bytes, swa_page_bytes)] if layer % 2 == 0 else [])
        for layer in range(num_layers)
    ]
    src0 = _make_source_pages(
        "local",
        [[full_host_pages[0], full_host_pages[2], full_host_pages[4]], swa_host_pages[:2]],
        slices,
    )
    src1 = _make_source_pages(
        "local",
        [[full_host_pages[1], full_host_pages[3], full_host_pages[5]], swa_host_pages[2:]],
        slices,
    )

    full_dst_pages = [13, 2, 10, 0, 7, 15]
    swa_dst_pages = [11, 4, 1, 9]
    full_dst_tokens = torch.tensor(
        [p * page_tokens + t for p in full_dst_pages for t in range(page_tokens)],
        dtype=torch.int64,
        device=device,
    )
    swa_dst_tokens = torch.tensor(
        [p * page_tokens + t for p in swa_dst_pages for t in range(page_tokens)],
        dtype=torch.int64,
        device=device,
    )

    sim_runtime = _SimulatedGatherRuntime()
    with LoadReceiver(
        [full_pool, swa_pool],
        receiver_endpoint="test-recv",
        local_runtime=sim_runtime,
        ring_config=RingConfig(
            ring_bytes=64 * 1024,
            ring_slots=ring_slots,
            max_sources=4,
        ),
    ) as receiver:
        handle = receiver.start_load(
            [
                LoadSource(src0, {0: [0, 2, 4], 1: [0, 1]}),
                LoadSource(src1, {0: [1, 3, 5], 1: [2, 3]}),
            ],
            {"full": full_dst_tokens, "swa": swa_dst_tokens},
        )
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        torch.cuda.synchronize()
        assert len(sim_runtime.ended_sessions) == 2
        assert not receiver.quarantined

    for pos, dst_page in enumerate(full_dst_pages):
        for layer in range(num_layers):
            expected = full_host_pages[pos][
                layer * full_page_bytes : (layer + 1) * full_page_bytes
            ].to(device)
            got = full_layers[layer][
                dst_page * page_tokens : (dst_page + 1) * page_tokens
            ].reshape(-1)
            assert torch.equal(got, expected)

    for pos, dst_page in enumerate(swa_dst_pages):
        for phys_layer in range(num_layers // 2):
            expected = swa_host_pages[pos][
                phys_layer * swa_page_bytes : (phys_layer + 1) * swa_page_bytes
            ].to(device)
            got = swa_phys_layers[phys_layer][
                dst_page * page_tokens : (dst_page + 1) * page_tokens
            ].reshape(-1)
            assert torch.equal(got, expected)


def test_prefix_receiver_sharded_allgather_and_mid_layer_cancel():
    """End-to-end coverage of LoadReceiver's sharded (num_shards=4) path and cancellation."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_shards, num_layers, page_tokens, row_bytes, total_pages = 4, 6, 4, 40, 10
    full_page_bytes = page_tokens * row_bytes  # 160B
    shard_bytes = compute_shard_bytes(full_page_bytes, num_shards)  # 48B
    num_pages = 3

    pool, dst_layers = _make_pool(
        "mla",
        num_layers,
        total_pages,
        page_tokens,
        row_bytes,
        rank_replicated=True,
        sharding_mode="sharded",
    )

    # Ground-truth full pages and their 4 sharded host representations.
    truth_pages = [
        torch.randint(0, 256, (num_layers, full_page_bytes), dtype=torch.uint8)
        for _ in range(num_pages)
    ]
    shard_host_pages: list[list[torch.Tensor]] = [[] for _ in range(num_shards)]
    for p in range(num_pages):
        for s in range(num_shards):
            buf = torch.zeros((num_layers, shard_bytes), dtype=torch.uint8, pin_memory=True)
            begin = s * shard_bytes
            end = min(full_page_bytes, begin + shard_bytes)
            if end > begin:
                buf[:, : end - begin].copy_(truth_pages[p][:, begin:end])
            shard_host_pages[s].append(buf.reshape(-1))

    # Pre-pack each layer's gathered [num_shards, num_pages * shard_bytes] payload for mock NCCL.
    layer_gathered = []
    for layer in range(num_layers):
        per_shard = []
        for s in range(num_shards):
            chunks = [
                shard_host_pages[s][p][layer * shard_bytes : (layer + 1) * shard_bytes]
                for p in range(num_pages)
            ]
            per_shard.append(torch.cat(chunks))
        layer_gathered.append(torch.stack(per_shard, dim=0).to(device))

    call_layer = [0]

    def fake_all_gather(output_tensor, input_tensor, group=None):
        assert output_tensor.is_contiguous()
        assert input_tensor.is_contiguous()
        cur = call_layer[0]
        call_layer[0] += 1
        # Verify rank 0's received slice matches what the sender wrote to the GPU ring.
        assert torch.equal(input_tensor, layer_gathered[cur][0])
        output_tensor.copy_(layer_gathered[cur].reshape(-1))

    src = _make_source_pages(
        "local",
        [shard_host_pages[0]],
        [[(0, layer * shard_bytes, shard_bytes)] for layer in range(num_layers)],
    )
    dst_pages = [7, 1, 4]
    dst_tokens = torch.tensor(
        [p * page_tokens + t for p in dst_pages for t in range(page_tokens)],
        dtype=torch.int64,
        device=device,
    )

    sim_runtime = _SimulatedGatherRuntime()
    fake_group = object()
    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_all_gather),
        LoadReceiver(
            [pool],
            receiver_endpoint="sharded-recv",
            local_runtime=sim_runtime,
            tp_group=fake_group,
            ring_config=RingConfig(
                ring_bytes=32 * 1024,
                ring_slots=2,
                max_sources=2,
            ),
        ) as receiver,
    ):
        assert receiver.num_shards == num_shards
        handle = receiver.start_load([src], {"mla": dst_tokens})
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        torch.cuda.synchronize()

        for pos, dst_page in enumerate(dst_pages):
            for layer in range(num_layers):
                expected = truth_pages[pos][layer].to(device)
                got = dst_layers[layer][
                    dst_page * page_tokens : (dst_page + 1) * page_tokens
                ].reshape(-1)
                assert torch.equal(got, expected)

        # Mid-layer early finish_load must cancel cleanly without deadlocking or quarantining.
        call_layer[0] = 0
        handle2 = receiver.start_load([src], {"mla": dst_tokens})
        receiver.wait_layer(handle2, 1)
        receiver.finish_load(handle2)
        assert handle2.done and handle2.cancelled and not handle2.ok
        assert not receiver.quarantined

        # Asymmetric transfer error in sharded mode: wait_layer must still participate in
        # all_gather_into_tensor for every layer (without scattering) so sibling ranks do not
        # deadlock on NCCL, and finish_load must still raise the transfer error.
        for layer_t in dst_layers:
            layer_t.zero_()
        sim_runtime.abort_at_layer = 0
        allgather_layers_seen = [0]

        def count_all_gather(output_tensor, input_tensor, group=None):
            allgather_layers_seen[0] += 1
            output_tensor.zero_()

        with patch("torch.distributed.all_gather_into_tensor", side_effect=count_all_gather):
            handle3 = receiver.start_load([src], {"mla": dst_tokens})
            for layer in range(num_layers):
                receiver.wait_layer(handle3, layer)
            with pytest.raises(RuntimeError, match="aborted"):
                receiver.finish_load(handle3)
        assert allgather_layers_seen[0] == num_layers
        for layer_t in dst_layers:
            assert int(layer_t.sum().item()) == 0
        assert not receiver.quarantined


def test_prefix_receiver_custom_rate_policy_callback():
    """Verify on_first_layer_begin/end passes first_layer_ms to RatePolicy and updates rate."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 6, 4, 32
    page_bytes = page_tokens * row_bytes
    pool, _ = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)
    host_page = torch.randint(
        0, 256, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True
    )
    src = _make_source_pages(
        "local",
        [[host_page]],
        [[(0, layer * page_bytes, page_bytes)] for layer in range(num_layers)],
    )
    dst_tokens = torch.arange(page_tokens, dtype=torch.int64, device=device)

    observed: dict[str, Any] = {}

    class _RecordingRatePolicy:
        def initial_bytes_per_sec(self) -> int:
            return 5_000_000_000

        def compute_load_rates(
            self,
            batch_meta: ForwardBatchMeta,
            remaining_bytes_per_source: list[list[int]],
            first_layer_ms: float,
            startup_wait_ms: float,
            ring_slots: int,
            restore_ms: float,
        ) -> list[int] | None:
            observed["batch_meta"] = batch_meta
            observed["remaining"] = remaining_bytes_per_source
            observed["first_layer_ms"] = first_layer_ms
            observed["ring_slots"] = ring_slots
            return [2_500_000_000]

        def compute_pd_rate(
            self,
            ready_ms: list[float],
            transfer_bytes: list[int],
            deadline_ms: float,
            max_bytes_per_sec: int,
        ) -> int:
            return max_bytes_per_sec

    sim = _SimulatedGatherRuntime(layer_delay_s=0.005)
    with LoadReceiver(
        [pool],
        receiver_endpoint="rate-recv",
        local_runtime=sim,
        rate_policy=_RecordingRatePolicy(),
        ring_config=RingConfig(ring_bytes=32 * 1024, ring_slots=2, max_sources=2),
    ) as receiver:
        meta = ForwardBatchMeta(prefix_tokens=(64,), extend_tokens=(16,), total_tokens=80)
        # Single-pool start_load accepts bare tensor shorthand; on_first_layer_begin keeps meta.
        handle = receiver.start_load([src], dst_tokens, batch_meta=meta)
        receiver.wait_layer(handle, 0)
        receiver.on_first_layer_begin(handle)
        time.sleep(0.002)
        receiver.on_first_layer_end(handle)
        for layer in range(1, num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)

    assert observed["batch_meta"] == meta
    assert observed["first_layer_ms"] >= 1.0
    assert observed["ring_slots"] == 2
    assert sim.rate_updates == [(1, 2_500_000_000)]


def test_prefix_receiver_abort_drained_vs_quarantine_and_page_validation():
    _C = pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 4, 4, 32
    page_bytes = page_tokens * row_bytes
    pool, layers = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)
    host_page = torch.randint(
        0, 256, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True
    )
    src = _make_source_pages(
        "local",
        [[host_page]],
        [[(0, layer * page_bytes, page_bytes)] for layer in range(num_layers)],
    )
    dst_tokens = torch.arange(page_tokens, dtype=torch.int64, device=device)
    small_ring = RingConfig(ring_bytes=32 * 1024, ring_slots=2, max_sources=2)

    # 1) Final-layer abort: drained TRANSFER_FAILED must NOT quarantine.
    sim = _SimulatedGatherRuntime(abort_at_layer=num_layers - 1)
    with LoadReceiver(
        [pool], receiver_endpoint="recv", local_runtime=sim, ring_config=small_ring
    ) as receiver:
        handle = receiver.start_load([src], {"kv": dst_tokens})
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        with pytest.raises(RuntimeError, match="aborted"):
            receiver.finish_load(handle)
        torch.cuda.synchronize()
        assert torch.all(layers[num_layers - 1] == 0)
        assert not receiver.quarantined

        # Incomplete destination page coverage rejected before kernel launch.
        two_page_tokens = torch.arange(2 * page_tokens, dtype=torch.int64, device=device)
        sim.abort_at_layer = None
        bad_handle = receiver.start_load([src], {"kv": two_page_tokens})
        with pytest.raises(ValueError, match="missing 1 destination page"):
            receiver.finish_load(bad_handle)
        assert not receiver.quarantined

        # Next valid load succeeds cleanly.
        handle2 = receiver.start_load([src], {"kv": dst_tokens})
        for layer in range(num_layers):
            receiver.wait_layer(handle2, layer)
        receiver.finish_load(handle2)
        torch.cuda.synchronize()
        for layer in range(num_layers):
            expected = host_page[layer * page_bytes : (layer + 1) * page_bytes].to(device)
            assert torch.equal(layers[layer][:page_tokens].reshape(-1), expected)

    # 2) Undrained EndSession (TIMEOUT) must quarantine the ring and skip MR unregister on close.
    reg_calls: list[int] = []
    unreg_calls: list[int] = []
    timeout_sim = _SimulatedGatherRuntime(end_session_error_code=_C.ErrorCode.TIMEOUT)
    receiver = LoadReceiver(
        [pool],
        receiver_endpoint="recv",
        local_runtime=timeout_sim,
        ring_config=small_ring,
        register_gpu_memory=lambda ptr, _sz: reg_calls.append(ptr),
        unregister_gpu_memory=lambda ptr: unreg_calls.append(ptr),
    )
    assert len(reg_calls) == 2
    handle = receiver.start_load([src], {"kv": dst_tokens})
    with pytest.raises(RuntimeError, match="quarantined"):
        receiver.finish_load(handle)
    assert receiver.quarantined
    with pytest.raises(RuntimeError, match="quarantined"):
        receiver.start_load([src], {"kv": dst_tokens})
    with pytest.raises(RuntimeError, match="undrained"):
        receiver.close()
    assert unreg_calls == []


def test_rivus_transport_facade_and_strided_lazy_packer():
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 4, 4, 32
    page_bytes = page_tokens * row_bytes
    pool, layers = _make_pool("kv", num_layers, 8, page_tokens, row_bytes, random_fill=True)
    dst_pd_pool, dst_pd_layers = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)

    strided_backing = [
        torch.zeros((8 * page_tokens, 64), dtype=torch.uint8, device=device)
        for _ in range(num_layers)
    ]
    strided_layers = [t[:, :32] for t in strided_backing]
    strided_pool = KVPoolSpec(
        name="strided",
        buffers=[KVBuffer(strided_layers, {i: i for i in range(num_layers)}, page_tokens)],
        page_tokens=page_tokens,
        num_layers=num_layers,
    )

    sim = _SimulatedGatherRuntime(remaining_bytes_per_sec=25_000_000_000)
    with RivusTransport(
        [pool, strided_pool],
        nic="mlx5_0",
        runtime=sim,
        start_rpc_server=False,
        ring_config=RingConfig(ring_bytes=64 * 1024, ring_slots=2, max_sources=2),
        packer_max_pages=8,
    ) as transport:
        assert transport.remaining_bandwidth() == 25_000_000_000

        with pytest.raises(ValueError, match="tightly packed"):
            transport.pack_pages("strided", torch.tensor([0], dtype=torch.int64, device=device))

        with transport.create_pd_receive_pool({"kv": 4}) as own_pd_pool:
            assert own_pd_pool.target_names == ("kv",)
            assert own_pd_pool.free_pages("kv") == 4
        with pytest.raises(KeyError, match="unknown pool"):
            transport.create_pd_receive_pool({"missing": 4})

        with PDReceivePool([dst_pd_pool], capacity_pages={"kv": 8}) as pd_pool:
            src_ids = torch.tensor([6, 2], dtype=torch.int64, device=device)
            dst_ids = torch.tensor([3, 7], dtype=torch.int64, device=device)
            ptrs, sizes = transport.pack_pages("kv", src_ids)

            res = pd_pool.reserve("pd-1", {"kv": 2})
            dst_addrs = [res.slices["kv"].addr, res.slices["kv"].addr + sizes[0]]
            transport.send_pd(
                peer_endpoint="decode-0",
                src_addrs=ptrs,
                dst_addrs=dst_addrs,
                sizes=sizes,
                request_id="pd-1",
                rate_bytes_per_sec=UNLIMITED_RATE,
            )
            assert len(sim.pd_pushes) == 1
            assert sim.pd_pushes[0][0] == "decode-0"

            assert pd_pool.target_names_for("kv") == ("kv",)
            pd_pool.bind_pages(res, {"kv": dst_ids})
            pd_pool.restore(res).synchronize()
            pd_pool.release(res)

            for s_id, d_id in zip(src_ids.tolist(), dst_ids.tolist()):
                for layer in range(num_layers):
                    assert torch.equal(
                        dst_pd_layers[layer][d_id * page_tokens : (d_id + 1) * page_tokens],
                        layers[layer][s_id * page_tokens : (s_id + 1) * page_tokens],
                    )

        # Verify RivusTransport.close() closes still-open PDReceivePools it created.
        tracked_pd_pool = transport.create_pd_receive_pool({"kv": 2})

        transport.cancel_pd("pd-cancelled")
        with pytest.raises(RuntimeError, match="cancelled"):
            transport.send_pd("decode-0", [], [], [], request_id="pd-cancelled")
        with pytest.raises(ValueError, match="timeout_s"):
            transport.send_pd("decode-0", [], [], [], request_id="pd-bad-to", timeout_s=0.0)

        sig = PDLayerSignal(num_layers)
        sig.publish(0)
        sig.wait(0)
        assert sig.completed_layers() == 1

        host_kv = torch.randint(
            0, 256, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True
        )
        host_strided = torch.randint(
            0, 256, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True
        )
        src = _make_source_pages(
            "local",
            [[host_kv], [host_strided]],
            [
                [(0, layer * page_bytes, page_bytes), (1, layer * page_bytes, page_bytes)]
                for layer in range(num_layers)
            ],
        )
        dst_tokens = torch.arange(page_tokens, 2 * page_tokens, dtype=torch.int64, device=device)
        handle = transport.start_load([src], {"kv": dst_tokens, "strided": dst_tokens})
        for layer in range(num_layers):
            transport.wait_layer(handle, layer)
        transport.finish_load(handle)
        assert handle.done and handle.ok
        torch.cuda.synchronize()
        for layer in range(num_layers):
            exp_kv = host_kv[layer * page_bytes : (layer + 1) * page_bytes].to(device)
            exp_st = host_strided[layer * page_bytes : (layer + 1) * page_bytes].to(device)
            assert torch.equal(layers[layer][page_tokens : 2 * page_tokens].reshape(-1), exp_kv)
            assert torch.equal(
                strided_layers[layer][page_tokens : 2 * page_tokens].reshape(-1), exp_st
            )

    # Calling finish_load / cancel_load after close() must not raise AssertionError.
    transport.finish_load(handle)
    transport.cancel_load(handle)
    with pytest.raises(RuntimeError, match="closed"):
        tracked_pd_pool.free_pages("kv")


def test_load_receiver_startup_failure_raises_and_unregisters_mrs(monkeypatch):
    pytest.importorskip("rivus._C")

    pool, _ = _make_pool("kv", 2, 4, 4, 32)
    reg_calls: list[int] = []
    unreg_calls: list[int] = []

    def _boom(_self):
        raise RuntimeError("injected warmup failure")

    monkeypatch.setattr(LoadReceiver, "_warmup_scatter_kernel", _boom)
    with pytest.raises(RuntimeError, match="failed during startup"):
        LoadReceiver(
            [pool],
            receiver_endpoint="recv",
            local_runtime=_SimulatedGatherRuntime(),
            ring_config=RingConfig(ring_bytes=4 * 1024 * 1024, ring_slots=2),
            register_gpu_memory=lambda ptr, _sz: reg_calls.append(ptr),
            unregister_gpu_memory=lambda ptr: unreg_calls.append(ptr),
        )
    assert len(reg_calls) == 2
    assert set(unreg_calls) == set(reg_calls)


def test_load_receiver_multisource_sharded_canonical_and_close_no_deadlock(monkeypatch):
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 2, 4, 32
    full_page_bytes = page_tokens * row_bytes  # 128B -> 2 shards of 64B each
    shard_bytes = 64
    pool, layers = _make_pool(
        "kv",
        num_layers,
        8,
        page_tokens,
        row_bytes,
        rank_replicated=True,
        sharding_mode="sharded",
    )
    # Build 2 pages split across 2 sources in reversed dst_page_positions ([1] and [0]).
    full_pages = [
        torch.randint(1, 200, (num_layers, full_page_bytes), dtype=torch.uint8) for _ in range(2)
    ]
    shard0_pages = [p[:, :shard_bytes].contiguous() for p in full_pages]
    shard1_pages = [p[:, shard_bytes:].contiguous() for p in full_pages]

    src0 = LoadSource(
        pages=_make_source_pages(
            "local",
            [[shard0_pages[1].reshape(-1)]],
            [[(0, layer * shard_bytes, shard_bytes)] for layer in range(num_layers)],
        ),
        dst_page_positions={0: [1]},
    )
    src1 = LoadSource(
        pages=_make_source_pages(
            "local",
            [[shard0_pages[0].reshape(-1)]],
            [[(0, layer * shard_bytes, shard_bytes)] for layer in range(num_layers)],
        ),
        dst_page_positions={0: [0]},
    )

    # Simulate rank 1 having canonical [page0_s1, page1_s1] per layer independent of source split.
    layer_idx = {"cur": 0}

    def _fake_all_gather(dst, src, group=None):
        cur_layer = layer_idx["cur"]
        layer_idx["cur"] += 1
        n = src.numel()
        dst[:n].copy_(src)
        rank1 = torch.cat([shard1_pages[0][cur_layer], shard1_pages[1][cur_layer]]).to(device)
        dst[n : 2 * n].copy_(rank1)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", _fake_all_gather)

    sim = _SimulatedGatherRuntime()
    receiver = LoadReceiver(
        [pool],
        receiver_endpoint="recv",
        local_runtime=sim,
        tp_group=object(),
        ring_config=RingConfig(ring_bytes=4 * 1024 * 1024, ring_slots=2),
    )
    try:
        dst_tokens = torch.arange(2 * page_tokens, dtype=torch.int64, device=device)
        handle = receiver.start_load([src0, src1], dst_tokens)
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        torch.cuda.synchronize()
        for layer in range(num_layers):
            for p_idx in range(2):
                got = layers[layer][p_idx * page_tokens : (p_idx + 1) * page_tokens].reshape(-1)
                assert torch.equal(got, full_pages[p_idx][layer].to(device))

        # Queue 2 sharded loads and close() immediately without waiting -> must not deadlock.
        h1 = receiver.start_load([src0, src1], dst_tokens)
        h2 = receiver.start_load([src0, src1], dst_tokens)
        receiver.close()
        receiver.finish_load(h1)
        receiver.finish_load(h2)
    finally:
        receiver.close()


def test_rivus_transport_pd_session_and_register_memory():
    pytest.importorskip("rivus._C")

    pool, _ = _make_pool("kv", 2, 4, 4, 32)
    reg_calls: list[tuple[int, int]] = []
    unreg_calls: list[int] = []
    pushed: list[tuple[int, list[int], list[int], list[int], int]] = []
    rate_updates: list[tuple[int, int]] = []
    ended: list[int] = []

    class _FakePDRuntime:
        source_epoch = None

        def __init__(self) -> None:
            from rivus import _C

            self.source_epoch = _C.Epoch(1, 1)
            self._next_sid = 10

        def start_direct_push_session(self, _cfg):
            from types import SimpleNamespace

            sid = self._next_sid
            self._next_sid += 1
            return SimpleNamespace(session_id=sid)

        def push_ranges(self, sid, src_addrs, dst_addrs, sizes, timeout_ms):
            pushed.append((sid, src_addrs, dst_addrs, sizes, timeout_ms))

        def set_session_rate(self, sid, bps):
            rate_updates.append((sid, bps))

        def end_session(self, sid):
            ended.append(sid)

        def drain_all_sessions(self):
            pass

    rt = _FakePDRuntime()
    with RivusTransport(
        [pool],
        nic="mlx5_0",
        runtime=rt,
        start_rpc_server=False,
        receiver_endpoint="127.0.0.1:16639",
        register_gpu_memory=lambda ptr, sz: reg_calls.append((ptr, sz)),
        unregister_gpu_memory=lambda ptr: unreg_calls.append(ptr),
    ) as tx:
        # 1) register_memory is idempotent on exact match and rejects size mismatch.
        tx.register_memory(0x100000, 4096)
        tx.register_memory(0x100000, 4096)
        tx.register_memory(0x200000, 8192)
        with pytest.raises(ValueError, match="already registered"):
            tx.register_memory(0x100000, 8192)
        tx.unregister_memory(0x100000)
        tx.unregister_memory(0x100000)  # idempotent no-op
        assert (0x100000, 4096) in reg_calls
        assert (0x200000, 8192) in reg_calls
        assert unreg_calls.count(0x100000) == 1

        # 2) Multi-layer PDSession reuses one sid, supports set_rate & empty push, closes once.
        with tx.open_pd_session("decode-0", "req-layers", rate_bytes_per_sec=1_000_000) as sess:
            assert sess.request_id == "req-layers"
            assert not sess.closed
            sess.push([], [], [])
            sess.push([0x10], [0x20], [64], timeout_s=5.0)
            sess.set_rate(2_000_000)
            sess.push([0x30], [0x40], [128], timeout_s=5.0)
        assert sess.closed
        sess.close()  # idempotent
        with pytest.raises(RuntimeError, match="closed"):
            sess.push([0x10], [0x20], [64])

        # 3) Pre-open cancel_pd rejects the upcoming session cleanly.
        tx.cancel_pd("req-cancelled")
        with pytest.raises(RuntimeError, match="cancelled"):
            tx.open_pd_session("decode-0", "req-cancelled")

    # 0x200000 was not manually unregistered -> transport.close() must auto-unregister it.
    assert 0x200000 in unreg_calls
    assert pushed == [
        (10, [0x10], [0x20], [64], 5000),
        (10, [0x30], [0x40], [128], 5000),
    ]
    assert rate_updates == [(10, 2_000_000)]
    assert ended == [10]


def test_cuda_device_doorbell_credit_wrap_error_and_cancel():
    """Verify CUDA cuStreamWaitValue64 device doorbell: credit wrap, source error, and cancel."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 6, 4, 64
    page_bytes = page_tokens * row_bytes
    num_pages = 3

    # 1) Normal multi-layer load with credit wrap-around (6 layers > ring_slots=2).
    pool, layers = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)
    host_pages = [
        torch.randint(1, 250, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(num_pages)
    ]
    src = _make_source_pages(
        "local",
        [host_pages],
        [[(0, layer * page_bytes, page_bytes)] for layer in range(num_layers)],
    )
    sim_rt = _SimulatedGatherRuntime()
    with LoadReceiver(
        [pool],
        receiver_endpoint="recv-dev",
        local_runtime=sim_rt,
        ring_config=RingConfig(
            ring_bytes=4 * 1024 * 1024,
            ring_slots=2,
        ),
    ) as receiver:
        page_slots = [5, 1, 7]
        dst_tokens = torch.tensor(
            [p * page_tokens + t for p in page_slots for t in range(page_tokens)],
            dtype=torch.int64,
            device=device,
        )
        handle = receiver.start_load([src], {"kv": dst_tokens})
        try:
            for layer in range(num_layers):
                receiver.wait_layer(handle, layer)
        finally:
            receiver.finish_load(handle)
        assert handle.done and handle.ok
        torch.cuda.synchronize()
        for layer in range(num_layers):
            for idx, slot in enumerate(page_slots):
                expected = host_pages[idx][layer * page_bytes : (layer + 1) * page_bytes].to(device)
                actual = layers[layer][slot * page_tokens : (slot + 1) * page_tokens].reshape(-1)
                assert torch.equal(actual, expected)

    # 2) Source DOORBELL_ERROR at layer 2 must unblock cleanly without corrupting layers 2..5.
    pool_err, layers_err = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)
    err_rt = _SimulatedGatherRuntime(abort_at_layer=2)
    with LoadReceiver(
        [pool_err],
        receiver_endpoint="recv-err",
        local_runtime=err_rt,
        ring_config=RingConfig(
            ring_bytes=4 * 1024 * 1024,
            ring_slots=2,
        ),
    ) as receiver:
        receiver._ring.fill_(0xCD)
        torch.cuda.synchronize()
        dst_tokens = torch.arange(num_pages * page_tokens, dtype=torch.int64, device=device)
        handle = receiver.start_load([src], {"kv": dst_tokens})
        with pytest.raises(RuntimeError, match="DOORBELL_ERROR|TRANSFER_FAILED"):
            try:
                receiver.wait_layer(handle, 0)
            finally:
                receiver.finish_load(handle)
        torch.cuda.synchronize()
        # Layers 2..5 must remain zero (abort_flag skipped scatter on device).
        for layer in range(2, num_layers):
            assert torch.all(layers_err[layer] == 0)
        assert not receiver.quarantined

    # 3) Mid-load cancel must unblock cuStreamWaitValue64 cleanly without quarantine.
    pool_can, _ = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)
    slow_rt = _SimulatedGatherRuntime(layer_delay_s=0.1)
    with LoadReceiver(
        [pool_can],
        receiver_endpoint="recv-cancel",
        local_runtime=slow_rt,
        ring_config=RingConfig(
            ring_bytes=4 * 1024 * 1024,
            ring_slots=2,
        ),
    ) as receiver:
        dst_tokens = torch.arange(num_pages * page_tokens, dtype=torch.int64, device=device)
        handle = receiver.start_load([src], {"kv": dst_tokens})
        time.sleep(0.02)
        receiver.cancel_load(handle)
        receiver.finish_load(handle)
        assert handle.done and not handle.ok
        assert not receiver.quarantined


def test_cuda_device_doorbell_multisource_partial_abort_fast_fail():
    """One aborting source must write DOORBELL_ERROR to sibling credit slots and fail fast."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 6, 4, 64
    page_bytes = page_tokens * row_bytes
    pool, layers = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)
    pages_a = [
        torch.randint(1, 250, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    pages_b = [
        torch.randint(1, 250, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    slices = [[(0, layer * page_bytes, page_bytes)] for layer in range(num_layers)]
    src0 = _make_source_pages("local", [pages_a], slices)
    src1 = _make_source_pages("local", [pages_b], slices)

    # Session 1 (src0) is healthy and wraps ring_slots=2; session 2 (src1) aborts at layer 0.
    sim_rt = _SimulatedGatherRuntime(abort_at_layer_by_session={2: 0})
    with LoadReceiver(
        [pool],
        receiver_endpoint="recv-partial-abort",
        local_runtime=sim_rt,
        ring_config=RingConfig(
            ring_bytes=4 * 1024 * 1024,
            ring_slots=2,
            max_sources=4,
            transfer_timeout_s=10.0,
        ),
    ) as receiver:
        dst_tokens = torch.arange(4 * page_tokens, dtype=torch.int64, device=device)
        t0 = time.perf_counter()
        handle = receiver.start_load([src0, src1], {"kv": dst_tokens})
        with pytest.raises(RuntimeError, match="DOORBELL_ERROR|aborted"):
            receiver.finish_load(handle)
        elapsed_s = time.perf_counter() - t0
        assert elapsed_s < 3.0, f"multi-source partial abort stalled for {elapsed_s:.2f}s"
        assert 1 in sim_rt.credit_aborted_sessions
        torch.cuda.synchronize()
        for layer in range(num_layers):
            assert torch.all(layers[layer] == 0)
        assert not receiver.quarantined


def test_cuda_device_doorbell_pipelined_handles_isolated_event_banks():
    """Queued handles must acquire distinct event banks until finish_load releases them."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, page_tokens, row_bytes = 4, 4, 64
    page_bytes = page_tokens * row_bytes
    pool, layers = _make_pool("kv", num_layers, 8, page_tokens, row_bytes)
    slices = [[(0, layer * page_bytes, page_bytes)] for layer in range(num_layers)]

    pages_1 = [
        torch.randint(1, 250, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    pages_2 = [
        torch.randint(1, 250, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    src1 = _make_source_pages("local", [pages_1], slices)
    src2 = _make_source_pages("local", [pages_2], slices)

    sim_rt = _SimulatedGatherRuntime(layer_delay_s=0.002)
    with LoadReceiver(
        [pool],
        receiver_endpoint="recv-event-banks",
        local_runtime=sim_rt,
        ring_config=RingConfig(ring_bytes=4 * 1024 * 1024, ring_slots=2),
    ) as receiver:
        dst1 = torch.arange(0, 2 * page_tokens, dtype=torch.int64, device=device)
        dst2 = torch.arange(2 * page_tokens, 4 * page_tokens, dtype=torch.int64, device=device)
        h1 = receiver.start_load([src1], {"kv": dst1})
        h2 = receiver.start_load([src2], {"kv": dst2})
        # Consume both handles before calling finish_load(h1) so h1 and h2 overlap bank ownership.
        for layer in range(num_layers):
            receiver.wait_layer(h1, layer)
        for layer in range(num_layers):
            receiver.wait_layer(h2, layer)
        bank1 = h1._event_bank
        bank2 = h2._event_bank
        assert bank1 is not None and bank2 is not None and bank1 is not bank2
        receiver.finish_load(h1)
        receiver.finish_load(h2)
        assert h1._event_bank is None and h2._event_bank is None
        torch.cuda.synchronize()

        for layer in range(num_layers):
            for idx in range(2):
                exp1 = pages_1[idx][layer * page_bytes : (layer + 1) * page_bytes].to(device)
                exp2 = pages_2[idx][layer * page_bytes : (layer + 1) * page_bytes].to(device)
                got1 = layers[layer][idx * page_tokens : (idx + 1) * page_tokens].reshape(-1)
                got2 = layers[layer][
                    (idx + 2) * page_tokens : (idx + 3) * page_tokens
                ].reshape(-1)
                assert torch.equal(got1, exp1)
                assert torch.equal(got2, exp2)

        # Next load must reuse a pooled event bank rather than allocating endlessly.
        h3 = receiver.start_load([src1], {"kv": dst1})
        for layer in range(num_layers):
            receiver.wait_layer(h3, layer)
        assert h3._event_bank is bank1 or h3._event_bank is bank2
        receiver.finish_load(h3)


def test_cuda_device_doorbell_sharded_slow_source_cancel_no_deadlock():
    """Cancelling a sharded load while a slow source stalls must abort cleanly without deadlock."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_shards, num_layers, page_tokens, row_bytes = 2, 6, 4, 32
    full_page_bytes = page_tokens * row_bytes
    shard_bytes = compute_shard_bytes(full_page_bytes, num_shards)
    pool, _ = _make_pool(
        "mla",
        num_layers,
        8,
        page_tokens,
        row_bytes,
        rank_replicated=True,
        sharding_mode="sharded",
    )
    shard_page = torch.randint(
        1, 250, (num_layers * shard_bytes,), dtype=torch.uint8, pin_memory=True
    )
    src = _make_source_pages(
        "local",
        [[shard_page]],
        [[(0, layer * shard_bytes, shard_bytes)] for layer in range(num_layers)],
    )
    dst_tokens = torch.arange(page_tokens, dtype=torch.int64, device=device)

    def _noop_all_gather(output_tensor, input_tensor, group=None):
        output_tensor.zero_()

    # Slow source (0.2s/layer) ensures _load_stream is actively blocked in wait_doorbell when
    # finish_load cancels mid-transfer; without _doorbell.abort() this would deadlock forever.
    slow_rt = _SimulatedGatherRuntime(layer_delay_s=0.2)
    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=_noop_all_gather),
        LoadReceiver(
            [pool],
            receiver_endpoint="recv-sharded-slow-cancel",
            local_runtime=slow_rt,
            tp_group=object(),
            ring_config=RingConfig(
                ring_bytes=4 * 1024 * 1024,
                ring_slots=2,
                transfer_timeout_s=5.0,
            ),
        ) as receiver,
    ):
        t0 = time.perf_counter()
        handle = receiver.start_load([src], {"mla": dst_tokens})
        receiver.wait_layer(handle, 0)
        receiver.finish_load(handle)
        elapsed_s = time.perf_counter() - t0
        assert elapsed_s < 2.0, f"sharded mid-load cancel stalled for {elapsed_s:.2f}s"
        assert handle.done and handle.cancelled and not handle.ok
        assert not receiver.quarantined


def test_prefix_receiver_heterogeneous_page_tokens_and_mixed_sharding():
    """Verify hybrid MLA (sharded, page_tokens=4) + Mamba/KDA (direct, page_tokens=1) load."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, num_shards = 4, 2
    kv_page_tokens, kv_row_bytes = 4, 32
    kv_full_bytes = kv_page_tokens * kv_row_bytes
    kv_shard_bytes = compute_shard_bytes(kv_full_bytes, num_shards)
    ssm_bytes, conv_bytes = 128, 32

    # Disjoint layers: KV on {0, 2} (sharded), Mamba/KDA on {1, 3} (direct, 2 buffers).
    kv_layers = [torch.zeros((32, kv_row_bytes), dtype=torch.uint8, device=device) for _ in range(2)]
    ssm_layers = [torch.zeros((8, ssm_bytes), dtype=torch.uint8, device=device) for _ in range(2)]
    conv_layers = [torch.zeros((8, conv_bytes), dtype=torch.uint8, device=device) for _ in range(2)]

    kv_pool = KVPoolSpec(
        "kv",
        [KVBuffer(kv_layers, {0: 0, 2: 1}, rows_per_page=kv_page_tokens)],
        page_tokens=kv_page_tokens,
        num_layers=num_layers,
        rank_replicated=True,
        sharding_mode="sharded",
    )
    mamba_pool = KVPoolSpec(
        "mamba",
        [
            KVBuffer(ssm_layers, {1: 0, 3: 1}, rows_per_page=1),
            KVBuffer(conv_layers, {1: 0, 3: 1}, rows_per_page=1),
        ],
        page_tokens=1,
        num_layers=num_layers,
        rank_replicated=False,
        sharding_mode="direct",
    )

    # Reject sharded + direct pools overlapping on the same logical layer.
    overlap_mamba = KVPoolSpec(
        "mamba",
        [KVBuffer(ssm_layers, {0: 0, 1: 1}, rows_per_page=1)],
        page_tokens=1,
        num_layers=num_layers,
        rank_replicated=False,
        sharding_mode="direct",
    )
    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        pytest.raises(ValueError, match="mixes incompatible sharding counts"),
    ):
        LoadReceiver(
            [kv_pool, overlap_mamba],
            receiver_endpoint="overlap-bad",
            local_runtime=_SimulatedGatherRuntime(),
            tp_group=object(),
        )

    kv_dst_pages = [6, 1, 4]
    mamba_dst_slot = 5
    kv_truth = [
        torch.randint(0, 256, (2, kv_full_bytes), dtype=torch.uint8) for _ in kv_dst_pages
    ]
    # Pack each rank's 2 KV layers contiguously per page: [layer0_shard, layer2_shard].
    kv_host_rank0 = [
        torch.cat(
            [
                truth[0, :kv_shard_bytes],
                truth[1, :kv_shard_bytes],
            ]
        ).pin_memory()
        for truth in kv_truth
    ]
    allgather_payloads = {
        0: torch.stack(
            [
                torch.cat([t[0, s * kv_shard_bytes : (s + 1) * kv_shard_bytes] for t in kv_truth])
                for s in range(num_shards)
            ]
        ).to(device),
        2: torch.stack(
            [
                torch.cat([t[1, s * kv_shard_bytes : (s + 1) * kv_shard_bytes] for t in kv_truth])
                for s in range(num_shards)
            ]
        ).to(device),
    }

    ssm_truth = torch.randint(0, 256, (2, ssm_bytes), dtype=torch.uint8)
    conv_truth = torch.randint(0, 256, (2, conv_bytes), dtype=torch.uint8)
    mamba_host_obj = torch.cat([ssm_truth.reshape(-1), conv_truth.reshape(-1)]).pin_memory()

    # Layer layouts: layer 0 & 2 carry KV shard; layer 1 & 3 carry Mamba (ssm + conv).
    layer_slices = [
        [(0, 0, kv_shard_bytes)],
        [(1, 0, ssm_bytes), (1, 2 * ssm_bytes, conv_bytes)],
        [(0, kv_shard_bytes, kv_shard_bytes)],
        [(1, ssm_bytes, ssm_bytes), (1, 2 * ssm_bytes + conv_bytes, conv_bytes)],
    ]
    src = _make_source_pages("local", [kv_host_rank0, [mamba_host_obj]], layer_slices)

    kv_dst_tokens = torch.tensor(
        [p * kv_page_tokens + t for p in kv_dst_pages for t in range(kv_page_tokens)],
        dtype=torch.int64,
        device=device,
    )
    mamba_dst_indices = torch.tensor([mamba_dst_slot], dtype=torch.int64, device=device)

    allgather_layers = [0, 2]
    allgather_seen: list[int] = []

    def fake_all_gather(output_tensor, input_tensor, group=None):
        layer_id = allgather_layers[len(allgather_seen)]
        allgather_seen.append(layer_id)
        assert torch.equal(input_tensor, allgather_payloads[layer_id][0])
        output_tensor.copy_(allgather_payloads[layer_id].reshape(-1))

    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_all_gather),
        LoadReceiver(
            [kv_pool, mamba_pool],
            receiver_endpoint="hybrid-kda-recv",
            local_runtime=_SimulatedGatherRuntime(),
            tp_group=object(),
            ring_config=RingConfig(ring_bytes=32 * 1024, ring_slots=2, max_sources=2),
        ) as receiver,
    ):
        assert receiver.num_shards == num_shards
        handle = receiver.start_load(
            [src], {"kv": kv_dst_tokens, "mamba": mamba_dst_indices}
        )
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        torch.cuda.synchronize()

    # AllGather must fire ONLY on the sharded KV layers (0 and 2), never on direct Mamba layers.
    assert allgather_seen == [0, 2]
    for pos, page_id in enumerate(kv_dst_pages):
        for phys in range(2):
            got = kv_layers[phys][
                page_id * kv_page_tokens : (page_id + 1) * kv_page_tokens
            ].reshape(-1)
            assert torch.equal(got, kv_truth[pos][phys].to(device))
    for phys in range(2):
        assert torch.equal(ssm_layers[phys][mamba_dst_slot], ssm_truth[phys].to(device))
        assert torch.equal(conv_layers[phys][mamba_dst_slot], conv_truth[phys].to(device))


def test_elastic_ring_direct_tiny_ring_sublayer_split():
    """Oversized layers split transparently into pipelined sub-layers across a tiny ring."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, num_pages, page_tokens, row_bytes = 4, 12, 4, 128
    page_bytes = page_tokens * row_bytes  # 512 B/page; 12 pages = 6144 B/layer
    pool, layers = _make_pool("kv", num_layers, 16, page_tokens, row_bytes)

    host_pages = [
        torch.randint(1, 250, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(num_pages)
    ]
    slices = [[(0, layer * page_bytes, page_bytes)] for layer in range(num_layers)]
    src = _make_source_pages("local", [host_pages], slices)

    # Ring slot capacity = 1024 B (holds 2 pages) -> 12 pages split into 6 sub-layers/layer = 24.
    tiny_ring = RingConfig(ring_bytes=2 * 1024, ring_slots=2, max_sources=2)
    dst_page_slots = [15, 2, 11, 0, 9, 5, 14, 3, 7, 1, 13, 6]
    dst_tokens = torch.tensor(
        [p * page_tokens + t for p in dst_page_slots for t in range(page_tokens)],
        dtype=torch.int64,
        device=device,
    )

    sim = _SimulatedGatherRuntime()
    with LoadReceiver(
        [pool], receiver_endpoint="elastic-direct", local_runtime=sim, ring_config=tiny_ring
    ) as receiver:
        handle = receiver.start_load([src], {"kv": dst_tokens})
        assert handle._schedule.is_split is True
        assert handle._schedule.num_virtual_layers == num_layers * 6
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        assert handle.ok
        torch.cuda.synchronize()

        for layer in range(num_layers):
            for idx, page_slot in enumerate(dst_page_slots):
                expected = host_pages[idx][layer * page_bytes : (layer + 1) * page_bytes].to(
                    device
                )
                actual = layers[layer][
                    page_slot * page_tokens : (page_slot + 1) * page_tokens
                ].reshape(-1)
                assert torch.equal(actual, expected)

        # Unsplit fast path when prefix fits in one slot (2 pages = 1024 B).
        small_src = _make_source_pages("local", [host_pages[:2]], slices)
        small_dst = torch.arange(2 * page_tokens, dtype=torch.int64, device=device)
        handle_small = receiver.start_load([small_src], {"kv": small_dst})
        assert handle_small._schedule.is_split is False
        assert handle_small._schedule.num_virtual_layers == num_layers
        for layer in range(num_layers):
            receiver.wait_layer(handle_small, layer)
        receiver.finish_load(handle_small)
        assert handle_small.ok

    # Single page exceeding slot capacity must raise a clear ValueError.
    too_small_ring = RingConfig(ring_bytes=512, ring_slots=2, max_sources=2)  # 256 B/slot < 512 B
    with LoadReceiver(
        [pool], receiver_endpoint="elastic-too-small", local_runtime=sim, ring_config=too_small_ring
    ) as receiver:
        with pytest.raises(ValueError, match="single page.*exceeds"):
            receiver.start_load([src], {"kv": dst_tokens})


def test_elastic_ring_multisource_interleaved_split_and_rate_policy():
    """Multi-source interleaved pages split cleanly even when a source has 0 pages in a chunk."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, num_pages, page_tokens, row_bytes = 3, 10, 4, 128
    page_bytes = page_tokens * row_bytes  # 512 B/page
    pool, layers = _make_pool("kv", num_layers, 12, page_tokens, row_bytes)

    all_pages = [
        torch.randint(1, 250, (num_layers * page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(num_pages)
    ]
    slices = [[(0, layer * page_bytes, page_bytes)] for layer in range(num_layers)]
    # Source 0 owns pages [0, 1, 2, 5, 7]; source 1 owns [3, 4, 6, 8, 9].
    # With chunk_pages=2: chunk [0, 2) has ONLY source 0 (source 1 sends 0 B on that vlayer!).
    pos0 = [0, 1, 2, 5, 7]
    pos1 = [3, 4, 6, 8, 9]
    src0 = _make_source_pages("local", [[all_pages[i] for i in pos0]], slices)
    src1 = _make_source_pages("local", [[all_pages[i] for i in pos1]], slices)

    # Slot capacity = 1280 B, max_sources = 4 -> align headroom 64 B -> budget 1216 B -> 2 pages/slot.
    tiny_ring = RingConfig(ring_bytes=2 * 1280, ring_slots=2, max_sources=4)
    dst_tokens = torch.arange(num_pages * page_tokens, dtype=torch.int64, device=device)

    seen_remaining: list[list[list[int]]] = []

    class _SpyPolicy:
        def initial_bytes_per_sec(self) -> int:
            return UNLIMITED_RATE

        def compute_load_rates(
            self,
            batch_meta,
            remaining_bytes_per_source,
            first_layer_ms,
            startup_wait_ms,
            ring_slots,
            restore_ms,
        ):
            seen_remaining.append(remaining_bytes_per_source)
            return [1_000_000_000] * len(remaining_bytes_per_source)

        def compute_pd_rate(self, ready_ms, transfer_bytes, deadline_ms, max_bytes_per_sec):
            return max_bytes_per_sec

    sim = _SimulatedGatherRuntime(layer_delay_s=0.002)
    with LoadReceiver(
        [pool],
        receiver_endpoint="elastic-multisrc",
        local_runtime=sim,
        rate_policy=_SpyPolicy(),  # type: ignore[arg-type]
        ring_config=tiny_ring,
    ) as receiver:
        handle = receiver.start_load(
            [LoadSource(src0, {0: pos0}), LoadSource(src1, {0: pos1})],
            {"kv": dst_tokens},
            batch_meta=ForwardBatchMeta(prefix_tokens=(40,), extend_tokens=(4,), total_tokens=44),
        )
        assert handle._schedule.is_split is True
        assert handle._schedule.num_virtual_layers == num_layers * 5
        receiver.wait_layer(handle, 0)
        receiver.on_first_layer_begin(handle)
        receiver.on_first_layer_end(handle)
        for layer in range(1, num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        assert handle.ok
        torch.cuda.synchronize()

    for layer in range(num_layers):
        for p in range(num_pages):
            expected = all_pages[p][layer * page_bytes : (layer + 1) * page_bytes].to(device)
            actual = layers[layer][p * page_tokens : (p + 1) * page_tokens].reshape(-1)
            assert torch.equal(actual, expected)
    assert seen_remaining, "RatePolicy should be invoked with logical-layer byte sums"
    for src_rem in seen_remaining[0]:
        assert all(b == 5 * page_bytes for b in src_rem)


def test_elastic_ring_sharded_canonical_noncanonical_and_error_alignment():
    """Sharded AllGather splits rank-invariantly for canonical, multi-source, and error paths."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers, num_pages, page_tokens, row_bytes = 2, 6, 4, 128
    num_shards = 2
    full_page_bytes = page_tokens * row_bytes  # 512 B
    shard_bytes = compute_shard_bytes(full_page_bytes, num_shards)  # 256 B

    pool, layers = _make_pool(
        "kv", num_layers, 8, page_tokens, row_bytes, rank_replicated=True, sharding_mode="sharded"
    )
    truth = [
        torch.randint(1, 250, (num_layers, full_page_bytes), dtype=torch.uint8)
        for _ in range(num_pages)
    ]
    rank0_pages = [
        torch.cat([truth[p][l, :shard_bytes] for l in range(num_layers)]).pin_memory()
        for p in range(num_pages)
    ]
    slices = [[(0, l * shard_bytes, shard_bytes)] for l in range(num_layers)]
    dst_tokens = torch.arange(num_pages * page_tokens, dtype=torch.int64, device=device)

    # Slot capacity = 640 B, max_sources = 4 -> headroom 64 B -> budget 576 B -> 2 pages/vlayer.
    # 6 pages -> 3 sub-layers per logical layer = 6 virtual layers total.
    tiny_ring = RingConfig(ring_bytes=2 * 640, ring_slots=2, max_sources=4)

    expected_vlayer_chunks = [
        (layer, lo, min(lo + 2, num_pages))
        for layer in range(num_layers)
        for lo in range(0, num_pages, 2)
    ]
    allgather_chunks = [
        torch.stack(
            [
                torch.cat(
                    [
                        truth[p][layer, s * shard_bytes : (s + 1) * shard_bytes]
                        for p in range(lo, hi)
                    ]
                )
                for s in range(num_shards)
            ]
        ).to(device)
        for layer, lo, hi in expected_vlayer_chunks
    ]

    # 1) Canonical single-source sharded split.
    seen_canonical: list[int] = []

    def fake_allgather_canonical(output_tensor, input_tensor, group=None):
        idx = len(seen_canonical)
        seen_canonical.append(idx)
        assert torch.equal(input_tensor, allgather_chunks[idx][0])
        output_tensor.copy_(allgather_chunks[idx].reshape(-1))

    src_single = _make_source_pages("local", [rank0_pages], slices)
    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_allgather_canonical),
        LoadReceiver(
            [pool],
            receiver_endpoint="elastic-sharded-canon",
            local_runtime=_SimulatedGatherRuntime(),
            tp_group=object(),
            ring_config=tiny_ring,
        ) as receiver,
    ):
        handle = receiver.start_load([src_single], {"kv": dst_tokens})
        assert handle._schedule.is_split is True
        assert handle._schedule.num_virtual_layers == 6
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        torch.cuda.synchronize()

    assert seen_canonical == list(range(6))
    for layer in range(num_layers):
        for p in range(num_pages):
            got = layers[layer][p * page_tokens : (p + 1) * page_tokens].reshape(-1)
            assert torch.equal(got, truth[p][layer].to(device))

    # 2) Non-canonical multi-source sharded split (repacks into canonical_slot_buf per vlayer).
    pool2, layers2 = _make_pool(
        "kv", num_layers, 8, page_tokens, row_bytes, rank_replicated=True, sharding_mode="sharded"
    )
    pos_a = [0, 2, 4]
    pos_b = [1, 3, 5]
    src_a = _make_source_pages("local", [[rank0_pages[i] for i in pos_a]], slices)
    src_b = _make_source_pages("local", [[rank0_pages[i] for i in pos_b]], slices)
    seen_noncanon: list[int] = []

    def fake_allgather_noncanon(output_tensor, input_tensor, group=None):
        idx = len(seen_noncanon)
        seen_noncanon.append(idx)
        assert torch.equal(input_tensor, allgather_chunks[idx][0])
        output_tensor.copy_(allgather_chunks[idx].reshape(-1))

    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_allgather_noncanon),
        LoadReceiver(
            [pool2],
            receiver_endpoint="elastic-sharded-multi",
            local_runtime=_SimulatedGatherRuntime(),
            tp_group=object(),
            ring_config=tiny_ring,
        ) as receiver,
    ):
        handle = receiver.start_load(
            [LoadSource(src_a, {0: pos_a}), LoadSource(src_b, {0: pos_b})],
            {"kv": dst_tokens},
        )
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        torch.cuda.synchronize()

    assert seen_noncanon == list(range(6))
    for layer in range(num_layers):
        for p in range(num_pages):
            got = layers2[layer][p * page_tokens : (p + 1) * page_tokens].reshape(-1)
            assert torch.equal(got, truth[p][layer].to(device))

    # 3) Sharded split failure: dummy AllGather must match exact sub-layer count so NCCL aligns.
    pool3, _ = _make_pool(
        "kv", num_layers, 8, page_tokens, row_bytes, rank_replicated=True, sharding_mode="sharded"
    )
    err_allgather_sizes: list[int] = []

    def fake_allgather_err(output_tensor, input_tensor, group=None):
        err_allgather_sizes.append(int(input_tensor.numel()))
        output_tensor.zero_()

    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_allgather_err),
        LoadReceiver(
            [pool3],
            receiver_endpoint="elastic-sharded-err",
            local_runtime=_SimulatedGatherRuntime(abort_at_layer=0),
            tp_group=object(),
            ring_config=tiny_ring,
        ) as receiver,
    ):
        handle = receiver.start_load([src_single], {"kv": dst_tokens})
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        with pytest.raises(RuntimeError, match="DOORBELL_ERROR|aborted"):
            receiver.finish_load(handle)
    assert err_allgather_sizes == [2 * shard_bytes] * 6


def test_elastic_ring_hybrid_pool_mixed_split_and_unsplit():
    """Hybrid sharded KV (split) + direct Mamba (unsplit) layers restore bit-exactly."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    num_layers = 4
    num_shards = 2
    kv_page_tokens, kv_row_bytes = 4, 128
    kv_full_bytes = kv_page_tokens * kv_row_bytes  # 512 B
    kv_shard_bytes = compute_shard_bytes(kv_full_bytes, num_shards)  # 256 B
    kv_num_pages = 6
    ssm_bytes, conv_bytes = 384, 128  # Total 512 B <= budget (unsplit!)

    kv_layers = [
        torch.zeros((10 * kv_page_tokens, kv_row_bytes), dtype=torch.uint8, device=device)
        for _ in range(2)
    ]
    kv_pool = KVPoolSpec(
        name="kv",
        buffers=[KVBuffer(kv_layers, {0: 0, 2: 1}, kv_page_tokens)],
        page_tokens=kv_page_tokens,
        num_layers=num_layers,
        rank_replicated=True,
        sharding_mode="sharded",
    )
    ssm_layers = [torch.zeros((4, ssm_bytes), dtype=torch.uint8, device=device) for _ in range(2)]
    conv_layers = [torch.zeros((4, conv_bytes), dtype=torch.uint8, device=device) for _ in range(2)]
    mamba_pool = KVPoolSpec(
        name="mamba",
        buffers=[
            KVBuffer(ssm_layers, {1: 0, 3: 1}, 1),
            KVBuffer(conv_layers, {1: 0, 3: 1}, 1),
        ],
        page_tokens=1,
        num_layers=num_layers,
        rank_replicated=False,
        sharding_mode="direct",
    )

    kv_truth = [
        torch.randint(1, 250, (2, kv_full_bytes), dtype=torch.uint8) for _ in range(kv_num_pages)
    ]
    kv_host_rank0 = [
        torch.cat([t[0, :kv_shard_bytes], t[1, :kv_shard_bytes]]).pin_memory() for t in kv_truth
    ]
    ssm_truth = torch.randint(1, 250, (2, ssm_bytes), dtype=torch.uint8)
    conv_truth = torch.randint(1, 250, (2, conv_bytes), dtype=torch.uint8)
    mamba_host = torch.cat([ssm_truth.reshape(-1), conv_truth.reshape(-1)]).pin_memory()

    layer_slices = [
        [(0, 0, kv_shard_bytes)],
        [(1, 0, ssm_bytes), (1, 2 * ssm_bytes, conv_bytes)],
        [(0, kv_shard_bytes, kv_shard_bytes)],
        [(1, ssm_bytes, ssm_bytes), (1, 2 * ssm_bytes + conv_bytes, conv_bytes)],
    ]
    src = _make_source_pages("local", [kv_host_rank0, [mamba_host]], layer_slices)
    kv_dst_tokens = torch.arange(kv_num_pages * kv_page_tokens, dtype=torch.int64, device=device)
    mamba_dst = torch.tensor([2], dtype=torch.int64, device=device)

    # Slot capacity = 640 B, max_sources = 4 -> budget 576 B.
    # KV layers (6 * 256 = 1536 B) split into 3 sub-layers of 2 pages (512 B);
    # Mamba layers (384 + 128 = 512 B) stay unsplit (1 vlayer each) -> 3 + 1 + 3 + 1 = 8 vlayers!
    tiny_ring = RingConfig(ring_bytes=2 * 640, ring_slots=2, max_sources=4)

    expected_kv_chunks = [
        torch.stack(
            [
                torch.cat(
                    [
                        kv_truth[p][phys, s * kv_shard_bytes : (s + 1) * kv_shard_bytes]
                        for p in range(lo, lo + 2)
                    ]
                )
                for s in range(num_shards)
            ]
        ).to(device)
        for phys in range(2)
        for lo in range(0, kv_num_pages, 2)
    ]
    ag_calls = 0

    def fake_allgather(output_tensor, input_tensor, group=None):
        nonlocal ag_calls
        chunk = expected_kv_chunks[ag_calls]
        ag_calls += 1
        assert torch.equal(input_tensor, chunk[0])
        output_tensor.copy_(chunk.reshape(-1))

    with (
        patch("torch.distributed.get_world_size", return_value=num_shards),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_allgather),
        LoadReceiver(
            [kv_pool, mamba_pool],
            receiver_endpoint="elastic-hybrid",
            local_runtime=_SimulatedGatherRuntime(),
            tp_group=object(),
            ring_config=tiny_ring,
        ) as receiver,
    ):
        handle = receiver.start_load([src], {"kv": kv_dst_tokens, "mamba": mamba_dst})
        assert handle._schedule.is_split is True
        assert handle._schedule.num_virtual_layers == 8
        assert handle._schedule.logical_vlayer_ranges == ((0, 3), (3, 4), (4, 7), (7, 8))
        for layer in range(num_layers):
            receiver.wait_layer(handle, layer)
        receiver.finish_load(handle)
        torch.cuda.synchronize()

    assert ag_calls == 6
    for p in range(kv_num_pages):
        for phys in range(2):
            got = kv_layers[phys][p * kv_page_tokens : (p + 1) * kv_page_tokens].reshape(-1)
            assert torch.equal(got, kv_truth[p][phys].to(device))
    for phys in range(2):
        assert torch.equal(ssm_layers[phys][2], ssm_truth[phys].to(device))
        assert torch.equal(conv_layers[phys][2], conv_truth[phys].to(device))


def test_elastic_ring_review_edge_cases():
    """Verify intra-layer vlayer windowing, inactive-pool filtering, and extra pos keys."""
    pytest.importorskip("rivus._C")

    device = torch.device("cuda")
    # 1) Single logical layer spanning > _MAX_QUEUED_STREAM_OPS / 4 (160 vlayers > 128 window).
    num_layers, num_pages, page_tokens, row_bytes = 1, 160, 1, 64
    page_bytes = page_tokens * row_bytes  # 64 B/page
    pool, layers = _make_pool("kv", num_layers, num_pages, page_tokens, row_bytes)
    host_pages = [
        torch.randint(1, 250, (page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(num_pages)
    ]
    src = _make_source_pages("local", [host_pages], [[(0, 0, page_bytes)]])
    # 64 B/slot -> 1 page/vlayer -> 160 vlayers inside a single logical layer!
    one_page_ring = RingConfig(ring_bytes=2 * 64, ring_slots=2, max_sources=1)
    dst_tokens = torch.arange(num_pages, dtype=torch.int64, device=device)

    with LoadReceiver(
        [pool],
        receiver_endpoint="elastic-giant-layer",
        local_runtime=_SimulatedGatherRuntime(),
        ring_config=one_page_ring,
    ) as receiver:
        # Also include an extra unused component key in dst_page_positions to verify guard.
        handle = receiver.start_load(
            [LoadSource(src, {0: list(range(num_pages)), 99: []})],
            {"kv": dst_tokens},
        )
        assert handle._schedule is not None
        assert handle._schedule.num_virtual_layers == 160
        receiver.wait_layer(handle, 0)
        receiver.finish_load(handle)
        assert handle.ok
        torch.cuda.synchronize()
        for p in range(num_pages):
            assert torch.equal(layers[0][p], host_pages[p].to(device))

    # 2) Inactive pool (layer_mapping={}) with oversized num_pages must not break unsplit path
    #    or 0-page active-pool fast exit.
    active_pool, active_layers = _make_pool("kv", 2, 8, 2, 64)
    inactive_tensor = torch.zeros((4, 64), dtype=torch.uint8, device=device)
    inactive_pool = KVPoolSpec(
        name="unused",
        buffers=[KVBuffer([inactive_tensor], {}, rows_per_page=1)],
        page_tokens=1,
        num_layers=2,
    )
    kv_page_bytes = 2 * 64
    kv_pages = [
        torch.randint(1, 250, (2 * kv_page_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    kv_src = _make_source_pages(
        "local", [kv_pages], [[(0, 0, kv_page_bytes)], [(0, kv_page_bytes, kv_page_bytes)]]
    )
    empty_src = _make_source_pages("local", [[]], [[(0, 0, kv_page_bytes)], [(0, 0, kv_page_bytes)]])
    with LoadReceiver(
        [active_pool, inactive_pool],
        receiver_endpoint="elastic-inactive-pool",
        local_runtime=_SimulatedGatherRuntime(),
        ring_config=RingConfig(ring_bytes=2 * 512, ring_slots=2, max_sources=2),
    ) as receiver:
        # Unused pool passes 200 pages (> max_pages_per_slot=8), active pool passes 2 pages.
        h1 = receiver.start_load(
            [kv_src],
            {
                "kv": torch.arange(4, dtype=torch.int64, device=device),
                "unused": torch.arange(200, dtype=torch.int64, device=device),
            },
        )
        assert h1._schedule is not None and not h1._schedule.is_split
        assert h1._schedule.max_pages_in_vlayer == 2
        for layer in range(2):
            receiver.wait_layer(h1, layer)
        receiver.finish_load(h1)
        assert h1.ok

        # Active pool 0 pages + unused pool >0 pages must take the 0-page fast exit cleanly.
        h0 = receiver.start_load(
            [empty_src],
            {
                "kv": torch.empty(0, dtype=torch.int64, device=device),
                "unused": torch.arange(5, dtype=torch.int64, device=device),
            },
        )
        assert h0._max_num_pages == 0
        receiver.finish_load(h0)
        assert h0.ok
