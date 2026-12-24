"""Single-GPU standalone Rivus Prefix + layer-wise PD demo (no cluster or NIC needed).

Uses local fake doubles (``_FakeMooncakeStore`` and ``_FakeTransportRuntime``) at the
bottom of this file so you can exercise real ``RivusCache``, ``RivusTransport``,
``PDReceivePool``, ``PDLayerSignal``, and CUDA kernels on a single GPU without a
Mooncake master or RDMA NIC. For real multi-node RDMA/TCP, see ``distributed_demo.py``.
"""

from __future__ import annotations

import argparse
import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rivus import (
    ComputeRatePolicy,
    ComputeTimingSample,
    ForwardBatchMeta,
    KVBuffer,
    KVPoolSpec,
    LoadRequest,
    MooncakeStoreConfig,
    PDLayerSignal,
    RingConfig,
    RivusCache,
    RivusTransport,
    UnlimitedRatePolicy,
)
from rivus.mooncake_store import MooncakeStoreClient
from rivus.rate_policy import RatePolicy


def build_demo_pool(
    num_layers: int,
    num_pages: int,
    page_tokens: int,
    row_bytes: int,
    *,
    device: torch.device,
    random_fill: bool,
) -> tuple[KVPoolSpec, list[torch.Tensor], list[torch.Tensor]]:
    """Allocate a 2-buffer MHA (K + V) GPU KV pool and wrap it as a ``KVPoolSpec``."""
    total_rows = num_pages * page_tokens
    make = (
        (lambda: torch.randint(1, 250, (total_rows, row_bytes), dtype=torch.uint8, device=device))
        if random_fill
        else (lambda: torch.zeros((total_rows, row_bytes), dtype=torch.uint8, device=device))
    )
    k_layers = [make() for _ in range(num_layers)]
    v_layers = [make() for _ in range(num_layers)]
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
    return pool, k_layers, v_layers


def build_rate_policy(num_layers: int, *, use_compute_policy: bool) -> RatePolicy:
    """Return zero-warmup ``UnlimitedRatePolicy`` or a fitted ``ComputeRatePolicy``."""
    if not use_compute_policy:
        return UnlimitedRatePolicy()

    def _synth_ms(prefixes: tuple[int, ...], extends: tuple[int, ...]) -> tuple[float, ...]:
        q = sum(extends) / 1000.0
        cross = sum(p * e for p, e in zip(prefixes, extends)) / 1e9
        t0 = 0.4 + 0.8 * q + 1.5 * cross + 0.2 * q * q
        t1 = 0.3 + 0.6 * q + 1.2 * cross + 0.15 * q * q
        return (t0,) + (t1,) * (num_layers - 1)

    shapes = [
        ((0,), (1024,)),
        ((0,), (4096,)),
        ((4096,), (1024,)),
        ((16384,), (2048,)),
        ((8192, 8192), (1024, 1024)),
        ((32768,), (4096,)),
    ]
    samples = [ComputeTimingSample(p, e, _synth_ms(p, e)) for p, e in shapes]
    return ComputeRatePolicy(wait_budget_ms=10.0, rate_margin=1.3).fit(samples)


def run_demo(
    *,
    num_layers: int,
    num_pages: int,
    page_tokens: int,
    row_bytes: int,
    use_compute_policy: bool,
) -> None:
    """Run Prefix offload/load and layer-wise PD sharing one Prefill ``RivusTransport``."""
    device = torch.device("cuda")
    src_pool, src_k, src_v = build_demo_pool(
        num_layers, num_pages, page_tokens, row_bytes, device=device, random_fill=True
    )
    dst_pool, dst_k, dst_v = build_demo_pool(
        num_layers, num_pages, page_tokens, row_bytes, device=device, random_fill=False
    )

    cfg = MooncakeStoreConfig(enable_embedded_master=True)
    # Local stand-ins: replace Mooncake server & RDMA/TCP network transfer on one GPU.
    store_client = MooncakeStoreClient(cfg, store=_FakeMooncakeStore("127.0.0.1:16639"))
    runtime = _FakeTransportRuntime()
    policy = build_rate_policy(num_layers, use_compute_policy=use_compute_policy)
    ring_cfg = RingConfig(
        ring_bytes=16 * 1024 * 1024, ring_slots=max(4, num_layers), max_pages=64
    )

    with (
        store_client,
        RivusTransport(
            [src_pool],
            nic="mlx5_0",
            runtime=runtime,
            start_rpc_server=False,
            receiver_endpoint=store_client.transport_endpoint,
            rate_policy=policy,
            ring_config=ring_cfg,
        ) as prefill_tx,
        RivusCache(
            [src_pool], cfg, nic="mlx5_0", store_client=store_client, transport=prefill_tx
        ) as cache,
        RivusTransport(
            [dst_pool],
            nic="mlx5_0",
            runtime=runtime,
            start_rpc_server=False,
            ring_config=ring_cfg,
        ) as decode_tx,
    ):
        # 1. Prefix cache: offload -> lookup -> layer-wise load into disjoint pages.
        src_pages, load_pages = [0, 2, 3], [5, 6, 7]
        keys = [f"page-{i}" for i in range(len(src_pages))]
        src_ids = torch.tensor(src_pages, dtype=torch.int64, device=device)
        offload_h = cache.offload("kv", keys, src_ids)
        if not offload_h.wait(timeout_s=10.0):
            raise RuntimeError(f"offload failed: {offload_h.error}")
        bounds = cache.lookup("demo-req", keys)
        assert bounds and bounds[-1] == len(src_pages)

        dst_tokens = torch.cat(
            [
                torch.arange(p * page_tokens, (p + 1) * page_tokens, dtype=torch.int64)
                for p in load_pages
            ]
        ).to(device)
        batch_meta = ForwardBatchMeta(
            prefix_tokens=(len(src_pages) * page_tokens,), extend_tokens=(1024,), total_tokens=1024
        )
        handle = cache.start_load([LoadRequest("demo-req", len(src_pages), dst_tokens)], batch_meta)
        try:
            for layer in range(num_layers):
                if layer == 0:
                    cache.on_first_layer_begin(handle, batch_meta)
                cache.wait_layer(handle, layer)
                if layer == 0:
                    cache.on_first_layer_end(handle)
        finally:
            cache.finish_load(handle)

        # 2. Layer-wise PD on the SAME prefill_tx (shared NIC rail with Prefix above).
        for buf in src_pool.buffers:
            for tensor in buf.layer_tensors:
                st = tensor.untyped_storage()
                prefill_tx.register_memory(int(st.data_ptr()), int(st.nbytes()))

        pd_src_pages, pd_dst_pages = [1, 4], [2, 6]
        pd_pool = decode_tx.create_pd_receive_pool({"kv": 8})
        k_target, v_target = pd_pool.target_names_for("kv")
        res = pd_pool.reserve(
            "pd-req-0", {k_target: len(pd_dst_pages), v_target: len(pd_dst_pages)}
        )
        try:
            dst_ids = torch.tensor(pd_dst_pages, dtype=torch.int64, device=device)
            pd_pool.bind_pages(res, {k_target: dst_ids, v_target: dst_ids})
            signal = PDLayerSignal(num_layers)
            page_bytes = page_tokens * row_bytes
            page_stride = num_layers * page_bytes

            with prefill_tx.open_pd_session("decode-peer", request_id="pd-req-0") as session:
                for layer in range(num_layers):
                    signal.publish(layer)
                    signal.wait(layer, timeout_s=5.0)
                    src_addrs: list[int] = []
                    dst_addrs: list[int] = []
                    sizes: list[int] = []
                    for layer_buf, target in ((src_k[layer], k_target), (src_v[layer], v_target)):
                        base_src = int(layer_buf.data_ptr())
                        base_dst = res.slices[target].addr
                        for idx, src_p in enumerate(pd_src_pages):
                            src_addrs.append(base_src + src_p * page_bytes)
                            dst_addrs.append(base_dst + idx * page_stride + layer * page_bytes)
                            sizes.append(page_bytes)
                    session.push(src_addrs, dst_addrs, sizes, timeout_s=5.0)

            pd_pool.restore(res).synchronize()
        finally:
            pd_pool.release(res)

    torch.cuda.synchronize()
    for layer in range(num_layers):
        for s_p, d_p in zip(src_pages, load_pages):
            s_sl, d_sl = slice(s_p * page_tokens, (s_p + 1) * page_tokens), slice(
                d_p * page_tokens, (d_p + 1) * page_tokens
            )
            assert torch.equal(src_k[layer][d_sl], src_k[layer][s_sl])
            assert torch.equal(src_v[layer][d_sl], src_v[layer][s_sl])
        for s_p, d_p in zip(pd_src_pages, pd_dst_pages):
            s_sl, d_sl = slice(s_p * page_tokens, (s_p + 1) * page_tokens), slice(
                d_p * page_tokens, (d_p + 1) * page_tokens
            )
            assert torch.equal(dst_k[layer][d_sl], src_k[layer][s_sl])
            assert torch.equal(dst_v[layer][d_sl], src_v[layer][s_sl])

    print(
        f"[OK] Local Prefix + layer-wise PD verified "
        f"({num_layers} layers, policy={type(policy).__name__})"
    )


def main(argv: Sequence[str] | None = None) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This demo requires a CUDA GPU")
    parser = argparse.ArgumentParser(description="Rivus single-GPU fake-backend demo")
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-pages", type=int, default=8)
    parser.add_argument("--page-tokens", type=int, default=4)
    parser.add_argument("--row-bytes", type=int, default=64)
    parser.add_argument("--compute-policy", action="store_true")
    args = parser.parse_args(argv)
    run_demo(
        num_layers=args.num_layers,
        num_pages=args.num_pages,
        page_tokens=args.page_tokens,
        row_bytes=args.row_bytes,
        use_compute_policy=args.compute_policy,
    )


@dataclass
class _FakeReplicaDesc:
    transport_endpoint: str
    buffer_address: int
    size: int
    status: str = "COMPLETE"

    def is_memory_replica(self) -> bool:
        return True

    def get_memory_descriptor(self) -> Any:
        return type("_Mem", (), {"buffer_descriptor": self})()


class _FakeMooncakeStore:
    """Local fake ``MooncakeDistributedStore`` backed by a dict of pinned CPU tensors."""

    def __init__(self, endpoint: str) -> None:
        self._endpoint = endpoint
        self._objects: dict[str, torch.Tensor] = {}

    def get_hostname(self) -> str:
        return self._endpoint

    def put(self, _key: str, _data: bytes) -> int:
        return 0

    def get(self, _key: str) -> bytes:
        return b""

    def remove(self, _key: str, _force: bool = False) -> int:
        return 0

    def batch_put_from(
        self, keys: list[str], ptrs: list[int], sizes: list[int], _cfg: Any
    ) -> list[int]:
        for key, ptr, size in zip(keys, ptrs, sizes):
            dst = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            dst.copy_(_gpu_u8_view(ptr, size))
            self._objects[key] = dst
        torch.cuda.synchronize()
        return [0] * len(keys)

    def batch_get_replica_desc(self, keys: list[str]) -> dict[str, list[_FakeReplicaDesc]]:
        return {
            k: [_FakeReplicaDesc(self._endpoint, buf.data_ptr(), buf.numel())]
            for k in keys
            if (buf := self._objects.get(k)) is not None
        }

    def close(self) -> None:
        self._objects.clear()


class _FakeTransportRuntime:
    """Local fake ``TransportRuntime`` using CUDA copies and device doorbells (no RDMA/TCP)."""

    def __init__(self) -> None:
        from rivus import _C

        self.source_epoch = _C.Epoch(1, 1)
        self._next_sid = 1

    def remaining_bandwidth(self, _nic: str = "") -> int:
        return 50_000_000_000

    def start_gather_push_session(self, req: Any) -> Any:
        sid = self._next_sid
        self._next_sid += 1
        layout, ring = req.source.layout, req.target_ring
        num_layers = len(layout.layer_layouts)
        for layer in range(num_layers):
            slot = layer % ring.ring_slots
            dst_off = ring.ring_base_addr + slot * ring.slot_bytes + ring.layer_offsets[layer]
            chunks = [
                torch.from_numpy(
                    np.ctypeslib.as_array(
                        (ctypes.c_uint8 * slc.slice_bytes).from_address(
                            addr + slc.source_offset_bytes
                        )
                    ).copy()
                )
                for slc in layout.layer_layouts[layer].slices
                for addr in layout.components[slc.component].addrs
            ]
            if chunks:
                payload = torch.cat(chunks)
                _gpu_u8_view(dst_off, payload.numel()).copy_(payload.to("cuda"))
            flag = torch.tensor([layer + 1], dtype=torch.int64, device="cuda").view(torch.uint8)
            _gpu_u8_view(ring.doorbell_base_addr + layer * 8, 8).copy_(flag)
        torch.cuda.synchronize()
        return type("_Reply", (), {"session_id": sid})()

    def start_direct_push_session(self, _cfg: Any) -> Any:
        sid = self._next_sid
        self._next_sid += 1
        return type("_Reply", (), {"session_id": sid})()

    def push_ranges(
        self,
        _sid: int,
        src_addrs: list[int],
        dst_addrs: list[int],
        sizes: list[int],
        _timeout_ms: int,
    ) -> None:
        for src_ptr, dst_ptr, size in zip(src_addrs, dst_addrs, sizes):
            _gpu_u8_view(dst_ptr, size).copy_(_gpu_u8_view(src_ptr, size))
        torch.cuda.synchronize()

    def set_session_rate(self, _sid: int, _bps: int) -> None:
        pass

    def end_session(self, _sid: int) -> None:
        pass

    def reset_peer(self, _ep: str) -> None:
        pass

    def drain_all_sessions(self) -> None:
        pass


def _gpu_u8_view(ptr: int, nbytes: int) -> torch.Tensor:
    iface = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}
    arr = type("_CudaArray", (), {"__cuda_array_interface__": iface})()
    return torch.as_tensor(arr, device="cuda")


if __name__ == "__main__":
    main()
