"""Real multi-node Rivus Prefix + layer-wise PD demo over official Mooncake.

Zero fake doubles: runs unmodified ``MooncakeDistributedStore``, ``TransferEngine``,
C++ ``TransportRuntime`` (RDMA or TCP), ``RivusCache``, and ``RivusTransport`` across
two processes (on two hosts over RDMA, or two local processes over TCP/RDMA).

Start Node A (``--role prefill``) first, then Node B (``--role decode``). Both sides
use the same ``--seed`` to verify bit-exact cross-node KV recovery.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from collections.abc import Sequence
from typing import Any

import torch

from rivus import (
    KVBuffer,
    KVPoolSpec,
    LoadRequest,
    MooncakeStoreConfig,
    PDLayerSignal,
    RingConfig,
    RivusCache,
)

_PREFIX_SRC_PAGES = [0, 2, 3]
_PREFIX_DST_PAGES = [5, 6, 7]
_PD_SRC_PAGES = [1, 4]
_PD_DST_PAGES = [2, 4]


def build_pool(
    num_layers: int,
    num_pages: int,
    page_tokens: int,
    row_bytes: int,
    *,
    device: torch.device,
    seed: int | None,
) -> tuple[KVPoolSpec, list[torch.Tensor], list[torch.Tensor]]:
    """Allocate a deterministic (when ``seed`` is set) or zero-filled MHA GPU KV pool."""
    total_rows = num_pages * page_tokens
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
        k_layers = [
            torch.randint(
                1, 250, (total_rows, row_bytes), generator=gen, dtype=torch.uint8, device=device
            )
            for _ in range(num_layers)
        ]
        v_layers = [
            torch.randint(
                1, 250, (total_rows, row_bytes), generator=gen, dtype=torch.uint8, device=device
            )
            for _ in range(num_layers)
        ]
    else:
        k_layers = [
            torch.zeros((total_rows, row_bytes), dtype=torch.uint8, device=device)
            for _ in range(num_layers)
        ]
        v_layers = [
            torch.zeros((total_rows, row_bytes), dtype=torch.uint8, device=device)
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
    return pool, k_layers, v_layers


def run_prefill(args: argparse.Namespace) -> None:
    """Node A: offload Prefix pages to Mooncake Store, then push layer-wise PD to Node B."""
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    pool, src_k, src_v = build_pool(
        args.num_layers, args.num_pages, args.page_tokens, args.row_bytes,
        device=device, seed=args.seed,
    )
    cfg = _make_store_config(args)
    ring_cfg = RingConfig(ring_bytes=16 * 1024 * 1024, ring_slots=4, max_pages=64)

    with RivusCache(
        [pool], cfg, nic=args.nic, namespace=args.namespace, ring_config=ring_cfg
    ) as cache:
        # 1. Offload Prefix pages into Mooncake Store for Node B to load over RDMA/TCP.
        prefix_keys = [f"dist-page-{i}" for i in range(len(_PREFIX_SRC_PAGES))]
        src_ids = torch.tensor(_PREFIX_SRC_PAGES, dtype=torch.int64, device=device)
        offload_h = cache.offload("kv", prefix_keys, src_ids)
        if not offload_h.wait(timeout_s=30.0):
            raise RuntimeError(f"offload failed: {offload_h.error}")
        print(f"[Prefill] Offloaded {len(prefix_keys)} prefix pages; waiting on {args.coord_port}")

        # 2. Register Prefill GPU KV tensors for zero-copy layer-wise PD push.
        for buf in pool.buffers:
            for tensor in buf.layer_tensors:
                st = tensor.untyped_storage()
                cache.transport.register_memory(int(st.data_ptr()), int(st.nbytes()))

        # 3. Coordinate with Node B over a minimal TCP socket for PD slice addresses.
        with socket.create_server((args.coord_host, args.coord_port)) as srv:
            conn, peer_addr = srv.accept()
            with conn:
                print(f"[Prefill] Connected to Decode peer {peer_addr}")
                _send_json(conn, {"prefix_keys": prefix_keys})
                decode_msg = _recv_json(conn)

                peer_ep = str(decode_msg["peer_endpoint"])
                slices: dict[str, list[int]] = decode_msg["slices"]
                k_target, v_target = "kv:0", "kv:1"
                page_bytes = args.page_tokens * args.row_bytes
                page_stride = args.num_layers * page_bytes
                signal = PDLayerSignal(args.num_layers)

                with cache.transport.open_pd_session(peer_ep, request_id="dist-pd-0") as session:
                    for layer in range(args.num_layers):
                        signal.publish(layer)
                        signal.wait(layer, timeout_s=30.0)
                        src_addrs: list[int] = []
                        dst_addrs: list[int] = []
                        sizes: list[int] = []
                        for layer_buf, target in (
                            (src_k[layer], k_target),
                            (src_v[layer], v_target),
                        ):
                            base_src = int(layer_buf.data_ptr())
                            base_dst = int(slices[target][0])
                            for idx, src_p in enumerate(_PD_SRC_PAGES):
                                src_addrs.append(base_src + src_p * page_bytes)
                                dst_addrs.append(base_dst + idx * page_stride + layer * page_bytes)
                                sizes.append(page_bytes)
                        session.push(src_addrs, dst_addrs, sizes, timeout_s=30.0)

                _send_json(conn, {"pd_done": True})
                ack = _recv_json(conn)
                assert ack.get("verified") is True, f"Decode verification failed: {ack}"
                print("[Prefill] Decode confirmed bit-exact Prefix + layer-wise PD")


def run_decode(args: argparse.Namespace) -> None:
    """Node B: load Prefix pages from Node A, receive layer-wise PD, and verify bit-exact."""
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    pool, dst_k, dst_v = build_pool(
        args.num_layers, args.num_pages, args.page_tokens, args.row_bytes,
        device=device, seed=None,
    )
    _, truth_k, truth_v = build_pool(
        args.num_layers, args.num_pages, args.page_tokens, args.row_bytes,
        device=device, seed=args.seed,
    )
    cfg = _make_store_config(args)
    ring_cfg = RingConfig(ring_bytes=16 * 1024 * 1024, ring_slots=4, max_pages=64)

    with RivusCache(
        [pool], cfg, nic=args.nic, namespace=args.namespace, ring_config=ring_cfg
    ) as cache:
        conn = _connect_with_retry(args.coord_host, args.coord_port)
        with conn:
            prefix_keys: list[str] = _recv_json(conn)["prefix_keys"]

            # 1. Cross-node Prefix load directly into Decode GPU Ring -> scatter into pool.
            bounds = cache.lookup("dist-prefix-req", prefix_keys)
            hits = bounds[-1] if bounds else 0
            assert hits == len(prefix_keys), f"expected {len(prefix_keys)} prefix hits, got {hits}"
            dst_tokens = torch.cat(
                [
                    torch.arange(
                        p * args.page_tokens, (p + 1) * args.page_tokens, dtype=torch.int64
                    )
                    for p in _PREFIX_DST_PAGES
                ]
            ).to(device)
            handle = cache.start_load([LoadRequest("dist-prefix-req", hits, dst_tokens)])
            try:
                for layer in range(args.num_layers):
                    cache.wait_layer(handle, layer)
            finally:
                cache.finish_load(handle)

            # 2. Cross-node layer-wise PD receive + restore on the SAME cache.transport.
            pd_pool = cache.transport.create_pd_receive_pool({"kv": args.num_pages})
            k_target, v_target = pd_pool.target_names_for("kv")
            res = pd_pool.reserve(
                "dist-pd-0", {k_target: len(_PD_DST_PAGES), v_target: len(_PD_DST_PAGES)}
            )
            try:
                dst_ids = torch.tensor(_PD_DST_PAGES, dtype=torch.int64, device=device)
                pd_pool.bind_pages(res, {k_target: dst_ids, v_target: dst_ids})
                _send_json(
                    conn,
                    {
                        "peer_endpoint": cache.transport.receiver_endpoint,
                        "slices": {k: [s.addr, s.num_pages] for k, s in res.slices.items()},
                    },
                )
                assert _recv_json(conn).get("pd_done") is True
                pd_pool.restore(res).synchronize()
            finally:
                pd_pool.release(res)

            torch.cuda.synchronize()
            for layer in range(args.num_layers):
                for s_p, d_p in zip(_PREFIX_SRC_PAGES, _PREFIX_DST_PAGES):
                    s_sl = slice(s_p * args.page_tokens, (s_p + 1) * args.page_tokens)
                    d_sl = slice(d_p * args.page_tokens, (d_p + 1) * args.page_tokens)
                    assert torch.equal(dst_k[layer][d_sl], truth_k[layer][s_sl])
                    assert torch.equal(dst_v[layer][d_sl], truth_v[layer][s_sl])
                for s_p, d_p in zip(_PD_SRC_PAGES, _PD_DST_PAGES):
                    s_sl = slice(s_p * args.page_tokens, (s_p + 1) * args.page_tokens)
                    d_sl = slice(d_p * args.page_tokens, (d_p + 1) * args.page_tokens)
                    assert torch.equal(dst_k[layer][d_sl], truth_k[layer][s_sl])
                    assert torch.equal(dst_v[layer][d_sl], truth_v[layer][s_sl])

            _send_json(conn, {"verified": True})
            print(
                f"[OK] Cross-node Prefix + layer-wise PD verified "
                f"({args.num_layers} layers, protocol={args.protocol})"
            )


def main(argv: Sequence[str] | None = None) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This demo requires a CUDA GPU")
    parser = argparse.ArgumentParser(description="Real multi-node Rivus Prefix + PD demo")
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    parser.add_argument("--master-addr", required=True, help="Mooncake master host:port")
    parser.add_argument("--local-host", required=True, help="Routable IP/hostname of this node")
    parser.add_argument("--coord-host", required=True, help="Prefill TCP coordination host")
    parser.add_argument("--coord-port", type=int, default=29510)
    parser.add_argument("--protocol", choices=("rdma", "tcp"), default="rdma")
    parser.add_argument("--nic", default="", help="RDMA device name (e.g. mlx5_0) or rail hint")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--namespace", default="rivus-dist-demo")
    parser.add_argument("--segment-mb", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-pages", type=int, default=8)
    parser.add_argument("--page-tokens", type=int, default=4)
    parser.add_argument("--row-bytes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.role == "prefill":
        run_prefill(args)
    else:
        run_decode(args)


def _make_store_config(args: argparse.Namespace) -> MooncakeStoreConfig:
    return MooncakeStoreConfig(
        master_server_address=args.master_addr,
        metadata_server="P2PHANDSHAKE",
        local_hostname=args.local_host,
        protocol=args.protocol,
        device_name=args.nic if args.protocol == "rdma" else "",
        global_segment_size=args.segment_mb * 1024 * 1024,
        local_buffer_size=8 * 1024 * 1024,
    )


def _connect_with_retry(host: str, port: int, timeout_s: float = 30.0) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return socket.create_connection((host, port), timeout=5.0)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def _send_json(sock: socket.socket, payload: dict[str, Any]) -> None:
    sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))


def _recv_json(sock: socket.socket) -> dict[str, Any]:
    buf = bytearray()
    while not buf.endswith(b"\n"):
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("peer closed coordination socket unexpectedly")
        buf.extend(chunk)
    return json.loads(buf.decode("utf-8"))


if __name__ == "__main__":
    main()
