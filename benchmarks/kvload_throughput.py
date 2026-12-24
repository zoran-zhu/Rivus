#!/usr/bin/env python3
"""Pure transport bandwidth benchmark for Rivus across payload sizes and fragment granularities.

Measures CPU-DRAM-to-device-HBM gather-push throughput with zero forward compute across
4 default per-rank payload sizes (``128MB, 512MB, 2GB, 8GB``) and 6 fragment granularities
(``4KB, 16KB, 64KB, 256KB, 1MB, contiguous``), verifying bit-exactness on every case.

Examples::

    # 1-node (local CPU DRAM -> all local GPUs/NPUs)
    python3 benchmarks/kvload_throughput.py

    # 2-node (remote CPU DRAM -> receiver GPUs/NPUs)
    # On source node:
    python3 benchmarks/kvload_throughput.py --serve <SOURCE_IP> --nics mlx5_0,...
    # On receiver node:
    python3 benchmarks/kvload_throughput.py --source <SOURCE_IP> --nics mlx5_0,...
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as common  # noqa: E402

from rivus import RingConfig, RivusTransport, _C  # noqa: E402
from rivus.device import device_module  # noqa: E402

_ROW_UNIT_BYTES = 4096
_DEFAULT_PER_RANK_SIZES = "128MB,512MB,2GB,8GB"
_DEFAULT_FRAGMENTS = "4KB,16KB,64KB,256KB,1MB,contiguous"


def _parse_fragments(raw: str) -> list[str]:
    items = [p.strip() for p in raw.split(",") if p.strip()]
    if not items:
        raise ValueError("--fragments must not be empty")
    return items


def _resolve_fragment_bytes(token: str, layer_bytes: int) -> tuple[str, int]:
    if token.lower() in ("contiguous", "contig", "full"):
        return "Contiguous", layer_bytes
    nbytes = common.parse_byte_size(token)
    if nbytes < _ROW_UNIT_BYTES or nbytes % _ROW_UNIT_BYTES != 0:
        raise ValueError(f"fragment size ({token}) must be a multiple of {_ROW_UNIT_BYTES} B")
    if nbytes >= layer_bytes:
        return "Contiguous", layer_bytes
    if layer_bytes % nbytes != 0:
        raise ValueError(
            f"fragment size ({nbytes} B) must divide per-layer size ({layer_bytes} B)"
        )
    return common.format_bytes(nbytes), nbytes


def _fill_flat_buffer(nbytes: int, rank: int) -> torch.Tensor:
    """Allocate a pinned 1D uint8 buffer filled deterministically per 4 KB block."""
    if nbytes % _ROW_UNIT_BYTES != 0:
        raise ValueError(f"buffer size ({nbytes}) must be a multiple of {_ROW_UNIT_BYTES}")
    num_blocks = nbytes // _ROW_UNIT_BYTES
    reps = _ROW_UNIT_BYTES // common.TILE_BYTES
    buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)

    # Fill in 64 MB chunks so temporary int32 buffers stay small even for 8 GB per rank.
    chunk_blocks = min(num_blocks, (64 * 1024 * 1024) // _ROW_UNIT_BYTES)
    blk_inner = torch.arange(reps, dtype=torch.int32).view(1, reps, 1) * 5
    b_ramp = torch.arange(common.TILE_BYTES, dtype=torch.int32).view(1, 1, common.TILE_BYTES)
    inner_tile = blk_inner + b_ramp + (rank * 7)
    view = buf.view(num_blocks, reps, common.TILE_BYTES)
    for start in range(0, num_blocks, chunk_blocks):
        end = min(start + chunk_blocks, num_blocks)
        b_idx = torch.arange(start, end, dtype=torch.int32).view(end - start, 1, 1) * 37
        view[start:end].copy_(((b_idx + inner_tile) % 251 + 1).to(torch.uint8))
    return buf


def _build_scattered_source(
    rpc_addr: str,
    epoch_hi: int,
    epoch_lo: int,
    base_ptr: int,
    per_rank_bytes: int,
    num_layers: int,
    frag_bytes: int,
    seed: int,
) -> tuple[Any, list[int]]:
    """Build a LoadSource whose fragments are deterministically scattered across the buffer."""
    layer_bytes = per_rank_bytes // num_layers
    frags_per_layer = layer_bytes // frag_bytes
    perm = list(range(frags_per_layer))
    if frags_per_layer > 1:
        random.Random(seed).shuffle(perm)

    # Page addresses are scattered within layer 0; layer l sits at offset l * layer_bytes.
    # For each fragment p in perm, layer l reads base_ptr + l * layer_bytes + p * frag_bytes.
    layout = _C.GatherLayout()
    cp = _C.ComponentPages()
    cp.addrs = [base_ptr + p * frag_bytes for p in perm]
    cp.object_bytes = (num_layers - 1) * layer_bytes + frag_bytes
    layout.components = [cp]

    layer_layouts = []
    for layer_idx in range(num_layers):
        ll = _C.KVLayerLayout()
        cs = _C.ComponentSlice()
        cs.component = 0
        cs.source_offset_bytes = layer_idx * layer_bytes
        cs.slice_bytes = frag_bytes
        cs.row_bytes = frag_bytes
        cs.source_stride_bytes = frag_bytes
        ll.slices = [cs]
        layer_layouts.append(ll)
    layout.layer_layouts = layer_layouts

    sp = _C.SourcePages()
    sp.source_rpc_addr = rpc_addr
    sp.expected_epoch = _C.Epoch(epoch_hi, epoch_lo)
    sp.layout = layout
    return common.LoadSource(pages=sp), perm


def _verify_scattered_layers(
    layers: list[torch.Tensor],
    per_rank_bytes: int,
    num_layers: int,
    frag_bytes: int,
    src_perm: list[int],
    dst_perm: list[int],
    rank: int,
    device: torch.device,
) -> None:
    """Verify every received byte on-device for a scattered (src_perm -> dst_perm) transfer."""
    layer_bytes = per_rank_bytes // num_layers
    frags_per_layer = layer_bytes // frag_bytes
    rows_per_frag = frag_bytes // _ROW_UNIT_BYTES
    reps = _ROW_UNIT_BYTES // common.TILE_BYTES
    blocks_per_layer = layer_bytes // _ROW_UNIT_BYTES

    # Map destination fragment slot -> original source fragment slot.
    inv_src = [0] * frags_per_layer
    for idx, dst_p in enumerate(dst_perm):
        inv_src[dst_p] = src_perm[idx]
    src_block_base = (
        torch.tensor(inv_src, dtype=torch.int32, device=device) * rows_per_frag
    ).view(frags_per_layer, 1) + torch.arange(rows_per_frag, dtype=torch.int32, device=device).view(
        1, rows_per_frag
    )
    src_block_base = src_block_base.reshape(-1)  # [blocks_per_layer]

    blk_inner = torch.arange(reps, dtype=torch.int32, device=device).view(1, reps, 1) * 5
    b_ramp = torch.arange(common.TILE_BYTES, dtype=torch.int32, device=device).view(
        1, 1, common.TILE_BYTES
    )
    inner_tile = blk_inner + b_ramp + (rank * 7)

    for layer_idx, tensor in enumerate(layers):
        b_idx = (src_block_base + layer_idx * blocks_per_layer).view(-1, 1, 1) * 37
        expected = ((b_idx + inner_tile) % 251 + 1).to(torch.uint8)
        actual = tensor[:blocks_per_layer].view(blocks_per_layer, reps, common.TILE_BYTES)
        if not torch.equal(actual, expected):
            mismatch = (actual != expected).nonzero()
            pos = mismatch[0].tolist()
            raise AssertionError(
                f"bit-exact mismatch at layer={layer_idx} pos={pos}: "
                f"actual={int(actual[pos[0], pos[1], pos[2]].item())} "
                f"expected={int(expected[pos[0], pos[1], pos[2]].item())}"
            )


def _source_worker(
    rank: int,
    args: argparse.Namespace,
    max_per_rank_bytes: int,
    nics: list[str],
    ready_q: mp.Queue,
    stop_ev: mp.Event,
) -> None:
    common.set_numa_affinity(rank, args.world_size)
    dev_type = common.resolve_device_type(args.device)
    device = torch.device(f"{dev_type}:{rank}")
    device_module(device).set_device(device)

    host_buf = _fill_flat_buffer(max_per_rank_bytes, rank)
    base_ptr = int(host_buf.data_ptr())
    nbytes = int(host_buf.nbytes)
    dummy_pool, _ = common.make_kv_pool(args.num_layers, 1, 1, _ROW_UNIT_BYTES, device, "direct")
    backend_kw = common.create_backend_kwargs(
        dev_type, args.serve, nics[rank], args.protocol, rank
    )

    with RivusTransport(
        [dummy_pool],
        **backend_kw,
        rpc_host=args.serve,
        rpc_port=args.rpc_base_port + rank,
        hardware_profile_path=args.hardware_profile or None,
        ring_config=RingConfig(ring_bytes=4 * 1024 * 1024, ring_slots=2),
    ) as tx:
        tx.register_memory(base_ptr, nbytes, is_host=True)
        ep = tx.runtime.source_epoch
        ready_q.put(
            {
                "rank": rank,
                "rpc_addr": tx.rpc_addr,
                "epoch_hi": int(ep.hi),
                "epoch_lo": int(ep.lo),
                "base_ptr": base_ptr,
                "nbytes": nbytes,
            }
        )
        while not stop_ev.is_set():
            stop_ev.wait(timeout=0.5)


def _run_source_server(args: argparse.Namespace, sizes_per_rank: list[int]) -> None:
    max_per_rank = max(sizes_per_rank)
    nics = common.resolve_nics(args.nics, args.world_size)
    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    stop_ev = ctx.Event()
    procs = [
        ctx.Process(
            target=_source_worker,
            args=(r, args, max_per_rank, nics, ready_q, stop_ev),
        )
        for r in range(args.world_size)
    ]
    for proc in procs:
        proc.start()

    ranks_info: dict[str, dict[str, Any]] = {}
    try:
        for _ in range(args.world_size):
            item = ready_q.get(timeout=240.0)
            ranks_info[str(item["rank"])] = item
        total_gb = (max_per_rank * args.world_size) / (1024**3)
        print(
            f"[Source] Ready on {args.serve}:{args.coord_port} "
            f"({args.world_size} rails, {total_gb:.2f} GB pinned CPU DRAM)",
            flush=True,
        )
        with socket.create_server((args.serve, args.coord_port)) as srv:
            srv.settimeout(args.source_timeout_s)
            while True:
                conn, _peer = srv.accept()
                with conn:
                    msg = common.recv_json(conn)
                    cmd = msg.get("cmd")
                    if cmd == "info":
                        common.send_json(conn, {"ranks": ranks_info})
                    elif cmd == "stop":
                        common.send_json(conn, {"ok": True})
                        print("[Source] Stopped cleanly.", flush=True)
                        return
    finally:
        stop_ev.set()
        for proc in procs:
            proc.join(timeout=30.0)
            if proc.is_alive():
                proc.terminate()


def _receiver_worker(
    rank: int,
    args: argparse.Namespace,
    sizes_per_rank: list[int],
    frag_tokens: list[str],
    nics: list[str],
    remote_info: dict[str, Any] | None,
    result_q: mp.Queue,
) -> None:
    common.set_numa_affinity(rank, args.world_size)
    dev_type = common.resolve_device_type(args.device)
    device = torch.device(f"{dev_type}:{rank}")
    mod = device_module(device)
    mod.set_device(device)
    tp_group = common.init_dist_group(rank, args.world_size, device, args.dist_port)

    try:
        max_per_rank = max(sizes_per_rank)
        max_layer_bytes = max_per_rank // args.num_layers
        max_blocks = max_layer_bytes // _ROW_UNIT_BYTES

        # Allocate one reusable device buffer per layer and view it under each fragment geometry.
        raw_layers = [
            torch.zeros((max_blocks, _ROW_UNIT_BYTES), dtype=torch.uint8, device=device)
            for _ in range(args.num_layers)
        ]

        local_host: torch.Tensor | None = None
        if remote_info is None:
            local_host = _fill_flat_buffer(max_per_rank, rank)

        shared_backend_kw = (
            common.create_backend_kwargs(dev_type, args.local_ip, nics[rank], args.protocol, rank)
            if dev_type == "cuda"
            else None
        )

        rows_out: list[dict[str, Any]] = []
        for per_rank_bytes in sizes_per_rank:
            layer_bytes = per_rank_bytes // args.num_layers
            if per_rank_bytes % args.num_layers != 0 or layer_bytes % _ROW_UNIT_BYTES != 0:
                raise ValueError(
                    f"per-rank size ({per_rank_bytes}) must be divisible by "
                    f"num_layers * {_ROW_UNIT_BYTES}"
                )
            for frag_tok in frag_tokens:
                frag_label, frag_bytes = _resolve_fragment_bytes(frag_tok, layer_bytes)
                frags_per_layer = layer_bytes // frag_bytes
                rows_per_frag = frag_bytes // _ROW_UNIT_BYTES

                pool = common.KVPoolSpec(
                    name="kv",
                    buffers=[
                        common.KVBuffer(
                            layer_tensors=raw_layers,
                            layer_mapping={i: i for i in range(args.num_layers)},
                            rows_per_page=rows_per_frag,
                        )
                    ],
                    page_tokens=rows_per_frag,
                    num_layers=args.num_layers,
                    rank_replicated=False,
                    sharding_mode="direct",
                )
                backend_kw = (
                    shared_backend_kw
                    if shared_backend_kw is not None
                    else common.create_backend_kwargs(
                        dev_type, args.local_ip, nics[rank], args.protocol, rank
                    )
                )
                # Keep fixed --ring-mb so multi-page layers exercise sub-layer splitting; only bump
                # when a single fragment (e.g. Contiguous = 1 whole layer) exceeds one slot.
                min_slot_bytes = ((frag_bytes + 4095) // 4096 + 1) * 4096
                ring_bytes = max(args.ring_mb * 1024 * 1024, args.ring_slots * min_slot_bytes)
                with RivusTransport(
                    [pool],
                    **backend_kw,
                    start_rpc_server=False,
                    hardware_profile_path=args.hardware_profile or None,
                    ring_config=RingConfig(
                        ring_bytes=ring_bytes,
                        ring_slots=args.ring_slots,
                        scatter_blocks=args.scatter_blocks,
                    ),
                ) as tx:
                    if remote_info is None:
                        assert local_host is not None
                        tx.register_memory(
                            int(local_host.data_ptr()), int(local_host.nbytes), is_host=True
                        )
                        ep = tx.runtime.source_epoch
                        src_rpc, ep_hi, ep_lo = "", int(ep.hi), int(ep.lo)
                        src_base = int(local_host.data_ptr())
                    else:
                        rinfo = remote_info["ranks"][str(rank)]
                        src_rpc = str(rinfo["rpc_addr"])
                        ep_hi, ep_lo = int(rinfo["epoch_hi"]), int(rinfo["epoch_lo"])
                        src_base = int(rinfo["base_ptr"])

                    src, src_perm = _build_scattered_source(
                        src_rpc,
                        ep_hi,
                        ep_lo,
                        src_base,
                        per_rank_bytes,
                        args.num_layers,
                        frag_bytes,
                        seed=1009 + rank,
                    )
                    dst_perm = list(range(frags_per_layer))
                    if frags_per_layer > 1:
                        random.Random(2027 + rank).shuffle(dst_perm)
                    dst_tokens = (
                        torch.tensor(dst_perm, dtype=torch.int64, device=device).view(-1, 1)
                        * rows_per_frag
                        + torch.arange(rows_per_frag, dtype=torch.int64, device=device).view(1, -1)
                    ).reshape(-1)

                    blocks_used = frags_per_layer * rows_per_frag
                    for w in range(args.warmup):
                        if w == 0:
                            for t in raw_layers:
                                t[:blocks_used].zero_()
                        if tp_group is not None:
                            dist.barrier()
                        mod.synchronize()
                        h = tx.start_load([src], {"kv": dst_tokens})
                        try:
                            for layer_idx in range(args.num_layers):
                                tx.wait_layer(h, layer_idx)
                        finally:
                            tx.finish_load(h)
                        mod.synchronize()
                        if w == 0:
                            _verify_scattered_layers(
                                raw_layers,
                                per_rank_bytes,
                                args.num_layers,
                                frag_bytes,
                                src_perm,
                                dst_perm,
                                rank,
                                device,
                            )

                    times_ms: list[float] = []
                    for _ in range(args.iters):
                        if tp_group is not None:
                            dist.barrier()
                        mod.synchronize()
                        t0 = time.perf_counter()
                        h = tx.start_load([src], {"kv": dst_tokens})
                        try:
                            for layer_idx in range(args.num_layers):
                                tx.wait_layer(h, layer_idx)
                        finally:
                            tx.finish_load(h)
                        mod.synchronize()
                        if tp_group is not None:
                            dist.barrier()
                        times_ms.append((time.perf_counter() - t0) * 1e3)

                    _verify_scattered_layers(
                        raw_layers,
                        per_rank_bytes,
                        args.num_layers,
                        frag_bytes,
                        src_perm,
                        dst_perm,
                        rank,
                        device,
                    )
                    if rank == 0:
                        avg_ms = sum(times_ms) / len(times_ms)
                        per_rank_bw = (per_rank_bytes / 1e9) / (avg_ms / 1e3)
                        agg_bw = per_rank_bw * args.world_size
                        rows_out.append(
                            {
                                "per_rank_bytes": per_rank_bytes,
                                "total_bytes": per_rank_bytes * args.world_size,
                                "fragment": frag_label,
                                "fragments_per_rank": frags_per_layer * args.num_layers,
                                "time_ms": avg_ms,
                                "per_rank_bw_gbps": per_rank_bw,
                                "agg_bw_gbps": agg_bw,
                            }
                        )

        if rank == 0:
            result_q.put({"device_name": common.device_display_name(dev_type), "rows": rows_out})
    finally:
        common.destroy_dist_group()


def _print_report(args: argparse.Namespace, device_name: str, rows: list[dict[str, Any]]) -> None:
    src_label = "Remote CPU DRAM" if args.source else "Local CPU DRAM"
    rail_str = f"{args.world_size} rail" + ("s" if args.world_size != 1 else "")
    print("\n=== Rivus Transport Bandwidth Benchmark ===", flush=True)
    print(
        f"Path: {src_label} -> {args.world_size}x {device_name} ({rail_str}) | "
        f"Layers: {args.num_layers} | Ring: {args.ring_slots} slots",
        flush=True,
    )
    print("Bit-exact verification: PASSED", flush=True)

    by_size: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_size.setdefault(row["per_rank_bytes"], []).append(row)

    for per_rank_bytes, group in by_size.items():
        total_bytes = per_rank_bytes * args.world_size
        print(
            f"\n[Total: {common.format_bytes(total_bytes)} | "
            f"Per-Rank: {common.format_bytes(per_rank_bytes)}]",
            flush=True,
        )
        print(
            f"{'Fragment Size':<15} {'Fragments/Rank':>14} {'Time':>10} "
            f"{'Per-Rank BW':>14} {'Agg BW':>12}",
            flush=True,
        )
        for row in group:
            print(
                f"{row['fragment']:<15} {row['fragments_per_rank']:>14,} "
                f"{row['time_ms']:>7.2f} ms {row['per_rank_bw_gbps']:>9.1f} GB/s "
                f"{row['agg_bw_gbps']:>7.1f} GB/s",
                flush=True,
            )


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Measure Rivus pure CPU->device transport bandwidth across payload sizes and "
        "fragment granularities.",
    )
    ap.add_argument(
        "--gpus",
        dest="world_size",
        type=int,
        default=0,
        help="Number of local GPUs/NPUs to use (default: auto-detect all visible devices).",
    )
    ap.add_argument(
        "--sizes",
        default=_DEFAULT_PER_RANK_SIZES,
        help=f"Comma-separated per-rank transfer sizes (default: {_DEFAULT_PER_RANK_SIZES}).",
    )
    ap.add_argument(
        "--fragments",
        default=_DEFAULT_FRAGMENTS,
        help=f"Comma-separated fragment granularities (default: {_DEFAULT_FRAGMENTS}).",
    )
    ap.add_argument(
        "--serve",
        default="",
        metavar="IP",
        help="Run as the remote CPU DRAM source node bound to IP (2-node mode).",
    )
    ap.add_argument(
        "--source",
        default="",
        metavar="IP",
        help="Pull KV from a remote --serve node at IP (omit for 1-node local CPU DRAM).",
    )
    ap.add_argument(
        "--nics",
        default="",
        help="Comma-separated per-rank NIC/rail names (e.g. mlx5_0,mlx5_1,...).",
    )

    adv = ap.add_argument_group("Advanced / Developer Options")
    adv.add_argument("--local-ip", default="", help="Local IP for receiver RDMA/TCP binding.")
    adv.add_argument("--device", choices=("auto", "cuda", "npu"), default="auto", help="Device type.")
    adv.add_argument("--protocol", choices=("rdma", "tcp"), default="rdma", help="Mooncake protocol.")
    adv.add_argument("--num-layers", type=int, default=64, help="Logical layer count (default: 64).")
    adv.add_argument("--ring-slots", type=int, default=4, help="Receive ring slots (default: 4).")
    adv.add_argument("--ring-mb", type=int, default=256, help="Receive ring MiB (default: 256).")
    adv.add_argument("--scatter-blocks", type=int, default=None, help="Override scatter blocks.")
    adv.add_argument("--hardware-profile", default="", help="Optional hardware profile YAML path.")
    adv.add_argument("--warmup", type=int, default=2, help="Warmup iterations (default: 2).")
    adv.add_argument("--iters", type=int, default=5, help="Timed iterations (default: 5).")
    adv.add_argument("--rpc-base-port", type=int, default=29700, help="Base RPC port.")
    adv.add_argument("--coord-port", type=int, default=29790, help="Coordination TCP port.")
    adv.add_argument("--dist-port", type=int, default=29795, help="ProcessGroup port.")
    adv.add_argument("--source-timeout-s", type=float, default=600.0, help="Source idle timeout.")
    adv.add_argument("--stop-source", action="store_true", help="Stop --serve node on exit.")
    adv.add_argument("--out-json", default="", help="Optional path to write JSON results.")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.serve and args.source:
        raise ValueError("cannot specify both --serve and --source")

    dev_type = common.resolve_device_type(args.device)
    if args.world_size <= 0:
        args.world_size = common.detect_device_count(dev_type)
    if not args.local_ip:
        args.local_ip = common.detect_local_ip(args.source) if args.source else "127.0.0.1"

    sizes_per_rank = [common.parse_byte_size(s) for s in args.sizes.split(",") if s.strip()]
    if not sizes_per_rank:
        raise ValueError("--sizes must not be empty")
    frag_tokens = _parse_fragments(args.fragments)
    nics = common.resolve_nics(args.nics, args.world_size)

    if args.serve:
        _run_source_server(args, sizes_per_rank)
        return

    remote_info = (
        common.query_coord(args.source, args.coord_port, {"cmd": "info"}) if args.source else None
    )
    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    try:
        if args.world_size == 1:
            _receiver_worker(0, args, sizes_per_rank, frag_tokens, nics, remote_info, result_q)
        else:
            mp.spawn(
                _receiver_worker,
                args=(args, sizes_per_rank, frag_tokens, nics, remote_info, result_q),
                nprocs=args.world_size,
                join=True,
            )
        payload = result_q.get(timeout=60.0)
        _print_report(args, payload["device_name"], payload["rows"])
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "source": "remote" if args.source else "local",
                        "world_size": args.world_size,
                        "device": payload["device_name"],
                        "num_layers": args.num_layers,
                        "ring_slots": args.ring_slots,
                        "rows": payload["rows"],
                    },
                    fh,
                    indent=2,
                )
    finally:
        if args.source and args.stop_source:
            try:
                common.query_coord(args.source, args.coord_port, {"cmd": "stop"}, retries=3)
            except Exception:
                pass


if __name__ == "__main__":
    main()
