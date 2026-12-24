#!/usr/bin/env python3
"""Layer-wise forward compute + KV transfer benchmark comparing Pure GPU against Rivus.

Simulates realistic model-free per-layer forward compute (projections, real
``scaled_dot_product_attention`` consuming the received KV cache, MoE SwiGLU FFN,
and optional collective ``AllReduce``) overlapped with Rivus layer-wise KV loading
from local CPU DRAM (1-node) or remote CPU DRAM (2-node) — with no model checkpoints
or inference engine required.

Default profiles model two representative production architectures:

- ``direct`` (distinct KV per rank, no KV ``AllGather``): models **Qwen3-235B-A22B**
  (94 layers, GQA 64Q / 4KV, ``head_dim=128``, 1 KV head = ``512 B/tok/L/rank`` in BF16,
  ``hidden_size=4096``, active MoE FFN ``8 x 1536``).
- ``sharded`` (shared KV across ranks, ``1/N`` shard transfer + per-layer ``AllGather``):
  models **GLM-5** (78 layers, MLA + DSA ``index_topk=2048``, 64Q, ``kv_lora_rank=512``,
  ``qk_rope_head_dim=64``, ``704 B/tok/L`` total FP8 latent + BF16 RoPE + DSA indexer,
  ``hidden_size=6144``, active MoE FFN ``(8 routed + 1 shared) x 2048``).

All geometry flags (``--num-layers``, ``--bytes-per-token``, ``--page-tokens``,
``--hidden-size``, ``--ffn-per-rank``, ``--no-forward-allreduce``) are orthogonal to
``--sharding-mode`` and can be overridden independently.

Examples::

    # 1-node (local CPU DRAM -> all local GPUs/NPUs)
    python3 benchmarks/layerwise_forward.py

    # 2-node (remote CPU DRAM -> receiver GPUs/NPUs)
    # On source node:
    python3 benchmarks/layerwise_forward.py --serve <SOURCE_IP> --nics mlx5_0,...
    # On receiver node:
    python3 benchmarks/layerwise_forward.py --source <SOURCE_IP> --nics mlx5_0,...
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as common  # noqa: E402

from rivus import RingConfig, RivusTransport  # noqa: E402
from rivus.device import device_module  # noqa: E402

_DEFAULT_SHAPES = "4K/64,4K/4096,32K/512,32K/4096,128K/512,128K/4096,128K/8192"


@dataclass(frozen=True)
class _Geometry:
    """Per-layer KV geometry and synthetic forward compute sizing."""

    sharding_mode: str
    preset_name: str
    num_layers: int
    page_tokens: int
    bytes_per_token: int
    hidden_size: int
    num_q_heads: int
    head_dim: int
    ffn_per_rank: int
    # MLA + DSA fields (used when sharding_mode == "sharded"):
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    index_n_heads: int = 0
    index_head_dim: int = 0
    index_topk: int = 0

    @property
    def page_bytes(self) -> int:
        return self.page_tokens * self.bytes_per_token


def _default_geometry(sharding_mode: str, args: argparse.Namespace) -> _Geometry:
    world = max(1, args.world_size)
    has_custom_geom = bool(
        args.num_layers
        or args.page_tokens
        or args.bytes_per_token
        or args.hidden_size
        or args.ffn_per_rank
    )
    if sharding_mode == "sharded":
        # Models GLM-5 (GlmMoeDsaForCausalLM): 78L, H=6144, 64Q, MLA (kv_lora=512, qk_rope=64,
        # qk_nope=192, v=256, q_lora=2048) + DSA (32 index heads, topk=2048), FP8 latent +
        # BF16 RoPE + DSA indexer = 704 B/tok/L shared across ranks, MoE (8+1)x2048 active FFN.
        return _Geometry(
            sharding_mode="sharded",
            preset_name="" if has_custom_geom else "GLM-5-like",
            num_layers=args.num_layers or 78,
            page_tokens=args.page_tokens or 64,
            bytes_per_token=args.bytes_per_token or 704,
            hidden_size=args.hidden_size or 6144,
            num_q_heads=64,
            head_dim=256,
            ffn_per_rank=args.ffn_per_rank or max(512, (9 * 2048) // world),
            q_lora_rank=2048,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=64,
            index_topk=2048,
        )
    # Models Qwen3-235B-A22B (Qwen3MoeForCausalLM): 94L, H=4096, GQA 64Q/4KV, head_dim=128,
    # 1 KV head/rank in BF16 (2 * 128 * 2B = 512 B/tok/L/rank), MoE 8x1536 active FFN.
    return _Geometry(
        sharding_mode="direct",
        preset_name="" if has_custom_geom else "Qwen3-235B-A22B-like",
        num_layers=args.num_layers or 94,
        page_tokens=args.page_tokens or 64,
        bytes_per_token=args.bytes_per_token or 512,
        hidden_size=args.hidden_size or 4096,
        num_q_heads=64,
        head_dim=128,
        ffn_per_rank=args.ffn_per_rank or max(512, (8 * 1536) // world),
    )


def _parse_tok_count(raw: str) -> int:
    s = raw.strip().upper()
    if s.endswith("K"):
        return int(s[:-1]) * 1024
    return int(s)


def _parse_shapes(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        pref_s, ext_s = item.split("/")
        out.append((_parse_tok_count(pref_s), _parse_tok_count(ext_s)))
    if not out:
        raise ValueError("--shapes must contain at least one prefix/extend pair")
    return out


def _format_shape(prefix_tokens: int, extend_tokens: int) -> str:
    pref = f"{prefix_tokens // 1024}K" if prefix_tokens % 1024 == 0 else str(prefix_tokens)
    return f"{pref} / {extend_tokens}"


def _align_pages(tokens: int, page_tokens: int) -> int:
    return (tokens + page_tokens - 1) // page_tokens


def _sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, enable_gqa: bool = False
) -> torch.Tensor:
    """Call native scaled_dot_product_attention with a zero-copy GQA fallback for older PyTorch."""
    if not enable_gqa or q.size(1) == k.size(1):
        return F.scaled_dot_product_attention(q, k, v)
    try:
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    except TypeError:
        rep = q.size(1) // k.size(1)
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        )


class _ForwardLayerSim:
    """Realistic model-free per-layer forward step (projections + real SDPA + MoE FFN + AllReduce).

    Consumes the received ``kv_layer[:prefix_rows]`` directly inside real FlashAttention/SDPA
    kernels so HBM bandwidth, compute-vs-transfer overlap, and cross-stream ordering reflect
    production LLM prefill:

    - ``direct`` (Qwen3-235B-A22B-like): GQA ``Q`` projection -> real GQA SDPA directly over
      the received BF16 K/V buffer -> ``O`` projection + ``AllReduce`` -> SwiGLU MoE FFN + ``AllReduce``.
    - ``sharded`` (GLM-5-like): MLA ``Q`` LoRA down/up projection -> DSA indexer SDPA over
      all ``prefix`` tokens -> MLA ``c_KV`` decompression + FlashAttention SDPA over ``top_k``
      tokens -> ``O`` projection + ``AllReduce`` -> SwiGLU MoE FFN + ``AllReduce``.
    """

    def __init__(
        self,
        geom: _Geometry,
        world_size: int,
        device: torch.device,
        *,
        tp_group: Any,
        enable_allreduce: bool,
    ) -> None:
        self._geom = geom
        self._tp_group = tp_group
        self._do_allreduce = enable_allreduce and world_size > 1 and tp_group is not None
        self._device = device
        self._is_mla = (
            geom.sharding_mode == "sharded"
            and geom.kv_lora_rank > 0
            and geom.bytes_per_token >= geom.kv_lora_rank + geom.index_head_dim
        )

        hidden = geom.hidden_size
        self._q_heads = max(1, geom.num_q_heads // max(1, world_size))
        self._ffn = geom.ffn_per_rank
        dtype = torch.bfloat16

        if self._is_mla:
            self._q_dim = geom.qk_nope_head_dim + geom.qk_rope_head_dim
            self._v_dim = geom.v_head_dim
            self._idx_heads = max(1, geom.index_n_heads // max(1, world_size))
            self._idx_dim = geom.index_head_dim
            self._w_dq = torch.empty((hidden, geom.q_lora_rank), dtype=dtype, device=device).uniform_(
                -0.02, 0.02
            )
            self._w_uq = torch.empty(
                (geom.q_lora_rank, self._q_heads * self._q_dim), dtype=dtype, device=device
            ).uniform_(-0.02, 0.02)
            self._w_idx = torch.empty(
                (geom.q_lora_rank, self._idx_heads * self._idx_dim), dtype=dtype, device=device
            ).uniform_(-0.02, 0.02)
            self._w_ukv = torch.empty(
                (geom.kv_lora_rank, self._q_heads * (geom.qk_nope_head_dim + self._v_dim)),
                dtype=dtype,
                device=device,
            ).uniform_(-0.02, 0.02)
            o_in = self._q_heads * self._v_dim
        else:
            max_head_dim = max(16, (geom.bytes_per_token // 4 // 16) * 16)
            self._head_dim = min(geom.head_dim, max_head_dim)
            kv_head_bytes = 2 * self._head_dim * 2  # K + V in BF16
            self._kv_heads = max(1, geom.bytes_per_token // kv_head_bytes)
            while self._q_heads % self._kv_heads != 0 and self._kv_heads > 1:
                self._kv_heads -= 1
            self._kv_used_bytes = self._kv_heads * kv_head_bytes
            o_in = self._q_heads * self._head_dim
            self._w_q = torch.empty((hidden, o_in), dtype=dtype, device=device).uniform_(
                -0.02, 0.02
            )

        self._w_o = torch.empty((o_in, hidden), dtype=dtype, device=device).uniform_(-0.02, 0.02)
        self._w_up = torch.empty((hidden, self._ffn * 2), dtype=dtype, device=device).uniform_(
            -0.02, 0.02
        )
        self._w_down = torch.empty((self._ffn, hidden), dtype=dtype, device=device).uniform_(
            -0.02, 0.02
        )
        self._x_cache: dict[int, torch.Tensor] = {}

    def input_for(self, extend_tokens: int) -> torch.Tensor:
        x = self._x_cache.get(extend_tokens)
        if x is None:
            x = torch.empty(
                (extend_tokens, self._geom.hidden_size), dtype=torch.bfloat16, device=self._device
            ).uniform_(-0.02, 0.02)
            self._x_cache[extend_tokens] = x
        return x

    def _run_mla_dsa_attention(
        self, x: torch.Tensor, kv_raw: torch.Tensor, prefix_rows: int
    ) -> torch.Tensor:
        ext = x.size(0)
        g = self._geom
        q_c = torch.mm(x, self._w_dq)
        q = torch.mm(q_c, self._w_uq).view(1, ext, self._q_heads, self._q_dim).transpose(1, 2)

        # 1) DSA indexer over all prefix tokens (consumes the received indexer slice).
        q_idx = (
            torch.mm(q_c, self._w_idx)
            .view(1, ext, self._idx_heads, self._idx_dim)
            .transpose(1, 2)
        )
        idx_start = min(g.kv_lora_rank + g.qk_rope_head_dim * 2, kv_raw.size(1) - self._idx_dim)
        k_idx = (
            kv_raw[:, idx_start : idx_start + self._idx_dim]
            .to(torch.bfloat16)
            .view(1, 1, prefix_rows, self._idx_dim)
        )
        idx_out = _sdpa(q_idx, k_idx, k_idx, enable_gqa=(self._idx_heads > 1))

        # 2) MLA latent decompression + FlashAttention SDPA on top-k selected prefix tokens.
        k_len = min(prefix_rows, g.index_topk)
        kv_latent = kv_raw[:k_len, : g.kv_lora_rank].to(torch.bfloat16)
        kv_up = torch.mm(kv_latent, self._w_ukv).view(
            k_len, self._q_heads, g.qk_nope_head_dim + self._v_dim
        )
        k_nope = kv_up[:, :, : g.qk_nope_head_dim]
        v = kv_up[:, :, g.qk_nope_head_dim :].transpose(0, 1).unsqueeze(0)

        rope_bytes = g.qk_rope_head_dim * 2
        rope_start = min(g.kv_lora_rank, kv_raw.size(1) - rope_bytes)
        k_rope = (
            kv_raw[:k_len, rope_start : rope_start + rope_bytes]
            .contiguous()
            .view(torch.bfloat16)
            .view(k_len, 1, g.qk_rope_head_dim)
            .expand(k_len, self._q_heads, g.qk_rope_head_dim)
        )
        k = torch.cat((k_nope, k_rope), dim=-1).transpose(0, 1).unsqueeze(0)
        attn = _sdpa(q, k, v).transpose(1, 2).reshape(ext, self._q_heads * self._v_dim)
        # Keep idx_out live in the dependency chain with negligible overhead.
        return attn + idx_out[:, 0, :, :1].reshape(ext, 1) * 1e-4

    def _run_gqa_attention(
        self, x: torch.Tensor, kv_raw: torch.Tensor, prefix_rows: int
    ) -> torch.Tensor:
        ext = x.size(0)
        q = (
            torch.mm(x, self._w_q)
            .view(1, ext, self._q_heads, self._head_dim)
            .transpose(1, 2)
        )
        # Zero-copy BF16 view over the received paged K/V buffer.
        kv_bf16 = (
            kv_raw[:, : self._kv_used_bytes]
            .contiguous()
            .view(torch.bfloat16)
            .view(prefix_rows, 2, self._kv_heads, self._head_dim)
        )
        k = kv_bf16[:, 0].transpose(0, 1).unsqueeze(0)
        v = kv_bf16[:, 1].transpose(0, 1).unsqueeze(0)
        return (
            _sdpa(q, k, v, enable_gqa=(self._q_heads != self._kv_heads))
            .transpose(1, 2)
            .reshape(ext, self._q_heads * self._head_dim)
        )

    def run_layer(self, x: torch.Tensor, kv_layer: torch.Tensor, prefix_rows: int) -> torch.Tensor:
        kv_raw = kv_layer[:prefix_rows]
        if self._is_mla:
            attn = self._run_mla_dsa_attention(x, kv_raw, prefix_rows)
        else:
            attn = self._run_gqa_attention(x, kv_raw, prefix_rows)

        attn_out = torch.mm(attn, self._w_o)
        if self._do_allreduce:
            dist.all_reduce(attn_out, group=self._tp_group)

        up = torch.mm(attn_out, self._w_up)
        act = F.silu(up[:, : self._ffn]) * up[:, self._ffn :]
        out = torch.mm(act, self._w_down)
        if self._do_allreduce:
            dist.all_reduce(out, group=self._tp_group)
        return out


def _source_worker(
    rank: int,
    args: argparse.Namespace,
    geometries: list[_Geometry],
    shapes: list[tuple[int, int]],
    nics: list[str],
    ready_q: mp.Queue,
    stop_ev: mp.Event,
) -> None:
    common.set_numa_affinity(rank, args.world_size)
    dev_type = common.resolve_device_type(args.device)
    device = torch.device(f"{dev_type}:{rank}")
    device_module(device).set_device(device)

    host_buffers: list[torch.Tensor] = []
    mode_meta: dict[str, dict[str, Any]] = {}
    for geom in geometries:
        max_pages = max(_align_pages(p, geom.page_tokens) for p, _ in shapes)
        shard_bytes = (
            geom.page_bytes // args.world_size
            if geom.sharding_mode == "sharded"
            else geom.page_bytes
        )
        shard_offset = rank * shard_bytes if geom.sharding_mode == "sharded" else 0
        rank_salt = 0 if geom.sharding_mode == "sharded" else rank
        buf = common.fill_deterministic_pages(
            max_pages, geom.num_layers, shard_bytes, shard_offset, rank_salt
        )
        host_buffers.append(buf)
        base_ptr = int(buf.data_ptr())
        stride = geom.num_layers * shard_bytes
        mode_meta[geom.sharding_mode] = {
            "page_addrs": [base_ptr + p * stride for p in range(max_pages)],
            "shard_bytes": shard_bytes,
            "base_ptr": base_ptr,
            "nbytes": int(buf.nbytes),
        }

    dummy_pool, _ = common.make_kv_pool(geometries[0].num_layers, 1, 64, 64, device, "direct")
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
        for meta in mode_meta.values():
            tx.register_memory(meta["base_ptr"], meta["nbytes"], is_host=True)
        ep = tx.runtime.source_epoch
        ready_q.put(
            {
                "rank": rank,
                "rpc_addr": tx.rpc_addr,
                "epoch_hi": int(ep.hi),
                "epoch_lo": int(ep.lo),
                "modes": {
                    k: {"page_addrs": v["page_addrs"], "shard_bytes": v["shard_bytes"]}
                    for k, v in mode_meta.items()
                },
                "host_bytes": sum(v["nbytes"] for v in mode_meta.values()),
            }
        )
        while not stop_ev.is_set():
            stop_ev.wait(timeout=0.5)


def _run_source_server(
    args: argparse.Namespace, geometries: list[_Geometry], shapes: list[tuple[int, int]]
) -> None:
    nics = common.resolve_nics(args.nics, args.world_size)
    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    stop_ev = ctx.Event()
    procs = [
        ctx.Process(
            target=_source_worker,
            args=(r, args, geometries, shapes, nics, ready_q, stop_ev),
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
        total_gb = sum(v["host_bytes"] for v in ranks_info.values()) / (1024**3)
        mode_list = ",".join(g.sharding_mode for g in geometries)
        print(
            f"[Source] Ready on {args.serve}:{args.coord_port} "
            f"({args.world_size} rails, modes={mode_list}, {total_gb:.2f} GB pinned CPU DRAM)",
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
    geometries: list[_Geometry],
    shapes: list[tuple[int, int]],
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
        sections: list[dict[str, Any]] = []
        for geom in geometries:
            max_pages = max(_align_pages(p, geom.page_tokens) for p, _ in shapes)
            shard_bytes = (
                geom.page_bytes // args.world_size
                if geom.sharding_mode == "sharded"
                else geom.page_bytes
            )
            shard_offset = rank * shard_bytes if geom.sharding_mode == "sharded" else 0
            rank_salt = 0 if geom.sharding_mode == "sharded" else rank

            pool, layers = common.make_kv_pool(
                geom.num_layers,
                max_pages,
                geom.page_tokens,
                geom.bytes_per_token,
                device,
                geom.sharding_mode,
            )
            sim = _ForwardLayerSim(
                geom,
                args.world_size,
                device,
                tp_group=tp_group,
                enable_allreduce=not args.no_forward_allreduce,
            )

            local_host: torch.Tensor | None = None
            local_addrs: list[int] | None = None
            if remote_info is None:
                local_host = common.fill_deterministic_pages(
                    max_pages, geom.num_layers, shard_bytes, shard_offset, rank_salt
                )
                base_ptr = int(local_host.data_ptr())
                stride = geom.num_layers * shard_bytes
                local_addrs = [base_ptr + p * stride for p in range(max_pages)]

            dst_tokens_all = torch.arange(
                max_pages * geom.page_tokens, dtype=torch.int64, device=device
            )

            # 1. Pure GPU (compute-only) baseline
            pure_gpu_ms: dict[tuple[int, int], float] = {}
            for pref_tok, ext_tok in shapes:
                n_pages = _align_pages(pref_tok, geom.page_tokens)
                pref_rows = n_pages * geom.page_tokens
                x = sim.input_for(ext_tok)
                for _ in range(args.warmup):
                    if tp_group is not None:
                        dist.barrier()
                    cur = x
                    for layer_idx in range(geom.num_layers):
                        cur = sim.run_layer(cur, layers[layer_idx], pref_rows)
                    mod.synchronize()

                times: list[float] = []
                for _ in range(args.iters):
                    if tp_group is not None:
                        dist.barrier()
                    mod.synchronize()
                    t0 = time.perf_counter()
                    cur = x
                    for layer_idx in range(geom.num_layers):
                        cur = sim.run_layer(cur, layers[layer_idx], pref_rows)
                    mod.synchronize()
                    if tp_group is not None:
                        dist.barrier()
                    times.append((time.perf_counter() - t0) * 1e3)
                pure_gpu_ms[(pref_tok, ext_tok)] = sum(times) / len(times)

            # 2. Rivus overlapped forward + layer-wise KV load
            # Respect --ring-mb so oversized layers exercise elastic sub-layer splitting;
            # keep 4 KiB alignment headroom so sharded single-page budgets always fit.
            min_slot_bytes = ((shard_bytes + 4095) // 4096 + 1) * 4096
            ring_bytes = max(args.ring_mb * 1024 * 1024, args.ring_slots * min_slot_bytes)
            backend_kw = common.create_backend_kwargs(
                dev_type, args.local_ip, nics[rank], args.protocol, rank
            )

            section_rows: list[dict[str, Any]] = []
            with RivusTransport(
                [pool],
                **backend_kw,
                tp_group=tp_group if geom.sharding_mode == "sharded" else None,
                start_rpc_server=False,
                hardware_profile_path=args.hardware_profile or None,
                ring_config=RingConfig(
                    ring_bytes=ring_bytes,
                    ring_slots=args.ring_slots,
                    scatter_blocks=args.scatter_blocks,
                ),
            ) as tx:
                if remote_info is None:
                    assert local_host is not None and local_addrs is not None
                    tx.register_memory(
                        int(local_host.data_ptr()), int(local_host.nbytes), is_host=True
                    )
                    ep = tx.runtime.source_epoch
                    src_rpc, ep_hi, ep_lo = "", int(ep.hi), int(ep.lo)
                    all_page_addrs = local_addrs
                else:
                    rinfo = remote_info["ranks"][str(rank)]
                    src_rpc = str(rinfo["rpc_addr"])
                    ep_hi, ep_lo = int(rinfo["epoch_hi"]), int(rinfo["epoch_lo"])
                    all_page_addrs = rinfo["modes"][geom.sharding_mode]["page_addrs"]

                for pref_tok, ext_tok in shapes:
                    n_pages = _align_pages(pref_tok, geom.page_tokens)
                    pref_rows = n_pages * geom.page_tokens
                    dst_tokens = dst_tokens_all[:pref_rows]
                    src = common.build_load_source(
                        src_rpc,
                        ep_hi,
                        ep_lo,
                        all_page_addrs[:n_pages],
                        geom.num_layers,
                        shard_bytes,
                    )
                    x = sim.input_for(ext_tok)

                    for w in range(args.warmup):
                        if w == 0:
                            for t in layers:
                                t[:pref_rows].zero_()
                        if tp_group is not None:
                            dist.barrier()
                        mod.synchronize()
                        h = tx.start_load([src], {"kv": dst_tokens})
                        try:
                            cur = x
                            for layer_idx in range(geom.num_layers):
                                tx.wait_layer(h, layer_idx)
                                cur = sim.run_layer(cur, layers[layer_idx], pref_rows)
                        finally:
                            tx.finish_load(h)
                        mod.synchronize()
                        if w == 0:
                            common.verify_layers_on_device(
                                layers, n_pages, geom.page_bytes, rank_salt, device
                            )

                    rivus_times: list[float] = []
                    enq_times: list[float] = []
                    for _ in range(args.iters):
                        if tp_group is not None:
                            dist.barrier()
                        mod.synchronize()
                        t0 = time.perf_counter()
                        h = tx.start_load([src], {"kv": dst_tokens})
                        try:
                            cur = x
                            for layer_idx in range(geom.num_layers):
                                tx.wait_layer(h, layer_idx)
                                cur = sim.run_layer(cur, layers[layer_idx], pref_rows)
                            t_enq = time.perf_counter()
                        finally:
                            tx.finish_load(h)
                        mod.synchronize()
                        if tp_group is not None:
                            dist.barrier()
                        t1 = time.perf_counter()
                        enq_times.append((t_enq - t0) * 1e3)
                        rivus_times.append((t1 - t0) * 1e3)

                    common.verify_layers_on_device(
                        layers, n_pages, geom.page_bytes, rank_salt, device
                    )
                    if rank == 0:
                        kv_bytes = n_pages * shard_bytes * geom.num_layers * args.world_size
                        rivus_avg = sum(rivus_times) / len(rivus_times)
                        enq_avg = sum(enq_times) / len(enq_times)
                        gpu_avg = pure_gpu_ms[(pref_tok, ext_tok)]
                        section_rows.append(
                            {
                                "shape": _format_shape(pref_tok, ext_tok),
                                "kv_bytes": kv_bytes,
                                "pure_gpu_ms": gpu_avg,
                                "rivus_ms": rivus_avg,
                                "overhead_ms": rivus_avg - gpu_avg,
                                "overhead_pct": (
                                    (rivus_avg - gpu_avg) / gpu_avg * 100.0 if gpu_avg > 0 else 0.0
                                ),
                                "cpu_enq_ms": enq_avg,
                            }
                        )

                if args.check_cancel:
                    n_pages = _align_pages(shapes[0][0], geom.page_tokens)
                    pref_rows = n_pages * geom.page_tokens
                    dst_tokens = dst_tokens_all[:pref_rows]
                    src = common.build_load_source(
                        src_rpc,
                        ep_hi,
                        ep_lo,
                        all_page_addrs[:n_pages],
                        geom.num_layers,
                        shard_bytes,
                    )
                    if tp_group is not None:
                        dist.barrier()
                    h = tx.start_load([src], {"kv": dst_tokens})
                    for layer_idx in range(min(3, geom.num_layers)):
                        tx.wait_layer(h, layer_idx)
                    tx.cancel_load(h)
                    tx.finish_load(h)
                    assert h.done and not h.ok and not tx.receiver.quarantined
                    for t in layers:
                        t[:pref_rows].zero_()
                    if tp_group is not None:
                        dist.barrier()
                    mod.synchronize()
                    h2 = tx.start_load([src], {"kv": dst_tokens})
                    try:
                        for layer_idx in range(geom.num_layers):
                            tx.wait_layer(h2, layer_idx)
                    finally:
                        tx.finish_load(h2)
                    mod.synchronize()
                    assert h2.done and h2.ok
                    common.verify_layers_on_device(
                        layers, n_pages, geom.page_bytes, rank_salt, device
                    )

            if rank == 0:
                sections.append(
                    {
                        "sharding_mode": geom.sharding_mode,
                        "preset_name": geom.preset_name,
                        "num_layers": geom.num_layers,
                        "bytes_per_token": geom.bytes_per_token,
                        "page_tokens": geom.page_tokens,
                        "rows": section_rows,
                    }
                )
            # Release GPU tensors before moving to the next section to keep peak HBM low.
            del layers, pool, sim, local_host
            mod.empty_cache()

        if rank == 0:
            result_q.put(
                {"device_name": common.device_display_name(dev_type), "sections": sections}
            )
    finally:
        common.destroy_dist_group()


def _print_report(
    args: argparse.Namespace, device_name: str, sections: list[dict[str, Any]]
) -> None:
    src_label = "Remote CPU DRAM" if args.source else "Local CPU DRAM"
    rail_str = f"{args.world_size} rail" + ("s" if args.world_size != 1 else "")
    print("\n=== Rivus Layer-Wise Forward Benchmark ===", flush=True)
    print(
        f"Path: {src_label} -> {args.world_size}x {device_name} ({rail_str}) | "
        f"Ring: {args.ring_slots} slots",
        flush=True,
    )
    print("Bit-exact verification: PASSED", flush=True)

    for sec in sections:
        mode = sec["sharding_mode"]
        if mode == "sharded":
            desc = (
                f"Shared KV across ranks (1/{args.world_size} shard transfer + per-layer AllGather)"
            )
            bpt_unit = "B/tok/L"
        else:
            desc = "Distinct KV per rank (full per-rank transfer, no KV AllGather)"
            bpt_unit = "B/tok/L/rank"
        preset = sec.get("preset_name", "")
        geom_str = (
            f"{sec['num_layers']}L, {sec['bytes_per_token']} {bpt_unit}, "
            f"{sec['page_tokens']} tok/page"
        )
        suffix = f"{preset} ({geom_str})" if preset else geom_str
        print(f"\n[{mode}] {desc} -- {suffix}", flush=True)
        header = f"{'Shape':<13} {'KV Size':>9} {'Pure GPU':>11} {'Rivus':>11} {'Overhead':>20}"
        if args.verbose:
            header += f" {'CPU Enq':>10}"
        print(header, flush=True)
        for row in sec["rows"]:
            kv_gb = row["kv_bytes"] / (1024**3)
            ov_str = f"{row['overhead_ms']:+7.2f} ms ({row['overhead_pct']:+5.1f}%)"
            line = (
                f"{row['shape']:<13} {kv_gb:>6.2f} GB {row['pure_gpu_ms']:>8.2f} ms "
                f"{row['rivus_ms']:>8.2f} ms {ov_str:>20}"
            )
            if args.verbose:
                line += f" {row['cpu_enq_ms']:>7.2f} ms"
            print(line, flush=True)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compare Pure GPU forward compute against Rivus overlapped layer-wise KV load.",
    )
    ap.add_argument(
        "--sharding-mode",
        choices=("both", "sharded", "direct"),
        default="both",
        help="KV transfer mode(s) to benchmark (default: both).",
    )
    ap.add_argument(
        "--gpus",
        dest="world_size",
        type=int,
        default=0,
        help="Number of local GPUs/NPUs to use (default: auto-detect all visible devices).",
    )
    ap.add_argument(
        "--shapes",
        default=_DEFAULT_SHAPES,
        help=f"Comma-separated prefix/extend shapes (default: {_DEFAULT_SHAPES}).",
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
    adv.add_argument("--num-layers", type=int, default=0, help="Override layer count.")
    adv.add_argument("--page-tokens", type=int, default=0, help="Override tokens per page.")
    adv.add_argument("--bytes-per-token", type=int, default=0, help="Override KV bytes/tok/layer.")
    adv.add_argument("--hidden-size", type=int, default=0, help="Override forward hidden size.")
    adv.add_argument("--ffn-per-rank", type=int, default=0, help="Override forward FFN shard width.")
    adv.add_argument(
        "--no-forward-allreduce",
        action="store_true",
        help="Disable per-layer forward AllReduce (for independent DP runs).",
    )
    adv.add_argument("--ring-slots", type=int, default=4, help="Receive ring slots (default: 4).")
    adv.add_argument("--ring-mb", type=int, default=256, help="Receive ring MiB (default: 256).")
    adv.add_argument("--scatter-blocks", type=int, default=None, help="Override scatter blocks.")
    adv.add_argument("--hardware-profile", default="", help="Optional hardware profile YAML path.")
    adv.add_argument("--warmup", type=int, default=3, help="Warmup iterations (default: 3).")
    adv.add_argument("--iters", type=int, default=6, help="Timed iterations (default: 6).")
    adv.add_argument("--check-cancel", action="store_true", help="Run mid-load cancel smoke check.")
    adv.add_argument("--verbose", action="store_true", help="Include CPU Enq column in output.")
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

    mode_names = (
        ["direct", "sharded"]
        if args.sharding_mode == "both"
        else [args.sharding_mode]
    )
    if args.world_size == 1 and "sharded" in mode_names:
        mode_names = ["direct"] if mode_names == ["direct", "sharded"] else mode_names
    geometries = [_default_geometry(m, args) for m in mode_names]
    shapes = _parse_shapes(args.shapes)
    nics = common.resolve_nics(args.nics, args.world_size)

    if args.serve:
        _run_source_server(args, geometries, shapes)
        return

    remote_info = (
        common.query_coord(args.source, args.coord_port, {"cmd": "info"}) if args.source else None
    )
    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    try:
        if args.world_size == 1:
            _receiver_worker(0, args, geometries, shapes, nics, remote_info, result_q)
        else:
            mp.spawn(
                _receiver_worker,
                args=(args, geometries, shapes, nics, remote_info, result_q),
                nprocs=args.world_size,
                join=True,
            )
        payload = result_q.get(timeout=60.0)
        _print_report(args, payload["device_name"], payload["sections"])
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "source": "remote" if args.source else "local",
                        "world_size": args.world_size,
                        "device": payload["device_name"],
                        "ring_slots": args.ring_slots,
                        "sections": payload["sections"],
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
