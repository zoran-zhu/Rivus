---
name: bench-dataplane
description: >-
  Benchmark Rivus's core KV data plane (RivusTransport) with two lightweight,
  model-free multi-device scripts: pure transport throughput across payload
  sizes and fragment granularities (benchmarks/kvload_throughput.py), and
  layer-wise forward compute + KV load overlap comparing Pure GPU against Rivus
  (benchmarks/layerwise_forward.py). Use when evaluating data-plane changes on
  1-node or 2-node GPU/NPU clusters.
---

# Rivus Core Data-Plane Benchmark

Run lightweight, inference-engine-free, model-weight-free benchmarks covering
both **pure transport throughput** and **layer-wise forward compute overlap**.

Keep this workflow platform-agnostic: adapt device runtime (CUDA / Ascend NPU),
collective backend (NCCL / HCCL), and transport backend (Mooncake RDMA/TCP,
Ascend URMA, etc.) to the target cluster without changing the benchmark matrix
or reporting contract.

## 1. Unified Topology Model (1-Node vs 2-Node)

Both benchmark scripts auto-detect all local accelerators and use the same CLI
contract across 1-node and 2-node deployments:

| Topology | Invocation | Source KV Placement |
|---|---|---|
| **1-node** (local) | `python3 benchmarks/<script>.py` | Local host CPU DRAM -> all local GPUs/NPUs |
| **2-node** (remote) | Source node: `--serve <SOURCE_IP>` / Receiver node: `--source <SOURCE_IP>` | Remote host CPU DRAM -> receiver GPUs/NPUs over multi-rail fabric |

- Probe hardware utilization first, never disturb co-tenant workloads, and
  remove temporary remote scratch directories when done.

## 2. Standard Benchmark Scripts

### A. Pure Transport Throughput (`benchmarks/kvload_throughput.py`)

Model- and parallelism-agnostic communication test (zero forward compute).
Sweeps 4 typical per-rank payload sizes (`128MB, 512MB, 2GB, 8GB` — i.e.
`1GB, 4GB, 16GB, 64GB` total on 8 ranks), with one table per payload size across
identical fragment granularities (`4KB, 16KB, 64KB, 256KB, 1MB, Contiguous`):

| Fragment Size | Fragments/Rank | Time | Per-Rank BW | Agg BW |
|---|---:|---:|---:|---:|

### B. Layer-Wise Forward + KV Load Overlap (`benchmarks/layerwise_forward.py`)

Simulates realistic per-layer forward compute (projections + real
`scaled_dot_product_attention` consuming the received KV cache + MoE SwiGLU FFN
+ optional collective `AllReduce`) overlapped with Rivus layer-wise KV loading,
comparing **Pure GPU** (KV already in HBM) against **Rivus** across 7 standard
`(prefix_len / extend_len)` shapes (`4K/64`, `4K/4096`, `32K/512`, `32K/4096`,
`128K/512`, `128K/4096`, `128K/8192`).

Test both KV transfer modes (aligned with `KVPoolSpec.sharding_mode`, with
realistic production presets that remain fully overridable via CLI flags):

1. **`direct`**: distinct KV per rank (full per-rank transfer, no KV `AllGather`;
   default preset models **Qwen3-235B-A22B** GQA: 94L, `512 B/tok/L/rank`).
2. **`sharded`**: shared KV across ranks (`1/N` shard transfer per rail +
   per-layer collective `AllGather`; default preset models **GLM-5** MLA+DSA:
   78L, `704 B/tok/L`).

Geometry flags (`--num-layers`, `--bytes-per-token`, `--page-tokens`,
`--no-forward-allreduce`) are orthogonal to `--sharding-mode`.

Report one clean table per transfer mode (average latency, no P95/BW clutter):

| Shape | KV Size | Pure GPU | Rivus | Overhead |
|---|---:|---:|---:|---:|

## 3. Execution & Verification Invariants

1. **Bit-exactness (mandatory)**: verify every received byte across all layers
   and ranks (including `AllGather` shard ordering in `sharded` mode). Print a
   single `Bit-exact verification: PASSED` line above the tables.
2. **Timing hygiene**: run >=2 warmup iterations before timing, synchronize all
   ranks/devices at iteration boundaries, and report mean latency across >=5
   timed iterations.
3. **Safety smoke check**: when changing doorbell, abort, or lifecycle code,
   pass `--check-cancel` on `benchmarks/layerwise_forward.py` to verify
   mid-load cancellation and subsequent clean recovery.
