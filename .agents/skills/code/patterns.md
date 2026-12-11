# Rivus Design Patterns

This file captures the architectural invariants and engineering patterns that keep Rivus decoupled, predictable, and safe across C++, CUDA, and Python.

## 1. Strict Layering & Zero Upstream Forks

- **Three clean layers**:
  1. `TransferBackend` (`cpp/include/rivus/transfer_backend.h`) isolates `mooncake::TransferEngine` (and allows future NIXL/UCX backends).
  2. `TransportRuntime` + `kernels/` + `RivusTransport` form the control-plane-agnostic, single-rank KV data plane.
  3. `RivusStore` (`python/rivus/store.py`) + `control/mooncake_store.py` provide the default turnkey facade over unmodified official `MooncakeDistributedStore`.
- **No inference engine imports in core**: `cpp/`, `kernels/`, and `python/rivus/` must never import `sglang`, `vllm`, or `tvm::ffi`. All engine-specific integration stays under `examples/`.
- **No Mooncake source patches**: configure official `TransferEngine` via env vars before init, share handles via `get_engine_ptr()`, and use official `batch_get_replica_desc` / `batch_put_from` APIs.

## 2. Single-Rank Core & Optional TP Group

- **Control-plane TP sync belongs to the inference engine**: `RivusStore` and `RivusTransport` do not create gloo process groups to synchronize lookup hit lengths or offload completions across TP ranks.
- **Data-plane `tp_group` is opt-in**: only passed when `tp_sharded` (or TP-sharded PD) needs NCCL `AllGather` reconstruction.

## 3. Resource Ownership & DMA Drain Safety

- **One owner per resource**: C++ uses RAII; Python uses context managers or `try/finally`. Every `StartLayerPush` session must be ended via `EndSession`, and every `PDReceivePool.reserve` must be paired with `restore` or `release`.
- **Drain before release**: never free, unmap, or reuse a GPU ring slot, pinned doorbell/credit buffer, staging block, or Mooncake segment before all in-flight gather workers, RDMA batches, and CUDA streams referencing it have drained.
- **Bounds check every remote-supplied source address**: `TransportRuntime` validates every `[addr, addr + size)` in `SourceBatch` against local `RegisteredRegion` / `SegmentDesc::buffers` before reading.

## 4. Clean Interfaces & Hot-Path Discipline

- **Validate at boundaries, trust internals**: validate shapes, alignments, and capacities once at initialization or public API entry points.
- **Explicit inputs over hidden state**: prefer stateless batch calls (`start_load(requests: list[LoadRequest]) -> LoadHandle`, `offload(...) -> OffloadHandle`) over implicit internal queues.
- **Keep hot paths allocation-free**: pre-allocate page tables, staging rings, and transfer request arrays; avoid dynamic heap allocations or unnecessary locks inside per-chunk or per-layer loops.
- **Pluggable rate policies**: `TransportRuntime` enforces rail pacing via `RateController` (default `UnlimitedRatePolicy`); optional `ComputeRatePolicy` lives in `python/rivus/policy/` and operates purely on numeric timing/byte inputs.
