# Rivus Design Patterns

This file captures the architectural invariants and engineering patterns that keep Rivus decoupled, predictable, and safe across C++, CUDA, and Python.

## 1. Strict Layering & Zero Upstream Forks

- **Three clean layers**:
  1. `RdmaBackend` (`cpp/include/rivus/rdma_backend.h`) isolates `mooncake::TransferEngine` (and allows future NIXL/UCX backends).
  2. `TransportRuntime` + `kernels/` + `RivusTransport` form the control-plane-agnostic, single-rank KV data plane.
  3. `RivusStore` (`python/rivus/store.py`) + `control/mooncake_store.py` provide the default turnkey facade over unmodified official `MooncakeDistributedStore`.
- **No inference engine imports in core**: `cpp/`, `kernels/`, and `python/rivus/` must never import `sglang`, `vllm`, or `tvm::ffi`. All engine-specific integration stays under `examples/`.
- **No Mooncake source patches**: configure official `TransferEngine` via env vars before init, share handles via `get_engine_ptr()`, and use official `batch_get_replica_desc` / `batch_put_from` APIs.

## 2. Single-Rank Core & Optional TP Group

- **Control-plane TP sync belongs to the inference engine**: `RivusStore` and `RivusTransport` do not create gloo process groups to synchronize lookup hit lengths or offload completions across TP ranks.
- **Data-plane `tp_group` is opt-in**: only passed when `tp_sharded` (or TP-sharded PD) needs NCCL `AllGather` reconstruction.

## 3. Resource Ownership & DMA Drain Safety

- **One owner per resource**: C++ uses RAII; Python uses context managers or `try/finally`. Every `StartGatherPushSession` / `StartDirectPushSession` must be ended via `EndSession`, and every `PDReceivePool.reserve` must be paired with `restore` or `release`.
- **Drain before release**: never free, unmap, or reuse a GPU ring slot, pinned doorbell/credit buffer, gather buffer block, or Mooncake segment before all in-flight gather workers, RDMA batches, and CUDA streams referencing it have drained.
- **Bounds check every remote-supplied source address**: `TransportRuntime` validates every `[addr, addr + size)` in `SourcePages` against local `RegisteredRegion` / `SegmentDesc::buffers` before reading.

## 4. Clean Interfaces & Hot-Path Discipline

- **Validate at boundaries, trust internals**: validate shapes, alignments, and capacities once at initialization or public API entry points.
- **Explicit inputs over hidden state**: prefer stateless batch calls (`start_load(requests: list[LoadRequest]) -> LoadHandle`, `offload(...) -> OffloadHandle`) over implicit internal queues.
- **Keep hot paths allocation-free**: pre-allocate page tables, gather buffers, and transfer request arrays; avoid dynamic heap allocations or unnecessary locks inside per-chunk or per-layer loops.
- **Pluggable rate policies**: `TransportRuntime` enforces rail rate control via `RateController` (default `UnlimitedRatePolicy`); optional `ComputeRatePolicy` lives in `python/rivus/policy/` and operates purely on numeric timing/byte inputs.

## 5. C++ Naming, Header & Style Conventions

Rivus C++ follows Google C++ Style (`.clang-format`: 4-space indent, 100-column limit, left-aligned pointers, `}  // namespace rivus`) with these project-specific conventions:

- **Identifiers**:
  - Types (`class`/`struct`/`enum`/`using`): `PascalCase`; enumerators & constants: `kPascalCase` (`ErrorCode::kOutOfBounds`, `kUnlimitedRate`).
  - Actions, mutators, parameterized lookups, and free utilities: `PascalCase` (`StartGatherPushSession`, `SetCapacity`, `SetTargetBlocks`, `AvailableBytes`, `ChunkData`, `ErrorCodeToString`); no `get_`/`set_` prefixes.
  - Trivial read-only accessors: `snake_case` matching the field (`code()`, `capacity()`, `capacity_chunks()`, `owned_blocks()`, `free_blocks()`). Avoid giving a private container the same name as a count accessor (e.g. `free_block_ids_` vs `free_blocks()`).
  - Private members: `snake_case_`; public struct fields and locals: `snake_case`.
  - Acronyms: 2-letter acronyms stay uppercase (`KVLayerLayout`, `CopyKVRows`, `GatherKV256`); 3+ letters use CamelCase (`RdmaBackend`, `RpcServer`); NUMA fields use `numa_node`.
  - Booleans: adjective style in config structs (`enabled`, `avx512_enabled`) and `Is*` predicates (`IsGathered()`, `IsZero()`); action parameters stay verb phrases (`bool register_mr`, `bool overwrite`).
- **Units & domain vocabulary**:
  - Data fields and parameters carry explicit physical units (`_bytes`, `_chunks`, `_blocks`, `_ns`, `_us`, `_ms`, `_bytes_per_sec`); concise method/constant names (`RemainingBandwidth()`, `capacity()`, `rate()`, `kUnlimitedRate`) are allowed when unambiguous.
  - Sender CPU side uses `Buffer`/`Pool` (`GatherBufferPool`, `GatherBuffer`, `pool_bytes`, `pool_chunks`, `pool_mib`); receiver GPU side exclusively uses `Ring` (`ReceiveRing`, `ring_base_addr`, `ring_slots`).
  - Bidirectional RDMA ops (`TransferOp` for `kWrite` and `kRead`) use `local_addr`/`remote_addr`; unidirectional push DTOs (`TransferRange`) use `src_addr`/`dst_addr`.
  - RPC wire fields in `protocol.h` use fixed-width `uint32_t`/`uint64_t` (e.g. `ComponentSlice::component`); internal container indices use `size_t`.
  - YAML profile keys in `hardware_profile.cpp` use human-friendly unit suffixes where appropriate (`pool_mib`, `chunk_kib`, `rail_bandwidth_gb_s`) and align unitless parameter names with `TransportRuntimeConfig` / `GatherConfig` (`chunks_per_block`, `chunks_per_worker_task`, `idle_spin_us`, `max_chunks_per_write`).
- **Encapsulation, concurrency & error handling**:
  - Pure DTO structs expose public fields only; stateful classes with invariants keep fields `private` behind accessors.
  - Document thread ownership on multi-threaded state (`Shared between rail runner and gather workers (atomic)` vs `Accessed exclusively by the rail runner thread`). On private helpers requiring a caller-held lock, annotate the specific mutex (`// requires mutex_`, `// requires rail.control_mutex`) instead of using a generic `Locked` suffix.
  - Public C++ APIs return `Status` / `Expected<T>` without throwing; internal constructors (`GatherChunkLayout`) may throw only if caught and converted to `Status` at the public boundary; `assert` guards internal invariants only.
- **Header organization**:
  - `cpp/include/rivus/` contains only public headers (`status.h`, `protocol.h`, `rdma_backend.h`, `mooncake_backend.h`, `rate_controller.h`, `transport_runtime.h`, `hardware_profile.h`, `rpc_server.h`). Internal runtime headers and sources live under `cpp/src/runtime/` (`constants.h`, `state.h`, `buffer_pool.h`, `copy.{h,cpp}`, `rail.cpp`, `transport_runtime.cpp`, `gather_push.cpp`, `direct_push.cpp`) as `PRIVATE` CMake includes.
  - Keep headers self-contained, prefer forward declarations where possible (`rpc_server.h`), isolate SIMD intrinsics (`<immintrin.h>`) inside `.cpp` files, and treat `ErrorCode` numeric values (`status.h`) and RPC serialization order (`protocol.h` / `rpc_server.cpp`) as wire-stable (append-only or bump protocol version).
