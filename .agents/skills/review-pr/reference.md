# Rivus PR Review Reference

Domain-specific review lenses for Rivus PRs:

## 1. C++ Data Plane (`include/`, `src/`)
- **Source bounds validation**: every `[addr, addr + object_bytes)` in `SourcePages` is checked against local `RegisteredRegion` / `SegmentDesc::buffers` before gather workers read it.
- **Session & DMA drain**: `EndSession`, cancellation, and error paths wait for all gather tasks, RDMA data batches, doorbell WRITEs, and credit READs to complete before releasing staging blocks or returning.
- **Gather buffer pool & rail scheduling**: `GatherBufferPool` per-rail multi-session block counts stay balanced on rate changes, `TrimTail`, and cancellation; `RateController` never starves foreground Prefix/PD traffic under heavy background offload.
- **No Mooncake patches**: `MooncakeTransferBackend` uses only official `TransferEngine` APIs and skips `InvalidatePeer` on the local endpoint.

## 2. CUDA Kernels (`src/kernels/cuda/kv_ops.cu`)
- **Layer-agnostic & standalone**: pure PyTorch CUDA extension, no `sgl_kernel` or `tvm::ffi`.
- **Stream & alignment correctness**: every kernel launches on the intended CUDA stream (`signal_layer_pd_transfer_ready` uses `st.release.sys.global.u32` on the forward stream); `uint4`/`uint2` accesses respect alignment and bounds checks (including tail shard padding).

## 3. Python Package (`python/rivus/`)
- **Layering**: `RivusTransport` stays control-plane-agnostic and single-rank; `tp_group` is optional and only used for data-plane collective `AllGather` in `sharded` mode.
- **Official Mooncake Store integration**: `RivusCache` binds NUMA before `store.setup(...)`, uses `preferred_segments` (never `prefer_alloc_in_same_node=True` on `batch_put_from`), and handles Lease/epoch refresh cleanly.
- **Explicit handles**: `start_load(requests) -> LoadHandle` and `offload(...) -> OffloadHandle` leave no leaked pending state on exceptions or cancellations.

## 4. Docs & Examples (`docs/`, `examples/`)
- Public API names, struct fields, and data flows stay consistent with the actual code.
- Inference-engine-specific code stays under `examples/`, never inside `python/rivus/`.

## 5. Code Aesthetics & Modularity
- Apply [code-aesthetic-review](../code-aesthetic-review/SKILL.md) during the design pass: check module depth (shallow wrappers, information leakage, pass-through variables, special-case overload), domain/unit naming consistency, and redundant or drifting parallel logic.
