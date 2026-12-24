# SGLang Integration

Drop-in external Prefix cache linker for SGLang's `UnifiedCacheLinker` interface backed by standalone `RivusCache`.

## Overview & Files

- [rivus_linker.py](rivus_linker.py): implements SGLang's `UnifiedCacheLinker` (`RivusDirectLinker`), mapping SGLang Prefix lookup, layer-wise load, and offload onto `RivusCache`. Exposes `linker.transport` so PD disaggregation can share the same rail.

## Prerequisites

- Build and install Rivus with Mooncake Transfer (NVIDIA, `mooncake-transfer-engine`) or Ascend URMA + Mooncake Transfer (Ascend 950DT, `mooncake-transfer-engine-non-cuda`); see [Build & Install](../../README.md#build--install).
- An SGLang installation providing the `UnifiedCacheLinker` external linker interface and a reachable `mooncake_master` service.

## Integration & Launch

1. Copy [rivus_linker.py](rivus_linker.py) into SGLang's storage directory (e.g., `python/sglang/srt/mem_cache/storage/rivus_linker.py`).
2. Add `"rivus"` to the `--unified-cache-external-linker-backend` argument choices.
3. Add a `"rivus"` branch in SGLang's `UnifiedRadixCache` external-linker factory to instantiate `RivusDirectLinker`:
   ```python
   elif backend == "rivus":
       from sglang.srt.mem_cache.storage.rivus_linker import RivusDirectLinker

       linker_cls = RivusDirectLinker
   ```
4. *(Optional)* Forward lookup cancellation on request abort in `UnifiedCacheLinkerWrapper.release_request`:
   ```python
   cancel_lookup = getattr(self.cache_linker, "cancel_lookup", None)
   if cancel_lookup is not None:
       cancel_lookup(rid)
   ```
5. Launch SGLang with the Rivus external linker enabled:
   - **NVIDIA CUDA (`mooncake_transfer` + `mooncake_store`)**:
     ```bash
     python3 -m sglang.launch_server \
       --model-path <MODEL_PATH> \
       --enable-unified-cache-external-linker \
       --unified-cache-external-linker-backend rivus \
       --hicache-storage-backend-extra-config '{"master_server_address":"<MASTER_IP>:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"<LOCAL_IP>","device_name":"mlx5_0","protocol":"rdma"}'
     ```
   - **Huawei Ascend 950DT (`ascend_urma` data plane + `mooncake_store` control plane)**:
     On Ascend 950DT (`npu`), `RivusDirectLinker` automatically uses the Ascend URMA data plane and TCP Mooncake Store—no `device_name` is required:
     ```bash
     python3 -m sglang.launch_server \
       --model-path <MODEL_PATH> \
       --enable-unified-cache-external-linker \
       --unified-cache-external-linker-backend rivus \
       --hicache-storage-backend-extra-config '{"master_server_address":"<MASTER_IP>:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"<LOCAL_IP>"}'
     ```
     Optional URMA/ring overrides (e.g., `urma_rail_name`, `urma_bind_host`, `urma_listen_port`) are parsed in [`rivus_linker.py`](rivus_linker.py).

## Online Compute-Aware Rate Control (`rate_policy: "compute"`)

By default, `RivusDirectLinker` uses `UnlimitedRatePolicy` (`rate_policy: "unlimited"`). To pace foreground Prefix loads to match per-layer compute time (preserving headroom for concurrent loads, PD transfers, and background offloads), enable `"rate_policy": "compute"` in `--hicache-storage-backend-extra-config`:

```json
{
  "master_server_address": "<MASTER_IP>:50051",
  "local_hostname": "<LOCAL_IP>",
  "device_name": "mlx5_0",
  "rate_policy": "compute",
  "wait_budget_ms": 10.0,
  "rate_margin": 1.3
}
```

Multi-GPU nodes can pass a comma-separated list or device-index map for `device_name`; see `ComputeRatePolicy` and [`rivus_linker.py`](rivus_linker.py) for additional tuning knobs.

### Optional `scheduler.py` Hooks

Wire these three hooks on `RivusDirectLinker` in SGLang's scheduler/model runner so the online compute policy can observe real forward passes (all are no-ops when `rate_policy` is `"unlimited"`):

1. Call `attach_model_layers(layers)` once after model load to time per-layer device (CUDA/NPU) compute.
2. Call `set_next_batch_meta(prefix_tokens, extend_tokens)` right before `start_layer_wise_loading()`.
3. Bracket `run_batch()` with `begin_forward(prefix_tokens, extend_tokens)` and `end_forward()` (in `try/finally`).

## Shared-Rail PD Notes

When combining Prefix caching with disaggregated Prefill/Decode serving, pass `linker.transport` into your PD transfer backend so Prefix loads, background offloads, and PD transfers share one transport and rate-controlled rail:

- **Prefill**: register KV/aux memory with `transport.register_memory(...)`, publish per-layer readiness via `PDLayerSignal.publish(layer)`, and push layers over a request-scoped `transport.open_pd_session(...)`.
- **Decode**: allocate a `PDReceivePool` via `transport.create_pd_receive_pool(...)`, reserve and bind pages before transfer, and restore (with automatic collective `AllGather` in `sharded` mode) on completion.

See [../standalone/local_demo.py](../standalone/local_demo.py) and [../standalone/distributed_demo.py](../standalone/distributed_demo.py) for complete runnable examples of this shared-transport Prefix + layer-wise PD flow.
