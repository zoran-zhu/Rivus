# SGLang Integration

Drop-in external Prefix cache linker for SGLang's `UnifiedCacheLinker` interface backed by standalone `RivusCache`.

## Overview & Files

- [rivus_linker.py](rivus_linker.py): implements SGLang's `UnifiedCacheLinker` (`RivusDirectLinker`), mapping `UnifiedRadixCache` Prefix `lookup`, `load`, per-layer `wait_until`, `finish_layer_wise_loading`, and `offload` onto `RivusCache`. Exposes `linker.transport` so PD disaggregation can share the same `RivusTransport` rail.

## Prerequisites

- Build and install Rivus with Mooncake enabled (see [Build & Install](../../README.md#build--install)).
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
   ```bash
   python3 -m sglang.launch_server \
     --model-path <MODEL_PATH> \
     --enable-unified-cache-external-linker \
     --unified-cache-external-linker-backend rivus \
     --hicache-storage-backend-extra-config '{"master_server_address":"<MASTER_IP>:50051","metadata_server":"P2PHANDSHAKE","local_hostname":"<LOCAL_IP>","device_name":"mlx5_0","protocol":"rdma"}'
   ```

## Online Compute-Aware Rate Control (`rate_policy: "compute"`)

By default, `RivusDirectLinker` uses `UnlimitedRatePolicy` (`rate_policy: "unlimited"`). To throttle foreground Prefix loads to match the model's per-layer compute time (leaving headroom for concurrent loads, PD transfers, and background offloads), enable `"rate_policy": "compute"` in `--hicache-storage-backend-extra-config`:

```json
{
  "master_server_address": "<MASTER_IP>:50051",
  "local_hostname": "<LOCAL_IP>",
  "device_name": "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_6,mlx5_7,mlx5_8,mlx5_9",
  "rate_policy": "compute",
  "wait_budget_ms": 10.0,
  "rate_margin": 1.3,
  "converge_samples": 16,
  "converge_rel_err": 0.05
}
```

Additional supported keys: `outlier_rel_err`, `decay`, `max_samples`, and `drift_probe_interval`.

### Optional `scheduler.py` Hooks

`ComputeRatePolicy` learns a 4-feature least-squares layer-time model online from real forward passes and computes each batch's per-source target rates after layer 0 completes. Wire the four lightweight hooks on `RivusDirectLinker` in SGLang's scheduler/model runner:

1. **Attach per-layer CUDA Event hooks** once after model load (`attach_model_layers(layers)`): measures pure per-layer GPU time, forwards `on_first_layer_begin`/`on_first_layer_end` on layer 0, and automatically subtracts any `wait_layer` stall so network waits never bias the compute model.
2. **Pass upcoming batch shape** right before `start_layer_wise_loading()` (`set_next_batch_meta(prefix_tokens, extend_tokens)`): attaches `ForwardBatchMeta` to the load handle so `on_first_layer_end()` can compute the per-source rate budget after layer 0 finishes.
3. **Bracket each forward pass** (`begin_forward(prefix_tokens, extend_tokens)` before `run_batch()`, `end_forward()` in `finally`): feeds online samples to `ComputeRatePolicy.observe(...)` until convergence, then auto-skips timing overhead for in-domain shapes (and automatically re-samples out-of-domain shapes).

All four methods are no-ops when `rate_policy` is `"unlimited"`. See [`rivus_linker.py`](rivus_linker.py) for exact signatures.

## Shared-Rail PD Notes

When combining Prefix caching with disaggregated Prefill/Decode serving, pass `linker.transport` into your PD transfer backend so Prefix loads, background offloads, and PD transfers share one `TransferEngine` and NIC `RateController`:

- **Prefill**: register KV/aux memory with `transport.register_memory(...)`, publish per-layer readiness via `PDLayerSignal.publish(layer)`, and push layers over a request-scoped `transport.open_pd_session(...)`.
- **Decode**: allocate a `PDReceivePool` via `transport.create_pd_receive_pool(...)`, reserve and bind pages before transfer, and restore (with automatic TP `AllGather` when `tp_sharded`) on completion.

See [../standalone/local_demo.py](../standalone/local_demo.py) and [../standalone/distributed_demo.py](../standalone/distributed_demo.py) for complete runnable examples of this shared-transport Prefix + layer-wise PD flow.
