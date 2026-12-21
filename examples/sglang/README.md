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

## Shared-Rail PD Notes

When combining Prefix caching with disaggregated Prefill/Decode serving, pass `linker.transport` into your PD transfer backend so Prefix loads, background offloads, and PD transfers share one `TransferEngine` and NIC `RateController`:

- **Prefill**: register KV/aux memory with `transport.register_memory(...)`, publish per-layer readiness via `PDLayerSignal.publish(layer)`, and push layers over a request-scoped `transport.open_pd_session(...)`.
- **Decode**: allocate a `PDReceivePool` via `transport.create_pd_receive_pool(...)`, reserve and bind pages before transfer, and restore (with automatic TP `AllGather` when `tp_sharded`) on completion.

See [../standalone/local_demo.py](../standalone/local_demo.py) and [../standalone/distributed_demo.py](../standalone/distributed_demo.py) for complete runnable examples of this shared-transport Prefix + layer-wise PD flow.
