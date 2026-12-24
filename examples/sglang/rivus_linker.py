# SPDX-License-Identifier: Apache-2.0
"""SGLang remote/local DRAM Prefix cache linker backed by standalone ``RivusCache``.

Drop this file into SGLang's storage module and register ``"rivus"`` in SGLang's
external linker factory (see ``README.md``).
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from rivus import (
    ComputeRatePolicy,
    ComputeTimingSample,
    ForwardBatchMeta,
    KVBuffer,
    KVPoolSpec,
    LoadRequest,
    MooncakeStoreConfig,
    RingConfig,
    RivusCache,
    create_ascend_urma_backend,
)
from rivus.device import DeviceEvent, device_module, is_accelerator
from rivus.mooncake_store import split_host_port

try:
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker
except ImportError:
    UnifiedCacheLinker = object  # type: ignore[misc, assignment]

logger = logging.getLogger(__name__)


class RivusDirectLinker(UnifiedCacheLinker):
    """Thin SGLang ``UnifiedCacheLinker`` delegating Prefix KV I/O to ``RivusCache``."""

    def __init__(
        self,
        server_args: Any,
        params: Any,
        *,
        components: set[Any] | None = None,
        cache: Any = None,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        self.page_size = int(params.page_size)
        self._page_offsets = torch.arange(self.page_size)

        cfg = dict(extra_config) if extra_config is not None else _load_sglang_extra_config()
        sharding_mode = str(cfg.pop("sharding_mode", "auto"))

        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        pool_group = _try_resolve_hybrid_pool_group(
            kvcache=kvcache,
            params=params,
            components=components or set(),
            page_size=self.page_size,
        )
        raw_specs = (
            None
            if pool_group is not None
            else build_kv_pool_specs(
                kvcache, page_tokens=self.page_size, sharding_mode=sharding_mode
            )
        )
        base_rank_replicated = (
            bool(
                pool_group.rank_replicated
                if hasattr(pool_group, "rank_replicated")
                else all(getattr(e, "tp_replicated", False) for e in pool_group.entries)
            )
            if pool_group is not None
            else all(spec.rank_replicated for spec in (raw_specs or ()))
        )

        pp_rank = int(getattr(params, "pp_rank", 0) or 0)
        parallel_topo = _resolve_parallel_topology(params, server_args)
        shard_topo = _select_shard_topology(
            parallel_topo,
            base_rank_replicated=base_rank_replicated,
            pp_rank=pp_rank,
        )

        self._bindings = _build_pool_bindings(
            pool_group=pool_group,
            raw_specs=raw_specs,
            shard_topo=shard_topo,
            sharding_mode=sharding_mode,
        )
        if not self._bindings:
            raise ValueError("RivusDirectLinker found no non-empty pool bindings")

        self._rate_policy = _extract_rate_policy(cfg)
        self._num_layers = self._bindings[0].spec.num_layers
        self._device = self._bindings[0].spec.device
        self._shard_sync_group = (
            (shard_topo.cpu_group or shard_topo.group) if shard_topo.size > 1 else None
        )
        self._is_sharded = shard_topo.size > 1 and any(
            b.spec.resolve_sharding(shard_topo.size)[0] for b in self._bindings
        )

        if cache is not None:
            self._cache = cache
            self._owns_cache = False
        else:
            dev_idx = 0 if self._device.index is None else int(self._device.index)
            transport_backend = str(cfg.pop("transport_backend", "auto")).strip().lower()
            if transport_backend == "auto":
                transport_backend = (
                    "ascend_urma" if self._device.type == "npu" else "mooncake_transfer"
                )
            if transport_backend not in ("mooncake_transfer", "ascend_urma"):
                raise ValueError(
                    f"unsupported transport_backend {transport_backend!r}; "
                    "expected 'auto', 'mooncake_transfer', or 'ascend_urma'"
                )

            if transport_backend == "mooncake_transfer":
                raw_nic = cfg.pop("nic", cfg.get("device_name", ""))
                nic = _resolve_rank_nic(raw_nic, dev_idx)
                if not nic:
                    raise ValueError(
                        "Rivus linker requires 'nic' (or 'device_name') in "
                        "--hicache-storage-backend-extra-config."
                    )
                cfg["device_name"] = nic
                urma_cfg: dict[str, Any] = {}
            else:
                urma_cfg = _extract_urma_config(cfg, dev_idx)
                cfg.pop("nic", None)
                if "device_name" in cfg:
                    cfg["device_name"] = _resolve_rank_nic(cfg["device_name"], dev_idx)
                # Ascend URMA decouples the data plane from Mooncake Store's internal engine;
                # default Mooncake Store to TCP when no explicit protocol is provided.
                cfg.setdefault("protocol", "tcp")
                nic = urma_cfg["rail_name"] or ""

            model_path = _resolve_model_path(server_args)
            namespace = str(cfg.pop("namespace", f"{model_path}:{shard_topo.namespace_suffix}"))
            ring_cfg = _extract_ring_config(cfg)
            rpc_host = str(cfg.pop("rpc_host", "0.0.0.0"))
            raw_rpc_port = int(cfg.pop("rpc_port", 0))
            rpc_port = raw_rpc_port + dev_idx if raw_rpc_port > 0 else 0
            hardware_profile_path = cfg.pop("hardware_profile_path", None)
            packer_max_pages = int(cfg.pop("packer_max_pages", 64))
            max_queued_offloads = int(cfg.pop("max_queued_offloads", 64))
            store_cfg = MooncakeStoreConfig.from_dict(cfg)
            tp_group = shard_topo.group if shard_topo.size > 1 else None
            specs = [b.spec for b in self._bindings]

            backend = None
            if transport_backend == "ascend_urma":
                advertise_host = (
                    urma_cfg["advertise_host"]
                    or split_host_port(store_cfg.local_hostname)[0]
                    or None
                )
                backend = create_ascend_urma_backend(
                    self._device,
                    rail_name=nic or None,
                    numa_node=urma_cfg["numa_node"],
                    bind_host=urma_cfg["bind_host"],
                    listen_port=urma_cfg["listen_port"],
                    advertise_host=advertise_host,
                    connect_timeout_ms=urma_cfg["connect_timeout_ms"],
                )

            self._cache = RivusCache(
                specs,
                store_cfg,
                nic=nic,
                namespace=namespace,
                backend=backend,
                tp_group=tp_group,
                rate_policy=self._rate_policy,
                ring_config=ring_cfg,
                hardware_profile_path=hardware_profile_path,
                rpc_host=rpc_host,
                rpc_port=rpc_port,
                packer_max_pages=packer_max_pages,
                max_queued_offloads=max_queued_offloads,
            )
            self._owns_cache = True

        self.layer_done_counter = _RivusLayerCounter(self._cache)
        if any(
            b.spec.name == "mamba" or (self.page_size > 1 and b.spec.page_tokens == 1)
            for b in self._bindings
        ):
            req_to_token_pool = getattr(params, "req_to_token_pool", None)
            register_counter = getattr(req_to_token_pool, "register_layer_transfer_counter", None)
            if callable(register_counter):
                register_counter(self.layer_done_counter)
        self._pending_loads: dict[str, LoadRequest] = {}
        self._pending_offloads: deque[tuple[Any, ...] | None] = deque()
        self._next_batch_meta: ForwardBatchMeta | None = None
        self._active_batch_meta: ForwardBatchMeta | None = None
        self._active_timing: _LayerTimingRecord | None = None
        self._pending_timings: deque[_LayerTimingRecord] = deque(maxlen=4)
        self._hook_handles: list[Any] = []
        self._closed = False

    @property
    def cache(self) -> Any:
        return self._cache

    @property
    def transport(self) -> Any:
        """Underlying ``RivusTransport`` (reusable by PD adapters on the same NIC rail)."""
        return self._cache.transport

    @property
    def rate_policy(self) -> ComputeRatePolicy | None:
        """Optional ``ComputeRatePolicy`` enabled via ``rate_policy='compute'``."""
        return self._rate_policy

    def set_next_batch_meta(
        self,
        prefix_tokens: Sequence[int],
        extend_tokens: Sequence[int],
        total_tokens: int = 0,
    ) -> None:
        """Pass upcoming forward batch token counts for the next ``start_layer_wise_loading``."""
        self._next_batch_meta = _build_batch_meta(prefix_tokens, extend_tokens, total_tokens)

    def attach_model_layers(self, model_layers: Sequence[Any] | None) -> None:
        """Attach lightweight per-layer timing hooks for online ``ComputeRatePolicy`` sensing."""
        if self._rate_policy is None or self._hook_handles or not model_layers:
            return
        num_layers = min(len(model_layers), self._num_layers)
        if num_layers <= 0:
            return
        for layer_idx in range(num_layers):

            def _make_pre(idx: int) -> Callable[..., None]:
                def _pre(_mod: Any, _inp: Any) -> None:
                    if idx == 0:
                        handle = self.layer_done_counter.active_handle()
                        if handle is not None:
                            self._cache.on_first_layer_begin(handle, self._active_batch_meta)
                    timing = self._active_timing
                    if timing is not None:
                        timing.record_start(idx)

                return _pre

            def _make_post(idx: int) -> Callable[..., None]:
                def _post(_mod: Any, _inp: Any, _out: Any) -> None:
                    if idx == 0:
                        handle = self.layer_done_counter.active_handle()
                        if handle is not None:
                            self._cache.on_first_layer_end(handle)
                    timing = self._active_timing
                    if timing is not None:
                        timing.record_end(idx)

                return _post

            self._hook_handles.append(
                model_layers[layer_idx].register_forward_pre_hook(_make_pre(layer_idx))
            )
            self._hook_handles.append(
                model_layers[layer_idx].register_forward_hook(_make_post(layer_idx))
            )

    def begin_forward(
        self,
        prefix_tokens: Sequence[int],
        extend_tokens: Sequence[int],
        total_tokens: int = 0,
    ) -> None:
        """Arm per-layer online timing before an extend/prefill forward when policy needs data."""
        self._drain_completed_timings()
        meta = _build_batch_meta(prefix_tokens, extend_tokens, total_tokens)
        if meta is None:
            self._active_batch_meta = None
            self._active_timing = None
            self.layer_done_counter.set_active_timing(None)
            return
        self._active_batch_meta = meta
        policy = self._rate_policy
        if policy is not None and self._hook_handles and policy.needs_sample(meta):
            num_hooked = len(self._hook_handles) // 2
            timing = _LayerTimingRecord(meta, num_hooked, self._device)
        else:
            timing = None
        self._active_timing = timing
        self.layer_done_counter.set_active_timing(timing)

    def end_forward(self) -> None:
        """Queue any armed timing record and non-blockingly feed finished samples to the policy."""
        timing = self._active_timing
        self._active_timing = None
        self._active_batch_meta = None
        self.layer_done_counter.set_active_timing(None)
        if timing is not None and timing.is_complete():
            self._pending_timings.append(timing)
        self._drain_completed_timings()

    def lookup(self, rid: str, transfers: Sequence[Any]) -> list[int]:
        by_pool = {_pool_key(t.name): t for t in transfers}
        kv_src = by_pool.get("kv")
        kv_keys = list(kv_src.keys) if kv_src is not None and kv_src.keys else []
        keys_by_pool: dict[str, list[str]] = {}
        hit_policies: dict[str, Any] = {}
        trailing_windows: dict[str, int] = {}
        for binding in self._bindings:
            src = by_pool.get(binding.source_pool)
            if src is None or not src.keys:
                return []
            src_keys = list(src.keys)
            raw_pol = getattr(src, "hit_policy", None)
            pol_name = _pool_key(raw_pol).lower() if raw_pol is not None else ""
            is_state_pool = binding.spec.name == "mamba" or (
                self.page_size > 1 and binding.spec.page_tokens == 1
            )
            if not pol_name:
                pol_name = "trailing_pages" if is_state_pool else "all_pages"
            hit_policies[binding.spec.name] = pol_name
            if pol_name == "trailing_pages":
                raw_win = getattr(src, "trailing_window", None)
                if raw_win is not None and int(raw_win) > 0:
                    trailing_windows[binding.spec.name] = int(raw_win)
                else:
                    # SGLang SWA PoolTransfer conveys its trailing window via len(keys) rather
                    # than a separate field; Mamba checkpoints always use a 1-slot window.
                    trailing_windows[binding.spec.name] = 1 if is_state_pool else len(src_keys)
                    if (
                        kv_keys
                        and len(src_keys) < len(kv_keys)
                        and src_keys == kv_keys[-len(src_keys) :]
                    ):
                        src_keys = list(kv_keys)
            keys_by_pool[binding.spec.name] = src_keys

        return list(
            self._cache.lookup(
                rid,
                keys_by_pool,
                hit_policies=hit_policies,
                trailing_windows=trailing_windows or None,
            )
        )

    def cancel_lookup(self, rid: str) -> None:
        self._cache.cancel_lookup(rid)

    def load(self, rid: str, transfers: Sequence[Any]) -> bool:
        if rid in self._pending_loads:
            raise RuntimeError(f"Rivus load for rid={rid} is already queued.")
        by_pool = {_pool_key(t.name): t for t in transfers}
        dst_by_pool: dict[str, torch.Tensor] = {}
        keys_by_pool: dict[str, list[str]] = {}
        for binding in self._bindings:
            src = by_pool.get(binding.source_pool)
            if src is None or not src.keys or src.device_indices is None:
                return False
            keys_by_pool[binding.spec.name] = list(src.keys)
            indices = src.device_indices
            if binding.index_mapper is not None:
                indices = binding.index_mapper(indices)
            dst_by_pool[binding.spec.name] = indices.to(
                device=binding.spec.device, dtype=torch.int64
            )
        self._pending_loads[rid] = LoadRequest.from_keys(rid, keys_by_pool, dst_by_pool)
        return True

    def cancel_queued_load(self, rid: str) -> bool:
        removed = self._pending_loads.pop(rid, None) is not None
        if removed:
            self._cache.cancel_lookup(rid)
        return removed

    def start_layer_wise_loading(self) -> int:
        batch_meta = self._next_batch_meta
        self._next_batch_meta = None
        if not self._pending_loads:
            return -1
        requests = list(self._pending_loads.values())
        self._pending_loads.clear()
        handle = None
        failed = False
        try:
            handle = (
                self._cache.start_load(requests, batch_meta=batch_meta)
                if batch_meta is not None
                else self._cache.start_load(requests)
            )
        except BaseException:
            logger.exception("Rivus start_load failed for %d request(s)", len(requests))
            failed = True

        if (
            self._is_sharded
            and self._shard_sync_group is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            # Sharded wait_layer executes NCCL/HCCL AllGather in lockstep; agree on start_load
            # outcome (preferring the CPU Gloo group to avoid syncing the default device stream)
            # so a rank-local failure never orphans sibling ranks in wait_layer.
            backend = torch.distributed.get_backend(self._shard_sync_group)
            flag_dev = self._device if backend in ("nccl", "hccl") else torch.device("cpu")
            ok_flag = torch.tensor([0 if failed else 1], dtype=torch.int32, device=flag_dev)
            torch.distributed.all_reduce(
                ok_flag, op=torch.distributed.ReduceOp.MIN, group=self._shard_sync_group
            )
            if int(ok_flag.item()) == 0:
                if handle is not None:
                    try:
                        self._cache.cancel_load(handle)
                    except BaseException:
                        logger.exception("Rivus cancel_load failed after sibling start_load error")
                failed = True

        return self.layer_done_counter.register(handle, failed=failed)

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        return self.layer_done_counter.finish(counter_index)

    def offload(self, transfers: Sequence[Any]) -> bool:
        by_pool = {_pool_key(t.name): t for t in transfers}
        tasks: list[tuple[str, list[str], torch.Tensor]] = []
        for binding in self._bindings:
            src = by_pool.get(binding.source_pool)
            if src is None or not src.keys or src.device_indices is None:
                continue
            if not binding.offload_owner:
                continue
            indices = src.device_indices
            if binding.index_mapper is not None:
                indices = binding.index_mapper(indices)
            page_ids = self._extract_page_ids(
                indices, binding.spec.device, page_tokens=binding.spec.page_tokens
            )
            tasks.append((binding.spec.name, list(src.keys), page_ids))

        if not tasks:
            has_any = any(
                by_pool.get(b.source_pool) is not None and bool(by_pool[b.source_pool].keys)
                for b in self._bindings
            )
            if not has_any:
                return False
            self._pending_offloads.append(None)
            return True

        ready_event = _record_ready_event(self._bindings[0].spec.device)
        handles = tuple(
            self._cache.offload(pool_name, keys, page_ids, ready_event=ready_event)
            for pool_name, keys, page_ids in tasks
        )
        self._pending_offloads.append(handles)
        return True

    def num_completed_loads(self) -> int:
        # RivusDirectLinker executes loads layer-wise via start_layer_wise_loading /
        # finish_layer_wise_loading rather than a separate background load queue.
        return 0

    def pop_completed_load(self) -> list[str]:
        return []

    def num_completed_offloads(self) -> int:
        count = 0
        for item in self._pending_offloads:
            if item is None or all(h.done for h in item):
                count += 1
            else:
                break
        return count

    def pop_completed_offload(self) -> bool:
        item = self._pending_offloads.popleft()
        if item is None:
            return True
        return all(h.ok for h in item)

    def reset(self) -> None:
        first_error: Exception | None = None

        def _capture(fn: Callable[[], Any]) -> None:
            nonlocal first_error
            try:
                fn()
            except Exception as exc:
                if first_error is None:
                    first_error = exc

        self._next_batch_meta = None
        self._active_batch_meta = None
        self._active_timing = None
        self._pending_timings.clear()
        self.layer_done_counter.set_active_timing(None)

        pending_rids = list(self._pending_loads)
        self._pending_loads.clear()
        for rid in pending_rids:
            _capture(lambda r=rid: self._cache.cancel_lookup(r))

        _capture(self.layer_done_counter.reset)

        pending_offloads = list(self._pending_offloads)
        self._pending_offloads.clear()
        for item in pending_offloads:
            if item is not None:
                for handle in item:
                    _capture(handle.wait)

        if first_error is not None:
            raise first_error

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error: Exception | None = None
        try:
            self.reset()
        except Exception as exc:
            first_error = exc
        hook_handles = list(self._hook_handles)
        self._hook_handles.clear()
        for hook in hook_handles:
            try:
                hook.remove()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if self._owns_cache:
            try:
                self._cache.close()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _drain_completed_timings(self) -> None:
        policy = self._rate_policy
        if policy is None:
            self._pending_timings.clear()
            return
        while self._pending_timings and self._pending_timings[0].is_ready():
            record = self._pending_timings.popleft()
            layer_ms = record.pure_layer_ms()
            if layer_ms is None:
                continue
            try:
                policy.observe(
                    ComputeTimingSample(
                        prefix_tokens=record.meta.prefix_tokens,
                        extend_tokens=record.meta.extend_tokens,
                        layer_ms=layer_ms,
                        total_tokens=record.meta.total_tokens or None,
                    )
                )
            except Exception as exc:
                logger.warning("Rivus ComputeRatePolicy.observe failed: %s", exc)

    def _extract_page_ids(
        self,
        indices: torch.Tensor,
        device: torch.device,
        *,
        page_tokens: int | None = None,
    ) -> torch.Tensor:
        pt = self.page_size if page_tokens is None else int(page_tokens)
        slots = indices.detach().to(device="cpu", dtype=torch.int64).flatten()
        if pt == 1:
            return slots.to(device=device)
        if slots.numel() % pt != 0:
            raise ValueError(
                f"Expected token indices multiple of page_size={pt}, got {slots.numel()}."
            )
        pages = slots.reshape(-1, pt)
        starts = pages[:, 0]
        offsets = self._page_offsets if pt == self.page_size else torch.arange(pt)
        if torch.any(starts.remainder(pt)) or not torch.equal(pages, starts[:, None] + offsets):
            raise ValueError("Rivus offload requires page-aligned contiguous token slots.")
        return starts.div(pt, rounding_mode="floor").to(device=device)


def build_kv_pool_specs(
    kvcache: Any,
    *,
    page_tokens: int,
    sharding_mode: str = "auto",
) -> list[KVPoolSpec]:
    """Convert a standard SGLang KV pool (MHA, MLA, or DSA) into ``KVPoolSpec``s."""
    if hasattr(kvcache, "k_buffer") and hasattr(kvcache, "v_buffer"):
        k_tensors = list(kvcache.k_buffer)
        v_tensors = list(kvcache.v_buffer)
        num_layers = len(k_tensors)
        mapping = {layer: layer for layer in range(num_layers)}
        return [
            KVPoolSpec(
                name="kv",
                buffers=[
                    KVBuffer(k_tensors, mapping, rows_per_page=page_tokens),
                    KVBuffer(v_tensors, mapping, rows_per_page=page_tokens),
                ],
                page_tokens=page_tokens,
                num_layers=num_layers,
                rank_replicated=False,
                sharding_mode=sharding_mode,  # type: ignore[arg-type]
            )
        ]

    if hasattr(kvcache, "kv_buffer"):
        raw_kv_tensors = list(kvcache.kv_buffer)
        num_layers = len(raw_kv_tensors)
        active_kv = [layer for layer, tensor in enumerate(raw_kv_tensors) if tensor.shape[0] > 0]
        if not active_kv:
            raise ValueError("RivusDirectLinker found no non-empty kv_buffer layers")
        kv_tensors = [raw_kv_tensors[layer] for layer in active_kv]
        mapping = {layer: phys for phys, layer in enumerate(active_kv)}
        buffers = [KVBuffer(kv_tensors, mapping, rows_per_page=page_tokens)]
        index_buf = getattr(kvcache, "index_k_with_scale_buffer", None)
        if index_buf:
            raw_idx_tensors = list(index_buf)
            skip_flags = getattr(kvcache, "skip_topk_layers", None)
            if len(raw_idx_tensors) == num_layers:
                active = [
                    layer
                    for layer, tensor in enumerate(raw_idx_tensors)
                    if tensor.shape[0] > 0 and (skip_flags is None or not skip_flags[layer])
                ]
                idx_tensors = [raw_idx_tensors[layer] for layer in active]
            else:
                active = (
                    [layer for layer in range(num_layers) if not skip_flags[layer]]
                    if skip_flags is not None
                    else list(range(len(raw_idx_tensors)))
                )
                paired = [
                    (layer, tensor)
                    for layer, tensor in zip(active, raw_idx_tensors)
                    if tensor.shape[0] > 0
                ]
                active = [layer for layer, _ in paired]
                idx_tensors = [tensor for _, tensor in paired]
            if active:
                idx_mapping = {layer: phys for phys, layer in enumerate(active)}
                rows_per_page = (
                    1
                    if hasattr(kvcache, "index_key_cache")
                    or idx_tensors[0].shape[0] * page_tokens == kv_tensors[0].shape[0]
                    else page_tokens
                )
                buffers.append(KVBuffer(idx_tensors, idx_mapping, rows_per_page=rows_per_page))
        return [
            KVPoolSpec(
                name="kv",
                buffers=buffers,
                page_tokens=page_tokens,
                num_layers=num_layers,
                rank_replicated=True,
                sharding_mode=sharding_mode,  # type: ignore[arg-type]
            )
        ]

    raise ValueError(f"RivusDirectLinker does not support KV pool {type(kvcache).__name__!r}")


@dataclass(frozen=True)
class _ParallelTopology:
    attn_tp_group: Any
    attn_tp_rank: int
    attn_tp_size: int
    attn_cp_group: Any
    attn_cp_rank: int
    attn_cp_size: int
    tp_group: Any
    tp_rank: int
    tp_size: int
    attn_dp_size: int
    dsa_layer_split: bool
    cp_tp_group_sharing: bool
    attn_tp_cpu_group: Any = None
    attn_cp_cpu_group: Any = None
    tp_cpu_group: Any = None


@dataclass(frozen=True)
class _ShardTopology:
    group: Any
    rank: int
    size: int
    rank_replicated: bool
    namespace_suffix: str
    offload_owner_eligible: bool = True
    cpu_group: Any = None
    promoted_by_cp: bool = False


@dataclass(frozen=True)
class _PoolBinding:
    spec: KVPoolSpec
    source_pool: str
    offload_owner: bool
    index_mapper: Callable[[torch.Tensor], torch.Tensor] | None = None


class _LayerTimingRecord:
    """Per-batch layer timing events that subtract Prefix wait_layer stall bubbles."""

    def __init__(self, meta: ForwardBatchMeta, num_layers: int, device: torch.device) -> None:
        self.meta = meta
        self._num_layers = num_layers
        self._device = device
        self._use_device_events = is_accelerator(device)
        self._dev_mod = device_module(device) if self._use_device_events else None
        self._start: list[Any] = [None] * num_layers
        self._end: list[Any] = [None] * num_layers
        self._wait_begin: list[Any] = [None] * num_layers
        self._wait_end: list[Any] = [None] * num_layers

    def _stamp(self) -> Any:
        if self._use_device_events:
            assert self._dev_mod is not None
            ev = self._dev_mod.Event(enable_timing=True)
            ev.record(self._dev_mod.current_stream(self._device))
            return ev
        return time.perf_counter() * 1e3

    def _elapsed_ms(self, begin: Any, end: Any) -> float:
        if self._use_device_events:
            return float(begin.elapsed_time(end))
        return float(end - begin)

    def record_start(self, layer: int) -> None:
        if 0 <= layer < self._num_layers:
            self._start[layer] = self._stamp()

    def record_wait_begin(self, layer: int) -> None:
        # Record only the first wait per layer; multi-buffer pools (e.g. DSA indexer + KV)
        # call wait_until twice for the same layer, and the second wait is already satisfied.
        if 0 <= layer < self._num_layers and self._wait_begin[layer] is None:
            self._wait_begin[layer] = self._stamp()

    def record_wait_end(self, layer: int) -> None:
        if (
            0 <= layer < self._num_layers
            and self._wait_begin[layer] is not None
            and self._wait_end[layer] is None
        ):
            self._wait_end[layer] = self._stamp()

    def record_end(self, layer: int) -> None:
        if 0 <= layer < self._num_layers:
            self._end[layer] = self._stamp()

    def is_complete(self) -> bool:
        return all(s is not None and e is not None for s, e in zip(self._start, self._end))

    def is_ready(self) -> bool:
        last = self._end[-1] if self._end else None
        if last is None:
            return False
        return bool(last.query()) if self._use_device_events else True

    def pure_layer_ms(self) -> tuple[float, ...] | None:
        if not self.is_complete():
            return None
        durations: list[float] = []
        for idx in range(self._num_layers):
            wb, we = self._wait_begin[idx], self._wait_end[idx]
            if wb is not None and we is not None:
                ms = self._elapsed_ms(self._start[idx], wb) + self._elapsed_ms(we, self._end[idx])
            else:
                ms = self._elapsed_ms(self._start[idx], self._end[idx])
            if not math.isfinite(ms) or ms <= 0.0:
                return None
            durations.append(ms)
        return tuple(durations)


class _RivusLayerCounter:
    """Layer transfer counter bridging SGLang KV pools' wait hook to ``RivusCache``."""

    def __init__(self, cache: Any) -> None:
        self._cache = cache
        self._next_index = 0
        self.consumer_index = -1
        self._handles: dict[int, Any] = {}
        self._failed: set[int] = set()
        self._active_timing: _LayerTimingRecord | None = None

    def register(self, handle: Any | None, *, failed: bool = False) -> int:
        idx = self._next_index
        self._next_index += 1
        if handle is not None:
            self._handles[idx] = handle
        if failed:
            self._failed.add(idx)
        return idx

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def set_active_timing(self, timing: _LayerTimingRecord | None) -> None:
        self._active_timing = timing

    def active_handle(self) -> Any | None:
        idx = self.consumer_index
        if idx < 0 or idx in self._failed:
            return None
        return self._handles.get(idx)

    def wait_until(self, threshold: int) -> None:
        idx = self.consumer_index
        if idx < 0 or idx in self._failed:
            return
        handle = self._handles.get(idx)
        if handle is None:
            return
        timing = self._active_timing
        if timing is not None:
            timing.record_wait_begin(threshold)
        # Never raise into forward; record failure so finish_loads aborts across TP ranks.
        try:
            self._cache.wait_layer(handle, threshold)
        except BaseException:
            self._failed.add(idx)
            logger.exception("Rivus layer-wise wait failed at layer %d", threshold)
        finally:
            if timing is not None:
                timing.record_wait_end(threshold)

    def finish(self, index: int) -> bool:
        handle = self._handles.pop(index, None)
        failed = index in self._failed
        self._failed.discard(index)
        if handle is None:
            return not failed
        try:
            self._cache.finish_load(handle)
        except BaseException:
            logger.exception("Rivus finish_load failed for batch %d", index)
            return False
        return not failed

    def reset(self) -> None:
        handles = list(self._handles.values())
        self._handles.clear()
        self._failed.clear()
        self.consumer_index = -1
        for handle in handles:
            try:
                self._cache.cancel_load(handle)
            except BaseException:
                logger.exception("Rivus cancel_load failed during reset")
            try:
                self._cache.finish_load(handle)
            except BaseException:
                logger.exception("Rivus finish_load failed during reset")


def _pool_key(name: Any) -> str:
    return str(name.value) if hasattr(name, "value") else str(name)


def _record_ready_event(device: torch.device) -> DeviceEvent | None:
    if not is_accelerator(device):
        return None
    mod = device_module(device)
    event = mod.Event()
    event.record(mod.current_stream(device))
    return event


def _extract_rate_policy(cfg: dict[str, Any]) -> ComputeRatePolicy | None:
    mode = str(cfg.pop("rate_policy", "unlimited")).strip().lower()
    if mode in ("", "unlimited", "none"):
        return None
    if mode != "compute":
        raise ValueError(f"unsupported Rivus rate_policy {mode!r}; expected 'unlimited'/'compute'")
    float_keys = ("wait_budget_ms", "rate_margin", "converge_rel_err", "outlier_rel_err", "decay")
    int_keys = ("max_samples", "converge_samples", "drift_probe_interval")
    kwargs: dict[str, Any] = {}
    for k in float_keys:
        if k in cfg:
            kwargs[k] = float(cfg.pop(k))
    for k in int_keys:
        if k in cfg:
            kwargs[k] = int(cfg.pop(k))
    return ComputeRatePolicy(**kwargs)


def _extract_ring_config(cfg: dict[str, Any]) -> RingConfig | None:
    from rivus.mooncake_store import parse_byte_size

    kwargs: dict[str, Any] = {}
    for k in ("ring_bytes", "ring_slots", "max_pages"):
        if k in cfg:
            raw = cfg.pop(k)
            kwargs[k] = parse_byte_size(raw) if k == "ring_bytes" else int(raw)
    if "transfer_timeout_s" in cfg:
        kwargs["transfer_timeout_s"] = float(cfg.pop("transfer_timeout_s"))
    return RingConfig(**kwargs) if kwargs else None


def _extract_urma_config(cfg: dict[str, Any], dev_idx: int) -> dict[str, Any]:
    raw_port = cfg.pop("urma_listen_port", None)
    listen_port: int | None = None
    if raw_port is not None:
        port_val = int(raw_port)
        listen_port = port_val + dev_idx if port_val > 0 else 0
    raw_numa = cfg.pop("urma_numa_node", None)
    raw_timeout = cfg.pop("urma_connect_timeout_ms", None)
    raw_rail = cfg.pop("urma_rail_name", None)
    return {
        "rail_name": _resolve_rank_nic(raw_rail, dev_idx) if raw_rail is not None else "",
        "bind_host": cfg.pop("urma_bind_host", None),
        "listen_port": listen_port,
        "advertise_host": cfg.pop("urma_advertise_host", None),
        "numa_node": int(raw_numa) if raw_numa is not None else None,
        "connect_timeout_ms": int(raw_timeout) if raw_timeout is not None else None,
    }


def _group_rank_and_size(group: Any, fallback_rank: int, fallback_size: int) -> tuple[int, int]:
    if (
        group is not None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        return (
            int(torch.distributed.get_rank(group=group)),
            int(torch.distributed.get_world_size(group=group)),
        )
    return fallback_rank, fallback_size


def _build_batch_meta(
    prefix_tokens: Sequence[int],
    extend_tokens: Sequence[int],
    total_tokens: int = 0,
) -> ForwardBatchMeta | None:
    if not extend_tokens or len(prefix_tokens) != len(extend_tokens):
        return None
    return ForwardBatchMeta(
        prefix_tokens=tuple(int(p) for p in prefix_tokens),
        extend_tokens=tuple(int(e) for e in extend_tokens),
        total_tokens=(
            int(total_tokens) if total_tokens > 0 else sum(int(e) for e in extend_tokens)
        ),
    )


def _coordinator_group(coord: Any, attr: str) -> Any:
    if coord is None:
        return None
    return getattr(coord, attr, None)


def _resolve_parallel_topology(params: Any, server_args: Any) -> _ParallelTopology:
    """Resolve SGLang attention TP/CP/DP topology and NCCL/Gloo process groups."""
    try:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        attn_tp_coord = getattr(p, "attn_tp_group", None)
        attn_cp_coord = getattr(p, "attn_cp_group", None)
        tp_coord = getattr(p, "tp_group", None)
        return _ParallelTopology(
            attn_tp_group=_coordinator_group(attn_tp_coord, "device_group"),
            attn_tp_rank=int(getattr(p, "attn_tp_rank", 0) or 0),
            attn_tp_size=int(getattr(p, "attn_tp_size", 1) or 1),
            attn_cp_group=_coordinator_group(attn_cp_coord, "device_group"),
            attn_cp_rank=int(getattr(p, "attn_cp_rank", 0) or 0),
            attn_cp_size=int(getattr(p, "attn_cp_size", 1) or 1),
            tp_group=_coordinator_group(tp_coord, "device_group"),
            tp_rank=int(getattr(p, "tp_rank", 0) or 0),
            tp_size=int(getattr(p, "tp_size", 1) or 1),
            attn_dp_size=int(getattr(p, "attn_dp_size", 1) or 1),
            dsa_layer_split=bool(getattr(p, "enable_dsa_cache_layer_split", False)),
            cp_tp_group_sharing=bool(getattr(p, "enable_cp_tp_group_sharing", False)),
            attn_tp_cpu_group=_coordinator_group(attn_tp_coord, "cpu_group"),
            attn_cp_cpu_group=_coordinator_group(attn_cp_coord, "cpu_group"),
            tp_cpu_group=_coordinator_group(tp_coord, "cpu_group"),
        )
    except Exception:
        pass

    attn_tp_group = getattr(params, "attn_tp_cache_group", None) or getattr(
        params, "tp_cache_group", None
    )
    attn_cp_group = getattr(params, "attn_cp_cache_group", None)
    tp_group = getattr(params, "tp_cache_group", None) or attn_tp_group
    attn_cp_rank, attn_cp_size = _group_rank_and_size(
        attn_cp_group,
        int(getattr(params, "attn_cp_rank", 0) or 0),
        int(getattr(params, "attn_cp_size", 1) or 1),
    )
    fallback_tp = int(getattr(server_args, "tp_size", 1) or 1)
    attn_dp_size = int(getattr(server_args, "attn_dp_size", 1) or 1)
    fallback_attn_tp = max(1, fallback_tp // max(1, attn_dp_size * attn_cp_size))
    attn_tp_rank, attn_tp_size = _group_rank_and_size(attn_tp_group, 0, fallback_attn_tp)
    tp_rank, tp_size = _group_rank_and_size(tp_group, 0, fallback_tp)
    return _ParallelTopology(
        attn_tp_group=attn_tp_group,
        attn_tp_rank=attn_tp_rank,
        attn_tp_size=attn_tp_size,
        attn_cp_group=attn_cp_group,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=attn_cp_size,
        tp_group=tp_group,
        tp_rank=tp_rank,
        tp_size=tp_size,
        attn_dp_size=attn_dp_size,
        dsa_layer_split=bool(getattr(server_args, "enable_dsa_cache_layer_split", False)),
        cp_tp_group_sharing=bool(getattr(server_args, "enable_cp_tp_group_sharing", False)),
    )


def _select_shard_topology(
    topo: _ParallelTopology,
    *,
    base_rank_replicated: bool,
    pp_rank: int,
) -> _ShardTopology:
    """Choose the KV replica/shard group so plain Prefill CP reuses TP-style sharding."""
    if topo.attn_cp_size > 1 and (topo.dsa_layer_split or topo.cp_tp_group_sharing):
        return _ShardTopology(
            group=topo.attn_tp_group,
            rank=topo.attn_tp_rank,
            size=topo.attn_tp_size,
            rank_replicated=base_rank_replicated,
            namespace_suffix=f"cp{topo.attn_cp_rank}:pp{pp_rank}",
            cpu_group=topo.attn_tp_cpu_group,
        )

    if topo.attn_cp_size > 1:
        if not base_rank_replicated:
            # GQA under plain Prefill CP replicates each attn-TP head partition across CP ranks.
            suffix = (
                f"tp{topo.attn_tp_rank}of{topo.attn_tp_size}:pp{pp_rank}"
                if topo.attn_tp_size > 1
                else f"pp{pp_rank}"
            )
            return _ShardTopology(
                group=topo.attn_cp_group,
                rank=topo.attn_cp_rank,
                size=topo.attn_cp_size,
                rank_replicated=True,
                namespace_suffix=suffix,
                cpu_group=topo.attn_cp_cpu_group,
                promoted_by_cp=True,
            )
        if topo.attn_tp_size == 1:
            return _ShardTopology(
                group=topo.attn_cp_group,
                rank=topo.attn_cp_rank,
                size=topo.attn_cp_size,
                rank_replicated=True,
                namespace_suffix=f"pp{pp_rank}",
                cpu_group=topo.attn_cp_cpu_group,
            )
        if topo.attn_dp_size == 1 and topo.tp_size == topo.attn_cp_size * topo.attn_tp_size:
            return _ShardTopology(
                group=topo.tp_group,
                rank=topo.tp_rank,
                size=topo.tp_size,
                rank_replicated=True,
                namespace_suffix=f"pp{pp_rank}",
                cpu_group=topo.tp_cpu_group,
            )
        # Three-axis DP > 1, CP > 1, attn_tp > 1: shard across CP and offload only from attn_tp 0.
        return _ShardTopology(
            group=topo.attn_cp_group,
            rank=topo.attn_cp_rank,
            size=topo.attn_cp_size,
            rank_replicated=True,
            namespace_suffix=f"pp{pp_rank}",
            offload_owner_eligible=(topo.attn_tp_rank == 0),
            cpu_group=topo.attn_cp_cpu_group,
        )

    return _ShardTopology(
        group=topo.attn_tp_group,
        rank=topo.attn_tp_rank,
        size=topo.attn_tp_size,
        rank_replicated=base_rank_replicated,
        namespace_suffix=f"pp{pp_rank}",
        cpu_group=topo.attn_tp_cpu_group,
    )


def _resolve_model_path(server_args: Any) -> str:
    try:
        from sglang.srt.runtime_context import get_model

        return str(get_model().model_path)
    except Exception:
        return str(getattr(server_args, "model_path", ""))


def _load_sglang_extra_config() -> dict[str, Any]:
    try:
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )
        from sglang.srt.runtime_context import get_memory

        extra, *_ = HybridCacheController.parse_storage_backend_extra_config(
            get_memory().hicache_storage_backend_extra_config
        )
        return dict(extra or {})
    except Exception:
        return {}


def _try_resolve_hybrid_pool_group(
    *,
    kvcache: Any,
    params: Any,
    components: set[Any],
    page_size: int,
) -> Any | None:
    if not components:
        return None
    try:
        from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
            resolve_hybrid_device_pool_group,
        )

        return resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=page_size,
            params=params,
            components=components,
        )
    except (ImportError, ValueError, AttributeError):
        return None


def _build_pool_bindings(
    *,
    pool_group: Any | None,
    raw_specs: list[KVPoolSpec] | None,
    shard_topo: _ShardTopology,
    sharding_mode: str,
) -> list[_PoolBinding]:
    if pool_group is not None:
        return _bindings_from_pool_group(
            pool_group, shard_topo=shard_topo, sharding_mode=sharding_mode
        )

    bindings: list[_PoolBinding] = []
    for base_spec in raw_specs or ():
        spec = (
            base_spec
            if base_spec.rank_replicated == shard_topo.rank_replicated
            else KVPoolSpec(
                name=base_spec.name,
                buffers=base_spec.buffers,
                page_tokens=base_spec.page_tokens,
                num_layers=base_spec.num_layers,
                rank_replicated=shard_topo.rank_replicated,
                sharding_mode=base_spec.sharding_mode,
            )
        )
        is_sharded, _ = spec.resolve_sharding(shard_topo.size)
        offload_owner = shard_topo.offload_owner_eligible and (
            is_sharded or (not spec.rank_replicated) or shard_topo.rank == 0
        )
        bindings.append(
            _PoolBinding(spec=spec, source_pool=spec.name, offload_owner=offload_owner)
        )
    return bindings


def _bindings_from_pool_group(
    pool_group: Any,
    *,
    shard_topo: _ShardTopology,
    sharding_mode: str,
) -> list[_PoolBinding]:
    bindings: list[_PoolBinding] = []
    for entry in pool_group.entries:
        buffers = _buffers_from_device_entry(entry)
        if not buffers:
            continue
        entry_rep = getattr(entry, "tp_replicated", None)
        rank_replicated = (
            shard_topo.rank_replicated
            if (entry_rep is None or shard_topo.promoted_by_cp)
            else bool(entry_rep)
        )
        spec = KVPoolSpec(
            name=_pool_key(entry.name),
            buffers=buffers,
            page_tokens=entry.page_size,
            num_layers=pool_group.num_layers,
            rank_replicated=rank_replicated,
            sharding_mode=sharding_mode,  # type: ignore[arg-type]
        )
        is_sharded, _ = spec.resolve_sharding(shard_topo.size)
        offload_owner = shard_topo.offload_owner_eligible and (
            is_sharded or (not spec.rank_replicated) or shard_topo.rank == 0
        )
        bindings.append(
            _PoolBinding(
                spec=spec,
                source_pool=_pool_key(entry.indices_from_pool),
                offload_owner=offload_owner,
                index_mapper=entry._index_mapper,
            )
        )
    return bindings


def _buffers_from_device_entry(entry: Any) -> list[KVBuffer]:
    rows_per_page = entry._row_span
    buffers: list[KVBuffer] = []
    for component in entry.components:
        raw_tensors = list(component)
        active_tensors: list[torch.Tensor] = []
        old_to_new: dict[int, int] = {}
        for old_idx, tensor in enumerate(raw_tensors):
            if tensor.shape[0] > 0:
                old_to_new[old_idx] = len(active_tensors)
                active_tensors.append(tensor)
        if not active_tensors:
            continue
        max_slots = max(
            (len(v) if isinstance(v, Sequence) else 1 for v in entry.layer_mapping.values()),
            default=1,
        )
        for slot in range(max_slots):
            mapping: dict[int, int] = {}
            for layer, mapped in entry.layer_mapping.items():
                if isinstance(mapped, Sequence):
                    if slot < len(mapped) and int(mapped[slot]) in old_to_new:
                        mapping[layer] = old_to_new[int(mapped[slot])]
                elif slot == 0 and int(mapped) in old_to_new:
                    mapping[layer] = old_to_new[int(mapped)]
            if mapping:
                buffers.append(KVBuffer(active_tensors, mapping, rows_per_page))
    return buffers


def _resolve_rank_nic(raw: Any, device_index: int) -> str:
    """Resolve a single NIC name for ``device_index`` from a string, JSON map, dict, or list."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ""
        if text.startswith("{") or text.startswith("["):
            return _resolve_rank_nic(json.loads(text), device_index)
        if "," in text:
            parts = [part.strip() for part in text.split(",") if part.strip()]
            return parts[device_index % len(parts)] if parts else ""
        return text
    if isinstance(raw, dict):
        if str(device_index) in raw:
            return str(raw[str(device_index)]).strip()
        if device_index in raw:
            return str(raw[device_index]).strip()
        raise ValueError(f"no NIC/rail entry for device index {device_index} in {raw!r}")
    if isinstance(raw, Sequence):
        if not raw:
            return ""
        return str(raw[device_index % len(raw)]).strip()
    return str(raw).strip()
