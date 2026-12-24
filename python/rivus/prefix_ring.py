"""GPU/NPU receive ring buffer ownership and scatter page-table planning for prefix loads."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from rivus.device import DeviceStream
from rivus.kv_spec import (
    SHARD_ALIGNMENT_BYTES,
    KVBuffer,
    KVPoolSpec,
    align_up,
    compute_shard_bytes,
)

# Upper bound on per-slot scatter pointer-table entries so tiny test pages never over-allocate.
# Real LLM pages (>= 16 KiB) saturate a 64 MiB slot well before 4096 pages.
_MAX_PAGES_PER_SLOT = 4096


@dataclass(frozen=True)
class CanonicalLayout:
    """Rank-invariant sharded byte layout per virtual layer for collective AllGather."""

    vlayer_bytes: tuple[int, ...]
    slot_bytes: int
    region_offsets_by_vlayer: tuple[dict[int, int], ...]


@dataclass(frozen=True)
class VirtualLayerSchedule:
    """Mapping between logical model layers and pipelined ring virtual layers (sub-layers)."""

    is_split: bool
    num_logical_layers: int
    num_virtual_layers: int
    vlayer_logical: tuple[int, ...]
    logical_vlayer_ranges: tuple[tuple[int, int], ...]
    vlayer_active_regions: tuple[tuple[int, ...], ...]
    vlayer_page_slices: tuple[dict[str, tuple[int, int]], ...]
    vlayer_num_shards: tuple[int, ...]
    max_pages_in_vlayer: int
    canonical: CanonicalLayout | None = None


@dataclass(frozen=True)
class RingLayout:
    """Per-source ring offsets and byte counts across virtual layers (plus logical-layer sums)."""

    source_offsets: list[list[int]]
    source_vlayer_bytes: list[list[int]]
    source_logical_layer_bytes: list[list[int]]
    vlayer_bytes: list[int]
    slot_bytes: int


@dataclass(frozen=True)
class ScatterPlan:
    """Compiled per-vlayer GPU scatter pointer tables and optional canonical-sharded repack plan."""

    slot_tables: tuple[tuple[torch.Tensor, ...], ...]
    ring_slot_bytes: int
    vlayer_bytes: tuple[int, ...]
    canonical_vlayer_bytes: tuple[int, ...]
    canonical_slot_bytes: int
    canonical_indices_gpu: torch.Tensor | None = None
    canonical_index_tables_gpu: tuple[torch.Tensor, ...] = ()
    canonical_meta: tuple[torch.Tensor, ...] = ()
    canonical_gather_tables: tuple[tuple[torch.Tensor, ...], ...] = ()


class PrefixRingPlanner:
    """Owns the prefix receive ring buffers, region metadata, and scatter page-table compiler."""

    def __init__(
        self,
        pools: list[KVPoolSpec],
        *,
        device: torch.device,
        dev_mod: Any,
        tp_group: Any,
        ring_bytes: int,
        ring_slots: int,
        max_sources: int = 16,
    ) -> None:
        self._device = device
        self._dev_mod = dev_mod
        self._ring_slots = ring_slots
        self._max_sources = max_sources
        self._num_layers = pools[0].num_layers
        self._pool_page_tokens = {p.name: p.page_tokens for p in pools}

        self._init_regions(pools, tp_group)

        self.slot_capacity_bytes = (
            (ring_bytes // ring_slots) // SHARD_ALIGNMENT_BYTES
        ) * SHARD_ALIGNMENT_BYTES
        min_page_bytes = min(r.shard_page_bytes for r in self.regions)
        self.max_pages_per_slot = max(
            1, min(_MAX_PAGES_PER_SLOT, self.slot_capacity_bytes // min_page_bytes)
        )
        # Reserve per-source alignment headroom so split chunks fit on every rank regardless of
        # how many sources each rank pulls from (keeps sharded AllGather schedules rank-invariant).
        align_headroom = min(max_sources * SHARD_ALIGNMENT_BYTES, self.slot_capacity_bytes // 2)
        self._split_slot_budget_bytes = max(
            SHARD_ALIGNMENT_BYTES,
            ((self.slot_capacity_bytes - align_headroom) // SHARD_ALIGNMENT_BYTES)
            * SHARD_ALIGNMENT_BYTES,
        )

        self.ring = torch.empty(
            self.slot_capacity_bytes * ring_slots,
            dtype=torch.uint8,
            device=self._device,
        )
        self.gather_ring: torch.Tensor | None = (
            torch.empty(
                self.slot_capacity_bytes * ring_slots * self.num_shards,
                dtype=torch.uint8,
                device=self._device,
            )
            if self.num_shards > 1
            else None
        )
        self.canonical_slot_buf: torch.Tensor | None = None
        self._prepare_stream: DeviceStream = self._dev_mod.Stream(device=self._device)
        self._prepare_ready_event = self._dev_mod.Event()

        with self._dev_mod.device(self._device):
            distinct_patterns = max(1, len(set(self._active_regions_by_layer)))
            table_entries = ring_slots * self.max_pages_per_slot * self.num_regions
            self._page_tables_cpu = torch.zeros(
                (distinct_patterns, table_entries), dtype=torch.int64, pin_memory=True
            )
            self._dst_index_tables_cpu = torch.zeros(
                (self.num_regions, 2), dtype=torch.int64, pin_memory=True
            )
            self._split_dst_tables_cpu = torch.zeros(
                (16, self.num_regions, 2), dtype=torch.int64, pin_memory=True
            )
        self._page_tables_gpu = torch.zeros(
            (distinct_patterns, table_entries), dtype=torch.int64, device=self._device
        )
        self._dst_index_tables_gpu = torch.zeros(
            (self.num_regions, 2), dtype=torch.int64, device=self._device
        )
        self._split_dst_tables_gpu = torch.zeros(
            (16, self.num_regions, 2), dtype=torch.int64, device=self._device
        )

    @property
    def ring_base_addr(self) -> int:
        return self.ring.data_ptr()

    def synchronize(self) -> None:
        """Drain pending page-table H2D copies on the planner's prepare stream."""
        self._prepare_stream.synchronize()

    def plan_virtual_layers(
        self,
        sources: list[Any],
        dst_page_positions: list[dict[int, list[int]] | None],
        num_pages_by_pool: dict[str, int],
    ) -> tuple[
        VirtualLayerSchedule,
        list[Any],
        list[dict[int, list[int]] | None],
        tuple[_SourceMeta, ...],
    ]:
        """Validate sources and build a rank-invariant virtual-layer schedule.

        When every logical layer fits within one ring slot and ``max_pages_per_slot``, returns
        the zero-overhead unsplit fast path (original ``sources`` untouched).
        """
        orig_snaps, orig_metas = self._snapshot_source_pages(sources)
        positions_by_source = self._resolve_source_positions(orig_metas, dst_page_positions)
        self._validate_logical_sources(orig_metas, positions_by_source, num_pages_by_pool)

        # Sharded loads and multi-source loads use the rank-invariant alignment-reserved budget;
        # single-source direct loads can use the full slot capacity without padding.
        budget = (
            self._split_slot_budget_bytes
            if (self.num_shards > 1 or len(sources) > 1)
            else self.slot_capacity_bytes
        )

        layer_needs_split = [
            self._logical_layer_needs_split(layer, num_pages_by_pool, budget)
            for layer in range(self._num_layers)
        ]

        if not any(layer_needs_split):
            max_active_pages = max(
                (num_pages_by_pool[p] for p in self._active_pool_names), default=0
            )
            schedule = VirtualLayerSchedule(
                is_split=False,
                num_logical_layers=self._num_layers,
                num_virtual_layers=self._num_layers,
                vlayer_logical=tuple(range(self._num_layers)),
                logical_vlayer_ranges=tuple((i, i + 1) for i in range(self._num_layers)),
                vlayer_active_regions=tuple(self._active_regions_by_layer),
                vlayer_page_slices=tuple(
                    {p: (0, n) for p, n in num_pages_by_pool.items()}
                    for _ in range(self._num_layers)
                ),
                vlayer_num_shards=tuple(self.layer_num_shards),
                max_pages_in_vlayer=max_active_pages,
            )
            if self.num_shards > 1:
                schedule = replace(schedule, canonical=self.compute_canonical_layout(schedule))
            return schedule, sources, dst_page_positions, orig_metas

        schedule = self._build_split_schedule(layer_needs_split, num_pages_by_pool, budget)
        if self.num_shards > 1:
            schedule = replace(schedule, canonical=self.compute_canonical_layout(schedule))

        rewritten_sources: list[Any] = []
        rewritten_positions: list[dict[int, list[int]] | None] = []
        rewritten_metas: list[_SourceMeta] = []
        for orig_src, snap, pos_map in zip(sources, orig_snaps, positions_by_source):
            new_sp, new_pos, new_meta = self._rewrite_single_source(
                orig_src, snap, pos_map, schedule
            )
            rewritten_sources.append(new_sp)
            rewritten_positions.append(new_pos)
            rewritten_metas.append(new_meta)

        return schedule, rewritten_sources, rewritten_positions, tuple(rewritten_metas)

    def compute_canonical_layout(self, schedule: VirtualLayerSchedule) -> CanonicalLayout:
        """Compute rank-invariant sharded byte counts per virtual layer for collective AllGather."""
        vlayer_bytes: list[int] = [0] * schedule.num_virtual_layers
        region_offsets_by_vlayer: list[dict[int, int]] = []
        for vlayer in range(schedule.num_virtual_layers):
            if schedule.vlayer_num_shards[vlayer] <= 1:
                region_offsets_by_vlayer.append({})
                continue
            offset = 0
            reg_offsets: dict[int, int] = {}
            slices = schedule.vlayer_page_slices[vlayer]
            for r_idx in schedule.vlayer_active_regions[vlayer]:
                region = self.regions[r_idx]
                lo, hi = slices[region.pool_name]
                reg_offsets[r_idx] = offset
                offset += (hi - lo) * region.shard_page_bytes
            vlayer_bytes[vlayer] = offset
            region_offsets_by_vlayer.append(reg_offsets)
        slot_bytes = max(SHARD_ALIGNMENT_BYTES, max(vlayer_bytes, default=0))
        return CanonicalLayout(
            vlayer_bytes=tuple(vlayer_bytes),
            slot_bytes=slot_bytes,
            region_offsets_by_vlayer=tuple(region_offsets_by_vlayer),
        )

    def compute_source_layout(
        self,
        sources: list[Any],
        schedule: VirtualLayerSchedule,
        *,
        source_meta: tuple[_SourceMeta, ...] | None = None,
    ) -> RingLayout:
        """Compute per-source virtual-layer ring offsets and validate slot capacity."""
        metas = source_meta if source_meta is not None else self._extract_source_meta(sources)
        num_sources = len(sources)
        num_vlayers = schedule.num_virtual_layers
        source_vlayer_bytes: list[list[int]] = [[0] * num_vlayers for _ in range(num_sources)]
        source_logical_bytes: list[list[int]] = [
            [0] * self._num_layers for _ in range(num_sources)
        ]
        source_offsets: list[list[int]] = [[0] * num_vlayers for _ in range(num_sources)]
        total_vlayer_bytes: list[int] = [0] * num_vlayers

        for vlayer in range(num_vlayers):
            logical = schedule.vlayer_logical[vlayer]
            offset = 0
            for src_idx, meta in enumerate(metas):
                counts = meta.comp_counts
                n_bytes = sum(
                    counts[comp] * s_bytes for comp, s_bytes in meta.layer_slices[vlayer]
                )
                source_offsets[src_idx][vlayer] = offset
                source_vlayer_bytes[src_idx][vlayer] = n_bytes
                source_logical_bytes[src_idx][logical] += n_bytes
                offset = align_up(offset + n_bytes, SHARD_ALIGNMENT_BYTES)
            total_vlayer_bytes[vlayer] = offset

        slot_bytes = max(SHARD_ALIGNMENT_BYTES, max(total_vlayer_bytes, default=0))
        if slot_bytes > self.slot_capacity_bytes:
            raise ValueError(
                f"per-layer receive buffer requirement ({slot_bytes} B) exceeds "
                f"RingConfig slot capacity ({self.slot_capacity_bytes} B); "
                "increase RingConfig.ring_bytes or reduce ring_slots"
            )
        return RingLayout(
            source_offsets=source_offsets,
            source_vlayer_bytes=source_vlayer_bytes,
            source_logical_layer_bytes=source_logical_bytes,
            vlayer_bytes=total_vlayer_bytes,
            slot_bytes=slot_bytes,
        )

    def prepare_dst_index_tables(
        self,
        *,
        schedule: VirtualLayerSchedule,
        dst_token_indices: dict[str, torch.Tensor],
        num_pages_by_pool: dict[str, int],
        load_stream: DeviceStream,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Stage full and per-vlayer ``[num_regions, 2]`` ``(ptr, num_pages)`` tables on device."""
        dst_cpu = self._dst_index_tables_cpu.numpy()
        for r in self.regions:
            dst_cpu[r.region_index, 0] = dst_token_indices[r.pool_name].data_ptr()
            dst_cpu[r.region_index, 1] = num_pages_by_pool[r.pool_name]

        with self._dev_mod.stream(load_stream):
            self._dst_index_tables_gpu.copy_(self._dst_index_tables_cpu, non_blocking=True)
            if not schedule.is_split:
                return (
                    self._dst_index_tables_gpu,
                    [self._dst_index_tables_gpu] * schedule.num_virtual_layers,
                )

            pool_ptrs = {name: t.data_ptr() for name, t in dst_token_indices.items()}
            key_to_idx: dict[tuple[tuple[int, int], ...], int] = {}
            unique_rows: list[list[list[int]]] = []
            vlayer_table_idx: list[int] = []
            for vlayer in range(schedule.num_virtual_layers):
                active_set = set(schedule.vlayer_active_regions[vlayer])
                v_slices = schedule.vlayer_page_slices[vlayer]
                rows: list[list[int]] = []
                key_items: list[tuple[int, int]] = []
                for r in self.regions:
                    if r.region_index in active_set:
                        lo, hi = v_slices[r.pool_name]
                        cnt = hi - lo
                        ptr = (
                            pool_ptrs[r.pool_name] + lo * self._pool_page_tokens[r.pool_name] * 8
                            if cnt > 0
                            else 0
                        )
                        rows.append([ptr, cnt])
                        key_items.append((lo, hi))
                    else:
                        rows.append([0, 0])
                        key_items.append((0, 0))
                key = tuple(key_items)
                idx = key_to_idx.get(key)
                if idx is None:
                    idx = len(unique_rows)
                    key_to_idx[key] = idx
                    unique_rows.append(rows)
                vlayer_table_idx.append(idx)

            needed = len(unique_rows)
            if needed > self._split_dst_tables_cpu.size(0):
                self._grow_split_dst_tables(needed, load_stream)
            split_cpu = self._split_dst_tables_cpu[:needed]
            split_cpu.numpy()[:] = unique_rows
            split_gpu = self._split_dst_tables_gpu[:needed]
            split_gpu.copy_(split_cpu, non_blocking=True)
            views = split_gpu.unbind(0)
            return self._dst_index_tables_gpu, [views[i] for i in vlayer_table_idx]

    def prepare_plan(
        self,
        *,
        sources: list[Any],
        dst_page_positions: list[dict[int, list[int]] | None],
        schedule: VirtualLayerSchedule,
        ring_layout: RingLayout,
        source_meta: tuple[_SourceMeta, ...] | None,
        load_stream: DeviceStream,
    ) -> ScatterPlan:
        """Compile deduplicated per-vlayer GPU pointer tables on ``_prepare_stream``."""
        metas = source_meta if source_meta is not None else self._extract_source_meta(sources)
        canonical = schedule.canonical
        canonical_vlayer_bytes = canonical.vlayer_bytes if canonical is not None else ()
        canonical_slot_bytes = canonical.slot_bytes if canonical is not None else 0

        max_vlayer_pages = schedule.max_pages_in_vlayer
        if max_vlayer_pages == 0:
            for src_idx, meta in enumerate(metas):
                for comp_idx, count in enumerate(meta.comp_counts):
                    if count > 0:
                        raise ValueError(
                            f"source[{src_idx}] component {comp_idx} has {count} pages "
                            "but destination token indices are empty"
                        )
            return ScatterPlan(
                slot_tables=(),
                ring_slot_bytes=ring_layout.slot_bytes,
                vlayer_bytes=tuple(ring_layout.vlayer_bytes),
                canonical_vlayer_bytes=canonical_vlayer_bytes,
                canonical_slot_bytes=canonical_slot_bytes,
            )

        positions_by_source = self._resolve_source_positions(metas, dst_page_positions)
        is_canonical_sharded = self.num_shards > 1 and self._is_canonical_ring_layout(
            positions_by_source
        )
        patterns: dict[Any, tuple[torch.Tensor, ...]] = {}
        slot_tables: list[tuple[torch.Tensor, ...]] = []
        canon_indices: torch.Tensor | None = None
        canon_index_tables: tuple[torch.Tensor, ...] = ()
        canon_meta: tuple[torch.Tensor, ...] = ()
        canon_gather_tables: tuple[tuple[torch.Tensor, ...], ...] = ()

        with self._dev_mod.stream(self._prepare_stream):
            if self.num_shards > 1 and not is_canonical_sharded:
                (
                    canon_indices,
                    canon_index_tables,
                    canon_meta,
                    canon_gather_tables,
                ) = self._prepare_canonical_sharded(schedule, load_stream)

            direct_ring_base = self.ring.data_ptr()
            direct_slot_offsets = (
                np.arange(self._ring_slots, dtype=np.int64)[:, None] * ring_layout.slot_bytes
            )
            gather_ring_base = (
                self.gather_ring.data_ptr()
                if self.gather_ring is not None and is_canonical_sharded
                else 0
            )
            gather_slot_offsets = (
                np.arange(self._ring_slots, dtype=np.int64)[:, None]
                * (canonical_slot_bytes * self.num_shards)
                if gather_ring_base
                else direct_slot_offsets
            )

            for vlayer in range(schedule.num_virtual_layers):
                use_gather_ring = schedule.vlayer_num_shards[vlayer] > 1 and is_canonical_sharded
                v_slices = schedule.vlayer_page_slices[vlayer]
                v_active = schedule.vlayer_active_regions[vlayer]
                v_counts_key = tuple(
                    (
                        r,
                        v_slices[self.regions[r].pool_name][1]
                        - v_slices[self.regions[r].pool_name][0],
                    )
                    for r in v_active
                )
                pattern_key = (
                    use_gather_ring,
                    v_active,
                    v_counts_key,
                    tuple(
                        (
                            ring_layout.source_offsets[src_idx][vlayer],
                            tuple(meta.layer_slices[vlayer]),
                        )
                        for src_idx, meta in enumerate(metas)
                    ),
                )
                views = patterns.get(pattern_key)
                if views is None:
                    v_pages_by_pool = {p: hi - lo for p, (lo, hi) in v_slices.items()}
                    tbl = self._build_pattern_table(
                        source_meta=metas,
                        source_offsets=ring_layout.source_offsets,
                        num_pages_by_pool=v_pages_by_pool,
                        max_vlayer_pages=max_vlayer_pages,
                        vlayer=vlayer,
                        logical_layer=schedule.vlayer_logical[vlayer],
                        active_regions=v_active,
                        pat_idx=len(patterns),
                        positions_by_source=positions_by_source,
                        ring_base=gather_ring_base if use_gather_ring else direct_ring_base,
                        slot_offsets=(
                            gather_slot_offsets if use_gather_ring else direct_slot_offsets
                        ),
                    )
                    tbl.record_stream(load_stream)
                    views = tuple(tbl.unbind(0))
                    patterns[pattern_key] = views
                slot_tables.append(views)

            self._prepare_ready_event.record(self._prepare_stream)

        load_stream.wait_event(self._prepare_ready_event)
        return ScatterPlan(
            slot_tables=tuple(slot_tables),
            ring_slot_bytes=ring_layout.slot_bytes,
            vlayer_bytes=tuple(ring_layout.vlayer_bytes),
            canonical_vlayer_bytes=canonical_vlayer_bytes,
            canonical_slot_bytes=canonical_slot_bytes,
            canonical_indices_gpu=canon_indices,
            canonical_index_tables_gpu=canon_index_tables,
            canonical_meta=canon_meta,
            canonical_gather_tables=canon_gather_tables,
        )

    def _logical_layer_needs_split(
        self, layer: int, num_pages_by_pool: dict[str, int], budget: int
    ) -> bool:
        active = self._active_regions_by_layer[layer]
        if not active:
            return False
        payload_bytes = sum(
            num_pages_by_pool[self.regions[r].pool_name] * self.regions[r].shard_page_bytes
            for r in active
        )
        exceeds_pages = any(
            num_pages_by_pool[self.regions[r].pool_name] > self.max_pages_per_slot for r in active
        )
        return exceeds_pages or payload_bytes > budget

    def _build_split_schedule(
        self,
        layer_needs_split: list[bool],
        num_pages_by_pool: dict[str, int],
        budget: int,
    ) -> VirtualLayerSchedule:
        vlayer_logical: list[int] = []
        logical_ranges: list[tuple[int, int]] = []
        vlayer_active_regions: list[tuple[int, ...]] = []
        vlayer_page_slices: list[dict[str, tuple[int, int]]] = []
        vlayer_num_shards: list[int] = []
        max_pages_in_vlayer = 0

        for layer in range(self._num_layers):
            v_start = len(vlayer_logical)
            active = self._active_regions_by_layer[layer]
            if not layer_needs_split[layer]:
                active_pools = {self.regions[r].pool_name for r in active}
                slices = {
                    p: (0, num_pages_by_pool[p]) if p in active_pools else (0, 0)
                    for p in num_pages_by_pool
                }
                vlayer_logical.append(layer)
                vlayer_active_regions.append(active)
                vlayer_page_slices.append(slices)
                vlayer_num_shards.append(self.layer_num_shards[layer])
                for p in active_pools:
                    max_pages_in_vlayer = max(max_pages_in_vlayer, num_pages_by_pool[p])
            else:
                # Group active regions by pool so multi-pool layers pack slots tightly without
                # cross-pool rounding skew.
                pool_regions: dict[str, list[int]] = {}
                for r_idx in active:
                    pool_regions.setdefault(self.regions[r_idx].pool_name, []).append(r_idx)

                for pool_name, reg_list in pool_regions.items():
                    total_pages = num_pages_by_pool[pool_name]
                    if total_pages == 0:
                        continue
                    per_page_bytes = sum(self.regions[r].shard_page_bytes for r in reg_list)
                    if per_page_bytes > budget:
                        raise ValueError(
                            f"layer {layer} pool {pool_name!r} single page ({per_page_bytes} B) "
                            f"exceeds effective ring slot budget ({budget} B; "
                            f"slot capacity {self.slot_capacity_bytes} B); "
                            "increase RingConfig.ring_bytes or reduce ring_slots"
                        )
                    chunk_pages = min(self.max_pages_per_slot, budget // per_page_bytes)
                    reg_tuple = tuple(reg_list)
                    for lo in range(0, total_pages, chunk_pages):
                        hi = min(lo + chunk_pages, total_pages)
                        slices = {
                            p: (lo, hi) if p == pool_name else (0, 0) for p in num_pages_by_pool
                        }
                        vlayer_logical.append(layer)
                        vlayer_active_regions.append(reg_tuple)
                        vlayer_page_slices.append(slices)
                        vlayer_num_shards.append(self.layer_num_shards[layer])
                        max_pages_in_vlayer = max(max_pages_in_vlayer, hi - lo)

                if len(vlayer_logical) == v_start:
                    vlayer_logical.append(layer)
                    vlayer_active_regions.append(())
                    vlayer_page_slices.append({p: (0, 0) for p in num_pages_by_pool})
                    vlayer_num_shards.append(self.layer_num_shards[layer])

            logical_ranges.append((v_start, len(vlayer_logical)))

        return VirtualLayerSchedule(
            is_split=True,
            num_logical_layers=self._num_layers,
            num_virtual_layers=len(vlayer_logical),
            vlayer_logical=tuple(vlayer_logical),
            logical_vlayer_ranges=tuple(logical_ranges),
            vlayer_active_regions=tuple(vlayer_active_regions),
            vlayer_page_slices=tuple(vlayer_page_slices),
            vlayer_num_shards=tuple(vlayer_num_shards),
            max_pages_in_vlayer=max_pages_in_vlayer,
        )

    @staticmethod
    def _extract_source_meta(sources: list[Any]) -> tuple[_SourceMeta, ...]:
        """Read pybind11 SourcePages vectors into plain Python tuples once per load."""
        metas: list[_SourceMeta] = []
        for source in sources:
            layout = source.layout
            comp_counts = [len(comp.addrs) for comp in layout.components]
            layer_slices = [
                [(slc.component, slc.slice_bytes) for slc in ll.slices]
                for ll in layout.layer_layouts
            ]
            metas.append(_SourceMeta(layer_slices=layer_slices, comp_counts=comp_counts))
        return tuple(metas)

    @staticmethod
    def _snapshot_source_pages(
        sources: list[Any],
    ) -> tuple[list[_SourceSnapshot], tuple[_SourceMeta, ...]]:
        """Read each pybind11 ``SourcePages.layout`` once into Python snapshots and metadata."""
        snaps: list[_SourceSnapshot] = []
        metas: list[_SourceMeta] = []
        for orig_src in sources:
            orig_layout = orig_src.layout
            orig_comps = list(orig_layout.components)
            orig_addrs = [list(comp.addrs) for comp in orig_comps]
            orig_obj_bytes = [int(comp.object_bytes) for comp in orig_comps]
            orig_layer_slices = [list(ll.slices) for ll in orig_layout.layer_layouts]
            snaps.append(
                _SourceSnapshot(
                    addrs=orig_addrs,
                    object_bytes=orig_obj_bytes,
                    layer_slices=orig_layer_slices,
                )
            )
            metas.append(
                _SourceMeta(
                    layer_slices=[
                        [(slc.component, slc.slice_bytes) for slc in ll_slices]
                        for ll_slices in orig_layer_slices
                    ],
                    comp_counts=[len(addrs) for addrs in orig_addrs],
                )
            )
        return snaps, tuple(metas)

    def _validate_logical_sources(
        self,
        source_meta: tuple[_SourceMeta, ...],
        positions_by_source: list[dict[int, np.ndarray]],
        num_pages_by_pool: dict[str, int],
    ) -> None:
        """Validate source slice structure, shard sizes, and page-position bounds once."""
        for src_idx, meta in enumerate(source_meta):
            for layer in range(self._num_layers):
                active = self._active_regions_by_layer[layer]
                slices = meta.layer_slices[layer]
                if len(slices) != len(active):
                    raise ValueError(
                        f"source[{src_idx}] layer {layer} has {len(slices)} slices, "
                        f"expected {len(active)} active regions"
                    )
                for r_idx, (comp_idx, slice_bytes) in zip(active, slices):
                    region = self.regions[r_idx]
                    if slice_bytes != region.shard_page_bytes:
                        raise ValueError(
                            f"source[{src_idx}] layer {layer} region {r_idx} "
                            f"slice_bytes ({slice_bytes}) != expected "
                            f"shard_page_bytes ({region.shard_page_bytes})"
                        )
                    if not (0 <= comp_idx < len(meta.comp_counts)):
                        raise ValueError(
                            f"source[{src_idx}] layer {layer} slice component {comp_idx} "
                            f"out of range [0, {len(meta.comp_counts)})"
                        )
                    count = meta.comp_counts[comp_idx]
                    if count == 0:
                        continue
                    dst_pos = positions_by_source[src_idx].get(comp_idx)
                    if dst_pos is None or dst_pos.size != count:
                        raise ValueError(
                            f"source[{src_idx}] component {comp_idx} "
                            f"dst_page_positions count does not match addr count ({count})"
                        )
                    pool_pages = num_pages_by_pool[region.pool_name]
                    if np.any(dst_pos < 0) or np.any(dst_pos >= pool_pages):
                        raise ValueError(
                            f"source[{src_idx}] component {comp_idx} "
                            f"dst_page_positions out of range [0, {pool_pages})"
                        )

    def _rewrite_single_source(
        self,
        orig_src: Any,
        snap: _SourceSnapshot,
        pos_map: dict[int, np.ndarray],
        schedule: VirtualLayerSchedule,
    ) -> tuple[Any, dict[int, list[int]], _SourceMeta]:
        """Split one ``SourcePages`` into deduplicated page-range sub-components per vlayer."""
        from rivus import _C

        identity_comps = {
            cid
            for cid, arr in pos_map.items()
            if 0 <= cid < len(snap.addrs)
            and arr.size == len(snap.addrs[cid])
            and (arr.size == 0 or np.array_equal(arr, np.arange(arr.size, dtype=np.int64)))
        }

        sub_comp_ids: dict[tuple[int, int, int], int] = {}
        new_components: list[Any] = []
        new_comp_counts: list[int] = []
        new_pos_map: dict[int, list[int]] = {}

        def get_sub_comp(orig_comp_idx: int, lo: int, hi: int) -> int:
            key = (orig_comp_idx, lo, hi)
            cid = sub_comp_ids.get(key)
            if cid is not None:
                return cid
            cid = len(new_components)
            sub_comp_ids[key] = cid
            cp = _C.ComponentPages()
            cp.object_bytes = snap.object_bytes[orig_comp_idx]
            addrs_in = snap.addrs[orig_comp_idx]
            if addrs_in and hi > lo:
                if orig_comp_idx in identity_comps:
                    sliced = addrs_in[lo:hi]
                    cp.addrs = sliced
                    new_pos_map[cid] = list(range(len(sliced)))
                    new_comp_counts.append(len(sliced))
                else:
                    dst_pos = pos_map[orig_comp_idx]
                    selected = np.flatnonzero((dst_pos >= lo) & (dst_pos < hi))
                    cp.addrs = [addrs_in[int(i)] for i in selected]
                    new_pos_map[cid] = (dst_pos[selected] - lo).tolist()
                    new_comp_counts.append(int(selected.size))
            else:
                cp.addrs = []
                new_pos_map[cid] = []
                new_comp_counts.append(0)
            new_components.append(cp)
            return cid

        new_layer_layouts: list[Any] = []
        new_meta_slices: list[list[tuple[int, int]]] = []
        for vlayer in range(schedule.num_virtual_layers):
            logical = schedule.vlayer_logical[vlayer]
            full_active = self._active_regions_by_layer[logical]
            v_active_set = set(schedule.vlayer_active_regions[vlayer])
            v_slices = schedule.vlayer_page_slices[vlayer]

            ll = _C.KVLayerLayout()
            v_cs_list = []
            v_meta_list: list[tuple[int, int]] = []
            for r_idx, orig_slc in zip(full_active, snap.layer_slices[logical]):
                if r_idx not in v_active_set:
                    continue
                lo, hi = v_slices[self.regions[r_idx].pool_name]
                sub_cid = get_sub_comp(orig_slc.component, lo, hi)
                cs = _C.ComponentSlice()
                cs.component = sub_cid
                cs.source_offset_bytes = orig_slc.source_offset_bytes
                cs.slice_bytes = orig_slc.slice_bytes
                cs.row_bytes = orig_slc.row_bytes
                cs.source_stride_bytes = orig_slc.source_stride_bytes
                v_cs_list.append(cs)
                v_meta_list.append((sub_cid, orig_slc.slice_bytes))
            ll.slices = v_cs_list
            new_layer_layouts.append(ll)
            new_meta_slices.append(v_meta_list)

        if not new_components:
            # C++ ValidateSourcePages requires at least one component even for 0-page loads.
            cp = _C.ComponentPages()
            cp.addrs = []
            cp.object_bytes = snap.object_bytes[0] if snap.object_bytes else 0
            new_components.append(cp)
            new_comp_counts.append(0)
            new_pos_map[0] = []

        new_layout = _C.GatherLayout()
        new_layout.components = new_components
        new_layout.layer_layouts = new_layer_layouts

        new_sp = _C.SourcePages()
        new_sp.source_rpc_addr = orig_src.source_rpc_addr
        new_sp.expected_epoch = orig_src.expected_epoch
        new_sp.layout = new_layout

        return (
            new_sp,
            new_pos_map,
            _SourceMeta(layer_slices=new_meta_slices, comp_counts=new_comp_counts),
        )

    def _init_regions(self, pools: list[KVPoolSpec], tp_group: Any) -> None:
        tp_size = 1 if tp_group is None else int(torch.distributed.get_world_size(group=tp_group))
        seen_names: set[str] = set()
        pool_shards_by_name: dict[str, int] = {}
        for pool in pools:
            if pool.name in seen_names:
                raise ValueError(f"duplicate pool name {pool.name!r}")
            if pool.device != self._device:
                raise ValueError(f"pool {pool.name!r} device mismatch: {pool.device}")
            if pool.num_layers != self._num_layers:
                raise ValueError(
                    f"pool {pool.name!r} num_layers ({pool.num_layers}) != {self._num_layers}"
                )
            _, pool_shards = pool.resolve_sharding(tp_size)
            pool_shards_by_name[pool.name] = pool_shards
            seen_names.add(pool.name)

        self.regions: list[_RegionInfo] = []
        for pool in pools:
            pool_shards = pool_shards_by_name[pool.name]
            for b_idx, buf in enumerate(pool.buffers):
                shard_bytes = compute_shard_bytes(buf.full_page_bytes, pool_shards)
                if pool_shards > 1 and buf.full_page_bytes % SHARD_ALIGNMENT_BYTES != 0:
                    raise ValueError(
                        f"sharded pool {pool.name!r} buffer {b_idx} full_page_bytes "
                        f"({buf.full_page_bytes}) must be a multiple of {SHARD_ALIGNMENT_BYTES}"
                    )
                self.regions.append(
                    _RegionInfo(
                        region_index=len(self.regions),
                        pool_name=pool.name,
                        buffer=buf,
                        index_divisor=pool.page_tokens // buf.rows_per_page,
                        shard_page_bytes=shard_bytes,
                        num_shards=pool_shards,
                    )
                )

        self.num_regions = len(self.regions)
        self._active_regions_by_layer: list[tuple[int, ...]] = [
            tuple(r.region_index for r in self.regions if layer in r.buffer.layer_mapping)
            for layer in range(self._num_layers)
        ]
        self._active_pool_names: frozenset[str] = frozenset(
            self.regions[r].pool_name
            for active in self._active_regions_by_layer
            for r in active
        )

        # Allow heterogeneous sharded (e.g. MLA) and direct (e.g. KDA/Mamba) pools in the same
        # model so long as active pools on any single logical layer share the same shard count.
        self.layer_num_shards: list[int] = []
        for layer in range(self._num_layers):
            layer_shards = {self.regions[r].num_shards for r in self._active_regions_by_layer[layer]}
            if len(layer_shards) > 1:
                raise ValueError(
                    f"layer {layer} mixes incompatible sharding counts {sorted(layer_shards)}; "
                    "active pools on the same layer must resolve to the same num_shards"
                )
            self.layer_num_shards.append(next(iter(layer_shards)) if layer_shards else 1)
        self.num_shards = max(self.layer_num_shards, default=1)

        self.region_meta: list[torch.Tensor] = []
        # Layer-invariant [num_regions, 5] geometry (col 0 reserved) for once-per-load contiguity.
        geom_rows = [
            [
                0,
                r.buffer.row_stride_bytes,
                r.buffer.row_bytes,
                r.buffer.rows_per_page,
                r.index_divisor,
            ]
            for r in self.regions
        ]
        self.region_geometry = torch.tensor(geom_rows, dtype=torch.int64, device=self._device)
        for layer in range(self._num_layers):
            rows = []
            for r in self.regions:
                phys = r.buffer.layer_mapping.get(layer)
                if phys is None:
                    rows.append([0, 0, 0, 0, 1])
                else:
                    tensor = r.buffer.layer_tensors[phys]
                    rows.append(
                        [
                            tensor.data_ptr(),
                            r.buffer.row_stride_bytes,
                            r.buffer.row_bytes,
                            r.buffer.rows_per_page,
                            r.index_divisor,
                        ]
                    )
            self.region_meta.append(torch.tensor(rows, dtype=torch.int64, device=self._device))

    @staticmethod
    def _resolve_source_positions(
        source_meta: tuple[_SourceMeta, ...],
        dst_page_positions: list[dict[int, list[int]] | None],
    ) -> list[dict[int, np.ndarray]]:
        positions: list[dict[int, np.ndarray]] = []
        comp_cursors: dict[int, int] = {}
        for meta, explicit in zip(source_meta, dst_page_positions):
            if explicit is not None:
                pos_map = {
                    comp_idx: np.asarray(pos_list, dtype=np.int64)
                    for comp_idx, pos_list in explicit.items()
                }
                positions.append(pos_map)
                for comp_idx, arr in pos_map.items():
                    if arr.size > 0:
                        comp_cursors[comp_idx] = max(
                            comp_cursors.get(comp_idx, 0), int(arr.max()) + 1
                        )
                continue
            pos_map = {}
            for comp_idx, count in enumerate(meta.comp_counts):
                start = comp_cursors.get(comp_idx, 0)
                pos_map[comp_idx] = np.arange(start, start + count, dtype=np.int64)
                comp_cursors[comp_idx] = start + count
            positions.append(pos_map)
        return positions

    @staticmethod
    def _is_canonical_ring_layout(positions_by_source: list[dict[int, np.ndarray]]) -> bool:
        """True when ``self.ring`` already matches canonical ``(region, page)`` byte order."""
        if len(positions_by_source) != 1:
            return False
        pos_map = positions_by_source[0]
        for arr in pos_map.values():
            if arr.size > 0 and not np.array_equal(arr, np.arange(arr.size, dtype=np.int64)):
                return False
        return True

    def _build_pattern_table(
        self,
        *,
        source_meta: tuple[_SourceMeta, ...],
        source_offsets: list[list[int]],
        num_pages_by_pool: dict[str, int],
        max_vlayer_pages: int,
        vlayer: int,
        logical_layer: int,
        active_regions: tuple[int, ...],
        pat_idx: int,
        positions_by_source: list[dict[int, np.ndarray]],
        ring_base: int,
        slot_offsets: np.ndarray,
    ) -> torch.Tensor:
        if pat_idx >= self._page_tables_cpu.size(0):
            self._grow_page_table_patterns(pat_idx + 1)

        shape = (self._ring_slots, max_vlayer_pages, self.num_regions)
        entries = self._ring_slots * max_vlayer_pages * self.num_regions
        cpu_table = self._page_tables_cpu[pat_idx, :entries].view(shape)
        gpu_table = self._page_tables_gpu[pat_idx, :entries].view(shape)
        pointers = cpu_table.numpy()
        pointers.fill(0)

        covered: dict[int, np.ndarray] = {
            r_idx: np.zeros(num_pages_by_pool[self.regions[r_idx].pool_name], dtype=bool)
            for r_idx in active_regions
        }

        for src_idx, meta in enumerate(source_meta):
            slices = meta.layer_slices[vlayer]
            src_base = ring_base + source_offsets[src_idx][vlayer]
            slice_offset = 0
            for region_idx, (comp_idx, slice_bytes) in zip(active_regions, slices):
                count = meta.comp_counts[comp_idx]
                if count == 0:
                    continue
                dst_pos = positions_by_source[src_idx][comp_idx]
                page_offsets = np.arange(count, dtype=np.int64)[None, :] * slice_bytes
                pointers[:, dst_pos, region_idx] = (
                    src_base + slice_offset + page_offsets + slot_offsets
                )
                covered[region_idx][dst_pos] = True
                slice_offset += count * slice_bytes

        for region_idx, mask in covered.items():
            if mask.size > 0 and not np.all(mask):
                missing = int(np.count_nonzero(~mask))
                raise ValueError(
                    f"layer {logical_layer} region {region_idx} is missing {missing} "
                    f"destination page(s) in source coverage"
                )

        gpu_table.copy_(cpu_table, non_blocking=True)
        return gpu_table

    def _prepare_canonical_sharded(
        self, schedule: VirtualLayerSchedule, load_stream: DeviceStream
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...],
        tuple[tuple[torch.Tensor, ...], ...],
    ]:
        """Build rank-invariant canonical sharded layout so multi-source AllGather aligns."""
        assert self.gather_ring is not None
        canonical = schedule.canonical
        if canonical is None:
            canonical = self.compute_canonical_layout(schedule)

        if self.canonical_slot_buf is None:
            self.canonical_slot_buf = torch.empty(
                self.slot_capacity_bytes, dtype=torch.uint8, device=self._device
            )
        canon_base = self.canonical_slot_buf.data_ptr()
        gather_base = self.gather_ring.data_ptr()
        gather_slot_stride = canonical.slot_bytes * self.num_shards
        slot_offsets = np.arange(self._ring_slots, dtype=np.int64)[:, None] * gather_slot_stride

        max_vlayer_pages = schedule.max_pages_in_vlayer
        indices_gpu = torch.arange(max_vlayer_pages, dtype=torch.int64, device=self._device)
        indices_gpu.record_stream(load_stream)
        indices_ptr = indices_gpu.data_ptr()

        index_tables_by_counts: dict[tuple[int, ...], torch.Tensor] = {}
        canonical_index_tables: list[torch.Tensor] = []
        canonical_meta: list[torch.Tensor] = []
        meta_by_key: dict[tuple[tuple[int, int], ...], torch.Tensor] = {}
        gather_tables_by_key: dict[Any, tuple[torch.Tensor, ...]] = {}
        canonical_gather_tables: list[tuple[torch.Tensor, ...]] = []

        for vlayer in range(schedule.num_virtual_layers):
            active = schedule.vlayer_active_regions[vlayer]
            reg_offsets = canonical.region_offsets_by_vlayer[vlayer]
            v_slices = schedule.vlayer_page_slices[vlayer]
            active_set = set(active)
            counts_tuple = tuple(
                (
                    v_slices[r.pool_name][1] - v_slices[r.pool_name][0]
                    if r.region_index in active_set
                    else 0
                )
                for r in self.regions
            )
            idx_tbl = index_tables_by_counts.get(counts_tuple)
            if idx_tbl is None:
                idx_rows = [[indices_ptr, cnt] for cnt in counts_tuple]
                idx_tbl = torch.tensor(idx_rows, dtype=torch.int64, device=self._device)
                idx_tbl.record_stream(load_stream)
                index_tables_by_counts[counts_tuple] = idx_tbl
            canonical_index_tables.append(idx_tbl)

            meta_key = tuple(
                (r.region_index, reg_offsets.get(r.region_index, -1)) for r in self.regions
            )
            meta_t = meta_by_key.get(meta_key)
            if meta_t is None:
                meta_rows = []
                for r in self.regions:
                    off = reg_offsets.get(r.region_index)
                    if off is None:
                        meta_rows.append([0, 0, 0, 0, 1])
                    else:
                        meta_rows.append(
                            [canon_base + off, r.shard_page_bytes, r.shard_page_bytes, 1, 1]
                        )
                meta_t = torch.tensor(meta_rows, dtype=torch.int64, device=self._device)
                meta_t.record_stream(load_stream)
                meta_by_key[meta_key] = meta_t
            canonical_meta.append(meta_t)

            if schedule.vlayer_num_shards[vlayer] <= 1:
                canonical_gather_tables.append(())
                continue
            gather_key = (active, counts_tuple)
            views = gather_tables_by_key.get(gather_key)
            if views is None:
                tbl_np = np.zeros(
                    (self._ring_slots, max_vlayer_pages, self.num_regions),
                    dtype=np.int64,
                )
                for r_idx in active:
                    r = self.regions[r_idx]
                    count = counts_tuple[r_idx]
                    if count == 0:
                        continue
                    page_offsets = np.arange(count, dtype=np.int64)[None, :] * r.shard_page_bytes
                    tbl_np[:, :count, r_idx] = (
                        gather_base + reg_offsets[r_idx] + page_offsets + slot_offsets
                    )
                tbl_gpu = torch.from_numpy(tbl_np).to(device=self._device)
                tbl_gpu.record_stream(load_stream)
                views = tuple(tbl_gpu.unbind(0))
                gather_tables_by_key[gather_key] = views
            canonical_gather_tables.append(views)

        return (
            indices_gpu,
            tuple(canonical_index_tables),
            tuple(canonical_meta),
            tuple(canonical_gather_tables),
        )

    def _grow_page_table_patterns(self, needed_patterns: int) -> None:
        # Drain pending H2D copies from the old pinned CPU staging before replacing it.
        self._prepare_stream.synchronize()
        old_rows = self._page_tables_cpu.size(0)
        new_rows = max(needed_patterns, old_rows * 2)
        entries = self._page_tables_cpu.size(1)
        with self._dev_mod.device(self._device):
            self._page_tables_cpu = torch.zeros(
                (new_rows, entries), dtype=torch.int64, pin_memory=True
            )
        self._page_tables_gpu = torch.zeros(
            (new_rows, entries), dtype=torch.int64, device=self._device
        )

    def _grow_split_dst_tables(self, needed_tables: int, load_stream: DeviceStream) -> None:
        # Drain pending H2D copies from the old pinned staging before reallocating it.
        load_stream.synchronize()
        new_rows = max(needed_tables, self._split_dst_tables_cpu.size(0) * 2)
        with self._dev_mod.device(self._device):
            self._split_dst_tables_cpu = torch.zeros(
                (new_rows, self.num_regions, 2), dtype=torch.int64, pin_memory=True
            )
        self._split_dst_tables_gpu = torch.zeros(
            (new_rows, self.num_regions, 2), dtype=torch.int64, device=self._device
        )


@dataclass(frozen=True)
class _RegionInfo:
    region_index: int
    pool_name: str
    buffer: KVBuffer
    index_divisor: int
    shard_page_bytes: int
    num_shards: int = 1


@dataclass(frozen=True)
class _SourceMeta:
    """Per-load Python copy of C++ SourcePages vectors to avoid repeated pybind11 conversions."""

    layer_slices: list[list[tuple[int, int]]]
    comp_counts: list[int]


@dataclass(frozen=True)
class _SourceSnapshot:
    """Single-read Python snapshot of a pybind11 ``SourcePages`` used during sub-layer rewrite."""

    addrs: list[list[int]]
    object_bytes: list[int]
    layer_slices: list[list[Any]]
