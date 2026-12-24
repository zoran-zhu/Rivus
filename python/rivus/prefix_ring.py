"""GPU/NPU receive ring buffer ownership and scatter page-table planning for prefix loads."""

from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class RingLayout:
    """Per-source ring offsets and layer byte counts computed before opening sessions."""

    source_offsets: list[list[int]]
    source_layer_bytes: list[list[int]]
    layer_bytes: list[int]
    slot_bytes: int
    _source_meta: tuple[_SourceMeta, ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class ScatterPlan:
    """Compiled per-layer GPU scatter pointer tables and optional canonical-sharded repack plan."""

    slot_tables: list[tuple[torch.Tensor, ...]]
    ring_slot_bytes: int
    layer_bytes: list[int]
    canonical_layer_bytes: list[int]
    canonical_slot_bytes: int
    canonical_indices_gpu: torch.Tensor | None = None
    canonical_index_tables_gpu: torch.Tensor | None = None
    canonical_meta: list[torch.Tensor] = ()  # type: ignore[assignment]
    canonical_gather_tables: list[tuple[torch.Tensor, ...]] = ()  # type: ignore[assignment]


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
        max_pages: int,
    ) -> None:
        self._device = device
        self._dev_mod = dev_mod
        self._ring_slots = ring_slots
        self._max_pages = max_pages
        self._num_layers = pools[0].num_layers

        self._init_regions(pools, tp_group)

        self.slot_capacity_bytes = (
            (ring_bytes // ring_slots) // SHARD_ALIGNMENT_BYTES
        ) * SHARD_ALIGNMENT_BYTES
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
            table_entries = ring_slots * max_pages * self.num_regions
            self._page_tables_cpu = torch.zeros(
                (distinct_patterns, table_entries), dtype=torch.int64, pin_memory=True
            )
        self._page_tables_gpu = torch.zeros(
            (distinct_patterns, table_entries), dtype=torch.int64, device=self._device
        )

    @property
    def ring_base_addr(self) -> int:
        return self.ring.data_ptr()

    def synchronize(self) -> None:
        """Drain pending page-table H2D copies on the planner's prepare stream."""
        self._prepare_stream.synchronize()

    def compute_canonical_layout(
        self, num_pages_by_pool: dict[str, int]
    ) -> tuple[list[int], int, list[dict[int, int]]]:
        """Compute rank-invariant sharded byte counts per layer for collective AllGather."""
        canonical_layer_bytes: list[int] = [0] * self._num_layers
        region_offsets_by_layer: list[dict[int, int]] = []
        for layer in range(self._num_layers):
            if self.layer_num_shards[layer] <= 1:
                region_offsets_by_layer.append({})
                continue
            offset = 0
            reg_offsets: dict[int, int] = {}
            for r_idx in self._active_regions_by_layer[layer]:
                region = self.regions[r_idx]
                reg_offsets[r_idx] = offset
                offset += num_pages_by_pool[region.pool_name] * region.shard_page_bytes
            canonical_layer_bytes[layer] = offset
            region_offsets_by_layer.append(reg_offsets)
        canonical_slot_bytes = max(SHARD_ALIGNMENT_BYTES, max(canonical_layer_bytes, default=0))
        return canonical_layer_bytes, canonical_slot_bytes, region_offsets_by_layer

    @staticmethod
    def _extract_source_meta(sources: list[Any]) -> tuple[_SourceMeta, ...]:
        """Read pybind11 SourcePages vectors into plain Python tuples once per load.

        Accessing ``layout.layer_layouts`` or ``layout.components[i].addrs`` through pybind11
        copies the entire C++ ``std::vector`` into a fresh Python list on every access, so
        snapshotting once avoids repeating those full-vector copies on every layer.
        """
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

    def compute_source_layout(self, sources: list[Any]) -> RingLayout:
        """Compute per-source layer offsets and validate total ring slot capacity."""
        source_meta = self._extract_source_meta(sources)
        num_sources = len(sources)
        source_layer_bytes: list[list[int]] = [
            [0] * self._num_layers for _ in range(num_sources)
        ]
        source_offsets: list[list[int]] = [[0] * self._num_layers for _ in range(num_sources)]
        total_layer_bytes: list[int] = [0] * self._num_layers

        for layer in range(self._num_layers):
            offset = 0
            for src_idx, meta in enumerate(source_meta):
                counts = meta.comp_counts
                n_bytes = sum(counts[comp] * s_bytes for comp, s_bytes in meta.layer_slices[layer])
                source_offsets[src_idx][layer] = offset
                source_layer_bytes[src_idx][layer] = n_bytes
                offset = align_up(offset + n_bytes, SHARD_ALIGNMENT_BYTES)
            total_layer_bytes[layer] = offset

        slot_bytes = max(SHARD_ALIGNMENT_BYTES, max(total_layer_bytes, default=0))
        if slot_bytes > self.slot_capacity_bytes:
            raise ValueError(
                f"per-layer receive buffer requirement ({slot_bytes} B) exceeds "
                f"RingConfig slot capacity ({self.slot_capacity_bytes} B); "
                "increase RingConfig.ring_bytes or reduce ring_slots / prefix length"
            )
        return RingLayout(
            source_offsets=source_offsets,
            source_layer_bytes=source_layer_bytes,
            layer_bytes=total_layer_bytes,
            slot_bytes=slot_bytes,
            _source_meta=source_meta,
        )

    def prepare_plan(
        self,
        *,
        sources: list[Any],
        dst_page_positions: list[dict[int, list[int]] | None],
        num_pages_by_pool: dict[str, int],
        max_num_pages: int,
        ring_layout: RingLayout,
        canonical_layer_bytes: list[int],
        canonical_slot_bytes: int,
        load_stream: DeviceStream,
    ) -> ScatterPlan:
        """Compile deduplicated per-layer GPU pointer tables on ``_prepare_stream``."""
        source_meta = ring_layout._source_meta or self._extract_source_meta(sources)
        if max_num_pages == 0:
            for src_idx, meta in enumerate(source_meta):
                for comp_idx, count in enumerate(meta.comp_counts):
                    if count > 0:
                        raise ValueError(
                            f"source[{src_idx}] component {comp_idx} has {count} pages "
                            "but destination token indices are empty"
                        )
            return ScatterPlan(
                slot_tables=[],
                ring_slot_bytes=ring_layout.slot_bytes,
                layer_bytes=ring_layout.layer_bytes,
                canonical_layer_bytes=canonical_layer_bytes,
                canonical_slot_bytes=canonical_slot_bytes,
                canonical_meta=[],
                canonical_gather_tables=[],
            )

        positions_by_source = self._resolve_source_positions(source_meta, dst_page_positions)
        is_canonical_sharded = self.num_shards > 1 and self._is_canonical_ring_layout(
            positions_by_source
        )
        patterns: dict[Any, tuple[torch.Tensor, ...]] = {}
        slot_tables: list[tuple[torch.Tensor, ...]] = []
        canon_indices: torch.Tensor | None = None
        canon_index_tables: torch.Tensor | None = None
        canon_meta: list[torch.Tensor] = []
        canon_gather_tables: list[tuple[torch.Tensor, ...]] = []

        with self._dev_mod.stream(self._prepare_stream):
            if self.num_shards > 1 and not is_canonical_sharded:
                (
                    canon_indices,
                    canon_index_tables,
                    canon_meta,
                    canon_gather_tables,
                ) = self._prepare_canonical_sharded(num_pages_by_pool, max_num_pages)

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

            for layer in range(self._num_layers):
                use_gather_ring = self.layer_num_shards[layer] > 1 and is_canonical_sharded
                pattern_key = (
                    use_gather_ring,
                    self._active_regions_by_layer[layer],
                    tuple(
                        (
                            ring_layout.source_offsets[src_idx][layer],
                            tuple(meta.layer_slices[layer]),
                        )
                        for src_idx, meta in enumerate(source_meta)
                    ),
                )
                views = patterns.get(pattern_key)
                if views is None:
                    tbl = self._build_pattern_table(
                        source_meta=source_meta,
                        source_offsets=ring_layout.source_offsets,
                        num_pages_by_pool=num_pages_by_pool,
                        max_num_pages=max_num_pages,
                        layer=layer,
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
            slot_tables=slot_tables,
            ring_slot_bytes=ring_layout.slot_bytes,
            layer_bytes=ring_layout.layer_bytes,
            canonical_layer_bytes=canonical_layer_bytes,
            canonical_slot_bytes=canonical_slot_bytes,
            canonical_indices_gpu=canon_indices,
            canonical_index_tables_gpu=canon_index_tables,
            canonical_meta=canon_meta,
            canonical_gather_tables=canon_gather_tables,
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
        max_num_pages: int,
        layer: int,
        pat_idx: int,
        positions_by_source: list[dict[int, np.ndarray]],
        ring_base: int,
        slot_offsets: np.ndarray,
    ) -> torch.Tensor:
        if pat_idx >= self._page_tables_cpu.size(0):
            self._grow_page_table_patterns(pat_idx + 1)

        shape = (self._ring_slots, max_num_pages, self.num_regions)
        entries = self._ring_slots * max_num_pages * self.num_regions
        cpu_table = self._page_tables_cpu[pat_idx, :entries].view(shape)
        gpu_table = self._page_tables_gpu[pat_idx, :entries].view(shape)
        pointers = cpu_table.numpy()
        pointers.fill(0)

        active_regions = self._active_regions_by_layer[layer]
        covered: dict[int, np.ndarray] = {
            r_idx: np.zeros(num_pages_by_pool[self.regions[r_idx].pool_name], dtype=bool)
            for r_idx in active_regions
        }

        for src_idx, meta in enumerate(source_meta):
            slices = meta.layer_slices[layer]
            if len(slices) != len(active_regions):
                raise ValueError(
                    f"source[{src_idx}] layer {layer} has {len(slices)} slices, "
                    f"expected {len(active_regions)} active regions"
                )
            src_base = ring_base + source_offsets[src_idx][layer]
            slice_offset = 0
            for region_idx, (comp_idx, slice_bytes) in zip(active_regions, slices):
                region = self.regions[region_idx]
                if slice_bytes != region.shard_page_bytes:
                    raise ValueError(
                        f"source[{src_idx}] layer {layer} region {region_idx} "
                        f"slice_bytes ({slice_bytes}) != expected "
                        f"shard_page_bytes ({region.shard_page_bytes})"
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
                    f"layer {layer} region {region_idx} is missing {missing} "
                    f"destination page(s) in source coverage"
                )

        gpu_table.copy_(cpu_table, non_blocking=True)
        return gpu_table

    def _prepare_canonical_sharded(
        self, num_pages_by_pool: dict[str, int], max_num_pages: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
        list[tuple[torch.Tensor, ...]],
    ]:
        """Build rank-invariant canonical sharded layout so multi-source AllGather aligns."""
        assert self.gather_ring is not None
        _, canonical_slot_bytes, region_offsets_by_layer = self.compute_canonical_layout(
            num_pages_by_pool
        )

        if self.canonical_slot_buf is None:
            self.canonical_slot_buf = torch.empty(
                self.slot_capacity_bytes, dtype=torch.uint8, device=self._device
            )
        canon_base = self.canonical_slot_buf.data_ptr()
        gather_base = self.gather_ring.data_ptr()
        gather_slot_stride = canonical_slot_bytes * self.num_shards
        slot_offsets = np.arange(self._ring_slots, dtype=np.int64)[:, None] * gather_slot_stride

        indices_gpu = torch.arange(max_num_pages, dtype=torch.int64, device=self._device)
        indices_ptr = indices_gpu.data_ptr()
        index_rows = [[indices_ptr, num_pages_by_pool[r.pool_name]] for r in self.regions]
        index_tables_gpu = torch.tensor(index_rows, dtype=torch.int64, device=self._device)

        canonical_meta: list[torch.Tensor] = []
        gather_tables_by_pattern: dict[tuple[int, ...], tuple[torch.Tensor, ...]] = {}
        canonical_gather_tables: list[tuple[torch.Tensor, ...]] = []

        for layer in range(self._num_layers):
            active = self._active_regions_by_layer[layer]
            reg_offsets = region_offsets_by_layer[layer]
            meta_rows = []
            for r in self.regions:
                off = reg_offsets.get(r.region_index)
                if off is None:
                    meta_rows.append([0, 0, 0, 0, 1])
                else:
                    meta_rows.append(
                        [canon_base + off, r.shard_page_bytes, r.shard_page_bytes, 1, 1]
                    )
            canonical_meta.append(torch.tensor(meta_rows, dtype=torch.int64, device=self._device))

            if self.layer_num_shards[layer] <= 1:
                canonical_gather_tables.append(())
                continue
            views = gather_tables_by_pattern.get(active)
            if views is None:
                tbl_np = np.zeros(
                    (self._ring_slots, max_num_pages, self.num_regions),
                    dtype=np.int64,
                )
                for r_idx in active:
                    r = self.regions[r_idx]
                    count = num_pages_by_pool[r.pool_name]
                    if count == 0:
                        continue
                    page_offsets = np.arange(count, dtype=np.int64)[None, :] * r.shard_page_bytes
                    tbl_np[:, :count, r_idx] = (
                        gather_base + reg_offsets[r_idx] + page_offsets + slot_offsets
                    )
                tbl_gpu = torch.from_numpy(tbl_np).to(device=self._device)
                views = tuple(tbl_gpu.unbind(0))
                gather_tables_by_pattern[active] = views
            canonical_gather_tables.append(views)

        return indices_gpu, index_tables_gpu, canonical_meta, canonical_gather_tables

    def _grow_page_table_patterns(self, needed_patterns: int) -> None:
        # Drain pending H2D copies from the old pinned CPU staging before replacing it.
        self._prepare_stream.synchronize()
        old_rows = self._page_tables_cpu.size(0)
        new_rows = min(self._num_layers, max(needed_patterns, old_rows * 2))
        entries = self._page_tables_cpu.size(1)
        with self._dev_mod.device(self._device):
            self._page_tables_cpu = torch.zeros(
                (new_rows, entries), dtype=torch.int64, pin_memory=True
            )
        self._page_tables_gpu = torch.zeros(
            (new_rows, entries), dtype=torch.int64, device=self._device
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
