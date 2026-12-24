"""Engine-agnostic KV buffer/pool specifications and byte-alignment helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeVar

if TYPE_CHECKING:
    import torch

_T = TypeVar("_T")

ROW_ALIGNMENT_BYTES: int = 8
SHARD_ALIGNMENT_BYTES: int = 16

ShardingMode = Literal["auto", "sharded", "direct"]
_VALID_SHARDING_MODES: frozenset[str] = frozenset({"auto", "sharded", "direct"})

RegisterFn = Callable[[int, int], None]
UnregisterFn = Callable[[int], None]


@dataclass(frozen=True)
class KVBuffer:
    """Layered GPU tensor group (e.g. K, V, or MLA) with 8B-aligned rows and strides."""

    layer_tensors: list[torch.Tensor]
    layer_mapping: dict[int, int]
    rows_per_page: int

    def __post_init__(self) -> None:
        if not self.layer_tensors:
            raise ValueError("KVBuffer.layer_tensors must not be empty")
        if self.rows_per_page <= 0:
            raise ValueError(f"rows_per_page must be positive, got {self.rows_per_page}")

        first = self.layer_tensors[0]
        if first.ndim < 2:
            raise ValueError(
                f"layer_tensors must have at least 2 dimensions [num_rows, ...], got {first.ndim}"
            )
        ref_shape = tuple(first.shape[1:])
        ref_dtype = first.dtype
        ref_device = first.device
        ref_row_stride = first.stride(0) * first.element_size()
        row_bytes = math.prod(ref_shape) * first.element_size()

        if row_bytes == 0 or row_bytes % ROW_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"row byte size must be a positive multiple of {ROW_ALIGNMENT_BYTES}, "
                f"got {row_bytes}"
            )
        if ref_row_stride < row_bytes:
            raise ValueError(
                f"dim-0 byte stride ({ref_row_stride}) must be >= row_bytes ({row_bytes})"
            )
        if ref_row_stride % ROW_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"dim-0 byte stride ({ref_row_stride}) must be a multiple of {ROW_ALIGNMENT_BYTES}"
            )

        for idx, tensor in enumerate(self.layer_tensors):
            if tensor.ndim != first.ndim or tuple(tensor.shape[1:]) != ref_shape:
                raise ValueError(
                    f"layer_tensors[{idx}] trailing shape {tuple(tensor.shape[1:])} "
                    f"does not match layer_tensors[0] trailing shape {ref_shape}"
                )
            if tensor.dtype != ref_dtype:
                raise ValueError(
                    f"layer_tensors[{idx}] dtype {tensor.dtype} does not match {ref_dtype}"
                )
            if tensor.device != ref_device:
                raise ValueError(
                    f"layer_tensors[{idx}] device {tensor.device} does not match {ref_device}"
                )
            if tensor.stride(0) * tensor.element_size() != ref_row_stride:
                raise ValueError(
                    f"layer_tensors[{idx}] dim-0 byte stride "
                    f"{tensor.stride(0) * tensor.element_size()} does not match {ref_row_stride}"
                )
            if tensor.data_ptr() % ROW_ALIGNMENT_BYTES != 0:
                raise ValueError(
                    f"layer_tensors[{idx}] data pointer (0x{tensor.data_ptr():x}) "
                    f"must be {ROW_ALIGNMENT_BYTES}-byte aligned"
                )
            if tensor.size(0) > 0 and not tensor[0].is_contiguous():
                raise ValueError(f"layer_tensors[{idx}] rows must be contiguous in memory")

        num_phys = len(self.layer_tensors)
        for logical_layer, phys_idx in self.layer_mapping.items():
            if not (0 <= phys_idx < num_phys):
                raise ValueError(
                    f"layer_mapping[{logical_layer}]={phys_idx} out of range [0, {num_phys})"
                )

    @property
    def device(self) -> torch.device:
        return self.layer_tensors[0].device

    @property
    def row_bytes(self) -> int:
        t = self.layer_tensors[0]
        return math.prod(t.shape[1:]) * t.element_size()

    @property
    def row_stride_bytes(self) -> int:
        t = self.layer_tensors[0]
        return t.stride(0) * t.element_size()

    @property
    def full_page_bytes(self) -> int:
        return self.rows_per_page * self.row_bytes

    @property
    def num_physical_layers(self) -> int:
        return len(self.layer_tensors)

    @property
    def is_packed_contiguous(self) -> bool:
        """True when rows are tightly packed (``row_stride_bytes == row_bytes``)."""
        return self.row_stride_bytes == self.row_bytes


@dataclass(frozen=True)
class KVPoolSpec:
    """Engine-agnostic description of one named device KV pool (e.g. ``kv``).

    Attributes:
        name: Logical pool identifier used to match sources and destination token indices.
        buffers: One or more ``KVBuffer`` tensor groups belonging to this pool.
        page_tokens: Number of tokens per KV page.
        num_layers: Total number of logical model layers.
        rank_replicated: Data-layout property — ``True`` when every rank in ``tp_group`` stores
            identical KV bytes (shared KV), ``False`` when each rank stores distinct KV bytes.
        sharding_mode: Transfer policy — ``"sharded"`` splits each page across ranks (1/N per
            rail) and reconstructs via collective ``AllGather``; ``"direct"`` loads full target
            pages per rank with no KV ``AllGather``; ``"auto"`` chooses ``"sharded"`` when
            ``rank_replicated=True`` and ``tp_size > 1``, otherwise ``"direct"``.
    """

    name: str
    buffers: list[KVBuffer]
    page_tokens: int
    num_layers: int
    rank_replicated: bool = False
    sharding_mode: ShardingMode = "auto"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("KVPoolSpec.name must not be empty")
        if not self.buffers:
            raise ValueError(f"KVPoolSpec({self.name!r}).buffers must not be empty")
        if self.page_tokens <= 0:
            raise ValueError(f"page_tokens must be positive, got {self.page_tokens}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.sharding_mode not in _VALID_SHARDING_MODES:
            raise ValueError(
                f"invalid sharding_mode {self.sharding_mode!r}; "
                f"expected one of {sorted(_VALID_SHARDING_MODES)}"
            )

        ref_device = self.buffers[0].device
        for idx, buf in enumerate(self.buffers):
            if buf.device != ref_device:
                raise ValueError(
                    f"pool {self.name!r} buffer {idx} device {buf.device} "
                    f"does not match buffer 0 device {ref_device}"
                )
            if self.page_tokens % buf.rows_per_page != 0:
                raise ValueError(
                    f"pool {self.name!r} buffer {idx} rows_per_page ({buf.rows_per_page}) "
                    f"must divide page_tokens ({self.page_tokens})"
                )
            for logical_layer in buf.layer_mapping:
                if not (0 <= logical_layer < self.num_layers):
                    raise ValueError(
                        f"pool {self.name!r} buffer {idx} logical layer {logical_layer} "
                        f"out of range [0, {self.num_layers})"
                    )

    @property
    def device(self) -> torch.device:
        return self.buffers[0].device

    def resolve_sharding(self, tp_size: int) -> tuple[bool, int]:
        """Return ``(is_sharded, num_shards)`` for a given collective group size."""
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        if self.sharding_mode == "auto":
            sharded = self.rank_replicated and tp_size > 1
        elif self.sharding_mode == "sharded":
            sharded = tp_size > 1
        else:
            sharded = False
        return sharded, (tp_size if sharded else 1)

    def shard_page_bytes(self, buffer_index: int, tp_size: int) -> int:
        """Per-rank byte width of one page for ``buffers[buffer_index]``."""
        _, num_shards = self.resolve_sharding(tp_size)
        return compute_shard_bytes(self.buffers[buffer_index].full_page_bytes, num_shards)

    def active_buffers(self, layer: int) -> list[int]:
        """Buffer indices that carry KV data on ``layer``."""
        return [idx for idx, buf in enumerate(self.buffers) if layer in buf.layer_mapping]


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to the next multiple of ``alignment``."""
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    if value < 0:
        raise ValueError(f"value must be non-negative, got {value}")
    return ((value + alignment - 1) // alignment) * alignment


def compute_shard_bytes(full_page_bytes: int, num_shards: int) -> int:
    """16-byte-aligned per-shard page width matching kv_ops.cu."""
    if full_page_bytes <= 0:
        raise ValueError(f"full_page_bytes must be positive, got {full_page_bytes}")
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if num_shards == 1:
        return full_page_bytes
    unit = num_shards * SHARD_ALIGNMENT_BYTES
    return ((full_page_bytes + unit - 1) // unit) * SHARD_ALIGNMENT_BYTES


def validate_packed_buffer(pool_name: str, buf_idx: int, buf: KVBuffer, owner: str) -> None:
    """Validate that ``buf`` is tightly packed and 16B-aligned for contiguous GPU packing."""
    if not buf.is_packed_contiguous:
        raise ValueError(
            f"pool {pool_name!r} buffer {buf_idx} must be tightly packed "
            f"(row_stride_bytes == row_bytes) for {owner}"
        )
    if buf.full_page_bytes % SHARD_ALIGNMENT_BYTES != 0:
        raise ValueError(
            f"pool {pool_name!r} buffer {buf_idx} full_page_bytes ({buf.full_page_bytes}) "
            f"must be a multiple of {SHARD_ALIGNMENT_BYTES}"
        )
    for layer_idx, tensor in enumerate(buf.layer_tensors):
        if tensor.data_ptr() % SHARD_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"pool {pool_name!r} buffer {buf_idx} layer_tensors[{layer_idx}] data pointer "
                f"(0x{tensor.data_ptr():x}) must be {SHARD_ALIGNMENT_BYTES}-byte aligned "
                f"for {owner}"
            )


def normalize_pool_map(
    pool_names: Sequence[str],
    value: _T | dict[str, _T],
    *,
    context: str,
) -> dict[str, _T]:
    """Normalize a single-pool bare value or multi-pool dict and validate exact pool keys."""
    if isinstance(value, dict):
        provided = set(value)
        expected = set(pool_names)
        unknown = provided - expected
        if unknown:
            raise KeyError(f"unknown pool(s) in {context}: {sorted(unknown)}")
        missing = expected - provided
        if missing:
            raise KeyError(f"missing pool(s) in {context}: {sorted(missing)}")
        return value
    if len(pool_names) != 1:
        raise ValueError(f"multi-pool {context} requires dict[pool_name, value]")
    return {pool_names[0]: value}
