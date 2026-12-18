"""CPU unit tests for Rivus specs, sharding math, and rate policies."""

from __future__ import annotations

import pytest
import torch

from rivus.kv_spec import KVBuffer, KVPoolSpec, align_up, compute_shard_bytes
from rivus.prefix_load import LoadSource, RingConfig
from rivus.rate_policy import UNLIMITED_RATE, ForwardBatchMeta, RatePolicy, UnlimitedRatePolicy


def test_align_up_and_compute_shard_bytes():
    assert align_up(0, 16) == 0
    assert align_up(1, 16) == 16
    assert align_up(16, 16) == 16
    assert align_up(17, 16) == 32
    with pytest.raises(ValueError):
        align_up(16, 0)
    with pytest.raises(ValueError):
        align_up(-1, 16)

    # Single shard returns full_page_bytes unchanged.
    assert compute_shard_bytes(48, 1) == 48
    # Multi-shard rounds up to 16B per shard.
    assert compute_shard_bytes(128, 4) == 32
    assert compute_shard_bytes(144, 4) == 48  # ceil(144 / 64) * 16 = 3 * 16
    assert compute_shard_bytes(144, 8) == 32  # ceil(144 / 128) * 16 = 2 * 16
    with pytest.raises(ValueError):
        compute_shard_bytes(0, 2)
    with pytest.raises(ValueError):
        compute_shard_bytes(64, 0)


def test_kv_buffer_geometry_and_validation():
    layers = [torch.zeros((32, 8), dtype=torch.float16) for _ in range(4)]
    buf = KVBuffer(
        layer_tensors=layers,
        layer_mapping={0: 0, 1: 1, 2: 2, 3: 3},
        rows_per_page=4,
    )
    assert buf.row_bytes == 16
    assert buf.row_stride_bytes == 16
    assert buf.full_page_bytes == 64
    assert buf.num_physical_layers == 4
    assert buf.is_packed_contiguous

    # Strided dim-0 tensor (8B-aligned stride) is valid for scatter_strided_to_paged.
    backing = torch.zeros((32, 16), dtype=torch.float16)
    strided = backing[:, :8]
    strided_buf = KVBuffer(
        layer_tensors=[strided],
        layer_mapping={0: 0},
        rows_per_page=4,
    )
    assert strided_buf.row_bytes == 16
    assert strided_buf.row_stride_bytes == 32
    assert not strided_buf.is_packed_contiguous

    # Row bytes not divisible by 8 should fail.
    bad_align = [torch.zeros((8, 3), dtype=torch.uint8)]
    with pytest.raises(ValueError, match="multiple of 8"):
        KVBuffer(layer_tensors=bad_align, layer_mapping={0: 0}, rows_per_page=1)

    # Row stride not divisible by 8 should fail.
    odd_backing = torch.zeros((8, 12), dtype=torch.uint8)
    with pytest.raises(ValueError, match="byte stride"):
        KVBuffer(layer_tensors=[odd_backing[:, :8]], layer_mapping={0: 0}, rows_per_page=1)

    # Unaligned base data pointer (not multiple of 8) should fail.
    unaligned_backing = torch.zeros((8, 16), dtype=torch.uint8)
    with pytest.raises(ValueError, match="8-byte aligned"):
        KVBuffer(layer_tensors=[unaligned_backing[:, 2:10]], layer_mapping={0: 0}, rows_per_page=1)

    # Out-of-range layer mapping should fail.
    with pytest.raises(ValueError, match="out of range"):
        KVBuffer(layer_tensors=layers, layer_mapping={0: 4}, rows_per_page=4)

    # Mismatched trailing shape across layers should fail.
    with pytest.raises(ValueError, match="trailing shape"):
        KVBuffer(
            layer_tensors=[
                torch.zeros((16, 8), dtype=torch.float16),
                torch.zeros((16, 16), dtype=torch.float16),
            ],
            layer_mapping={0: 0, 1: 1},
            rows_per_page=4,
        )


def test_kv_pool_spec_sharding_modes():
    buf = KVBuffer(
        layer_tensors=[torch.zeros((16, 16), dtype=torch.float16) for _ in range(2)],
        layer_mapping={0: 0, 2: 1},
        rows_per_page=4,
    )

    mla_auto = KVPoolSpec(
        name="mla",
        buffers=[buf],
        page_tokens=4,
        num_layers=4,
        rank_replicated=True,
        sharding_mode="auto",
    )
    assert mla_auto.resolve_sharding(1) == (False, 1)
    assert mla_auto.resolve_sharding(4) == (True, 4)
    assert mla_auto.shard_page_bytes(0, 4) == 32
    assert mla_auto.active_buffers(0) == [0]
    assert mla_auto.active_buffers(1) == []
    assert mla_auto.active_buffers(2) == [0]

    mha_auto = KVPoolSpec(
        name="mha",
        buffers=[buf],
        page_tokens=4,
        num_layers=4,
        rank_replicated=False,
        sharding_mode="auto",
    )
    assert mha_auto.resolve_sharding(4) == (False, 1)

    forced_replicated = KVPoolSpec(
        name="rep",
        buffers=[buf],
        page_tokens=4,
        num_layers=4,
        rank_replicated=True,
        sharding_mode="replicated",
    )
    assert forced_replicated.resolve_sharding(8) == (False, 1)

    # rows_per_page must divide page_tokens.
    with pytest.raises(ValueError, match="must divide page_tokens"):
        KVPoolSpec(name="bad", buffers=[buf], page_tokens=6, num_layers=4)

    # Invalid sharding_mode.
    with pytest.raises(ValueError, match="invalid sharding_mode"):
        KVPoolSpec(name="bad", buffers=[buf], page_tokens=4, num_layers=4, sharding_mode="other")  # type: ignore[arg-type]


def test_load_source_ring_config_and_unlimited_rate_policy():
    src = LoadSource(pages="dummy", dst_page_positions={0: [1, 3]})
    assert src.pages == "dummy"
    assert src.dst_page_positions == {0: [1, 3]}

    cfg = RingConfig(ring_bytes=1024, ring_slots=4, max_sources=8, max_pages=128)
    assert cfg.ring_slots == 4
    with pytest.raises(ValueError, match="ring_slots"):
        RingConfig(ring_slots=0)
    with pytest.raises(ValueError, match="ring_bytes"):
        RingConfig(ring_bytes=16, ring_slots=4)
    with pytest.raises(ValueError, match="transfer_timeout_s"):
        RingConfig(transfer_timeout_s=0.0)

    policy = UnlimitedRatePolicy()
    assert isinstance(policy, RatePolicy)
    assert policy.initial_bytes_per_sec() == UNLIMITED_RATE
    assert (
        policy.compute_load_rates(
            ForwardBatchMeta(prefix_tokens=(64,), extend_tokens=(16,), total_tokens=80),
            [[1024, 1024]],
            first_layer_ms=0.8,
            startup_wait_ms=1.0,
            ring_slots=4,
            restore_ms=0.2,
        )
        is None
    )
    assert (
        policy.compute_pd_rate([1.0], [4096], deadline_ms=5.0, max_bytes_per_sec=10_000) == 10_000
    )
    assert (
        policy.compute_pd_rate([1.0], [4096], deadline_ms=5.0, max_bytes_per_sec=0)
        == UNLIMITED_RATE
    )


def test_validate_packed_buffer_enforces_16b_pointer_alignment_and_helpers():
    from rivus.kv_spec import normalize_pool_map, validate_packed_buffer
    from rivus.page_packer import compute_packed_page_layout

    # Slice starting at +8 bytes: valid 8B-aligned KVBuffer, but NOT 16B-aligned for uint4 kernels.
    backing = torch.zeros(4 * 4 * 16 + 16, dtype=torch.uint8)
    unaligned_16 = backing[8 : 8 + 4 * 4 * 16].view(16, 16)
    assert unaligned_16.data_ptr() % 8 == 0
    assert unaligned_16.data_ptr() % 16 == 8
    buf_unaligned = KVBuffer(layer_tensors=[unaligned_16], layer_mapping={0: 0}, rows_per_page=4)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_packed_buffer("kv", 0, buf_unaligned, "PagePacker")

    aligned = backing[: 4 * 4 * 16].view(16, 16)
    buf_aligned = KVBuffer(layer_tensors=[aligned], layer_mapping={0: 0}, rows_per_page=4)
    validate_packed_buffer("kv", 0, buf_aligned, "PagePacker")

    pool = KVPoolSpec(
        name="kv",
        buffers=[buf_aligned],
        page_tokens=4,
        num_layers=2,
        rank_replicated=True,
    )
    layout = compute_packed_page_layout(pool, tp_size=2)
    assert layout.page_object_bytes == 32
    assert layout.layer_slices[0] == ((0, 32),)
    assert layout.layer_slices[1] == ()

    assert normalize_pool_map(("kv",), 42, context="test") == {"kv": 42}
    with pytest.raises(KeyError, match="unknown"):
        normalize_pool_map(("kv",), {"kv": 1, "bad": 2}, context="test")
    with pytest.raises(ValueError, match="multi-pool"):
        normalize_pool_map(("kv", "swa"), 42, context="test")
