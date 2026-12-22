"""Unit tests for Rivus layer-agnostic CUDA KV primitives (src/kernels/cuda/kv_ops.cu)."""

from __future__ import annotations

import time

import pytest
import torch

from rivus.kernels import load_kernels
from rivus.kv_spec import align_up, compute_shard_bytes

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.mark.parametrize(
    "num_shards,full_page_bytes,pad_rank_stride",
    [
        (1, 256, 0),
        (2, 512, 0),
        # Non-divisible by num_shards * 16: tests trailing zero-padding in gather & exact restore.
        (4, 304, 0),
        (4, 304, 128),
        (8, 1040, 256),
        # Few-layer big-page 3D-grid tile path.
        (4, 1048576, 0),
    ],
)
def test_gather_and_scatter_contiguous_roundtrip(
    num_shards: int, full_page_bytes: int, pad_rank_stride: int
):
    ops = load_kernels()
    num_layers = 2 if full_page_bytes >= 65536 else 5
    pool_pages = 4 if full_page_bytes >= 65536 else 32
    src_page_ids = (
        torch.tensor([2], dtype=torch.int64, device="cuda")
        if full_page_bytes >= 65536
        else torch.tensor([17, 3, 29, 0, 11, 24], dtype=torch.int64, device="cuda")
    )
    dst_page_ids = (
        torch.tensor([1], dtype=torch.int64, device="cuda")
        if full_page_bytes >= 65536
        else torch.tensor([2, 19, 8, 31, 5, 14], dtype=torch.int64, device="cuda")
    )
    num_pages = src_page_ids.numel()

    shard_bytes = compute_shard_bytes(full_page_bytes, num_shards)
    src_layers = [
        torch.randint(0, 256, (pool_pages, full_page_bytes), dtype=torch.uint8, device="cuda")
        for _ in range(num_layers)
    ]
    dst_layers = [torch.zeros_like(layer) for layer in src_layers]
    src_ptrs = torch.tensor([t.data_ptr() for t in src_layers], dtype=torch.int64, device="cuda")
    dst_ptrs = torch.tensor([t.data_ptr() for t in dst_layers], dtype=torch.int64, device="cuda")

    shard_payload_bytes = num_pages * num_layers * shard_bytes
    rank_stride = shard_payload_bytes + pad_rank_stride
    gathered_storage = torch.full(
        (num_shards * rank_stride,), 0xEE, dtype=torch.uint8, device="cuda"
    )

    for shard_idx in range(num_shards):
        staging = torch.full(
            (num_pages, num_layers, shard_bytes), 0xCC, dtype=torch.uint8, device="cuda"
        )
        ops.gather_paged_to_contiguous(src_ptrs, src_page_ids, staging, full_page_bytes, shard_idx)
        # Verify out-of-range tail bytes on the final shard are zero-padded.
        shard_start = shard_idx * shard_bytes
        if shard_start + shard_bytes > full_page_bytes:
            valid = max(0, full_page_bytes - shard_start)
            assert torch.all(staging[:, :, valid:] == 0)

        begin = shard_idx * rank_stride
        gathered_storage[begin : begin + shard_payload_bytes].copy_(staging.reshape(-1))

    gathered_view = gathered_storage.as_strided(
        size=(num_shards, num_pages, num_layers, shard_bytes),
        stride=(rank_stride, num_layers * shard_bytes, shard_bytes, 1),
    )
    ops.scatter_contiguous_to_paged(dst_ptrs, dst_page_ids, gathered_view, full_page_bytes)
    torch.cuda.synchronize()

    for layer_idx in range(num_layers):
        expected = src_layers[layer_idx].index_select(0, src_page_ids)
        actual = dst_layers[layer_idx].index_select(0, dst_page_ids)
        torch.testing.assert_close(actual, expected)
        # Untouched pages must remain zero.
        mask = torch.ones(pool_pages, dtype=torch.bool, device="cuda")
        mask[dst_page_ids] = False
        assert torch.all(dst_layers[layer_idx][mask] == 0)


def test_gather_and_scatter_empty_pages_noop():
    ops = load_kernels()
    ptrs = torch.tensor([0x1000, 0x2000], dtype=torch.int64, device="cuda")
    empty_ids = torch.empty((0,), dtype=torch.int64, device="cuda")
    staging = torch.empty((0, 2, 64), dtype=torch.uint8, device="cuda")
    gathered = torch.empty((1, 0, 2, 64), dtype=torch.uint8, device="cuda")
    ops.gather_paged_to_contiguous(ptrs, empty_ids, staging, 64, 0)
    ops.scatter_contiguous_to_paged(ptrs, empty_ids, gathered, 64)
    torch.cuda.synchronize()


@pytest.mark.parametrize("num_shards", [1, 4])
def test_scatter_strided_to_paged_heterogeneous_regions(num_shards: int):
    ops = load_kernels()
    page_tokens = 4
    num_pages = 6
    total_tokens = 48

    # Region 0: token-indexed KV rows with extra stride padding (row_bytes=64, stride=80).
    r0_row_bytes = 64
    r0_stride = 80
    r0_rows_per_page = page_tokens
    r0_divisor = 1
    r0_page_bytes = r0_rows_per_page * r0_row_bytes
    r0_dst = torch.zeros((total_tokens, r0_stride), dtype=torch.uint8, device="cuda")

    # Region 1: disabled / skipped region (dst_base_ptr == 0).
    # Region 2: page-indexed metadata/indexer region (rows_per_page=1, index_divisor=page_tokens).
    r2_row_bytes = 96
    r2_stride = 112
    r2_rows_per_page = 1
    r2_divisor = page_tokens
    r2_page_bytes = r2_rows_per_page * r2_row_bytes
    r2_dst = torch.zeros((total_tokens // page_tokens, r2_stride), dtype=torch.uint8, device="cuda")

    # Non-contiguous destination token indices: each page starts at a page_tokens-aligned slot.
    page_slot_ids = [9, 1, 6, 11, 3, 0]
    token_indices = torch.tensor(
        [p * page_tokens + t for p in page_slot_ids for t in range(page_tokens)],
        dtype=torch.int64,
        device="cuda",
    )

    r0_src_truth = torch.randint(
        0, 256, (num_pages, r0_rows_per_page, r0_row_bytes), dtype=torch.uint8, device="cuda"
    )
    r2_src_truth = torch.randint(
        0, 256, (num_pages, r2_rows_per_page, r2_row_bytes), dtype=torch.uint8, device="cuda"
    )

    r0_shard_bytes = compute_shard_bytes(r0_page_bytes, num_shards)
    r2_shard_bytes = compute_shard_bytes(r2_page_bytes, num_shards)
    per_rank_bytes = num_pages * (r0_shard_bytes + r2_shard_bytes) + 64
    rank_stride = align_up(per_rank_bytes, 16) if num_shards > 1 else 0

    ring_bytes = max(1, num_shards) * max(rank_stride, per_rank_bytes)
    ring_buf = torch.zeros((ring_bytes,), dtype=torch.uint8, device="cuda")

    src_page_ptrs_host = []
    for p in range(num_pages):
        r0_off = p * r0_shard_bytes
        r2_off = num_pages * r0_shard_bytes + p * r2_shard_bytes
        r0_flat = r0_src_truth[p].reshape(-1)
        r2_flat = r2_src_truth[p].reshape(-1)
        for s in range(num_shards):
            base = s * rank_stride
            s0_begin = s * r0_shard_bytes
            s0_end = min(r0_page_bytes, s0_begin + r0_shard_bytes)
            if s0_end > s0_begin:
                ring_buf[base + r0_off : base + r0_off + (s0_end - s0_begin)].copy_(
                    r0_flat[s0_begin:s0_end]
                )
            s2_begin = s * r2_shard_bytes
            s2_end = min(r2_page_bytes, s2_begin + r2_shard_bytes)
            if s2_end > s2_begin:
                ring_buf[base + r2_off : base + r2_off + (s2_end - s2_begin)].copy_(
                    r2_flat[s2_begin:s2_end]
                )
        src_page_ptrs_host.append([ring_buf.data_ptr() + r0_off, 0, ring_buf.data_ptr() + r2_off])

    src_page_ptrs = torch.tensor(src_page_ptrs_host, dtype=torch.int64, device="cuda")
    dst_index_tables = torch.tensor(
        [
            [token_indices.data_ptr(), num_pages],
            [0, 0],
            [token_indices.data_ptr(), num_pages],
        ],
        dtype=torch.int64,
        device="cuda",
    )
    region_meta = torch.tensor(
        [
            [r0_dst.data_ptr(), r0_stride, r0_row_bytes, r0_rows_per_page, r0_divisor],
            [0, 0, 0, 0, 0],
            [r2_dst.data_ptr(), r2_stride, r2_row_bytes, r2_rows_per_page, r2_divisor],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    ops.scatter_strided_to_paged(
        src_page_ptrs,
        dst_index_tables,
        region_meta,
        page_tokens,
        block_quota=16,
        num_shards=num_shards,
        rank_stride_bytes=rank_stride,
    )
    torch.cuda.synchronize()

    for p, page_slot in enumerate(page_slot_ids):
        for t in range(page_tokens):
            tok = page_slot * page_tokens + t
            torch.testing.assert_close(r0_dst[tok, :r0_row_bytes], r0_src_truth[p, t])
            assert torch.all(r0_dst[tok, r0_row_bytes:] == 0)
        torch.testing.assert_close(r2_dst[page_slot, :r2_row_bytes], r2_src_truth[p, 0])
        assert torch.all(r2_dst[page_slot, r2_row_bytes:] == 0)


def test_signal_layer_pd_transfer_ready_stream_order():
    ops = load_kernels()
    counters = [torch.zeros(1, dtype=torch.int32, pin_memory=True) for _ in range(2)]
    payload = torch.empty(4096, dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()

    # Warm up first so JIT/init latency does not affect polling timing.
    ops.signal_layer_pd_transfer_ready(counters[0], 1, stream.cuda_stream)
    stream.synchronize()
    assert int(counters[0].item()) == 1
    counters[0].zero_()

    with torch.cuda.stream(stream):
        torch.cuda._sleep(20_000_000)
        payload.fill_(42.0)
        ops.signal_layer_pd_transfer_ready(counters[0], 37, stream.cuda_stream)

    # Poll pinned CPU memory directly without calling stream.synchronize() first.
    deadline = time.monotonic() + 5.0
    while int(counters[0].item()) != 37 and time.monotonic() < deadline:
        time.sleep(0.0005)
    assert int(counters[0].item()) == 37
    assert int(counters[1].item()) == 0
    stream.synchronize()
    torch.testing.assert_close(payload.cpu(), torch.full((4096,), 42.0))

    # Default current stream overload (cuda_stream=None).
    ops.signal_layer_pd_transfer_ready(counters[1], 9)
    torch.cuda.synchronize()
    assert int(counters[1].item()) == 9


def test_validation_rejects_invalid_inputs():
    ops = load_kernels()
    unpinned = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(RuntimeError):
        ops.signal_layer_pd_transfer_ready(unpinned, 1)

    pinned = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    with pytest.raises(RuntimeError):
        ops.signal_layer_pd_transfer_ready(pinned, 0)

    ptrs = torch.zeros(2, dtype=torch.int64, device="cuda")
    page_ids = torch.zeros(1, dtype=torch.int64, device="cuda")
    bad_staging = torch.zeros((1, 2, 24), dtype=torch.uint8, device="cuda")  # not 16B aligned
    with pytest.raises(RuntimeError):
        ops.gather_paged_to_contiguous(ptrs, page_ids, bad_staging, 24, 0)
