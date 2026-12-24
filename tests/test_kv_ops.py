"""Unit tests for Rivus layer-agnostic device KV primitives (CUDA and Ascend NPU)."""

from __future__ import annotations

import time

import pytest
import torch

from rivus.device import device_module, infer_active_device, stream_handle
from rivus.kernels import load_kernels
from rivus.kv_spec import align_up, compute_shard_bytes
from rivus.prefix_load import DOORBELL_ERROR


@pytest.fixture(scope="module")
def active_device() -> torch.device:
    dev = infer_active_device()
    if dev is None:
        pytest.skip("CUDA GPU or Ascend NPU required")
    return dev


@pytest.mark.parametrize(
    "num_shards,full_page_bytes,pad_rank_stride",
    [
        (1, 256, 0),
        (2, 512, 0),
        # Non-divisible by num_shards * 16: tests trailing zero-padding in gather & exact restore.
        (4, 304, 0),
        (4, 304, 128),
        # All-pad trailing shards (shard_bytes=16, shards 6..7 have valid_bytes == 0).
        (8, 96, 0),
        (8, 1040, 256),
        # Multi-tile (>64 KiB) valid_bytes combined with non-zero tail zero-padding (16B).
        (4, 327664, 0),
        # Few-layer big-page tile path.
        (4, 1048576, 0),
    ],
)
def test_gather_and_scatter_contiguous_roundtrip(
    active_device: torch.device, num_shards: int, full_page_bytes: int, pad_rank_stride: int
):
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)
    num_layers = 2 if full_page_bytes >= 65536 else 5
    pool_pages = 4 if full_page_bytes >= 65536 else 32
    src_page_ids = (
        torch.tensor([2], dtype=torch.int64, device=dev)
        if full_page_bytes >= 65536
        else torch.tensor([17, 3, 29, 0, 11, 24], dtype=torch.int64, device=dev)
    )
    dst_page_ids = (
        torch.tensor([1], dtype=torch.int64, device=dev)
        if full_page_bytes >= 65536
        else torch.tensor([2, 19, 8, 31, 5, 14], dtype=torch.int64, device=dev)
    )
    num_pages = src_page_ids.numel()

    shard_bytes = compute_shard_bytes(full_page_bytes, num_shards)
    src_layers = [
        torch.randint(0, 256, (pool_pages, full_page_bytes), dtype=torch.uint8, device=dev)
        for _ in range(num_layers)
    ]
    dst_layers = [torch.zeros_like(layer) for layer in src_layers]
    src_ptrs = torch.tensor([t.data_ptr() for t in src_layers], dtype=torch.int64, device=dev)
    dst_ptrs = torch.tensor([t.data_ptr() for t in dst_layers], dtype=torch.int64, device=dev)

    shard_payload_bytes = num_pages * num_layers * shard_bytes
    rank_stride = shard_payload_bytes + pad_rank_stride
    gathered_storage = torch.full((num_shards * rank_stride,), 0xEE, dtype=torch.uint8, device=dev)

    for shard_idx in range(num_shards):
        staging = torch.full(
            (num_pages, num_layers, shard_bytes), 0xCC, dtype=torch.uint8, device=dev
        )
        ops.gather_paged_to_contiguous(src_ptrs, src_page_ids, staging, full_page_bytes, shard_idx)
        # Verify out-of-range tail bytes on partial or all-pad shards are zero-padded.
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
    mod.synchronize()

    for layer_idx in range(num_layers):
        expected = src_layers[layer_idx].index_select(0, src_page_ids)
        actual = dst_layers[layer_idx].index_select(0, dst_page_ids)
        torch.testing.assert_close(actual, expected)
        # Untouched pages must remain zero.
        mask = torch.ones(pool_pages, dtype=torch.bool, device=dev)
        mask[dst_page_ids] = False
        assert torch.all(dst_layers[layer_idx][mask] == 0)


def test_gather_and_scatter_empty_pages_noop(active_device: torch.device):
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)
    ptrs = torch.tensor([0x1000, 0x2000], dtype=torch.int64, device=dev)
    empty_ids = torch.empty((0,), dtype=torch.int64, device=dev)
    staging = torch.empty((0, 2, 64), dtype=torch.uint8, device=dev)
    gathered = torch.empty((1, 0, 2, 64), dtype=torch.uint8, device=dev)
    ops.gather_paged_to_contiguous(ptrs, empty_ids, staging, 64, 0)
    ops.scatter_contiguous_to_paged(ptrs, empty_ids, gathered, 64)
    mod.synchronize()


@pytest.mark.parametrize("num_shards", [1, 4])
def test_scatter_strided_to_paged_heterogeneous_regions(
    active_device: torch.device, num_shards: int
):
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)
    page_tokens = 4
    num_pages = 6
    total_tokens = 48

    # Region 0: token-indexed KV rows with extra stride padding (row_bytes=64, stride=80).
    r0_row_bytes, r0_stride, r0_rows_per_page, r0_divisor = 64, 80, page_tokens, 1
    r0_page_bytes = r0_rows_per_page * r0_row_bytes
    r0_dst = torch.zeros((total_tokens, r0_stride), dtype=torch.uint8, device=dev)

    # Region 1: disabled / skipped region (dst_base_ptr == 0).
    # Region 2: page-indexed metadata/indexer region (rows_per_page=1, index_divisor=page_tokens).
    r2_row_bytes, r2_stride, r2_rows_per_page, r2_divisor = 96, 112, 1, page_tokens
    r2_page_bytes = r2_rows_per_page * r2_row_bytes
    r2_dst = torch.zeros((total_tokens // page_tokens, r2_stride), dtype=torch.uint8, device=dev)

    # Region 3: contiguous-page KV fast path (dst_row_stride == row_bytes, 64B * 4 = 256B pages).
    r3_row_bytes, r3_stride, r3_rows_per_page, r3_divisor = 64, 64, page_tokens, 1
    r3_page_bytes = r3_rows_per_page * r3_row_bytes
    r3_dst = torch.zeros((total_tokens, r3_stride), dtype=torch.uint8, device=dev)

    # Region 4: intra-page non-contiguous token permutation with dst_row_stride == row_bytes
    # (verifies fallback from contiguous-page fast path to per-row copy).
    r4_row_bytes, r4_stride, r4_rows_per_page, r4_divisor = 64, 64, page_tokens, 1
    r4_page_bytes = r4_rows_per_page * r4_row_bytes
    r4_dst = torch.zeros((total_tokens, r4_stride), dtype=torch.uint8, device=dev)

    # Region 5: non-32B row_bytes (40B = 5 * 8B) straddling shard boundaries under num_shards == 4.
    r5_row_bytes, r5_stride, r5_rows_per_page, r5_divisor = 40, 40, page_tokens, 1
    r5_page_bytes = r5_rows_per_page * r5_row_bytes
    r5_dst = torch.zeros((total_tokens, r5_stride), dtype=torch.uint8, device=dev)

    # Non-contiguous destination page slots (each page starts at a page_tokens-aligned token slot).
    page_slot_ids = [9, 1, 6, 11, 3, 0]
    token_indices = torch.tensor(
        [p * page_tokens + t for p in page_slot_ids for t in range(page_tokens)],
        dtype=torch.int64,
        device=dev,
    )
    # Permuted within each page (reversed + interleaved slots) so rows are not contiguous in HBM.
    permuted_tokens = [
        p * page_tokens + t for p in page_slot_ids for t in (3, 0, 2, 1)
    ]
    permuted_indices = torch.tensor(permuted_tokens, dtype=torch.int64, device=dev)

    r0_src_truth = torch.randint(
        0, 256, (num_pages, r0_rows_per_page, r0_row_bytes), dtype=torch.uint8, device=dev
    )
    r2_src_truth = torch.randint(
        0, 256, (num_pages, r2_rows_per_page, r2_row_bytes), dtype=torch.uint8, device=dev
    )
    r3_src_truth = torch.randint(
        0, 256, (num_pages, r3_rows_per_page, r3_row_bytes), dtype=torch.uint8, device=dev
    )
    r4_src_truth = torch.randint(
        0, 256, (num_pages, r4_rows_per_page, r4_row_bytes), dtype=torch.uint8, device=dev
    )
    r5_src_truth = torch.randint(
        0, 256, (num_pages, r5_rows_per_page, r5_row_bytes), dtype=torch.uint8, device=dev
    )

    regions_cfg = [
        (r0_page_bytes, r0_src_truth),
        (r2_page_bytes, r2_src_truth),
        (r3_page_bytes, r3_src_truth),
        (r4_page_bytes, r4_src_truth),
        (r5_page_bytes, r5_src_truth),
    ]
    shard_sizes = [compute_shard_bytes(pg_b, num_shards) for pg_b, _ in regions_cfg]
    per_rank_bytes = num_pages * sum(shard_sizes) + 64
    rank_stride = align_up(per_rank_bytes, 16) if num_shards > 1 else 0

    ring_bytes = max(1, num_shards) * max(rank_stride, per_rank_bytes)
    ring_buf = torch.zeros((ring_bytes,), dtype=torch.uint8, device=dev)

    src_page_ptrs_host = []
    for p in range(num_pages):
        cursor = 0
        page_offs = []
        for idx, (pg_b, truth) in enumerate(regions_cfg):
            sh_b = shard_sizes[idx]
            off = cursor + p * sh_b
            cursor += num_pages * sh_b
            page_offs.append(off)
            flat = truth[p].reshape(-1)
            for s in range(num_shards):
                base = s * rank_stride
                s_begin = s * sh_b
                s_end = min(pg_b, s_begin + sh_b)
                if s_end > s_begin:
                    ring_buf[base + off : base + off + (s_end - s_begin)].copy_(
                        flat[s_begin:s_end]
                    )
        src_page_ptrs_host.append(
            [
                ring_buf.data_ptr() + page_offs[0],
                0,
                ring_buf.data_ptr() + page_offs[1],
                ring_buf.data_ptr() + page_offs[2],
                ring_buf.data_ptr() + page_offs[3],
                ring_buf.data_ptr() + page_offs[4],
            ]
        )

    src_page_ptrs = torch.tensor(src_page_ptrs_host, dtype=torch.int64, device=dev)
    dst_index_tables = torch.tensor(
        [
            [token_indices.data_ptr(), num_pages],
            [0, 0],
            [token_indices.data_ptr(), num_pages],
            [token_indices.data_ptr(), num_pages],
            [permuted_indices.data_ptr(), num_pages],
            [token_indices.data_ptr(), num_pages],
        ],
        dtype=torch.int64,
        device=dev,
    )
    region_meta = torch.tensor(
        [
            [r0_dst.data_ptr(), r0_stride, r0_row_bytes, r0_rows_per_page, r0_divisor],
            [0, 0, 0, 0, 0],
            [r2_dst.data_ptr(), r2_stride, r2_row_bytes, r2_rows_per_page, r2_divisor],
            [r3_dst.data_ptr(), r3_stride, r3_row_bytes, r3_rows_per_page, r3_divisor],
            [r4_dst.data_ptr(), r4_stride, r4_row_bytes, r4_rows_per_page, r4_divisor],
            [r5_dst.data_ptr(), r5_stride, r5_row_bytes, r5_rows_per_page, r5_divisor],
        ],
        dtype=torch.int64,
        device=dev,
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
    mod.synchronize()

    for p, page_slot in enumerate(page_slot_ids):
        for t in range(page_tokens):
            tok = page_slot * page_tokens + t
            torch.testing.assert_close(r0_dst[tok, :r0_row_bytes], r0_src_truth[p, t])
            assert torch.all(r0_dst[tok, r0_row_bytes:] == 0)
            torch.testing.assert_close(r3_dst[tok, :r3_row_bytes], r3_src_truth[p, t])
            torch.testing.assert_close(r5_dst[tok, :r5_row_bytes], r5_src_truth[p, t])
            perm_tok = permuted_tokens[p * page_tokens + t]
            torch.testing.assert_close(r4_dst[perm_tok, :r4_row_bytes], r4_src_truth[p, t])
        torch.testing.assert_close(r2_dst[page_slot, :r2_row_bytes], r2_src_truth[p, 0])
        assert torch.all(r2_dst[page_slot, r2_row_bytes:] == 0)


def test_signal_layer_pd_transfer_ready_stream_order(active_device: torch.device):
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)
    with mod.device(dev):
        counters = [torch.zeros(1, dtype=torch.int32, pin_memory=True) for _ in range(2)]
    payload = torch.empty(4096, dtype=torch.float32, device=dev)
    stream = mod.Stream(device=dev)
    sh = stream_handle(stream)

    # Warm up first so JIT/init latency does not affect polling timing.
    ops.signal_layer_pd_transfer_ready(counters[0], 1, stream=sh)
    stream.synchronize()
    assert int(counters[0].item()) == 1
    counters[0].zero_()

    delay_mat = torch.randn((1024, 1024), dtype=torch.float16, device=dev)
    with mod.stream(stream):
        if dev.type == "cuda":
            torch.cuda._sleep(20_000_000)
        else:
            _ = torch.matmul(delay_mat, delay_mat)
        payload.fill_(42.0)
        ops.signal_layer_pd_transfer_ready(counters[0], 37, stream=sh)

    # Poll pinned CPU memory directly without calling stream.synchronize() first.
    deadline = time.monotonic() + 5.0
    while int(counters[0].item()) != 37 and time.monotonic() < deadline:
        time.sleep(0.0005)
    assert int(counters[0].item()) == 37
    assert int(counters[1].item()) == 0
    stream.synchronize()
    torch.testing.assert_close(payload.cpu(), torch.full((4096,), 42.0))

    # Default current stream overload (stream=None) and large layer_id fallback (>4096 on NPU).
    ops.signal_layer_pd_transfer_ready(counters[1], 5009)
    mod.synchronize()
    assert int(counters[1].item()) == 5009


def test_wait_doorbell_stream_order(active_device: torch.device):
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)
    db = torch.zeros(16, dtype=torch.int64, device=dev)
    out = torch.zeros(16, dtype=torch.int64, device=dev)
    wait_stream = mod.Stream(device=dev)
    write_stream = mod.Stream(device=dev)
    mod.synchronize()

    # Launch doorbell wait on slot 5 (exercises non-32B lane extraction on NPU and direct offset on CUDA).
    with mod.stream(wait_stream):
        ops.wait_doorbell(db, 5, 7, stream=stream_handle(wait_stream))
        out.fill_(99)

    # Confirm the stream is genuinely blocked while doorbell[5] < 7.
    time.sleep(0.02)
    assert not wait_stream.query()

    # Release doorbell on a second stream and verify wait_stream finishes and executes out.fill_(99).
    with mod.stream(write_stream):
        db[5] = 7
    write_stream.synchronize()
    wait_stream.synchronize()
    assert torch.all(out.cpu() == 99)

    # Verify DOORBELL_ERROR (INT64_MAX) unblocks wait_doorbell and sets abort_flag = 1.
    db.zero_()
    abort_flag = torch.zeros(4, dtype=torch.int64, device=dev)
    mod.synchronize()
    with mod.stream(wait_stream):
        ops.wait_doorbell(
            db, 2, 1, stream=stream_handle(wait_stream), abort_flag=abort_flag
        )
    time.sleep(0.02)
    assert not wait_stream.query()
    with mod.stream(write_stream):
        db[2] = DOORBELL_ERROR
    write_stream.synchronize()
    wait_stream.synchronize()
    assert int(abort_flag[0].cpu().item()) == 1

    # Bounds / alignment validation.
    with pytest.raises(RuntimeError):
        ops.wait_doorbell(db, 16, 1)  # slot_idx out of range
    if dev.type == "npu":
        with pytest.raises(RuntimeError):
            ops.wait_doorbell(db.data_ptr() + 8, 0, 1)  # not 32-byte aligned
        db_short = torch.zeros(6, dtype=torch.int64, device=dev)
        with pytest.raises(RuntimeError):
            ops.wait_doorbell(db_short, 5, 1)  # 32B block [4..7] exceeds numel=6


def test_write_u64_strided_credit_broadcast(active_device: torch.device):
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)
    num_sources = 3
    stride_u64 = 12
    buf = torch.zeros((num_sources, stride_u64), dtype=torch.int64, device=dev)
    stream = mod.Stream(device=dev)

    ops.write_u64_strided(buf.view(-1), stride_u64, 9, num_sources, 42, stream=stream_handle(stream))
    stream.synchronize()

    host = buf.cpu()
    for src in range(num_sources):
        assert int(host[src, 9].item()) == 42
        for col in range(stride_u64):
            if col != 9:
                assert int(host[src, col].item()) == 0

    # Single-element unguarded write exercises cuStreamWriteValue64 fast path on CUDA.
    ops.write_u64_strided(buf.view(-1), stride_u64, 3, 1, 77, stream=stream_handle(stream))
    stream.synchronize()
    assert int(buf[0, 3].cpu().item()) == 77

    # Verify abort_flag != 0 skips strided write when abort_value is None.
    abort_flag = torch.ones(4, dtype=torch.int64, device=dev)
    mod.synchronize()
    ops.write_u64_strided(
        buf.view(-1),
        stride_u64,
        9,
        num_sources,
        999,
        stream=stream_handle(stream),
        abort_flag=abort_flag,
    )
    stream.synchronize()
    assert int(buf[0, 9].cpu().item()) == 42

    # Verify abort_flag != 0 writes abort_value when specified (multi-source credit abort).
    ops.write_u64_strided(
        buf.view(-1),
        stride_u64,
        9,
        num_sources,
        999,
        stream=stream_handle(stream),
        abort_flag=abort_flag,
        abort_value=DOORBELL_ERROR,
    )
    stream.synchronize()
    host_after = buf.cpu()
    for src in range(num_sources):
        assert int(host_after[src, 9].item()) == DOORBELL_ERROR

    with pytest.raises(RuntimeError):
        ops.write_u64_strided(buf.view(-1), stride_u64, stride_u64, num_sources, 1)


def test_validation_rejects_invalid_inputs(active_device: torch.device):
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)
    unpinned = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(RuntimeError):
        ops.signal_layer_pd_transfer_ready(unpinned, 1)

    with mod.device(dev):
        pinned = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    with pytest.raises(RuntimeError):
        ops.signal_layer_pd_transfer_ready(pinned, 0)

    ptrs = torch.zeros(2, dtype=torch.int64, device=dev)
    page_ids = torch.zeros(1, dtype=torch.int64, device=dev)
    bad_staging = torch.zeros((1, 2, 24), dtype=torch.uint8, device=dev)  # not 16B aligned
    with pytest.raises(RuntimeError):
        ops.gather_paged_to_contiguous(ptrs, page_ids, bad_staging, 24, 0)


def test_ascend_check_contiguous_and_fused_wait_scatter_credit(active_device: torch.device):
    """Verify Ascend check_contiguous and fused wait_scatter_credit (happy + abort paths)."""
    dev = active_device
    if dev.type != "npu":
        pytest.skip("Ascend NPU fused kernel test")

    mod = device_module(dev)
    ops = load_kernels("npu")
    page_tokens, row_bytes, num_pages = 4, 64, 80
    page_bytes = page_tokens * row_bytes
    total_pages = 96
    # gcd(7, 96) == 1 -> 80 distinct non-monotonic page IDs (> 64 AIV cores).
    chosen_pages = [(p * 7 + 3) % total_pages for p in range(num_pages)]
    src_pages = torch.randint(1, 250, (num_pages, page_bytes), dtype=torch.uint8, device=dev)
    dst_pool = torch.zeros((total_pages * page_tokens, row_bytes), dtype=torch.uint8, device=dev)
    src_ptrs = torch.tensor(
        [[src_pages[p].data_ptr()] for p in range(num_pages)], dtype=torch.int64, device=dev
    )
    region_meta = torch.tensor(
        [[dst_pool.data_ptr(), row_bytes, row_bytes, page_tokens, 1]],
        dtype=torch.int64,
        device=dev,
    )
    region_geom = torch.tensor(
        [[0, row_bytes, row_bytes, page_tokens, 1]], dtype=torch.int64, device=dev
    )

    # 1) Contiguous page indices -> contig_flag == 1; non-contiguous -> contig_flag == 0.
    contig_idx = torch.tensor(
        [p * page_tokens + t for p in chosen_pages for t in range(page_tokens)],
        dtype=torch.int64,
        device=dev,
    )
    shuf_idx = contig_idx.clone()
    shuf_idx[1], shuf_idx[2] = int(contig_idx[2].item()), int(contig_idx[1].item())
    contig_flag = torch.zeros(4, dtype=torch.int64, device=dev)
    stream = mod.Stream(device=dev)

    dst_tables = torch.tensor([[contig_idx.data_ptr(), num_pages]], dtype=torch.int64, device=dev)
    mod.synchronize()
    ops.check_contiguous(
        dst_tables, region_geom, num_pages, page_tokens, contig_flag, stream=stream_handle(stream)
    )
    stream.synchronize()
    assert int(contig_flag[0].cpu().item()) == 1

    shuf_tables = torch.tensor([[shuf_idx.data_ptr(), num_pages]], dtype=torch.int64, device=dev)
    mod.synchronize()
    ops.check_contiguous(
        shuf_tables, region_geom, num_pages, page_tokens, contig_flag, stream=stream_handle(stream)
    )
    stream.synchronize()
    assert int(contig_flag[0].cpu().item()) == 0

    # 2) Fused wait_scatter_credit happy path (2 sources, layer=1, credit_offset=6).
    num_sources, flag_stride = 2, 12
    backing = ops.alloc_doorbell_u64(num_sources * flag_stride + 8, dev.index or 0)
    flags = backing[: num_sources * flag_stride].view(num_sources, flag_stride)
    abort_flag = backing[num_sources * flag_stride : num_sources * flag_stride + 4]
    fused_contig = backing[num_sources * flag_stride + 4 :]

    def _run_fused(tables: torch.Tensor, meta: torch.Tensor = region_meta) -> None:
        ops.wait_scatter_credit(
            backing,
            flag_stride,
            num_sources,
            1,
            6,
            True,
            src_ptrs,
            tables,
            meta,
            page_tokens,
            1024,  # Exceeds physical AIV core count; verifies SyncAll-safe clamping.
            abort_flag=abort_flag,
            contig_flag=fused_contig,
            stream=stream_handle(stream),
        )
        stream.synchronize()

    flags[:, 1] = 2  # layer + 1 already ready for both sources
    fused_contig[0] = 1
    mod.synchronize()
    _run_fused(dst_tables)
    assert int(abort_flag[0].cpu().item()) == 0
    for s in range(num_sources):
        assert int(flags[s, 6].cpu().item()) == 2
    for idx, p in enumerate(chosen_pages):
        got = dst_pool[p * page_tokens : (p + 1) * page_tokens].reshape(-1).cpu()
        assert torch.equal(got, src_pages[idx].cpu())

    # 3) Non-contiguous fallback (contig_flag == 0) still scatters shuffled rows accurately.
    dst_pool.zero_()
    flags[:, 6] = 0
    fused_contig[0] = 0
    mod.synchronize()
    _run_fused(shuf_tables)
    assert int(abort_flag[0].cpu().item()) == 0
    shuf_cpu = shuf_idx.cpu().tolist()
    got_pool = dst_pool.cpu()
    for idx in range(num_pages):
        for t in range(page_tokens):
            row = shuf_cpu[idx * page_tokens + t]
            exp = src_pages[idx, t * row_bytes : (t + 1) * row_bytes].cpu()
            assert torch.equal(got_pool[row], exp)

    # 4) Source DOORBELL_ERROR -> sets abort_flag=1, skips scatter, writes DOORBELL_ERROR credit.
    dst_pool.zero_()
    flags.zero_()
    abort_flag.zero_()
    fused_contig[0] = 1
    flags[0, 1] = 2
    flags[1, 1] = DOORBELL_ERROR
    mod.synchronize()
    _run_fused(dst_tables)
    assert int(abort_flag[0].cpu().item()) == 1
    assert torch.all(dst_pool.cpu() == 0)
    for s in range(num_sources):
        assert int(flags[s, 6].cpu().item()) == DOORBELL_ERROR

    # 5) Boundary validation rejects malformed region_meta shapes before kernel launch.
    bad_meta = torch.zeros((1, 4), dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match="region_meta"):
        _run_fused(dst_tables, meta=bad_meta)


def test_scatter_strided_to_paged_heterogeneous_page_tokens(active_device: torch.device):
    """Regions with different page_tokens (e.g. KV=4 and Mamba state=1) scatter accurately."""
    dev = active_device
    mod = device_module(dev)
    ops = load_kernels(dev.type)

    kv_page_tokens, kv_pages, kv_row_bytes = 4, 3, 32
    state_slots, state_row_bytes = 2, 64

    kv_dst = torch.zeros((24, kv_row_bytes), dtype=torch.uint8, device=dev)
    state_dst = torch.zeros((8, state_row_bytes), dtype=torch.uint8, device=dev)

    kv_page_ids = [4, 1, 5]
    kv_indices = torch.tensor(
        [p * kv_page_tokens + t for p in kv_page_ids for t in range(kv_page_tokens)],
        dtype=torch.int64,
        device=dev,
    )
    state_indices = torch.tensor([6, 2], dtype=torch.int64, device=dev)

    kv_truth = torch.randint(
        0, 256, (kv_pages, kv_page_tokens, kv_row_bytes), dtype=torch.uint8, device=dev
    )
    state_truth = torch.randint(
        0, 256, (state_slots, 1, state_row_bytes), dtype=torch.uint8, device=dev
    )

    kv_page_bytes = kv_page_tokens * kv_row_bytes
    ring = torch.zeros(kv_pages * kv_page_bytes + state_slots * state_row_bytes, dtype=torch.uint8, device=dev)
    ring[: kv_pages * kv_page_bytes].copy_(kv_truth.reshape(-1))
    state_base_off = kv_pages * kv_page_bytes
    ring[state_base_off:].copy_(state_truth.reshape(-1))

    src_ptrs = torch.tensor(
        [
            [
                ring.data_ptr() + p * kv_page_bytes,
                (ring.data_ptr() + state_base_off + p * state_row_bytes) if p < state_slots else 0,
            ]
            for p in range(kv_pages)
        ],
        dtype=torch.int64,
        device=dev,
    )
    dst_tables = torch.tensor(
        [
            [kv_indices.data_ptr(), kv_pages],
            [state_indices.data_ptr(), state_slots],
        ],
        dtype=torch.int64,
        device=dev,
    )
    region_meta = torch.tensor(
        [
            [kv_dst.data_ptr(), kv_row_bytes, kv_row_bytes, kv_page_tokens, 1],
            [state_dst.data_ptr(), state_row_bytes, state_row_bytes, 1, 1],
        ],
        dtype=torch.int64,
        device=dev,
    )

    ops.scatter_strided_to_paged(src_ptrs, dst_tables, region_meta, kv_page_tokens, 8, 1, 0)
    mod.synchronize()

    for idx, page_id in enumerate(kv_page_ids):
        got = kv_dst[page_id * kv_page_tokens : (page_id + 1) * kv_page_tokens]
        torch.testing.assert_close(got, kv_truth[idx])
    for idx, slot_id in enumerate(state_indices.cpu().tolist()):
        torch.testing.assert_close(state_dst[slot_id], state_truth[idx, 0])
