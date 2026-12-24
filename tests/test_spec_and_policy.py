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

    forced_direct = KVPoolSpec(
        name="direct",
        buffers=[buf],
        page_tokens=4,
        num_layers=4,
        rank_replicated=True,
        sharding_mode="direct",
    )
    assert forced_direct.resolve_sharding(8) == (False, 1)

    forced_sharded = KVPoolSpec(
        name="sharded",
        buffers=[buf],
        page_tokens=4,
        num_layers=4,
        rank_replicated=False,
        sharding_mode="sharded",
    )
    assert forced_sharded.resolve_sharding(4) == (True, 4)
    assert forced_sharded.resolve_sharding(1) == (False, 1)

    # rows_per_page must divide page_tokens.
    with pytest.raises(ValueError, match="must divide page_tokens"):
        KVPoolSpec(name="bad", buffers=[buf], page_tokens=6, num_layers=4)

    # Invalid sharding_mode.
    with pytest.raises(ValueError, match="invalid sharding_mode"):
        KVPoolSpec(
            name="bad",
            buffers=[buf],
            page_tokens=4,
            num_layers=4,
            sharding_mode="other",  # type: ignore[arg-type]
        )


def test_load_source_ring_config_and_unlimited_rate_policy():
    src = LoadSource(pages="dummy", dst_page_positions={0: [1, 3]})
    assert src.pages == "dummy"
    assert src.dst_page_positions == {0: [1, 3]}

    cfg = RingConfig(ring_bytes=1024, ring_slots=4, max_sources=8)
    assert cfg.ring_slots == 4
    assert RingConfig().ring_bytes == 256 * 1024 * 1024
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


def test_compute_rate_policy_fit_predict_load_and_pd_rates():
    from rivus.rate_policy import (
        ComputeRatePolicy,
        ComputeTimingSample,
        estimate_pd_transfer_end_ms,
    )

    # Synthetic 4-layer ground truth: layer 0 has group0 weights, layers 1..3 share group1 weights.
    w0 = (0.4, 0.8, 1.5, 0.2)
    w1 = (0.3, 0.6, 1.2, 0.15)

    def _synth_ms(prefixes: tuple[int, ...], extends: tuple[int, ...]) -> tuple[float, ...]:
        q = sum(extends) / 1000.0
        cross = sum(p * e for p, e in zip(prefixes, extends)) / 1e9
        t0 = w0[0] + w0[1] * q + w0[2] * cross + w0[3] * q * q
        t1 = w1[0] + w1[1] * q + w1[2] * cross + w1[3] * q * q
        return (t0, t1, t1, t1)

    shapes = [
        ((0,), (1000,)),
        ((0,), (4000,)),
        ((4096,), (1000,)),
        ((16384,), (2000,)),
        ((8192, 8192), (1000, 1000)),
        ((32768,), (4000,)),
    ]
    samples = [
        ComputeTimingSample(p, e, _synth_ms(p, e)) for p, e in shapes
    ]

    policy = ComputeRatePolicy(wait_budget_ms=10.0, rate_margin=1.25)
    assert isinstance(policy, RatePolicy)
    assert not policy.fitted
    assert policy.initial_bytes_per_sec() == UNLIMITED_RATE
    # Unfitted policy returns None for load rates, but PD solver still works directly.
    meta = ForwardBatchMeta(prefix_tokens=(8192,), extend_tokens=(2000,), total_tokens=2000)
    assert policy.compute_load_rates(meta, [[1024] * 3], 1.0, 0.5, 4, 0.0) is None

    # PD solver: tightest suffix is layers [1, 2] -> 30 MB in 6 ms = 5 GB/s; *1.25 = 6.25 GB/s.
    pd_rate = policy.compute_pd_rate(
        ready_ms=[0.0, 4.0, 7.0],
        transfer_bytes=[10_000_000, 15_000_000, 15_000_000],
        deadline_ms=10.0,
        max_bytes_per_sec=50_000_000_000,
    )
    assert pd_rate == 6_250_000_000
    assert estimate_pd_transfer_end_ms(
        [0.0, 4.0, 7.0], [10_000_000, 15_000_000, 15_000_000], pd_rate
    ) <= 10.0
    # Infeasible deadline clamps to max_bytes_per_sec.
    assert (
        policy.compute_pd_rate([10.0], [1_000_000], deadline_ms=5.0, max_bytes_per_sec=999) == 999
    )

    # Fit and verify exact prediction inside domain and None outside domain.
    assert policy.fit(samples) is policy
    assert policy.fitted
    pred = policy.predict_layer_ms(meta)
    assert pred is not None
    expected = _synth_ms((8192,), (2000,))
    assert all(abs(a - b) < 1e-6 for a, b in zip(pred, expected))

    out_of_range = ForwardBatchMeta(prefix_tokens=(65536,), extend_tokens=(2000,))
    assert policy.predict_layer_ms(out_of_range) is None
    assert policy.compute_load_rates(out_of_range, [[1024] * 3], 1.0, 0.5, 4, 0.0) is None

    # Exhausted wait budget returns None (fall back to unlimited).
    assert policy.compute_load_rates(meta, [[1024] * 3], 1.0, 10.0, 4, 0.0) is None

    # Multi-source load rates (with and without restore_ms) keep wait within budget.
    rem_bytes = [
        [2_000_000, 2_000_000, 2_000_000],
        [4_000_000, 4_000_000, 4_000_000],
    ]
    rates_zero_restore = policy.compute_load_rates(meta, rem_bytes, 1.0, 1.0, 2, 0.0)
    rates_with_restore = policy.compute_load_rates(meta, rem_bytes, 1.0, 1.0, 2, 0.5)
    assert rates_zero_restore is not None and len(rates_zero_restore) == 2
    assert rates_with_restore is not None and len(rates_with_restore) == 2
    assert rates_zero_restore[1] > rates_zero_restore[0] > 0
    assert rates_with_restore[0] >= rates_zero_restore[0]

    # Rank-deficient samples and invalid layer_groups are rejected.
    with pytest.raises(ValueError, match="four feature coefficients"):
        ComputeRatePolicy().fit([samples[0], samples[0]])
    with pytest.raises(ValueError, match="partition"):
        ComputeRatePolicy().fit(samples, layer_groups=[(0, 1), (1, 2, 3)])

    # CUDA graph capture bucket mode requires graph_replay=True (or matching total_tokens).
    graph_policy = ComputeRatePolicy(graph_capture_sizes=(1024, 2048, 4096)).fit(samples)
    assert graph_policy.predict_layer_ms(meta, graph_replay=False) is None
    assert graph_policy.predict_layer_ms(meta, graph_replay=True) is not None
    graph_meta = ForwardBatchMeta(prefix_tokens=(8192,), extend_tokens=(2000,), total_tokens=2048)
    assert graph_policy.compute_load_rates(graph_meta, rem_bytes, 1.0, 1.0, 2, 0.0) is not None


def test_compute_rate_policy_online_observe_convergence_expansion_and_drift():
    from rivus.rate_policy import ComputeRatePolicy, ComputeTimingSample

    w0 = (0.4, 0.8, 1.5, 0.2)
    w1 = (0.3, 0.6, 1.2, 0.15)

    def _synth(
        prefixes: tuple[int, ...], extends: tuple[int, ...], scale: float = 1.0
    ) -> ComputeTimingSample:
        q = sum(extends) / 1000.0
        cross = sum(p * e for p, e in zip(prefixes, extends)) / 1e9
        t0 = scale * (w0[0] + w0[1] * q + w0[2] * cross + w0[3] * q * q)
        t1 = scale * (w1[0] + w1[1] * q + w1[2] * cross + w1[3] * q * q)
        return ComputeTimingSample(prefixes, extends, (t0, t1, t1, t1))

    policy = ComputeRatePolicy(
        wait_budget_ms=10.0,
        rate_margin=1.2,
        max_samples=16,
        converge_samples=6,
        converge_rel_err=0.05,
        outlier_rel_err=0.5,
        drift_probe_interval=3,
    )
    in_meta = ForwardBatchMeta(prefix_tokens=(4096,), extend_tokens=(2000,))
    assert not policy.fitted and not policy.converged
    assert policy.needs_sample(in_meta) is True
    assert policy.needs_sample(ForwardBatchMeta()) is False

    # Stalled samples are ignored and never pollute the window.
    assert policy.observe(_synth((0,), (1000,), scale=10.0), stalled=True) is False
    assert policy.sample_count == 0

    shapes = [
        ((0,), (1000,)),
        ((0,), (4000,)),
        ((4096,), (1000,)),
        ((16384,), (2000,)),
        ((8192, 8192), (1000, 1000)),
        ((16384,), (4000,)),
    ]
    # First 3 samples are rank-deficient (<4); 4th achieves full rank and fits immediately.
    for idx, (p, e) in enumerate(shapes[:3]):
        assert policy.observe(_synth(p, e)) is False
        assert not policy.fitted
        assert policy.sample_count == idx + 1

    assert policy.observe(_synth(*shapes[3])) is True
    assert policy.fitted
    assert not policy.converged  # only 4 < converge_samples=6
    assert policy.needs_sample(in_meta) is True

    assert policy.observe(_synth(*shapes[4])) is True
    assert not policy.converged
    assert policy.observe(_synth(*shapes[5])) is True
    assert policy.converged
    assert policy.sample_count == 6

    # Once converged, in-domain batches stop sampling except on drift_probe_interval=3.
    assert [policy.needs_sample(in_meta) for _ in range(6)] == [
        False,
        False,
        True,
        False,
        False,
        True,
    ]

    # Out-of-domain batch triggers on-demand sample and expands domain cleanly.
    big_meta = ForwardBatchMeta(prefix_tokens=(65536,), extend_tokens=(2000,))
    assert policy.predict_layer_ms(big_meta) is None
    assert policy.needs_sample(big_meta) is True
    assert policy.observe(_synth((65536,), (2000,))) is True
    pred_big = policy.predict_layer_ms(big_meta)
    assert pred_big is not None
    expected_big = _synth((65536,), (2000,)).layer_ms
    assert all(abs(a - b) < 1e-4 for a, b in zip(pred_big, expected_big))
    assert policy.needs_sample(big_meta) is False

    # Single transient spike is rejected without corrupting predictions; normal sample clears it.
    before = policy.predict_layer_ms(in_meta)
    assert before is not None
    assert policy.observe(_synth((4096,), (2000,), scale=5.0)) is False
    after = policy.predict_layer_ms(in_meta)
    assert after == before
    assert policy.observe(_synth((4096,), (2000,), scale=1.0)) is True
    assert policy.converged

    # Two consecutive shifted samples signal sustained regime drift and recalibrate.
    assert policy.observe(_synth((0,), (1000,), scale=2.0)) is False  # first candidate
    assert policy.observe(_synth((0,), (4000,), scale=2.0)) is False  # unfreezes & resets window
    assert not policy.fitted and not policy.converged
    assert policy.sample_count == 2
    assert policy.observe(_synth((4096,), (1000,), scale=2.0)) is False
    assert policy.observe(_synth((16384,), (2000,), scale=2.0)) is True
    assert policy.fitted
    pred_shifted = policy.predict_layer_ms(in_meta)
    assert pred_shifted is not None
    expected_shifted = _synth((4096,), (2000,), scale=2.0).layer_ms
    assert all(abs(a - b) < 1e-4 for a, b in zip(pred_shifted, expected_shifted))

    # Validation checks for online parameters and mismatched layer shapes.
    with pytest.raises(ValueError, match="layer_ms length"):
        policy.observe(ComputeTimingSample((0,), (1000,), (1.0, 1.0)))
    with pytest.raises(ValueError, match="converge_samples"):
        ComputeRatePolicy(max_samples=8, converge_samples=16)
    with pytest.raises(ValueError, match="decay"):
        ComputeRatePolicy(decay=0.0)
    with pytest.raises(ValueError, match="drift_probe_interval"):
        ComputeRatePolicy(drift_probe_interval=-1)


def test_compute_rate_policy_cold_start_warmup_outlier_recovery():
    from rivus.rate_policy import ComputeRatePolicy, ComputeTimingSample

    w0 = (3.0, 0.02, 4.0, 0.07)

    def _synth(p: int, e: int, scale: float = 1.0) -> ComputeTimingSample:
        q = e / 1000.0
        cross = (p * e) / 1e9
        t = scale * (w0[0] + w0[1] * q + w0[2] * cross + w0[3] * q * q)
        return ComputeTimingSample((p,), (e,), (t, t, t, t))

    policy = ComputeRatePolicy(converge_samples=6, converge_rel_err=0.05, outlier_rel_err=0.5)
    # Cold-start JIT warmup spike (70x slower) arrives before any model is fitted.
    policy.observe(_synth(0, 4, scale=70.0))
    for p, e in [
        (0, 512),
        (0, 4096),
        (4096, 512),
        (16384, 4096),
        (32768, 512),
        (32768, 4096),
    ]:
        policy.observe(_synth(p, e))
    assert policy.fitted
    assert policy.converged
    pred = policy.predict_layer_ms(ForwardBatchMeta((16384,), (2048,)))
    assert pred is not None
    expected = _synth(16384, 2048).layer_ms
    assert all(abs(a - b) / b < 0.02 for a, b in zip(pred, expected))
