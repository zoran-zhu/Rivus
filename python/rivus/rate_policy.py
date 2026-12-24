"""Pluggable rate-policy interface, forward-batch metadata, and built-in policies."""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

UNLIMITED_RATE: int = (1 << 64) - 1


@dataclass(frozen=True)
class ForwardBatchMeta:
    """Numeric forward-batch token counts passed to optional rate policies."""

    prefix_tokens: tuple[int, ...] = ()
    extend_tokens: tuple[int, ...] = ()
    total_tokens: int = 0


@dataclass(frozen=True)
class ComputeTimingSample:
    """One forward-pass layer timing measurement fed to ``ComputeRatePolicy.fit``."""

    prefix_tokens: tuple[int, ...]
    extend_tokens: tuple[int, ...]
    layer_ms: tuple[float, ...]
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.extend_tokens or len(self.prefix_tokens) != len(self.extend_tokens):
            raise ValueError("prefix_tokens and extend_tokens must be non-empty with equal length")
        if any(p < 0 for p in self.prefix_tokens) or any(e <= 0 for e in self.extend_tokens):
            raise ValueError("prefix_tokens must be non-negative and extend_tokens positive")
        if not self.layer_ms or any(not math.isfinite(t) or t <= 0 for t in self.layer_ms):
            raise ValueError("layer_ms must be non-empty with finite positive durations")
        if self.total_tokens is not None and self.total_tokens <= 0:
            raise ValueError(f"total_tokens must be positive, got {self.total_tokens}")


@runtime_checkable
class RatePolicy(Protocol):
    """Translate forward compute timing and remaining bytes into target rates (bytes/s)."""

    def initial_bytes_per_sec(self) -> int:
        """Return the initial rate hint (bytes/s) for a newly opened gather-push session."""
        ...

    def compute_load_rates(
        self,
        batch_meta: ForwardBatchMeta,
        remaining_bytes_per_source: list[list[int]],
        first_layer_ms: float,
        startup_wait_ms: float,
        ring_slots: int,
        restore_ms: float,
    ) -> list[int] | None:
        """Return per-source target rates in bytes/s, or ``None`` to skip rate updates."""
        ...

    def compute_pd_rate(
        self,
        ready_ms: list[float],
        transfer_bytes: list[int],
        deadline_ms: float,
        max_bytes_per_sec: int,
    ) -> int:
        """Return the target PD transfer rate in bytes/s."""
        ...


class UnlimitedRatePolicy:
    """Zero-warmup default policy; delegates rail fairness to C++ RateController."""

    def initial_bytes_per_sec(self) -> int:
        return UNLIMITED_RATE

    def compute_load_rates(
        self,
        batch_meta: ForwardBatchMeta,
        remaining_bytes_per_source: list[list[int]],
        first_layer_ms: float,
        startup_wait_ms: float,
        ring_slots: int,
        restore_ms: float,
    ) -> list[int] | None:
        return None

    def compute_pd_rate(
        self,
        ready_ms: list[float],
        transfer_bytes: list[int],
        deadline_ms: float,
        max_bytes_per_sec: int,
    ) -> int:
        return max_bytes_per_sec if max_bytes_per_sec > 0 else UNLIMITED_RATE


class ComputeRatePolicy:
    """Dynamic rate controller that paces KV transfers to match per-layer forward compute time.

    Predicts per-layer compute duration from each batch's prefix and extend token counts (calibrated
    offline via ``fit()`` or learned online via ``observe()``), then sets transfer rates so layers
    arrive just in time without starving concurrent traffic. Falls back to unlimited rate before
    calibration converges or when the wait budget is already spent.

    Primary user knobs:
        wait_budget_ms: Maximum acceptable startup stall on layer 0 before pacing kicks in.
        rate_margin: Safety multiplier (>= 1.0) above the predicted minimum transfer rate.

    Remaining keyword arguments tune online regression convergence and drift re-probing.
    """

    def __init__(
        self,
        *,
        wait_budget_ms: float = 10.0,
        rate_margin: float = 1.3,
        initial_rate_bytes_per_sec: int = UNLIMITED_RATE,
        graph_capture_sizes: Sequence[int] = (),
        max_samples: int = 256,
        converge_samples: int = 16,
        converge_rel_err: float = 0.05,
        outlier_rel_err: float = 0.5,
        drift_probe_interval: int = 0,
        decay: float = 0.99,
    ) -> None:
        if not math.isfinite(wait_budget_ms) or wait_budget_ms <= 0:
            raise ValueError(f"wait_budget_ms must be finite and positive, got {wait_budget_ms}")
        if not math.isfinite(rate_margin) or rate_margin < 1.0:
            raise ValueError(f"rate_margin must be finite and >= 1.0, got {rate_margin}")
        if not (0 < initial_rate_bytes_per_sec <= UNLIMITED_RATE):
            raise ValueError(
                f"initial_rate_bytes_per_sec out of range: {initial_rate_bytes_per_sec}"
            )
        if any(s <= 0 for s in graph_capture_sizes):
            raise ValueError("graph_capture_sizes entries must be positive")
        if max_samples < 4:
            raise ValueError(f"max_samples must be >= 4, got {max_samples}")
        if not (4 <= converge_samples <= max_samples):
            raise ValueError(
                f"converge_samples ({converge_samples}) must be in [4, max_samples={max_samples}]"
            )
        if not math.isfinite(converge_rel_err) or converge_rel_err <= 0:
            raise ValueError(f"converge_rel_err must be finite and positive: {converge_rel_err}")
        if not math.isfinite(outlier_rel_err) or outlier_rel_err <= 0:
            raise ValueError(f"outlier_rel_err must be finite and positive: {outlier_rel_err}")
        if drift_probe_interval < 0:
            raise ValueError(f"drift_probe_interval must be >= 0, got {drift_probe_interval}")
        if not math.isfinite(decay) or not (0.0 < decay <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay}")

        self._wait_budget_ms = float(wait_budget_ms)
        self._rate_margin = float(rate_margin)
        self._initial_rate_bps = int(initial_rate_bytes_per_sec)
        self._graph_capture_sizes = tuple(sorted(set(int(s) for s in graph_capture_sizes)))
        self._max_samples = int(max_samples)
        self._converge_samples = int(converge_samples)
        self._converge_rel_err = float(converge_rel_err)
        self._outlier_rel_err = float(outlier_rel_err)
        self._drift_probe_interval = int(drift_probe_interval)
        self._decay = float(decay)

        self._lock = threading.Lock()
        # Immutable snapshot read lock-free on prediction/load-rate hot paths.
        self._model: _FittedModel | None = None
        self._samples: deque[_WindowSample] = deque(maxlen=self._max_samples)
        self._layer_groups: tuple[tuple[int, ...], ...] = ()
        self._num_layers: int = 0
        self._converged: bool = False
        self._probe_counter: int = 0
        self._drift_candidate: _WindowSample | None = None

    @property
    def fitted(self) -> bool:
        """True once a full-rank 4-feature layer-time model has been calibrated."""
        return self._model is not None

    @property
    def converged(self) -> bool:
        """True once the model has converged and no longer requests routine online samples."""
        return self._converged

    @property
    def sample_count(self) -> int:
        """Number of samples currently retained in the fitting window."""
        with self._lock:
            return len(self._samples)

    def fit(
        self,
        samples: Sequence[ComputeTimingSample],
        layer_groups: Sequence[Sequence[int]] | None = None,
    ) -> ComputeRatePolicy:
        """Fit the 4-feature layer-time model from offline calibration samples."""
        if not samples:
            raise ValueError("samples must not be empty")
        num_layers = len(samples[0].layer_ms)
        if any(len(s.layer_ms) != num_layers for s in samples):
            raise ValueError("all ComputeTimingSamples must have identical layer_ms length")

        groups = _normalize_layer_groups(num_layers, layer_groups)
        encoded = [_encode_sample(s, groups) for s in samples]
        model, _, _ = _solve_model(encoded, groups, num_layers, decay=1.0, outlier_rel_err=None)
        if model is None:
            raise ValueError("samples do not identify all four feature coefficients")

        with self._lock:
            self._samples = deque(encoded[-self._max_samples :], maxlen=self._max_samples)
            self._layer_groups = groups
            self._num_layers = num_layers
            self._model = model
            self._converged = True
            self._probe_counter = 0
            self._drift_candidate = None
        return self

    def needs_sample(self, batch_meta: ForwardBatchMeta) -> bool:
        """Return True when timing this batch would calibrate, expand, or probe the model."""
        prefixes = batch_meta.prefix_tokens
        extends = batch_meta.extend_tokens
        if not extends or len(prefixes) != len(extends):
            return False
        if any(p < 0 for p in prefixes) or any(e <= 0 for e in extends):
            return False

        model = self._model
        if model is None or not self._converged:
            return True
        if (
            max(prefixes) > model.max_prefix
            or sum(extends) > model.max_extend
            or len(extends) > model.max_batch
        ):
            return True
        if self._drift_probe_interval > 0:
            with self._lock:
                self._probe_counter += 1
                return (self._probe_counter % self._drift_probe_interval) == 0
        return False

    def observe(
        self,
        sample: ComputeTimingSample,
        *,
        layer_groups: Sequence[Sequence[int]] | None = None,
        stalled: bool = False,
    ) -> bool:
        """Ingest one runtime timing sample and update the model if full-rank.

        Returns True when the model coefficients were updated from this sample.
        """
        if stalled:
            return False
        num_layers = len(sample.layer_ms)

        with self._lock:
            if self._num_layers == 0:
                groups = _normalize_layer_groups(num_layers, layer_groups)
                self._num_layers = num_layers
                self._layer_groups = groups
            else:
                if num_layers != self._num_layers:
                    raise ValueError(
                        f"sample layer_ms length ({num_layers}) != expected {self._num_layers}"
                    )
                if layer_groups is not None:
                    groups = _normalize_layer_groups(num_layers, layer_groups)
                    if groups != self._layer_groups:
                        raise ValueError("layer_groups does not match previously configured groups")
                groups = self._layer_groups

            entry = _encode_sample(sample, groups)
            model = self._model
            if model is not None and _entry_in_domain(entry, model):
                rel_err = _entry_relative_error(entry, model)
                if rel_err > self._outlier_rel_err:
                    # Reject a single transient spike; two consecutive shifted samples indicate
                    # genuine regime drift and trigger re-calibration on the new regime.
                    if self._drift_candidate is None:
                        self._drift_candidate = entry
                        return False
                    prev = self._drift_candidate
                    self._drift_candidate = None
                    self._samples.clear()
                    self._samples.append(prev)
                    self._samples.append(entry)
                    self._model = None
                    self._converged = False
                    self._probe_counter = 0
                    return False
                self._drift_candidate = None
            else:
                self._drift_candidate = None

            self._samples.append(entry)
            new_model, mean_rel_err, inlier_count = _solve_model(
                self._samples,
                groups,
                num_layers,
                decay=self._decay,
                outlier_rel_err=self._outlier_rel_err,
            )
            if new_model is None:
                return False

            self._model = new_model
            self._converged = (
                inlier_count >= self._converge_samples
                and mean_rel_err <= self._converge_rel_err
            )
            return True

    def predict_layer_ms(
        self,
        batch_meta: ForwardBatchMeta,
        *,
        graph_replay: bool = False,
    ) -> list[float] | None:
        """Predict per-layer compute durations (ms), or ``None`` if unfitted/out of range."""
        model = self._model
        if model is None:
            return None
        prefixes = batch_meta.prefix_tokens
        extends = batch_meta.extend_tokens
        if not extends or len(prefixes) != len(extends):
            return None
        if any(p < 0 for p in prefixes) or any(e <= 0 for e in extends):
            return None

        total_extend = sum(extends)
        num_tokens: int | None = batch_meta.total_tokens if batch_meta.total_tokens > 0 else None
        if self._graph_capture_sizes:
            if not graph_replay:
                return None
            bucket = self._graph_bucket(num_tokens if num_tokens is not None else total_extend)
            if bucket is None:
                return None
            num_tokens = bucket

        if (
            max(prefixes) > model.max_prefix
            or total_extend > model.max_extend
            or len(extends) > model.max_batch
        ):
            return None

        values = (
            np.asarray(_batch_features(prefixes, extends, num_tokens), dtype=np.float64)
            @ model.coefficients
        )
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            return None

        times = [0.0] * model.num_layers
        for group, value in zip(model.layer_groups, values):
            duration = float(value)
            for layer in group:
                times[layer] = duration
        return times

    def initial_bytes_per_sec(self) -> int:
        return self._initial_rate_bps

    def compute_load_rates(
        self,
        batch_meta: ForwardBatchMeta,
        remaining_bytes_per_source: list[list[int]],
        first_layer_ms: float,
        startup_wait_ms: float,
        ring_slots: int,
        restore_ms: float,
    ) -> list[int] | None:
        model = self._model
        if (
            model is None
            or not remaining_bytes_per_source
            or ring_slots <= 0
            or not math.isfinite(startup_wait_ms)
            or not math.isfinite(restore_ms)
            or restore_ms < 0
        ):
            return None
        budget_ms = self._wait_budget_ms - max(0.0, startup_wait_ms)
        if budget_ms <= 0:
            return None

        rem_layers = len(remaining_bytes_per_source[0])
        if rem_layers == 0 or rem_layers > model.num_layers:
            return None
        if any(len(src) != rem_layers for src in remaining_bytes_per_source):
            return None

        graph_replay = bool(
            self._graph_capture_sizes and batch_meta.total_tokens in self._graph_capture_sizes
        )
        predicted = self.predict_layer_ms(batch_meta, graph_replay=graph_replay)
        if predicted is None:
            return None

        layer_ms = predicted[-rem_layers:]
        rates = _estimate_source_rates(
            layer_ms,
            remaining_bytes_per_source,
            budget_ms,
            ring_slots=ring_slots,
            restore_ms=restore_ms,
        )
        if rates is None:
            return None
        requested = [
            0 if rate == 0 else min(UNLIMITED_RATE - 1, max(1, math.ceil(rate * self._rate_margin)))
            for rate in rates
        ]
        return requested if any(requested) else None

    def compute_pd_rate(
        self,
        ready_ms: list[float],
        transfer_bytes: list[int],
        deadline_ms: float,
        max_bytes_per_sec: int,
    ) -> int:
        """Smallest constant rail rate fitting every ready-ordered PD suffix before deadline."""
        if (
            len(ready_ms) != len(transfer_bytes)
            or max_bytes_per_sec < 0
            or not math.isfinite(deadline_ms)
        ):
            raise ValueError("invalid PD transfer timeline, deadline, or bandwidth cap")
        cap = max_bytes_per_sec if max_bytes_per_sec > 0 else UNLIMITED_RATE
        remaining = 0
        required_bps = 0.0
        for ready, size in reversed(list(zip(ready_ms, transfer_bytes))):
            if not math.isfinite(ready) or size < 0:
                raise ValueError("ready_ms must be finite and transfer_bytes non-negative")
            remaining += size
            if remaining == 0:
                continue
            window_ms = deadline_ms - ready
            if window_ms <= 0:
                return cap
            required_bps = max(required_bps, remaining * 1000.0 / window_ms)
        if required_bps == 0.0:
            return cap
        return min(cap, max(1, math.ceil(required_bps * self._rate_margin)))

    def _graph_bucket(self, num_tokens: int) -> int | None:
        return next((size for size in self._graph_capture_sizes if size >= num_tokens), None)


def estimate_pd_transfer_end_ms(
    ready_ms: Sequence[float],
    transfer_bytes: Sequence[int],
    bytes_per_sec: int,
) -> float:
    """Estimate PD transfer completion time (ms), including stalls waiting for layer readiness."""
    if len(ready_ms) != len(transfer_bytes) or bytes_per_sec <= 0:
        raise ValueError("ready_ms and transfer_bytes must match in length with positive rate")
    end_ms = 0.0
    for ready, size in zip(ready_ms, transfer_bytes):
        if size < 0 or not math.isfinite(ready):
            raise ValueError("ready_ms must be finite and transfer_bytes non-negative")
        if size > 0:
            end_ms = max(end_ms, ready) + size * 1000.0 / bytes_per_sec
    return end_ms


@dataclass(frozen=True)
class _WindowSample:
    features: tuple[float, float, float, float]
    targets: tuple[float, ...]
    max_prefix: int
    total_extend: int
    batch_size: int


@dataclass(frozen=True)
class _FittedModel:
    coefficients: np.ndarray
    layer_groups: tuple[tuple[int, ...], ...]
    group_weights: np.ndarray
    num_layers: int
    max_prefix: int
    max_extend: int
    max_batch: int


def _normalize_layer_groups(
    num_layers: int, layer_groups: Sequence[Sequence[int]] | None
) -> tuple[tuple[int, ...], ...]:
    if layer_groups is None:
        return ((0,), tuple(range(1, num_layers))) if num_layers > 1 else ((0,),)
    groups = tuple(tuple(int(i) for i in g) for g in layer_groups)
    if not groups or any(not g for g in groups):
        raise ValueError("layer_groups must be non-empty with non-empty groups")
    seen = [idx for g in groups for idx in g]
    if len(seen) != num_layers or set(seen) != set(range(num_layers)):
        raise ValueError(f"layer_groups must partition [0, {num_layers}) exactly once")
    return groups


def _encode_sample(
    sample: ComputeTimingSample, groups: tuple[tuple[int, ...], ...]
) -> _WindowSample:
    return _WindowSample(
        features=_batch_features(sample.prefix_tokens, sample.extend_tokens, sample.total_tokens),
        targets=tuple(float(np.mean([sample.layer_ms[layer] for layer in g])) for g in groups),
        max_prefix=max(sample.prefix_tokens),
        total_extend=sum(sample.extend_tokens),
        batch_size=len(sample.extend_tokens),
    )


def _entry_in_domain(entry: _WindowSample, model: _FittedModel) -> bool:
    return (
        entry.max_prefix <= model.max_prefix
        and entry.total_extend <= model.max_extend
        and entry.batch_size <= model.max_batch
    )


def _group_weights(groups: tuple[tuple[int, ...], ...], num_layers: int) -> np.ndarray:
    return np.asarray([len(g) / num_layers for g in groups], dtype=np.float64)


def _entry_relative_error(entry: _WindowSample, model: _FittedModel) -> float:
    pred = np.asarray(entry.features, dtype=np.float64) @ model.coefficients
    target = np.asarray(entry.targets, dtype=np.float64)
    if not np.all(np.isfinite(pred)) or np.any(pred <= 0):
        return float("inf")
    return float(
        (np.abs(pred - target) / np.maximum(np.minimum(pred, target), 1e-9)) @ model.group_weights
    )


def _nnls4(features: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Exact non-negative least squares for 4 physical compute features on one target vector."""
    best_c: np.ndarray | None = None
    best_res = float("inf")
    for mask in range(1, 16):
        cols = [j for j in range(4) if (mask >> j) & 1]
        c_sub = np.linalg.lstsq(features[:, cols], target, rcond=None)[0]
        if not np.all(np.isfinite(c_sub)) or np.any(c_sub < 0):
            continue
        r = features[:, cols] @ c_sub - target
        res = float(r @ r)
        if res < best_res:
            best_res = res
            cand = np.zeros(4, dtype=np.float64)
            cand[cols] = c_sub
            best_c = cand
    return best_c


def _solve_model(
    samples: Sequence[_WindowSample],
    groups: tuple[tuple[int, ...], ...],
    num_layers: int,
    *,
    decay: float,
    outlier_rel_err: float | None = None,
) -> tuple[_FittedModel | None, float, int]:
    n = len(samples)
    if n < 4:
        return None, float("inf"), 0
    features = np.asarray([s.features for s in samples], dtype=np.float64)
    if int(np.linalg.matrix_rank(features)) != 4:
        return None, float("inf"), 0
    targets = np.asarray([s.targets for s in samples], dtype=np.float64)
    base_w = (
        np.power(decay, np.arange(n - 1, -1, -1, dtype=np.float64))
        if decay < 1.0
        else np.ones(n, dtype=np.float64)
    )

    group_weights = _group_weights(groups, num_layers)
    weights = base_w
    coeffs: np.ndarray | None = None
    iters = 6 if (outlier_rel_err is not None and n >= 5) else 1
    # Relative-error scaling (1 / y) prevents a huge cold-start JIT spike from
    # hijacking iteration 0 of IRLS while directly optimizing relative accuracy.
    inv_scale = (
        1.0 / np.maximum(targets, 1e-6) if outlier_rel_err is not None else np.ones_like(targets)
    )
    for _ in range(iters):
        sqrt_w = np.sqrt(weights)[:, None]
        scaled_t = targets * inv_scale * sqrt_w
        coeffs = np.zeros((4, targets.shape[1]), dtype=np.float64)
        for g in range(targets.shape[1]):
            col_scale = inv_scale[:, g : g + 1] * sqrt_w
            cg = _nnls4(features * col_scale, scaled_t[:, g])
            if cg is None or not np.all(np.isfinite(cg)):
                return None, float("inf"), 0
            coeffs[:, g] = cg
        if iters == 1:
            break
        preds = features @ coeffs
        denom = np.maximum(np.minimum(np.maximum(preds, 1e-9), targets), 1e-9)
        rel = (np.abs(preds - targets) / denom) @ group_weights
        assert outlier_rel_err is not None
        huber_k = min(0.25, outlier_rel_err * 0.5)
        rob_w = np.where(
            rel <= huber_k,
            1.0,
            np.where(rel <= outlier_rel_err, huber_k / rel, 1e-4 / np.maximum(rel * rel, 1e-9)),
        )
        weights = base_w * rob_w

    assert coeffs is not None
    preds = features @ coeffs
    if not np.all(np.isfinite(preds)) or np.any(preds <= 0):
        return None, float("inf"), 0

    rel_per_sample = (np.abs(preds - targets) / np.maximum(targets, 1e-9)) @ group_weights
    if outlier_rel_err is not None and n >= 5:
        inlier_mask = rel_per_sample <= outlier_rel_err
        if int(inlier_mask.sum()) >= 4:
            inlier_samples = [s for s, ok in zip(samples, inlier_mask) if ok]
            mean_rel_err = float(np.mean(rel_per_sample[inlier_mask]))
            inlier_count = int(inlier_mask.sum())
        else:
            inlier_samples = list(samples)
            mean_rel_err = float(np.mean(rel_per_sample))
            inlier_count = n
    else:
        inlier_samples = list(samples)
        mean_rel_err = float(np.mean(rel_per_sample))
        inlier_count = n

    model = _FittedModel(
        coefficients=coeffs,
        layer_groups=groups,
        group_weights=group_weights,
        num_layers=num_layers,
        max_prefix=max(s.max_prefix for s in inlier_samples),
        max_extend=max(s.total_extend for s in inlier_samples),
        max_batch=max(s.batch_size for s in inlier_samples),
    )
    return model, mean_rel_err, inlier_count


def _batch_features(
    prefix_tokens: Sequence[int],
    extend_tokens: Sequence[int],
    total_tokens: int | None = None,
) -> tuple[float, float, float, float]:
    q = (sum(extend_tokens) if total_tokens is None else total_tokens) / 1000.0
    cross = sum(h * n for h, n in zip(prefix_tokens, extend_tokens)) / 1e9
    return (1.0, q, cross, q * q)


def _estimate_single_source_rate(
    layer_ms: Sequence[float], layer_bytes: Sequence[int], budget_ms: float
) -> int:
    if not any(layer_bytes):
        return 0
    transferred = 0
    compute_before = 0.0
    rate = 0.0
    for duration, size in zip(layer_ms, layer_bytes):
        transferred += size
        rate = max(rate, transferred * 1000.0 / (budget_ms + compute_before))
        compute_before += duration
    return math.ceil(rate)


def _source_arrivals_ms(
    source_bytes: Sequence[Sequence[int]],
    rates_bps: Sequence[float],
    num_layers: int,
    ring_slots: int,
    restore_ms: float = 0.0,
    compute_ms: Sequence[float] | None = None,
) -> list[float]:
    transfer_ends = [0.0] * len(source_bytes)
    arrivals: list[float] = []
    compute_end = 0.0
    for layer in range(num_layers):
        reusable_at = arrivals[layer - ring_slots] if layer >= ring_slots else 0.0
        for src_idx, (sizes, rate) in enumerate(zip(source_bytes, rates_bps)):
            size = sizes[layer]
            if size > 0 and rate > 0:
                transfer_ends[src_idx] = (
                    max(transfer_ends[src_idx], reusable_at) + size * 1000.0 / rate
                )
        restore_started = max(
            max(transfer_ends, default=0.0),
            arrivals[-1] if arrivals else 0.0,
            compute_end,
        )
        arrivals.append(restore_started + restore_ms)
        if compute_ms is not None:
            compute_end = arrivals[-1] + compute_ms[layer]
    return arrivals


def _multi_source_forward_wait_ms(
    layer_ms: Sequence[float],
    source_bytes: Sequence[Sequence[int]],
    rates_bps: Sequence[float],
    *,
    ring_slots: int,
    restore_ms: float,
) -> float:
    arrivals = _source_arrivals_ms(
        source_bytes,
        rates_bps,
        len(layer_ms),
        ring_slots,
        restore_ms,
        layer_ms if restore_ms > 0 else None,
    )
    compute_end = 0.0
    for duration, arrived in zip(layer_ms, arrivals):
        compute_end = max(compute_end, arrived) + duration
    return max(0.0, compute_end - sum(layer_ms) - len(layer_ms) * restore_ms)


def _estimate_source_rates(
    layer_ms: Sequence[float],
    source_bytes: Sequence[Sequence[int]],
    budget_ms: float,
    *,
    ring_slots: int,
    restore_ms: float,
) -> list[int] | None:
    rates = [_estimate_single_source_rate(layer_ms, sizes, budget_ms) for sizes in source_bytes]
    if not any(rates):
        return rates
    if restore_ms > 0:
        lower, upper = 1.0, 1.0
        max_rate = max(rates)
        while (
            _multi_source_forward_wait_ms(
                layer_ms,
                source_bytes,
                [rate * upper for rate in rates],
                ring_slots=ring_slots,
                restore_ms=restore_ms,
            )
            > budget_ms
        ):
            upper *= 2.0
            if max_rate * upper >= float(UNLIMITED_RATE):
                return None
        if upper == 1.0:
            return rates
        for _ in range(24):
            scale = (lower + upper) / 2.0
            if (
                _multi_source_forward_wait_ms(
                    layer_ms,
                    source_bytes,
                    [rate * scale for rate in rates],
                    ring_slots=ring_slots,
                    restore_ms=restore_ms,
                )
                > budget_ms
            ):
                lower = scale
            else:
                upper = scale
        return [math.ceil(rate * upper) for rate in rates]

    arrivals = _source_arrivals_ms(source_bytes, rates, len(layer_ms), ring_slots)
    compute_before = 0.0
    scale = 1.0
    for duration, arrived in zip(layer_ms, arrivals):
        scale = max(scale, arrived / (budget_ms + compute_before))
        compute_before += duration
    # With zero restore time, scaling every rate scales all arrival times inversely.
    return [math.ceil(rate * scale) for rate in rates]
