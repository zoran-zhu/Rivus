"""Default zero-warmup rate policy delegating fairness to C++ RateController."""

from __future__ import annotations

from rivus.policy.base import UNLIMITED_RATE, ForwardBatchMeta


class UnlimitedRatePolicy:
    """Zero-warmup default policy; delegates rail fairness to C++ RateController."""

    def initial_bytes_per_sec(self) -> int:
        return UNLIMITED_RATE

    def compute_prefix_rates(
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
