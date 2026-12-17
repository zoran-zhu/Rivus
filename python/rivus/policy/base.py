"""Pluggable rate-policy interface and forward-batch metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

UNLIMITED_RATE: int = (1 << 64) - 1


@dataclass(frozen=True)
class ForwardBatchMeta:
    """Numeric forward-batch token counts passed to optional rate policies."""

    prefix_tokens: tuple[int, ...] = ()
    extend_tokens: tuple[int, ...] = ()
    total_tokens: int = 0


@runtime_checkable
class RatePolicy(Protocol):
    """Translate forward compute timing and remaining bytes into target rates (bytes/s)."""

    def initial_bytes_per_sec(self) -> int:
        """Return the initial rate hint (bytes/s) for a newly opened gather-push session."""
        ...

    def compute_prefix_rates(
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
