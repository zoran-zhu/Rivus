#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

#include "rivus/protocol.h"

namespace rivus {

struct RateAllocation {
    uint64_t requested_bytes_per_sec = 0;
    uint64_t effective_bytes_per_sec = 0;
};

// Allocates a single rail's bandwidth capacity proportionally across active
// foreground flows (Prefix sessions and PD peer transfers).
inline void AllocateRates(std::span<RateAllocation> shares, uint64_t capacity_bytes_per_sec) {
    __extension__ using Uint128 = unsigned __int128;
    Uint128 total = 0;
    for (auto& share : shares) {
        share.effective_bytes_per_sec = share.requested_bytes_per_sec == kUnlimitedRate
            ? capacity_bytes_per_sec
            : share.requested_bytes_per_sec;
        total += share.effective_bytes_per_sec;
    }
    if (total <= capacity_bytes_per_sec || total == 0) return;
    for (auto& share : shares) {
        share.effective_bytes_per_sec = static_cast<uint64_t>(
            static_cast<Uint128>(share.effective_bytes_per_sec) * capacity_bytes_per_sec / total);
    }
}

// Computes remaining rail bandwidth (bytes/s) available after foreground allocations.
inline uint64_t ComputeRemainingBandwidth(
    std::span<const RateAllocation> shares, uint64_t capacity_bytes_per_sec) {
    __extension__ using Uint128 = unsigned __int128;
    Uint128 allocated = 0;
    for (const auto& share : shares) {
        allocated += share.effective_bytes_per_sec;
    }
    if (allocated >= capacity_bytes_per_sec) return 0;
    return capacity_bytes_per_sec - static_cast<uint64_t>(allocated);
}

// Default per-rail transmit bandwidth cap (50 GB/s = 400 Gbps).
inline constexpr uint64_t kDefaultRailBandwidthBytesPerSec = 50'000'000'000ULL;

// Token bucket enforcing per-flow and per-rail transmit rate limits.
class TokenBucket {
public:
    void Start(uint64_t now_ns, uint64_t rate_bytes_per_sec, uint64_t burst_bytes) {
        last_ns_ = now_ns;
        rate_bytes_per_sec_ = rate_bytes_per_sec;
        burst_bytes_ = burst_bytes;
        tokens_ = rate_bytes_per_sec == 0 ? 0.0 : static_cast<double>(burst_bytes);
        started_ = true;
    }

    void SetRate(uint64_t now_ns, uint64_t rate_bytes_per_sec, uint64_t burst_bytes) {
        if (!started_) {
            Start(now_ns, rate_bytes_per_sec, burst_bytes);
            return;
        }
        Refill(now_ns);
        rate_bytes_per_sec_ = rate_bytes_per_sec;
        burst_bytes_ = burst_bytes;
        tokens_ =
            rate_bytes_per_sec == 0 ? 0.0 : std::min(tokens_, static_cast<double>(burst_bytes));
    }

    uint64_t AvailableBytes(uint64_t now_ns) {
        Refill(now_ns);
        if (rate_bytes_per_sec_ == kUnlimitedRate) return kUnlimitedRate;
        if (tokens_ <= 0.0) return 0;
        return static_cast<uint64_t>(tokens_);
    }

    void Commit(uint64_t bytes) {
        if (rate_bytes_per_sec_ != kUnlimitedRate) {
            tokens_ -= static_cast<double>(bytes);
        }
    }

    uint64_t rate() const noexcept { return rate_bytes_per_sec_; }

private:
    void Refill(uint64_t now_ns) {
        if (rate_bytes_per_sec_ != kUnlimitedRate && now_ns > last_ns_) {
            const double delta = static_cast<double>(now_ns - last_ns_) *
                static_cast<double>(rate_bytes_per_sec_) / 1e9;
            tokens_ = std::min(static_cast<double>(burst_bytes_), tokens_ + delta);
        }
        last_ns_ = std::max(last_ns_, now_ns);
    }

    uint64_t rate_bytes_per_sec_ = 0;
    uint64_t burst_bytes_ = 0;
    uint64_t last_ns_ = 0;
    double tokens_ = 0.0;
    bool started_ = false;
};

// Rail-level bandwidth allocator and remaining-bandwidth tracker.
class RateController {
public:
    explicit RateController(uint64_t capacity_bytes_per_sec = kDefaultRailBandwidthBytesPerSec)
        : capacity_bytes_per_sec_(capacity_bytes_per_sec) {}

    uint64_t capacity() const noexcept { return capacity_bytes_per_sec_; }
    void SetCapacity(uint64_t capacity_bytes_per_sec) noexcept {
        capacity_bytes_per_sec_ = capacity_bytes_per_sec;
    }

    // Allocates foreground shares and returns remaining bandwidth in bytes/s.
    uint64_t Allocate(std::span<RateAllocation> shares) const {
        AllocateRates(shares, capacity_bytes_per_sec_);
        return ComputeRemainingBandwidth(shares, capacity_bytes_per_sec_);
    }

private:
    uint64_t capacity_bytes_per_sec_ = kDefaultRailBandwidthBytesPerSec;
};

}  // namespace rivus
