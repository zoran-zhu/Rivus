#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace rivus {

constexpr size_t kMaxSessionsPerRail = 64;
constexpr size_t kMaxChunkBytes = 64ULL << 20;
constexpr size_t kMaxLayers = 4096;
constexpr uint64_t kDefaultDirectPushTimeoutMs = 120'000;
constexpr uint64_t kDefaultControlTimeoutMs = 30'000;
constexpr uint64_t kFreeBatchSpinThresholdNs = 1'000'000ULL;
constexpr size_t kMaxCreditsPerRead = 8;
constexpr size_t kCreditScratchBytes = 64;
constexpr size_t kScratchAlignBytes = 4096;
static_assert(kMaxCreditsPerRead * sizeof(uint64_t) <= kCreditScratchBytes);

constexpr size_t AlignUp(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

constexpr size_t DoorbellScratchBytes(size_t max_layers) noexcept {
    return std::max<size_t>(kCreditScratchBytes, max_layers * sizeof(uint64_t));
}

constexpr size_t ScratchStrideBytes(size_t max_layers) noexcept {
    return AlignUp(DoorbellScratchBytes(max_layers) + kCreditScratchBytes, kScratchAlignBytes);
}

}  // namespace rivus
