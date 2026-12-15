#include <gtest/gtest.h>

#include <vector>

#include "rivus/rate_controller.h"

namespace rivus {
namespace {

TEST(RateControllerTest, ShareAndRemaining) {
    RateController controller(100'000'000'000ULL);

    // Under-subscribed: both get requested, background gets remainder.
    std::vector<RateAllocation> under = {{30'000'000'000ULL, 0}, {20'000'000'000ULL, 0}};
    EXPECT_EQ(controller.Allocate(under), 50'000'000'000ULL);
    EXPECT_EQ(under[0].effective_bytes_per_sec, 30'000'000'000ULL);
    EXPECT_EQ(under[1].effective_bytes_per_sec, 20'000'000'000ULL);

    // Over-subscribed: 3:1 split, background gets 0.
    std::vector<RateAllocation> over = {{150'000'000'000ULL, 0}, {50'000'000'000ULL, 0}};
    EXPECT_EQ(controller.Allocate(over), 0ULL);
    EXPECT_EQ(over[0].effective_bytes_per_sec, 75'000'000'000ULL);
    EXPECT_EQ(over[1].effective_bytes_per_sec, 25'000'000'000ULL);

    // Two unlimited flows split evenly.
    std::vector<RateAllocation> unlim = {{kUnlimitedRate, 0}, {kUnlimitedRate, 0}};
    EXPECT_EQ(controller.Allocate(unlim), 0ULL);
    EXPECT_EQ(unlim[0].effective_bytes_per_sec, 50'000'000'000ULL);
    EXPECT_EQ(unlim[1].effective_bytes_per_sec, 50'000'000'000ULL);
}

TEST(RateControllerTest, TokenBucketRefill) {
    TokenBucket bucket;
    bucket.Start(/*now_ns=*/1'000'000'000ULL, /*rate_bytes_per_sec=*/1'000'000'000ULL,
        /*burst_bytes=*/10'000ULL);
    EXPECT_EQ(bucket.AvailableBytes(1'000'000'000ULL), 10'000ULL);

    // Commit beyond burst -> negative token balance must clamp AvailableBytes() to 0 (no UB).
    bucket.Commit(15'000ULL);
    EXPECT_EQ(bucket.AvailableBytes(1'000'000'000ULL), 0ULL);

    // After 10 us at 1 GB/s -> +10,000 bytes -> net +5,000 bytes.
    EXPECT_EQ(bucket.AvailableBytes(1'000'010'000ULL), 5'000ULL);

    // Unlimited bucket always reports kUnlimitedRate.
    bucket.SetRate(1'000'020'000ULL, kUnlimitedRate, 10'000ULL);
    EXPECT_EQ(bucket.AvailableBytes(1'000'020'000ULL), kUnlimitedRate);

    // Calling SetRate on a fresh bucket auto-starts it with full burst.
    TokenBucket lazy;
    lazy.SetRate(/*now_ns=*/500'000'000ULL, /*rate_bytes_per_sec=*/1'000'000'000ULL,
        /*burst_bytes=*/4096ULL);
    EXPECT_EQ(lazy.AvailableBytes(500'000'000ULL), 4096ULL);
}

}  // namespace
}  // namespace rivus
