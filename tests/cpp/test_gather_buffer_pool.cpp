#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "runtime/buffer_pool.h"

namespace rivus {
namespace {

TEST(GatherBufferPoolTest, AllocateBlockShares) {
    std::vector<BufferShare> shares = {
        {30'000'000'000ULL, 0},
        {10'000'000'000ULL, 0},
        {0, 0},
    };
    EXPECT_TRUE(AllocateBufferBlocks(shares, 10));
    EXPECT_EQ(shares[2].target_blocks, 0u);
    EXPECT_EQ(shares[0].target_blocks + shares[1].target_blocks, 10u);
    EXPECT_GT(shares[0].target_blocks, shares[1].target_blocks);
    EXPECT_GE(shares[1].target_blocks, 1u);

    // Fails when active sessions exceed total blocks.
    std::vector<BufferShare> too_many = {{1, 0}, {1, 0}, {1, 0}};
    EXPECT_FALSE(AllocateBufferBlocks(too_many, 2));
}

TEST(GatherBufferPoolTest, ReserveAndTrim) {
    constexpr size_t kPoolChunks = 16;
    constexpr size_t kBlockChunks = 2;
    constexpr size_t kChunkBytes = 64;
    std::vector<char> arena(kPoolChunks * kChunkBytes, 0);

    GatherBufferPool pool(PoolGeometry{kPoolChunks, kBlockChunks, kChunkBytes}, arena.data());
    EXPECT_EQ(pool.total_blocks(), 8u);
    EXPECT_EQ(pool.free_blocks(), 8u);

    {
        GatherBuffer buffer(pool);
        buffer.SetTargetBlocks(4);

        // Reserve 8 chunks -> consumes 4 blocks.
        const uint64_t reserved = buffer.Reserve(0, 8);
        EXPECT_EQ(reserved, 8u);
        EXPECT_EQ(buffer.owned_blocks(), 4u);
        EXPECT_EQ(buffer.peak_blocks(), 4u);
        EXPECT_EQ(pool.free_blocks(), 4u);
        EXPECT_EQ(buffer.ContiguousChunks(0, 8), 8u);

        for (uint64_t c = 0; c < 8; ++c) {
            buffer.MarkGathered(c);
            EXPECT_TRUE(buffer.IsGathered(c));
        }

        // Shrink target to 2 blocks when only 2 chunks have been submitted.
        buffer.SetTargetBlocks(2);
        const uint64_t trimmed = buffer.TrimTail(reserved, /*submitted_chunks=*/2);
        EXPECT_EQ(trimmed, 4u);
        EXPECT_EQ(buffer.owned_blocks(), 2u);
        EXPECT_EQ(pool.free_blocks(), 6u);
        // Trimmed chunks must have their gathered flags cleared.
        EXPECT_FALSE(buffer.IsGathered(4));
        EXPECT_FALSE(buffer.IsGathered(5));

        // Verify worker cursor rewind does not skip holes.
        std::vector<uint64_t> cursors = {8, 9, 2, 7};
        RewindGatherCursors(cursors, trimmed);
        EXPECT_EQ(cursors[0], 4u);
        EXPECT_EQ(cursors[1], 5u);
        EXPECT_EQ(cursors[2], 2u);  // untouched because < tail_chunk (6)
        EXPECT_EQ(cursors[3], 7u);

        // Complete all 4 chunks -> all blocks returned on final completion.
        buffer.ReleaseCompleted(4, 4);
        EXPECT_EQ(buffer.owned_blocks(), 0u);
        EXPECT_EQ(pool.free_blocks(), 8u);
    }
    EXPECT_EQ(pool.free_blocks(), 8u);
}

TEST(GatherBufferPoolTest, MultiSessionSharing) {
    GatherBufferPool pool(PoolGeometry{12, 2, 0});
    {
        GatherBuffer a(pool);
        GatherBuffer b(pool);
        a.SetTargetBlocks(3);
        b.SetTargetBlocks(3);
        EXPECT_EQ(a.Reserve(0, 6), 6u);
        EXPECT_EQ(b.Reserve(0, 6), 6u);
        EXPECT_EQ(pool.free_blocks(), 0u);
    }
    // Destructors return all blocks cleanly.
    EXPECT_EQ(pool.free_blocks(), 6u);
}

}  // namespace
}  // namespace rivus
