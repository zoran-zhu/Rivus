#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <vector>

#include "core/copy.h"

namespace rivus {
namespace {

TEST(KVGatherTest, ContiguousAndStrided) {
    // 2 components (K and V), 3 pages each, 2 layers.
    // Component 0 (K): contiguous layer-major, 512 bytes/layer/page -> 1024 bytes/page.
    // Component 1 (V): token-major strided, 2 tokens/page, 256 bytes/token, stride = 512 (2
    // layers).
    constexpr size_t kNumPages = 3;
    constexpr size_t kNumLayers = 2;
    constexpr size_t kPageBytes = 512;

    std::vector<std::vector<uint8_t>> k_pages(
        kNumPages, std::vector<uint8_t>(kNumLayers * kPageBytes));
    std::vector<std::vector<uint8_t>> v_pages(
        kNumPages, std::vector<uint8_t>(kNumLayers * kPageBytes));
    for (size_t p = 0; p < kNumPages; ++p) {
        for (size_t i = 0; i < k_pages[p].size(); ++i) {
            k_pages[p][i] = static_cast<uint8_t>((p * 37 + i) & 0xFF);
            v_pages[p][i] = static_cast<uint8_t>((0x80 + p * 53 + i) & 0xFF);
        }
    }

    GatherLayout layout;
    layout.components.resize(2);
    layout.components[0].object_bytes = kNumLayers * kPageBytes;
    layout.components[1].object_bytes = kNumLayers * kPageBytes;
    for (size_t p = 0; p < kNumPages; ++p) {
        layout.components[0].addrs.push_back(reinterpret_cast<uint64_t>(k_pages[p].data()));
        layout.components[1].addrs.push_back(reinterpret_cast<uint64_t>(v_pages[p].data()));
    }
    layout.layer_layouts.resize(kNumLayers);
    for (size_t l = 0; l < kNumLayers; ++l) {
        layout.layer_layouts[l].slices.push_back(ComponentSlice{
            /*component=*/0,
            /*source_offset_bytes=*/l * kPageBytes,
            /*slice_bytes=*/kPageBytes,
            /*row_bytes=*/kPageBytes,
            /*source_stride_bytes=*/kPageBytes,
        });
        layout.layer_layouts[l].slices.push_back(ComponentSlice{
            /*component=*/1,
            /*source_offset_bytes=*/l * 256,
            /*slice_bytes=*/kPageBytes,
            /*row_bytes=*/256,
            /*source_stride_bytes=*/512,
        });
    }

    constexpr size_t kChunkBytes = 700;  // intentionally unaligned to page/row boundaries
    GatherChunkLayout chunks(layout, kChunkBytes);
    EXPECT_EQ(chunks.total_bytes(), kNumLayers * 2 * kNumPages * kPageBytes);
    EXPECT_EQ(chunks.LayerBytes(0), 2 * kNumPages * kPageBytes);
    EXPECT_EQ(chunks.LayerBytes(1), 2 * kNumPages * kPageBytes);

    for (bool use_vec : {false, true}) {
        if (use_vec && !HostSupportsVectorCopy(true)) continue;
        for (size_t l = 0; l < kNumLayers; ++l) {
            const size_t layer_bytes = chunks.LayerBytes(l);
            std::vector<uint8_t> gathered(layer_bytes, 0);
            const size_t start_chunk = chunks.LayerStartChunk(l);
            const size_t end_chunk = chunks.LayerStartChunk(l + 1);
            for (size_t c = start_chunk; c < end_chunk; ++c) {
                const size_t off = (c - start_chunk) * kChunkBytes;
                const size_t sz = std::min(kChunkBytes, layer_bytes - off);
                CopyGatherChunk(
                    layout, l, off, sz, reinterpret_cast<char*>(gathered.data() + off), use_vec);
            }

            // Build expected output: component 0 pages then component 1 pages.
            std::vector<uint8_t> expected;
            for (size_t p = 0; p < kNumPages; ++p) {
                const auto* base = k_pages[p].data() + l * kPageBytes;
                expected.insert(expected.end(), base, base + kPageBytes);
            }
            for (size_t p = 0; p < kNumPages; ++p) {
                for (size_t tok = 0; tok < 2; ++tok) {
                    const auto* base = v_pages[p].data() + l * 256 + tok * 512;
                    expected.insert(expected.end(), base, base + 256);
                }
            }
            EXPECT_EQ(gathered, expected);
        }
    }
}

TEST(KVGatherTest, StridedVectorRowSizes) {
    // Exercise 64B, 256B, 576B (MLA latent + RoPE), and 300B (non-64B tail) strided rows across
    // unaligned chunk cuts for both scalar and SIMD (AVX-512 / NEON) paths.
    constexpr size_t kRowsPerPage = 5;
    constexpr size_t kNumPages = 3;
    for (const size_t row_bytes : {size_t{64}, size_t{256}, size_t{576}, size_t{300}}) {
        const size_t stride_bytes = row_bytes + 128;
        const size_t slice_bytes = kRowsPerPage * row_bytes;
        const size_t obj_bytes = kRowsPerPage * stride_bytes + 64;

        std::vector<std::vector<uint8_t>> pages(kNumPages, std::vector<uint8_t>(obj_bytes));
        for (size_t p = 0; p < kNumPages; ++p) {
            for (size_t i = 0; i < obj_bytes; ++i) {
                pages[p][i] = static_cast<uint8_t>((p * 73 + i * 19 + row_bytes) & 0xFF);
            }
        }

        GatherLayout layout;
        layout.components.resize(1);
        layout.components[0].object_bytes = obj_bytes;
        for (const auto& p : pages) {
            layout.components[0].addrs.push_back(reinterpret_cast<uint64_t>(p.data()));
        }
        layout.layer_layouts.resize(1);
        layout.layer_layouts[0].slices.push_back(ComponentSlice{
            /*component=*/0,
            /*source_offset_bytes=*/32,
            /*slice_bytes=*/slice_bytes,
            /*row_bytes=*/row_bytes,
            /*source_stride_bytes=*/stride_bytes,
        });

        constexpr size_t kChunkBytes = 701;
        GatherChunkLayout chunks(layout, kChunkBytes);
        const size_t layer_bytes = chunks.LayerBytes(0);

        std::vector<uint8_t> expected;
        expected.reserve(layer_bytes);
        for (size_t p = 0; p < kNumPages; ++p) {
            for (size_t r = 0; r < kRowsPerPage; ++r) {
                const auto* base = pages[p].data() + 32 + r * stride_bytes;
                expected.insert(expected.end(), base, base + row_bytes);
            }
        }

        for (bool use_vec : {false, HostSupportsVectorCopy(true)}) {
            std::vector<uint8_t> gathered(layer_bytes, 0);
            for (size_t c = 0; c < chunks.total_chunks(); ++c) {
                const size_t off = c * kChunkBytes;
                const size_t sz = std::min(kChunkBytes, layer_bytes - off);
                CopyGatherChunk(
                    layout, 0, off, sz, reinterpret_cast<char*>(gathered.data() + off), use_vec);
            }
            EXPECT_EQ(gathered, expected) << "row_bytes=" << row_bytes << " use_vec=" << use_vec;
        }
    }
}

TEST(KVGatherTest, HybridEmptyLayer) {
    // Component 0 (FULL): 4 pages; Component 1 (SWA): 2 pages; Layer 1 has 0 slices.
    std::vector<std::vector<uint8_t>> full_pages(4, std::vector<uint8_t>(256, 0xAA));
    std::vector<std::vector<uint8_t>> swa_pages(2, std::vector<uint8_t>(128, 0xBB));

    GatherLayout layout;
    layout.components.resize(2);
    layout.components[0].object_bytes = 256;
    layout.components[1].object_bytes = 128;
    for (auto& p : full_pages)
        layout.components[0].addrs.push_back(reinterpret_cast<uint64_t>(p.data()));
    for (auto& p : swa_pages)
        layout.components[1].addrs.push_back(reinterpret_cast<uint64_t>(p.data()));

    layout.layer_layouts.resize(3);
    layout.layer_layouts[0].slices.push_back(ComponentSlice{0, 0, 256, 256, 256});
    // layer 1 intentionally empty (0 bytes)
    layout.layer_layouts[2].slices.push_back(ComponentSlice{1, 0, 128, 128, 128});

    GatherChunkLayout chunks(layout, 512);
    EXPECT_EQ(chunks.LayerBytes(0), 1024u);
    EXPECT_EQ(chunks.LayerBytes(1), 0u);
    EXPECT_EQ(chunks.LayerBytes(2), 256u);
    EXPECT_EQ(chunks.total_chunks(), 3u);
    EXPECT_EQ(chunks.LayerForChunk(0), 0u);
    EXPECT_EQ(chunks.LayerForChunk(1), 0u);
    EXPECT_EQ(chunks.LayerForChunk(2), 2u);  // skips empty layer 1
    EXPECT_EQ(chunks.BytesBeforeChunk(2), 1024u);
    EXPECT_EQ(chunks.ChunksWithinBytes(1024), 2u);
}

TEST(KVGatherTest, SliceBoundsOverflow) {
    uint64_t end = 0;
    // Contiguous: offset=64, page_bytes=256, row=256, stride=256 -> end = 320.
    EXPECT_TRUE(MaxSliceEnd(ComponentSlice{0, 64, 256, 256, 256}, &end));
    EXPECT_EQ(end, 320u);

    // Strided 3 full rows: offset=100, page_bytes=300, row=100, stride=400 -> 100 + 2*400 + 100 =
    // 1000.
    EXPECT_TRUE(MaxSliceEnd(ComponentSlice{0, 100, 300, 100, 400}, &end));
    EXPECT_EQ(end, 1000u);

    // Strided with tail: offset=0, page_bytes=250, row=100, stride=400 -> 2*400 + 50 = 850.
    EXPECT_TRUE(MaxSliceEnd(ComponentSlice{0, 0, 250, 100, 400}, &end));
    EXPECT_EQ(end, 850u);

    // Invalid stride < row_bytes.
    EXPECT_FALSE(MaxSliceEnd(ComponentSlice{0, 0, 256, 128, 64}, &end));
    // Overflow.
    EXPECT_FALSE(MaxSliceEnd(
        ComponentSlice{0, std::numeric_limits<uint64_t>::max() - 10, 256, 256, 256}, &end));
}

}  // namespace
}  // namespace rivus
