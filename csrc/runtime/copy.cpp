#include "runtime/copy.h"

#include <algorithm>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace rivus {
namespace {

#if defined(__x86_64__)
__attribute__((target("avx512f"), noinline)) void GatherKV256(
    char* destination, const char* source, size_t count, size_t stride) {
    for (size_t i = 0; i < count; ++i) {
        const char* row = source + i * stride;
        const auto a = _mm512_loadu_si512(row);
        const auto b = _mm512_loadu_si512(row + 64);
        const auto c = _mm512_loadu_si512(row + 128);
        const auto d = _mm512_loadu_si512(row + 192);
        asm volatile("" ::: "memory");
        _mm512_storeu_si512(destination, a);
        _mm512_storeu_si512(destination + 64, b);
        _mm512_storeu_si512(destination + 128, c);
        _mm512_storeu_si512(destination + 192, d);
        destination += 256;
    }
}
#endif

void CopyKVRows(char* destination, const char* source, size_t bytes, size_t row_bytes,
    size_t source_stride_bytes, size_t piece_offset, bool vector_copy) {
#if !defined(__x86_64__)
    (void)vector_copy;
#endif
    source += (piece_offset / row_bytes) * source_stride_bytes;
    const size_t intra = piece_offset % row_bytes;
    if (intra != 0) {
        const size_t head = std::min(bytes, row_bytes - intra);
        std::memcpy(destination, source + intra, head);
        destination += head;
        bytes -= head;
        if (bytes == 0) return;
        source += source_stride_bytes;
    }
    const size_t count = bytes / row_bytes;
    if (count != 0) {
        if (count == 1 || source_stride_bytes == row_bytes) {
            std::memcpy(destination, source, count * row_bytes);
#if defined(__x86_64__)
        } else if (vector_copy && row_bytes == 256) {
            GatherKV256(destination, source, count, source_stride_bytes);
#endif
        } else {
            for (size_t i = 0; i < count; ++i) {
                std::memcpy(
                    destination + i * row_bytes, source + i * source_stride_bytes, row_bytes);
            }
        }
        destination += count * row_bytes;
        bytes -= count * row_bytes;
        if (bytes == 0) return;
        source += count * source_stride_bytes;
    }
    if (bytes != 0) {
        std::memcpy(destination, source, bytes);
    }
}

}  // namespace

void CopyGatherChunk(const GatherLayout& layout, size_t layer, size_t offset, size_t bytes,
    char* destination, bool vector_copy) {
    for (const auto& slice : layout.layer_layouts[layer].slices) {
        const size_t pages = layout.ComponentPageCount(slice.component);
        const size_t slice_bytes = static_cast<size_t>(slice.slice_bytes);
        const size_t region_bytes = pages * slice_bytes;
        if (offset >= region_bytes) {
            offset -= region_bytes;
            continue;
        }
        size_t page = offset / slice_bytes;
        size_t piece_offset = offset % slice_bytes;
        while (bytes != 0 && page < pages) {
            const auto* source =
                reinterpret_cast<const char*>(layout.components[slice.component].addrs[page]);
            const size_t size = std::min(bytes, slice_bytes - piece_offset);
            CopyKVRows(destination, source + slice.source_offset_bytes, size,
                static_cast<size_t>(slice.row_bytes),
                static_cast<size_t>(slice.source_stride_bytes), piece_offset, vector_copy);
            destination += size;
            bytes -= size;
            piece_offset = 0;
            ++page;
        }
        if (bytes == 0) return;
        offset = 0;
    }
}

}  // namespace rivus
