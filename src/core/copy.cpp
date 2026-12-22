#include "core/copy.h"

#include <algorithm>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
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
#elif defined(__aarch64__)
__attribute__((noinline)) void GatherKV256(
    char* destination, const char* source, size_t count, size_t stride) {
    auto* dst = reinterpret_cast<uint8_t*>(destination);
    const auto* src = reinterpret_cast<const uint8_t*>(source);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* row = src + i * stride;
        if (i + 2 < count) {
            __builtin_prefetch(src + (i + 2) * stride, 0, 0);
            __builtin_prefetch(src + (i + 2) * stride + 128, 0, 0);
        }
        const uint8x16x4_t a = vld1q_u8_x4(row);
        const uint8x16x4_t b = vld1q_u8_x4(row + 64);
        const uint8x16x4_t c = vld1q_u8_x4(row + 128);
        const uint8x16x4_t d = vld1q_u8_x4(row + 192);
        vst1q_u8_x4(dst, a);
        vst1q_u8_x4(dst + 64, b);
        vst1q_u8_x4(dst + 128, c);
        vst1q_u8_x4(dst + 192, d);
        dst += 256;
    }
}

__attribute__((noinline)) void GatherKVNeon(
    char* destination, const char* source, size_t count, size_t row_bytes, size_t stride) {
    auto* dst = reinterpret_cast<uint8_t*>(destination);
    const auto* src = reinterpret_cast<const uint8_t*>(source);
    const size_t full_64 = row_bytes & ~size_t{63};
    const size_t tail = row_bytes - full_64;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* row = src + i * stride;
        if (i + 2 < count) {
            const uint8_t* pf = src + (i + 2) * stride;
            for (size_t off = 0; off < row_bytes; off += 128) {
                __builtin_prefetch(pf + off, 0, 0);
            }
        }
        size_t off = 0;
        for (; off + 256 <= full_64; off += 256) {
            const uint8x16x4_t a = vld1q_u8_x4(row + off);
            const uint8x16x4_t b = vld1q_u8_x4(row + off + 64);
            const uint8x16x4_t c = vld1q_u8_x4(row + off + 128);
            const uint8x16x4_t d = vld1q_u8_x4(row + off + 192);
            vst1q_u8_x4(dst + off, a);
            vst1q_u8_x4(dst + off + 64, b);
            vst1q_u8_x4(dst + off + 128, c);
            vst1q_u8_x4(dst + off + 192, d);
        }
        for (; off < full_64; off += 64) {
            const uint8x16x4_t v = vld1q_u8_x4(row + off);
            vst1q_u8_x4(dst + off, v);
        }
        if (tail != 0) {
            std::memcpy(dst + full_64, row + full_64, tail);
        }
        dst += row_bytes;
    }
}
#endif

void CopyKVRows(char* destination, const char* source, size_t bytes, size_t row_bytes,
    size_t source_stride_bytes, size_t piece_offset, bool vector_copy) {
#if !defined(__x86_64__) && !defined(__aarch64__)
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
#if defined(__x86_64__) || defined(__aarch64__)
        } else if (vector_copy && row_bytes == 256) {
            GatherKV256(destination, source, count, source_stride_bytes);
#endif
#if defined(__aarch64__)
        } else if (vector_copy && row_bytes >= 64 && row_bytes <= 4096) {
            GatherKVNeon(destination, source, count, row_bytes, source_stride_bytes);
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

bool HostSupportsVectorCopy(bool config_enabled) noexcept {
    if (!config_enabled) return false;
#if defined(__x86_64__)
    return __builtin_cpu_supports("avx512f");
#elif defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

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
