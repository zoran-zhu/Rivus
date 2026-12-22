#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "rivus/protocol.h"

namespace rivus {

inline bool IsValidSliceGeometry(const ComponentSlice& slice) noexcept {
    return slice.slice_bytes != 0 && slice.row_bytes != 0 &&
        slice.source_stride_bytes >= slice.row_bytes;
}

// Precomputes per-layer byte and chunk prefix sums over a GatherLayout.
class GatherChunkLayout {
public:
    GatherChunkLayout() = default;

    GatherChunkLayout(const GatherLayout& layout, size_t chunk_bytes)
        : chunk_bytes_(chunk_bytes), num_layers_(layout.num_layers()) {
        if (chunk_bytes == 0 || num_layers_ == 0) {
            throw std::invalid_argument("invalid gather dimensions");
        }
        layer_byte_offsets_.reserve(num_layers_ + 1);
        layer_chunk_offsets_.reserve(num_layers_ + 1);
        layer_byte_offsets_.push_back(0);
        layer_chunk_offsets_.push_back(0);

        for (const auto& layer : layout.layer_layouts) {
            size_t layer_bytes = 0;
            for (const auto& slice : layer.slices) {
                if (slice.component >= layout.components.size()) {
                    throw std::invalid_argument("slice component index out of range");
                }
                if (!IsValidSliceGeometry(slice)) {
                    throw std::invalid_argument("invalid slice geometry");
                }
                const size_t pages = layout.ComponentPageCount(slice.component);
                layer_bytes = CheckedAdd(
                    layer_bytes, CheckedMultiply(pages, static_cast<size_t>(slice.slice_bytes)));
            }
            const size_t chunks = layer_bytes ? (layer_bytes - 1) / chunk_bytes + 1 : 0;
            total_bytes_ = CheckedAdd(total_bytes_, layer_bytes);
            total_chunks_ = CheckedAdd(total_chunks_, chunks);
            layer_byte_offsets_.push_back(total_bytes_);
            layer_chunk_offsets_.push_back(total_chunks_);
            max_layer_bytes_ = std::max(max_layer_bytes_, layer_bytes);
        }
        if (total_bytes_ == 0) {
            throw std::invalid_argument("empty gather payload");
        }
    }

    size_t chunk_bytes() const noexcept { return chunk_bytes_; }
    size_t num_layers() const noexcept { return num_layers_; }
    size_t total_chunks() const noexcept { return total_chunks_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t max_layer_bytes() const noexcept { return max_layer_bytes_; }

    size_t LayerForChunk(size_t chunk) const { return LayerBound(layer_chunk_offsets_, chunk); }

    size_t LayerStartChunk(size_t layer) const { return layer_chunk_offsets_[layer]; }

    size_t LayerBytes(size_t layer) const {
        return layer_byte_offsets_[layer + 1] - layer_byte_offsets_[layer];
    }

    size_t BytesBeforeChunk(size_t chunk) const {
        if (chunk >= total_chunks_) return total_bytes_;
        const size_t layer = LayerForChunk(chunk);
        return layer_byte_offsets_[layer] + (chunk - LayerStartChunk(layer)) * chunk_bytes_;
    }

    size_t ChunksWithinBytes(size_t bytes) const {
        if (bytes >= total_bytes_) return total_chunks_;
        const size_t layer = LayerBound(layer_byte_offsets_, bytes);
        return layer_chunk_offsets_[layer] + (bytes - layer_byte_offsets_[layer]) / chunk_bytes_;
    }

private:
    static size_t LayerBound(const std::vector<size_t>& offsets, size_t value) {
        return static_cast<size_t>(
            std::upper_bound(offsets.begin(), offsets.end(), value) - offsets.begin() - 1);
    }
    static size_t CheckedMultiply(size_t left, size_t right) {
        if (right != 0 && left > std::numeric_limits<size_t>::max() / right) {
            throw std::overflow_error("gather payload is too large");
        }
        return left * right;
    }

    static size_t CheckedAdd(size_t left, size_t right) {
        if (left > std::numeric_limits<size_t>::max() - right) {
            throw std::overflow_error("gather payload is too large");
        }
        return left + right;
    }

    size_t chunk_bytes_ = 0;
    size_t num_layers_ = 0;
    size_t total_chunks_ = 0;
    size_t total_bytes_ = 0;
    size_t max_layer_bytes_ = 0;
    std::vector<size_t> layer_byte_offsets_;
    std::vector<size_t> layer_chunk_offsets_;
};

// Computes the maximum source byte offset accessed by `slice` within a page object.
// Returns false on integer overflow or invalid geometry.
inline bool MaxSliceEnd(const ComponentSlice& slice, uint64_t* end_offset) noexcept {
    if (!IsValidSliceGeometry(slice)) {
        return false;
    }
    const uint64_t num_rows = (slice.slice_bytes - 1) / slice.row_bytes + 1;
    const uint64_t gaps = num_rows - 1;
    const uint64_t last_row_bytes = slice.slice_bytes - gaps * slice.row_bytes;
    if (gaps > 0 && slice.source_stride_bytes > std::numeric_limits<uint64_t>::max() / gaps) {
        return false;
    }
    const uint64_t prefix = gaps * slice.source_stride_bytes;
    if (prefix > std::numeric_limits<uint64_t>::max() - last_row_bytes) {
        return false;
    }
    const uint64_t span = prefix + last_row_bytes;
    if (slice.source_offset_bytes > std::numeric_limits<uint64_t>::max() - span) {
        return false;
    }
    *end_offset = slice.source_offset_bytes + span;
    return true;
}

// Returns true when vector copy is enabled in config and supported on the host CPU
// (AVX-512 on x86_64, NEON on aarch64).
bool HostSupportsVectorCopy(bool config_enabled) noexcept;

// Copies [offset, offset + bytes) of `layer` from scattered page addresses into `destination`.
void CopyGatherChunk(const GatherLayout& layout, size_t layer, size_t offset, size_t bytes,
    char* destination, bool vector_copy);

}  // namespace rivus
