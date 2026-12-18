#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rivus {

// A reserved prefix may contain stripes never assigned to busy workers.
// Shrinking must rewind worker cursors so earlier holes are not skipped.
inline void RewindGatherCursors(std::span<uint64_t> next_chunks, uint64_t reserved_chunks) {
    const size_t num_workers = next_chunks.size();
    if (num_workers == 0) return;
    for (size_t worker_index = 0; worker_index < num_workers; ++worker_index) {
        const uint64_t tail_chunk = reserved_chunks +
            (worker_index + num_workers - (reserved_chunks % num_workers)) % num_workers;
        next_chunks[worker_index] = std::min(next_chunks[worker_index], tail_chunk);
    }
}

struct BufferShare {
    uint64_t weight = 0;
    size_t target_blocks = 0;
};

// Guarantees one block per active session (weight > 0), then distributes
// remaining blocks across active sessions proportionally to weight.
inline bool AllocateBufferBlocks(std::span<BufferShare> shares, size_t total_blocks) {
    __extension__ using Uint128 = unsigned __int128;
    size_t active = 0;
    Uint128 total_weight = 0;
    for (auto& share : shares) {
        share.target_blocks = share.weight ? 1 : 0;
        active += share.target_blocks;
        total_weight += share.weight;
    }
    if (active > total_blocks) return false;
    size_t remaining = total_blocks - active;
    const size_t distributable = remaining;
    if (total_weight > 0) {
        for (auto& share : shares) {
            const auto extra = static_cast<size_t>(
                static_cast<Uint128>(distributable) * share.weight / total_weight);
            share.target_blocks += extra;
            remaining -= extra;
        }
    }
    for (auto& share : shares) {
        if (remaining > 0 && share.weight > 0) {
            ++share.target_blocks;
            --remaining;
        }
    }
    return true;
}

struct PoolGeometry {
    size_t pool_chunks = 0;
    size_t chunks_per_block = 0;
    size_t chunk_bytes = 0;
};

// Single-process, per-rail LLC-bounded gather buffer pool dynamically shared
// across concurrent sessions on the same NIC rail.
class GatherBufferPool {
    friend class GatherBuffer;

public:
    explicit GatherBufferPool(PoolGeometry geometry, void* data = nullptr)
        : chunks_per_block_(geometry.chunks_per_block),
          total_blocks_(
              geometry.chunks_per_block ? geometry.pool_chunks / geometry.chunks_per_block : 0),
          free_block_ids_(total_blocks_),
          free_count_(total_blocks_),
          chunk_bytes_(geometry.chunk_bytes),
          data_(static_cast<char*>(data)) {
        assert(chunks_per_block_ > 0 && total_blocks_ > 0 &&
            geometry.pool_chunks % chunks_per_block_ == 0);
        for (size_t block = 0; block < total_blocks_; ++block) {
            free_block_ids_[block] = static_cast<int>(block);
        }
    }

    int Take() {
        if (free_count_ == 0) return -1;
        const int block = free_block_ids_[take_index_];
        take_index_ = (take_index_ + 1) % total_blocks_;
        --free_count_;
        return block;
    }

    void Return(int block, bool at_front = false) {
        assert(block >= 0 && static_cast<size_t>(block) < total_blocks_);
        assert(free_count_ < total_blocks_);
        if (at_front) {
            take_index_ = (take_index_ + total_blocks_ - 1) % total_blocks_;
            free_block_ids_[take_index_] = block;
        } else {
            free_block_ids_[return_index_] = block;
            return_index_ = (return_index_ + 1) % total_blocks_;
        }
        ++free_count_;
        // When the entire pool is idle, restore canonical 0..N-1 order so future sessions get
        // physically contiguous blocks for multi-chunk RDMA WRITE coalescing.
        if (free_count_ == total_blocks_) {
            take_index_ = return_index_ = 0;
            for (size_t index = 0; index < total_blocks_; ++index) {
                free_block_ids_[index] = static_cast<int>(index);
            }
        }
    }

    size_t chunks_per_block() const noexcept { return chunks_per_block_; }
    size_t total_blocks() const noexcept { return total_blocks_; }
    size_t free_blocks() const noexcept { return free_count_; }
    size_t chunk_bytes() const noexcept { return chunk_bytes_; }
    size_t capacity_chunks() const noexcept { return total_blocks_ * chunks_per_block_; }

private:
    size_t chunks_per_block_ = 0;
    size_t total_blocks_ = 0;
    std::vector<int> free_block_ids_;
    size_t take_index_ = 0;
    size_t return_index_ = 0;
    size_t free_count_ = 0;
    size_t chunk_bytes_ = 0;
    char* data_ = nullptr;
};

// Per-session sliding gather buffer backed by physical blocks borrowed from a GatherBufferPool.
class GatherBuffer {
public:
    struct alignas(64) ChunkSlot {
        std::atomic<uint64_t> done{0};
    };

    explicit GatherBuffer(GatherBufferPool& pool)
        : pool_(pool),
          blocks_(pool.total_blocks()),
          chunk_slots_(pool.capacity_chunks()),
          idle_blocks_(pool.total_blocks()) {
        for (auto& block : blocks_) {
            block.store(-1, std::memory_order_relaxed);
        }
    }

    ~GatherBuffer() { ReleaseAll(); }

    GatherBuffer(const GatherBuffer&) = delete;
    GatherBuffer& operator=(const GatherBuffer&) = delete;

    size_t capacity_chunks() const noexcept { return pool_.capacity_chunks(); }

    void MarkGathered(uint64_t chunk) {
        chunk_slots_[chunk % capacity_chunks()].done.store(chunk + 1, std::memory_order_release);
    }

    bool IsGathered(uint64_t chunk) const {
        return chunk_slots_[chunk % capacity_chunks()].done.load(std::memory_order_acquire) ==
            chunk + 1;
    }

    void* ChunkData(uint64_t chunk) const {
        return pool_.data_ + PhysicalChunk(chunk) * pool_.chunk_bytes_;
    }

    void Cancel() { cancelled_.store(true, std::memory_order_release); }
    bool IsCancelled() const { return cancelled_.load(std::memory_order_acquire); }

    size_t target_blocks() const noexcept { return target_blocks_; }
    void SetTargetBlocks(size_t target_blocks) noexcept { target_blocks_ = target_blocks; }
    size_t owned_blocks() const noexcept { return owned_blocks_; }
    size_t peak_blocks() const noexcept { return peak_blocks_; }

    // Reserves physical blocks up to chunk_limit and returns the new reserved chunk count.
    uint64_t Reserve(uint64_t reserved_chunks, uint64_t chunk_limit) {
        chunk_limit = std::min<uint64_t>(
            chunk_limit, (released_blocks_ + blocks_.size()) * pool_.chunks_per_block_);
        while (reserved_chunks < chunk_limit) {
            const uint64_t logical_block = reserved_chunks / pool_.chunks_per_block_;
            auto& entry = blocks_[logical_block % blocks_.size()];
            if (entry.load(std::memory_order_relaxed) < 0) {
                if (owned_blocks_ > target_blocks_) break;
                int physical_block = -1;
                if (idle_count_ > 0) {
                    physical_block = idle_blocks_[idle_head_];
                    idle_head_ = (idle_head_ + 1) % idle_blocks_.size();
                    --idle_count_;
                } else {
                    if (owned_blocks_ >= target_blocks_) break;
                    physical_block = pool_.Take();
                    if (physical_block >= 0) {
                        peak_blocks_ = std::max(peak_blocks_, ++owned_blocks_);
                    }
                }
                if (physical_block < 0) break;
                entry.store(physical_block, std::memory_order_release);
            }
            reserved_chunks =
                std::min<uint64_t>(chunk_limit, (logical_block + 1) * pool_.chunks_per_block_);
        }
        return reserved_chunks;
    }

    // Reclaims blocks whose chunks have all completed DMA.
    void ReleaseCompleted(uint64_t completed_chunks, uint64_t total_chunks) {
        while (released_blocks_ * pool_.chunks_per_block_ < total_chunks &&
            std::min<uint64_t>((released_blocks_ + 1) * pool_.chunks_per_block_, total_chunks) <=
                completed_chunks) {
            auto& entry = blocks_[released_blocks_ % blocks_.size()];
            const int physical_block = entry.exchange(-1, std::memory_order_acq_rel);
            assert(physical_block >= 0);
            if (owned_blocks_ > target_blocks_ || completed_chunks == total_chunks) {
                pool_.Return(physical_block);
                --owned_blocks_;
            } else {
                // Keep recently completed blocks hot in L3 for this session's working set.
                idle_blocks_[(idle_head_ + idle_count_) % idle_blocks_.size()] = physical_block;
                ++idle_count_;
            }
            ++released_blocks_;
        }
        if (completed_chunks == total_chunks) {
            ReturnIdleBlocks(0);
        }
    }

    // Returns all physical blocks owned by this buffer back to the pool.
    void ReleaseAll() {
        for (auto& entry : blocks_) {
            const int physical_block = entry.exchange(-1, std::memory_order_acq_rel);
            if (physical_block >= 0) {
                pool_.Return(physical_block);
                --owned_blocks_;
            }
        }
        ReturnIdleBlocks(0);
        assert(owned_blocks_ == 0);
    }

    // Discards unsubmitted tail blocks after gather workers have drained so another
    // session can claim them immediately when target_blocks_ shrinks.
    uint64_t TrimTail(uint64_t reserved_chunks, uint64_t submitted_chunks) {
        ReturnIdleBlocks(target_blocks_);
        const uint64_t old_reserved = reserved_chunks;
        while (owned_blocks_ > target_blocks_ && reserved_chunks > 0) {
            const uint64_t logical_block = (reserved_chunks - 1) / pool_.chunks_per_block_;
            const uint64_t first_chunk = logical_block * pool_.chunks_per_block_;
            if (first_chunk < submitted_chunks || logical_block < released_blocks_) {
                break;
            }
            auto& entry = blocks_[logical_block % blocks_.size()];
            const int physical_block = entry.exchange(-1, std::memory_order_acq_rel);
            assert(physical_block >= 0);
            // Return tail blocks to front to preserve physical contiguity.
            pool_.Return(physical_block, /*at_front=*/true);
            --owned_blocks_;
            reserved_chunks = first_chunk;
        }
        for (uint64_t chunk = reserved_chunks; chunk < old_reserved; ++chunk) {
            chunk_slots_[chunk % capacity_chunks()].done.store(0, std::memory_order_relaxed);
        }
        return reserved_chunks;
    }

    size_t PhysicalChunk(uint64_t chunk_index) const {
        const int physical_block =
            blocks_[chunk_index / pool_.chunks_per_block_ % blocks_.size()].load(
                std::memory_order_acquire);
        assert(physical_block >= 0);
        return static_cast<size_t>(physical_block) * pool_.chunks_per_block_ +
            chunk_index % pool_.chunks_per_block_;
    }

    size_t ContiguousChunks(uint64_t first_chunk, size_t max_chunks) const {
        size_t contiguous = std::min<size_t>(
            max_chunks, pool_.chunks_per_block_ - first_chunk % pool_.chunks_per_block_);
        while (contiguous < max_chunks) {
            if (PhysicalChunk(first_chunk + contiguous) !=
                PhysicalChunk(first_chunk) + contiguous) {
                break;
            }
            contiguous += std::min(pool_.chunks_per_block_, max_chunks - contiguous);
        }
        return contiguous;
    }

private:
    void ReturnIdleBlocks(size_t keep_owned) {
        while (idle_count_ > 0 && owned_blocks_ > keep_owned) {
            pool_.Return(idle_blocks_[idle_head_]);
            idle_head_ = (idle_head_ + 1) % idle_blocks_.size();
            --idle_count_;
            --owned_blocks_;
        }
    }

    GatherBufferPool& pool_;

    // Shared between the rail runner thread and gather worker threads (atomic).
    std::vector<std::atomic<int>> blocks_;
    std::vector<ChunkSlot> chunk_slots_;
    std::atomic<bool> cancelled_{false};

    // Accessed exclusively by the rail runner thread.
    size_t target_blocks_ = 0;
    size_t owned_blocks_ = 0;
    size_t peak_blocks_ = 0;
    std::vector<int> idle_blocks_;
    size_t idle_head_ = 0;
    size_t idle_count_ = 0;
    uint64_t released_blocks_ = 0;
};

}  // namespace rivus
