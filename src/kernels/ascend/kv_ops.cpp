#include <cstdint>

#include "kernel_operator.h"

namespace {

constexpr uint32_t kBufferNum = 2;
constexpr uint32_t kUBAlignBytes = 32;
constexpr uint32_t kFlagBlockU64 = kUBAlignBytes / static_cast<uint32_t>(sizeof(uint64_t));
constexpr uint32_t kFlagUBBytes = 64U;
constexpr uint32_t kTileBytes = 64U * 1024U;
constexpr uint32_t kIdxBatchPages = 16U;
constexpr uint32_t kIdxUBElems = 1024U;
constexpr uint32_t kIdxBufBytes = kIdxUBElems * static_cast<uint32_t>(sizeof(int64_t));
constexpr uint32_t kPtrUBElems = 256U;
constexpr uint32_t kPtrBufBytes = kPtrUBElems * static_cast<uint32_t>(sizeof(uint64_t));
constexpr uint64_t kMaxBulkPtrRegions = 8ULL;
constexpr uint64_t kRegionMetaCols = 5ULL;
constexpr uint64_t kDstTableCols = 2ULL;
constexpr uint64_t kVec16AlignBytes = 16ULL;
constexpr int64_t kSkipPage = -2;
constexpr int64_t kNonContigPage = -1;
// Matches rivus::kDoorbellError (INT64_MAX) in include/rivus/protocol.h.
constexpr uint64_t kDoorbellError = 0x7FFFFFFFFFFFFFFFULL;

__aicore__ inline uint64_t DivCeil(uint64_t num, uint64_t den) { return (num + den - 1ULL) / den; }

__aicore__ inline uint32_t Pow2Shift(uint64_t val) {
    uint32_t shift = 0;
    while (val > 1ULL) {
        val >>= 1U;
        ++shift;
    }
    return shift;
}

__aicore__ inline uint64_t DivideIndex(
    uint64_t value, uint64_t divisor, bool is_pow2, uint32_t shift) {
    if (divisor == 1ULL) return value;
    if (is_pow2) return value >> shift;
    return value / divisor;
}

template <AscendC::HardEvent kEvent>
__aicore__ inline void SyncHardEvent() {
    const event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(kEvent));
    AscendC::SetFlag<kEvent>(ev);
    AscendC::WaitFlag<kEvent>(ev);
}

__aicore__ inline bool Is32BAligned(uint64_t addr, uint32_t len_bytes) {
    return ((addr & (kUBAlignBytes - 1U)) == 0U) && ((len_bytes & (kUBAlignBytes - 1U)) == 0U);
}

// Copies GM -> UB via 32B DataCopy when aligned and byte-granular DataCopyPad otherwise.
__aicore__ inline void CopyGMToUB(
    const AscendC::LocalTensor<uint8_t>& ub, __gm__ uint8_t* src_ptr, uint32_t len_bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src_ptr, len_bytes);
    if (Is32BAligned(reinterpret_cast<uint64_t>(src_ptr), len_bytes)) {
        AscendC::DataCopy(ub, gm, len_bytes);
    } else {
        AscendC::DataCopyExtParams copy_params{1, len_bytes, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> pad_params{false, 0, 0, 0};
        AscendC::DataCopyPad(ub, gm, copy_params, pad_params);
    }
}

__aicore__ inline void CopyUBToGM(
    __gm__ uint8_t* dst_ptr, const AscendC::LocalTensor<uint8_t>& ub, uint32_t len_bytes) {
    AscendC::GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst_ptr, len_bytes);
    if (Is32BAligned(reinterpret_cast<uint64_t>(dst_ptr), len_bytes)) {
        AscendC::DataCopy(gm, ub, len_bytes);
    } else {
        AscendC::DataCopyExtParams copy_params{1, len_bytes, 0, 0, 0};
        AscendC::DataCopyPad(gm, ub, copy_params);
    }
}

template <typename QueType>
__aicore__ inline void CopyTileGMToGM(
    QueType& copy_q, __gm__ uint8_t* dst_ptr, __gm__ uint8_t* src_ptr, uint32_t len_bytes) {
    AscendC::LocalTensor<uint8_t> ub = copy_q.template AllocTensor<uint8_t>();
    CopyGMToUB(ub, src_ptr, len_bytes);
    copy_q.EnQue(ub);
    ub = copy_q.template DeQue<uint8_t>();
    CopyUBToGM(dst_ptr, ub, len_bytes);
    copy_q.FreeTensor(ub);
}

// Streams [src_ptr, src_ptr + total_bytes) -> [dst_ptr, dst_ptr + total_bytes) through a
// double-buffered UB queue so MTE2 and MTE3 overlap on multi-tile pages.
template <typename QueType>
__aicore__ inline void CopyRangeGMToGM(
    QueType& copy_q, __gm__ uint8_t* dst_ptr, __gm__ uint8_t* src_ptr, uint64_t total_bytes) {
    for (uint64_t off = 0; off < total_bytes; off += kTileBytes) {
        const uint64_t rem = total_bytes - off;
        const uint32_t len_bytes = (rem > kTileBytes) ? kTileBytes : static_cast<uint32_t>(rem);
        CopyTileGMToGM(copy_q, dst_ptr + off, src_ptr + off, len_bytes);
    }
}

// Zero-fills [dst_ptr, dst_ptr + total_bytes) where total_bytes is a multiple of 4.
template <typename QueType>
__aicore__ inline void ZeroRangeGM(QueType& copy_q, __gm__ uint8_t* dst_ptr, uint64_t total_bytes) {
    for (uint64_t off = 0; off < total_bytes; off += kTileBytes) {
        const uint64_t rem = total_bytes - off;
        const uint32_t len_bytes = (rem > kTileBytes) ? kTileBytes : static_cast<uint32_t>(rem);
        const uint32_t aligned_len = (len_bytes + kUBAlignBytes - 1U) & ~(kUBAlignBytes - 1U);
        AscendC::LocalTensor<uint8_t> ub = copy_q.template AllocTensor<uint8_t>();
        // Drain any prior MTE3 read on this recycled UB slot before PIPE_V overwrites it.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Duplicate<int32_t>(
            ub.ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(aligned_len / sizeof(int32_t)));
        AscendC::PipeBarrier<PIPE_ALL>();
        CopyUBToGM(dst_ptr + off, ub, len_bytes);
        AscendC::PipeBarrier<PIPE_ALL>();
        copy_q.FreeTensor(ub);
    }
}

// Reads a 32B-aligned uint64_t flag via UB DataCopy to bypass the AI Core scalar cache.
__aicore__ inline bool ReadFlagNonZero(
    AscendC::LocalTensor<uint64_t>& flag_ub, __gm__ uint64_t* flag_ptr) {
    if (flag_ptr == nullptr) return false;
    AscendC::GlobalTensor<uint64_t> flag_gm;
    flag_gm.SetGlobalBuffer(flag_ptr, kFlagBlockU64);
    AscendC::DataCopy(flag_ub, flag_gm, kFlagBlockU64);
    AscendC::PipeBarrier<PIPE_ALL>();
    return flag_ub.GetValue(0) != 0ULL;
}

__aicore__ inline bool IsDeviceAborted(__gm__ uint64_t* abort_flag) {
    if (abort_flag == nullptr) return false;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> q;
    pipe.InitBuffer(q, 1, kFlagUBBytes);
    AscendC::LocalTensor<uint64_t> ub = q.AllocTensor<uint64_t>();
    const bool aborted = ReadFlagNonZero(ub, abort_flag);
    q.FreeTensor(ub);
    return aborted;
}

__aicore__ inline void WriteU64ToGM(
    AscendC::LocalTensor<uint64_t>& ub, __gm__ uint64_t* dst_ptr, uint64_t value) {
    ub.SetValue(0, value);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<uint8_t> dst_gm;
    dst_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst_ptr), sizeof(uint64_t));
    AscendC::DataCopyExtParams copy_params{1, sizeof(uint64_t), 0, 0, 0};
    AscendC::DataCopyPad(dst_gm, ub.ReinterpretCast<uint8_t>(), copy_params);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void WriteU64StridedGM(
    GM_ADDR dst, uint64_t stride_u64, uint64_t offset_u64, uint64_t count, uint64_t value) {
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, kFlagUBBytes);
    AscendC::LocalTensor<uint64_t> ub = q.AllocTensor<uint64_t>();
    ub.SetValue(0, value);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::LocalTensor<uint8_t> ub_bytes = ub.ReinterpretCast<uint8_t>();
    AscendC::DataCopyExtParams copy_params{1, sizeof(uint64_t), 0, 0, 0};
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t byte_off = (i * stride_u64 + offset_u64) * sizeof(uint64_t);
        AscendC::GlobalTensor<uint8_t> dst_gm;
        dst_gm.SetGlobalBuffer(dst + byte_off, sizeof(uint64_t));
        AscendC::DataCopyPad(dst_gm, ub_bytes, copy_params);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    q.FreeTensor(ub);
}

// Polls `num_sources` 32B-aligned doorbell slots until >= target; records abort_flag = 1 on error.
__aicore__ inline void PollDoorbellsAndAbort(GM_ADDR flags_base, uint64_t flag_stride_u64,
    uint64_t num_sources, uint64_t slot_idx, uint64_t target, __gm__ uint64_t* abort_flag) {
    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, kFlagUBBytes);
    AscendC::LocalTensor<uint64_t> ub = q.AllocTensor<uint64_t>();
    const uint64_t aligned_slot_off = (slot_idx & ~3ULL) * sizeof(uint64_t);
    const uint32_t lane = static_cast<uint32_t>(slot_idx & 3ULL);
    bool saw_error = false;
    for (uint64_t s = 0; s < num_sources; ++s) {
        const uint64_t row_off = s * flag_stride_u64 * sizeof(uint64_t);
        AscendC::GlobalTensor<uint64_t> flag_gm;
        flag_gm.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t*>(flags_base + row_off + aligned_slot_off),
            kFlagBlockU64);
        uint64_t observed = 0;
        while (true) {
            AscendC::DataCopy(ub, flag_gm, kFlagBlockU64);
            AscendC::PipeBarrier<PIPE_ALL>();
            observed = ub.GetValue(lane);
            if (observed >= target) break;
        }
        if (observed == kDoorbellError) {
            saw_error = true;
            break;
        }
    }
    if (saw_error && abort_flag != nullptr) {
        WriteU64ToGM(ub, abort_flag, 1ULL);
    }
    q.FreeTensor(ub);
}

// Checks whether a page's `rows_per_page` destination rows are contiguous in either UB or GM.
template <typename TensorT, typename IndexT>
__aicore__ inline bool IsPageContiguous(const TensorT& indices, IndexT base, uint64_t rows_per_page,
    uint64_t index_divisor, bool div_is_pow2, uint32_t div_shift, uint64_t& first_row_out) {
    const int64_t raw0 = indices.GetValue(base);
    if (raw0 < 0) return false;
    if (index_divisor == 1ULL) {
        first_row_out = static_cast<uint64_t>(raw0);
        if (rows_per_page <= 1ULL) return true;
        const IndexT last_r = static_cast<IndexT>(rows_per_page - 1ULL);
        if (indices.GetValue(base + last_r) != raw0 + static_cast<int64_t>(last_r)) return false;
        int64_t expected = raw0 + 1;
        for (IndexT r = 1; r < last_r; ++r, ++expected) {
            if (indices.GetValue(base + r) != expected) return false;
        }
        return true;
    }
    first_row_out = DivideIndex(static_cast<uint64_t>(raw0), index_divisor, div_is_pow2, div_shift);
    for (uint64_t r = 1; r < rows_per_page; ++r) {
        const int64_t v = indices.GetValue(base + static_cast<IndexT>(r * index_divisor));
        if (v < 0 ||
            DivideIndex(static_cast<uint64_t>(v), index_divisor, div_is_pow2, div_shift) !=
                first_row_out + r) {
            return false;
        }
    }
    return true;
}

class GatherPagedToContiguousOp {
public:
    __aicore__ inline void Init(__gm__ uint64_t* src_buf_ptrs, __gm__ int64_t* src_page_ids,
        __gm__ uint8_t* dst_contiguous, uint64_t num_pages, uint64_t num_layers,
        uint64_t full_page_bytes, uint64_t shard_bytes, uint64_t shard_index) {
        src_buf_ptrs_.SetGlobalBuffer(src_buf_ptrs, num_layers);
        src_page_ids_.SetGlobalBuffer(src_page_ids, num_pages);
        dst_base_ = dst_contiguous;
        num_pages_ = num_pages;
        num_layers_ = num_layers;
        full_page_bytes_ = full_page_bytes;
        shard_bytes_ = shard_bytes;
        if (shard_bytes_ > 0 && shard_index < DivCeil(full_page_bytes_, shard_bytes_)) {
            shard_base_bytes_ = shard_index * shard_bytes_;
            const uint64_t rem = full_page_bytes_ - shard_base_bytes_;
            valid_bytes_ = (rem < shard_bytes_) ? rem : shard_bytes_;
        } else {
            shard_base_bytes_ = full_page_bytes_;
            valid_bytes_ = 0;
        }
        pipe_.InitBuffer(copy_q_, kBufferNum, kTileBytes);
    }

    __aicore__ inline void Process() {
        const uint64_t block_idx = AscendC::GetBlockIdx();
        const uint64_t block_num = AscendC::GetBlockNum();
        const uint64_t total_tasks = num_pages_ * num_layers_;
        for (uint64_t task = block_idx; task < total_tasks; task += block_num) {
            const uint64_t page = task / num_layers_;
            const uint64_t layer = task % num_layers_;
            const int64_t raw_page = src_page_ids_.GetValue(page);
            if (raw_page < 0) continue;
            const uint64_t src_buf = src_buf_ptrs_.GetValue(layer);
            const uint64_t src_page = static_cast<uint64_t>(raw_page);
            auto* src_ptr = reinterpret_cast<__gm__ uint8_t*>(
                src_buf + src_page * full_page_bytes_ + shard_base_bytes_);
            __gm__ uint8_t* dst_ptr = dst_base_ + task * shard_bytes_;
            if (valid_bytes_ > 0) {
                CopyRangeGMToGM(copy_q_, dst_ptr, src_ptr, valid_bytes_);
            }
            if (valid_bytes_ < shard_bytes_) {
                ZeroRangeGM(copy_q_, dst_ptr + valid_bytes_, shard_bytes_ - valid_bytes_);
            }
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, kBufferNum>
        copy_q_;
    AscendC::GlobalTensor<uint64_t> src_buf_ptrs_;
    AscendC::GlobalTensor<int64_t> src_page_ids_;
    __gm__ uint8_t* dst_base_{nullptr};
    uint64_t num_pages_{0};
    uint64_t num_layers_{0};
    uint64_t full_page_bytes_{0};
    uint64_t shard_bytes_{0};
    uint64_t shard_base_bytes_{0};
    uint64_t valid_bytes_{0};
};

class ScatterContiguousToPagedOp {
public:
    __aicore__ inline void Init(__gm__ uint64_t* dst_buf_ptrs, __gm__ int64_t* dst_page_ids,
        __gm__ uint8_t* src_contiguous, uint64_t num_shards, uint64_t num_pages,
        uint64_t num_layers, uint64_t full_page_bytes, uint64_t shard_bytes,
        uint64_t rank_stride_bytes) {
        dst_buf_ptrs_.SetGlobalBuffer(dst_buf_ptrs, num_layers);
        dst_page_ids_.SetGlobalBuffer(dst_page_ids, num_pages);
        src_base_ = src_contiguous;
        num_shards_ = num_shards;
        num_pages_ = num_pages;
        num_layers_ = num_layers;
        full_page_bytes_ = full_page_bytes;
        shard_bytes_ = shard_bytes;
        rank_stride_bytes_ = rank_stride_bytes;
        pipe_.InitBuffer(copy_q_, kBufferNum, kTileBytes);
    }

    __aicore__ inline void Process() {
        const uint64_t block_idx = AscendC::GetBlockIdx();
        const uint64_t block_num = AscendC::GetBlockNum();
        const uint64_t total_tasks = num_pages_ * num_layers_ * num_shards_;
        for (uint64_t task = block_idx; task < total_tasks; task += block_num) {
            const uint64_t shard = task % num_shards_;
            const uint64_t rem = task / num_shards_;
            const uint64_t layer = rem % num_layers_;
            const uint64_t page = rem / num_layers_;

            if (shard_bytes_ == 0 || shard >= DivCeil(full_page_bytes_, shard_bytes_)) continue;
            const uint64_t dst_shard_off = shard * shard_bytes_;
            const uint64_t remaining = full_page_bytes_ - dst_shard_off;
            const uint64_t copy_bytes = (shard_bytes_ < remaining) ? shard_bytes_ : remaining;

            const int64_t raw_page = dst_page_ids_.GetValue(page);
            if (raw_page < 0) continue;
            const uint64_t dst_buf = dst_buf_ptrs_.GetValue(layer);
            const uint64_t dst_page = static_cast<uint64_t>(raw_page);
            auto* dst_ptr = reinterpret_cast<__gm__ uint8_t*>(
                dst_buf + dst_page * full_page_bytes_ + dst_shard_off);
            __gm__ uint8_t* src_ptr = src_base_ + shard * rank_stride_bytes_ +
                (page * num_layers_ + layer) * shard_bytes_;
            CopyRangeGMToGM(copy_q_, dst_ptr, src_ptr, copy_bytes);
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, kBufferNum>
        copy_q_;
    AscendC::GlobalTensor<uint64_t> dst_buf_ptrs_;
    AscendC::GlobalTensor<int64_t> dst_page_ids_;
    __gm__ uint8_t* src_base_{nullptr};
    uint64_t num_shards_{0};
    uint64_t num_pages_{0};
    uint64_t num_layers_{0};
    uint64_t full_page_bytes_{0};
    uint64_t shard_bytes_{0};
    uint64_t rank_stride_bytes_{0};
};

// Scatters strided ring pages into paged KV pools (matches cuda/kv_ops.cu region_meta [R, 5]
// and dst_index_tables [R, 2] layouts).
class ScatterStridedToPagedOp {
public:
    __aicore__ inline void Init(__gm__ uint64_t* src_page_ptrs, __gm__ int64_t* dst_index_tables,
        __gm__ int64_t* region_meta, uint64_t num_pages_max, uint64_t num_regions,
        uint64_t page_tokens, uint64_t num_shards, uint64_t rank_stride_bytes,
        __gm__ uint64_t* abort_flag, __gm__ uint64_t* contig_flag = nullptr) {
        src_page_ptrs_.SetGlobalBuffer(src_page_ptrs, num_pages_max * num_regions);
        dst_index_tables_.SetGlobalBuffer(dst_index_tables, num_regions * kDstTableCols);
        region_meta_.SetGlobalBuffer(region_meta, num_regions * kRegionMetaCols);
        (void)page_tokens;
        num_pages_max_ = num_pages_max;
        num_regions_ = num_regions;
        num_shards_ = num_shards;
        rank_stride_bytes_ = rank_stride_bytes;
        abort_flag_ = abort_flag;
        contig_flag_ = contig_flag;
        pipe_.InitBuffer(copy_q_, kBufferNum, kTileBytes);
        pipe_.InitBuffer(idx_buf_, kIdxBufBytes);
        pipe_.InitBuffer(ptr_buf_, kPtrBufBytes);
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<uint64_t> flag_ub = idx_buf_.Get<uint64_t>();
        if (ReadFlagNonZero(flag_ub, abort_flag_)) return;
        const bool known_contiguous = ReadFlagNonZero(flag_ub, contig_flag_);

        const uint64_t block_idx = AscendC::GetBlockIdx();
        const uint64_t block_num = AscendC::GetBlockNum();
        AscendC::LocalTensor<int64_t> idx_ub = idx_buf_.Get<int64_t>();
        AscendC::LocalTensor<uint64_t> ptr_ub = ptr_buf_.Get<uint64_t>();
        AscendC::LocalTensor<uint8_t> ptr_ub_bytes = ptr_buf_.Get<uint8_t>();

        for (uint64_t region = 0; region < num_regions_; ++region) {
            const uint64_t meta_off = region * kRegionMetaCols;
            const uint64_t dst_base = static_cast<uint64_t>(region_meta_.GetValue(meta_off + 0));
            const int64_t raw_dst_row_stride = region_meta_.GetValue(meta_off + 1);
            const int64_t raw_row_bytes = region_meta_.GetValue(meta_off + 2);
            const int64_t raw_rows_per_page = region_meta_.GetValue(meta_off + 3);
            const int64_t raw_index_divisor = region_meta_.GetValue(meta_off + 4);

            const uint64_t tbl_off = region * kDstTableCols;
            const uint64_t idx_ptr_val = static_cast<uint64_t>(dst_index_tables_.GetValue(tbl_off));
            const int64_t raw_num_pages = dst_index_tables_.GetValue(tbl_off + 1);
            if (dst_base == 0 || idx_ptr_val == 0 || raw_num_pages <= 0 ||
                raw_dst_row_stride <= 0 || raw_row_bytes <= 0 || raw_rows_per_page <= 0 ||
                raw_index_divisor <= 0) {
                continue;
            }

            uint64_t num_pages = static_cast<uint64_t>(raw_num_pages);
            if (num_pages > num_pages_max_) num_pages = num_pages_max_;

            const uint64_t dst_row_stride = static_cast<uint64_t>(raw_dst_row_stride);
            const uint64_t row_bytes = static_cast<uint64_t>(raw_row_bytes);
            const uint64_t rows_per_page = static_cast<uint64_t>(raw_rows_per_page);
            const uint64_t index_divisor = static_cast<uint64_t>(raw_index_divisor);
            const uint64_t region_page_tokens = rows_per_page * index_divisor;

            // Contiguous page slice per core enables bulk UB DMA for src_page_ptrs and indices.
            const uint64_t pages_per_blk = DivCeil(num_pages, block_num);
            const uint64_t p_start = block_idx * pages_per_blk;
            if (p_start >= num_pages) continue;
            uint64_t p_end = p_start + pages_per_blk;
            if (p_end > num_pages) p_end = num_pages;

            const bool div_is_pow2 = (index_divisor & (index_divisor - 1ULL)) == 0ULL;
            const uint32_t div_shift = div_is_pow2 ? Pow2Shift(index_divisor) : 0U;
            const uint64_t page_bytes = rows_per_page * row_bytes;
            const uint64_t shard_bytes = (num_shards_ > 1)
                ? (DivCeil(page_bytes, num_shards_ * kVec16AlignBytes) * kVec16AlignBytes)
                : 0ULL;

            AscendC::GlobalTensor<int64_t> indices_gm;
            indices_gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ int64_t*>(idx_ptr_val), num_pages * region_page_tokens);

            const bool single_shard_packed = (num_shards_ == 1 && dst_row_stride == row_bytes);
            const bool direct_burst =
                single_shard_packed && (known_contiguous || rows_per_page == 1ULL);

            // Fast path 1: pre-verified contiguous (or single-row) pages with bulk UB pointer load.
            if (direct_burst) {
                const bool bulk_ptr = (num_regions_ <= kMaxBulkPtrRegions);
                const uint64_t batch_cap = bulk_ptr ? kIdxBatchPages : 1ULL;
                auto* ptrs_base = reinterpret_cast<__gm__ uint8_t*>(
                    const_cast<__gm__ uint64_t*>(src_page_ptrs_.GetPhyAddr()));
                for (uint64_t p0 = p_start; p0 < p_end; p0 += batch_cap) {
                    const uint64_t nb = ((p_end - p0) < batch_cap) ? (p_end - p0) : batch_cap;
                    if (bulk_ptr) {
                        const uint32_t ptr_bytes =
                            static_cast<uint32_t>(nb * num_regions_ * sizeof(uint64_t));
                        CopyGMToUB(ptr_ub_bytes, ptrs_base + p0 * num_regions_ * sizeof(uint64_t),
                            ptr_bytes);
                        SyncHardEvent<AscendC::HardEvent::MTE2_S>();
                    }
                    for (uint64_t b = 0; b < nb; ++b) {
                        const uint64_t page = p0 + b;
                        const uint64_t src_addr = bulk_ptr
                            ? ptr_ub.GetValue(static_cast<uint32_t>(b * num_regions_ + region))
                            : src_page_ptrs_.GetValue(page * num_regions_ + region);
                        if (src_addr == 0) continue;
                        const int64_t raw0 = indices_gm.GetValue(page * region_page_tokens);
                        if (raw0 < 0) continue;
                        const uint64_t first_dst_row = DivideIndex(
                            static_cast<uint64_t>(raw0), index_divisor, div_is_pow2, div_shift);
                        auto* dst_ptr = reinterpret_cast<__gm__ uint8_t*>(
                            dst_base + first_dst_row * dst_row_stride);
                        CopyRangeGMToGM(copy_q_, dst_ptr,
                            reinterpret_cast<__gm__ uint8_t*>(src_addr), page_bytes);
                    }
                    if (bulk_ptr) {
                        SyncHardEvent<AscendC::HardEvent::S_MTE2>();
                    }
                }
                continue;
            }

            // Fast path 2: batch index reads into UB and burst-copy contiguous single-tile pages.
            const bool can_bulk_idx = single_shard_packed && (page_bytes <= kTileBytes) &&
                (region_page_tokens <= kIdxUBElems) &&
                (((region_page_tokens * sizeof(int64_t)) & (kUBAlignBytes - 1U)) == 0U) &&
                ((idx_ptr_val & (kUBAlignBytes - 1U)) == 0U);
            if (can_bulk_idx) {
                const uint64_t max_batch = kIdxUBElems / region_page_tokens;
                const uint64_t batch_cap =
                    (max_batch < kIdxBatchPages) ? max_batch : kIdxBatchPages;
                const uint32_t page_bytes_u32 = static_cast<uint32_t>(page_bytes);
                uint64_t batch_src[kIdxBatchPages];
                int64_t batch_dst_row[kIdxBatchPages];

                for (uint64_t p0 = p_start; p0 < p_end; p0 += batch_cap) {
                    const uint64_t nb = ((p_end - p0) < batch_cap) ? (p_end - p0) : batch_cap;
                    AscendC::DataCopy(idx_ub, indices_gm[p0 * region_page_tokens],
                        static_cast<uint32_t>(nb * region_page_tokens));
                    SyncHardEvent<AscendC::HardEvent::MTE2_S>();

                    for (uint64_t b = 0; b < nb; ++b) {
                        const uint64_t page = p0 + b;
                        batch_src[b] = src_page_ptrs_.GetValue(page * num_regions_ + region);
                        if (batch_src[b] == 0) {
                            batch_dst_row[b] = kSkipPage;
                            continue;
                        }
                        uint64_t first = 0;
                        const bool contig =
                            IsPageContiguous(idx_ub, static_cast<uint32_t>(b * region_page_tokens),
                                rows_per_page, index_divisor, div_is_pow2, div_shift, first);
                        batch_dst_row[b] = contig ? static_cast<int64_t>(first) : kNonContigPage;
                    }

                    for (uint64_t b = 0; b < nb; ++b) {
                        if (batch_dst_row[b] == kSkipPage) continue;
                        auto* src_base = reinterpret_cast<__gm__ uint8_t*>(batch_src[b]);
                        if (batch_dst_row[b] >= 0) {
                            auto* dst_ptr = reinterpret_cast<__gm__ uint8_t*>(dst_base +
                                static_cast<uint64_t>(batch_dst_row[b]) * dst_row_stride);
                            CopyTileGMToGM(copy_q_, dst_ptr, src_base, page_bytes_u32);
                        } else {
                            const uint32_t ib = static_cast<uint32_t>(b * region_page_tokens);
                            for (uint64_t r = 0; r < rows_per_page; ++r) {
                                const int64_t raw_idx =
                                    idx_ub.GetValue(ib + static_cast<uint32_t>(r * index_divisor));
                                if (raw_idx < 0) continue;
                                const uint64_t dst_row = DivideIndex(static_cast<uint64_t>(raw_idx),
                                    index_divisor, div_is_pow2, div_shift);
                                auto* dst_ptr = reinterpret_cast<__gm__ uint8_t*>(
                                    dst_base + dst_row * dst_row_stride);
                                CopyRangeGMToGM(
                                    copy_q_, dst_ptr, src_base + r * row_bytes, row_bytes);
                            }
                        }
                    }
                    SyncHardEvent<AscendC::HardEvent::S_MTE2>();
                }
                continue;
            }

            // General fallback: multi-shard, strided destination rows, or large (>64 KiB) pages.
            for (uint64_t page = p_start; page < p_end; ++page) {
                const uint64_t src_addr = src_page_ptrs_.GetValue(page * num_regions_ + region);
                if (src_addr == 0) continue;
                auto* src_base = reinterpret_cast<__gm__ uint8_t*>(src_addr);
                const uint64_t page_idx_base = page * region_page_tokens;

                uint64_t first_dst_row = 0;
                if (single_shard_packed &&
                    IsPageContiguous(indices_gm, page_idx_base, rows_per_page, index_divisor,
                        div_is_pow2, div_shift, first_dst_row)) {
                    auto* dst_ptr = reinterpret_cast<__gm__ uint8_t*>(
                        dst_base + first_dst_row * dst_row_stride);
                    CopyRangeGMToGM(copy_q_, dst_ptr, src_base, page_bytes);
                    continue;
                }

                for (uint64_t r = 0; r < rows_per_page; ++r) {
                    const int64_t raw_idx = indices_gm.GetValue(page_idx_base + r * index_divisor);
                    if (raw_idx < 0) continue;
                    const uint64_t dst_row = DivideIndex(
                        static_cast<uint64_t>(raw_idx), index_divisor, div_is_pow2, div_shift);
                    auto* dst_ptr =
                        reinterpret_cast<__gm__ uint8_t*>(dst_base + dst_row * dst_row_stride);
                    ScatterSingleRow(dst_ptr, src_base, r * row_bytes, row_bytes, shard_bytes);
                }
            }
        }
    }

private:
    __aicore__ inline void ScatterSingleRow(__gm__ uint8_t* dst_ptr, __gm__ uint8_t* src_base,
        uint64_t row_start, uint64_t row_bytes, uint64_t shard_bytes) {
        if (num_shards_ == 1) {
            CopyRangeGMToGM(copy_q_, dst_ptr, src_base + row_start, row_bytes);
            return;
        }
        uint64_t copied = 0;
        while (copied < row_bytes) {
            const uint64_t abs_off = row_start + copied;
            const uint64_t shard = abs_off / shard_bytes;
            const uint64_t in_shard = abs_off - shard * shard_bytes;
            const uint64_t shard_rem = shard_bytes - in_shard;
            const uint64_t row_rem = row_bytes - copied;
            const uint64_t piece = (shard_rem < row_rem) ? shard_rem : row_rem;
            __gm__ uint8_t* piece_src = src_base + shard * rank_stride_bytes_ + in_shard;
            CopyRangeGMToGM(copy_q_, dst_ptr + copied, piece_src, piece);
            copied += piece;
        }
    }

    AscendC::TPipe pipe_;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, kBufferNum>
        copy_q_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idx_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ptr_buf_;
    AscendC::GlobalTensor<uint64_t> src_page_ptrs_;
    AscendC::GlobalTensor<int64_t> dst_index_tables_;
    AscendC::GlobalTensor<int64_t> region_meta_;
    uint64_t num_pages_max_{0};
    uint64_t num_regions_{0};
    uint64_t num_shards_{1};
    uint64_t rank_stride_bytes_{0};
    __gm__ uint64_t* abort_flag_{nullptr};
    __gm__ uint64_t* contig_flag_{nullptr};
};

}  // namespace

extern "C" __global__ __aicore__ void rivus_ascend_gather_paged_to_contiguous_kernel(
    __gm__ uint64_t* src_buf_ptrs, __gm__ int64_t* src_page_ids, __gm__ uint8_t* dst_contiguous,
    uint64_t num_pages, uint64_t num_layers, uint64_t full_page_bytes, uint64_t shard_bytes,
    uint64_t shard_index) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GatherPagedToContiguousOp op;
    op.Init(src_buf_ptrs, src_page_ids, dst_contiguous, num_pages, num_layers, full_page_bytes,
        shard_bytes, shard_index);
    op.Process();
}

extern "C" __global__ __aicore__ void rivus_ascend_scatter_contiguous_to_paged_kernel(
    __gm__ uint64_t* dst_buf_ptrs, __gm__ int64_t* dst_page_ids, __gm__ uint8_t* src_contiguous,
    uint64_t num_shards, uint64_t num_pages, uint64_t num_layers, uint64_t full_page_bytes,
    uint64_t shard_bytes, uint64_t rank_stride_bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScatterContiguousToPagedOp op;
    op.Init(dst_buf_ptrs, dst_page_ids, src_contiguous, num_shards, num_pages, num_layers,
        full_page_bytes, shard_bytes, rank_stride_bytes);
    op.Process();
}

extern "C" __global__ __aicore__ void rivus_ascend_scatter_strided_to_paged_kernel(
    __gm__ uint64_t* src_page_ptrs, __gm__ int64_t* dst_index_tables, __gm__ int64_t* region_meta,
    uint64_t num_pages_max, uint64_t num_regions, uint64_t page_tokens, uint64_t num_shards,
    uint64_t rank_stride_bytes, __gm__ uint64_t* abort_flag, __gm__ uint64_t* contig_flag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScatterStridedToPagedOp op;
    op.Init(src_page_ptrs, dst_index_tables, region_meta, num_pages_max, num_regions, page_tokens,
        num_shards, rank_stride_bytes, abort_flag, contig_flag);
    op.Process();
}

// Sets *contig_flag = 1 iff every region has packed, page-contiguous rows so per-layer scatter
// can burst-copy whole pages from a single index read.
extern "C" __global__ __aicore__ void rivus_ascend_check_contiguous_kernel(
    __gm__ int64_t* dst_index_tables, __gm__ int64_t* region_geometry, uint64_t num_pages_max,
    uint64_t num_regions, uint64_t page_tokens, __gm__ uint64_t* contig_flag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0 || contig_flag == nullptr) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idx_buf;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> out_q;
    pipe.InitBuffer(idx_buf, kIdxBufBytes);
    pipe.InitBuffer(out_q, 1, kFlagUBBytes);

    AscendC::GlobalTensor<int64_t> dst_tables_gm;
    AscendC::GlobalTensor<int64_t> region_geom_gm;
    dst_tables_gm.SetGlobalBuffer(dst_index_tables, num_regions * kDstTableCols);
    region_geom_gm.SetGlobalBuffer(region_geometry, num_regions * kRegionMetaCols);

    (void)page_tokens;
    uint64_t all_contig = 1ULL;
    for (uint64_t region = 0; all_contig != 0ULL && region < num_regions; ++region) {
        const uint64_t meta_off = region * kRegionMetaCols;
        const int64_t raw_dst_row_stride = region_geom_gm.GetValue(meta_off + 1);
        const int64_t raw_row_bytes = region_geom_gm.GetValue(meta_off + 2);
        const int64_t raw_rows_per_page = region_geom_gm.GetValue(meta_off + 3);
        const int64_t raw_index_divisor = region_geom_gm.GetValue(meta_off + 4);
        const uint64_t tbl_off = region * kDstTableCols;
        const uint64_t idx_ptr_val = static_cast<uint64_t>(dst_tables_gm.GetValue(tbl_off));
        const int64_t raw_num_pages = dst_tables_gm.GetValue(tbl_off + 1);
        if (idx_ptr_val == 0 || raw_num_pages <= 0) continue;
        if (raw_dst_row_stride <= 0 || raw_row_bytes <= 0 || raw_rows_per_page <= 0 ||
            raw_index_divisor <= 0 || raw_dst_row_stride != raw_row_bytes) {
            all_contig = 0ULL;
            break;
        }

        uint64_t num_pages = static_cast<uint64_t>(raw_num_pages);
        if (num_pages > num_pages_max) num_pages = num_pages_max;
        const uint64_t rows_per_page = static_cast<uint64_t>(raw_rows_per_page);
        const uint64_t index_divisor = static_cast<uint64_t>(raw_index_divisor);
        if (rows_per_page <= 1ULL) continue;
        const uint64_t region_page_tokens = rows_per_page * index_divisor;

        const bool div_is_pow2 = (index_divisor & (index_divisor - 1ULL)) == 0ULL;
        const uint32_t div_shift = div_is_pow2 ? Pow2Shift(index_divisor) : 0U;
        uint64_t ignored_first = 0;

        if (region_page_tokens <= kIdxUBElems) {
            const uint64_t pages_per_chunk = kIdxUBElems / region_page_tokens;
            AscendC::LocalTensor<uint8_t> idx_u8 = idx_buf.Get<uint8_t>();
            AscendC::LocalTensor<int64_t> idx_i64 = idx_buf.Get<int64_t>();
            for (uint64_t p0 = 0; all_contig != 0ULL && p0 < num_pages; p0 += pages_per_chunk) {
                const uint64_t cnt =
                    (p0 + pages_per_chunk <= num_pages) ? pages_per_chunk : (num_pages - p0);
                const uint32_t copy_bytes =
                    static_cast<uint32_t>(cnt * region_page_tokens * sizeof(int64_t));
                CopyGMToUB(idx_u8,
                    reinterpret_cast<__gm__ uint8_t*>(
                        idx_ptr_val + p0 * region_page_tokens * sizeof(int64_t)),
                    copy_bytes);
                SyncHardEvent<AscendC::HardEvent::MTE2_S>();
                for (uint64_t lp = 0; all_contig != 0ULL && lp < cnt; ++lp) {
                    if (!IsPageContiguous(idx_i64, static_cast<uint32_t>(lp * region_page_tokens),
                            rows_per_page, index_divisor, div_is_pow2, div_shift, ignored_first)) {
                        all_contig = 0ULL;
                    }
                }
                SyncHardEvent<AscendC::HardEvent::S_MTE2>();
            }
            continue;
        }

        AscendC::GlobalTensor<int64_t> indices_gm;
        indices_gm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t*>(idx_ptr_val), num_pages * region_page_tokens);
        for (uint64_t page = 0; all_contig != 0ULL && page < num_pages; ++page) {
            if (!IsPageContiguous(indices_gm, page * region_page_tokens, rows_per_page,
                    index_divisor, div_is_pow2, div_shift, ignored_first)) {
                all_contig = 0ULL;
            }
        }
    }

    AscendC::LocalTensor<uint64_t> out_ub = out_q.AllocTensor<uint64_t>();
    WriteU64ToGM(out_ub, contig_flag, all_contig);
    out_q.FreeTensor(out_ub);
}

// Fused direct-mode (num_shards == 1) wait -> scatter -> credit kernel.
// Each phase scopes its own AscendC::TPipe because GetTPipePtr() is a core singleton.
// `abort_flag` must be non-null whenever multi-source DOORBELL_ERROR propagation is expected.
extern "C" __global__ __aicore__ void rivus_ascend_wait_scatter_credit_kernel(GM_ADDR flags_base,
    uint64_t flag_stride_u64, uint64_t num_sources, uint64_t layer, uint64_t credit_offset_u64,
    uint8_t write_credit, __gm__ uint64_t* src_page_ptrs, __gm__ int64_t* dst_index_tables,
    __gm__ int64_t* region_meta, uint64_t num_pages_max, uint64_t num_regions, uint64_t page_tokens,
    __gm__ uint64_t* abort_flag, __gm__ uint64_t* contig_flag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t block_idx = AscendC::GetBlockIdx();
    const uint64_t block_num = AscendC::GetBlockNum();

    // Phase 1: wait for source doorbells.
    if (block_idx == 0 && num_sources > 0 && !IsDeviceAborted(abort_flag)) {
        PollDoorbellsAndAbort(
            flags_base, flag_stride_u64, num_sources, layer, layer + 1ULL, abort_flag);
    }
    if (block_num > 1) AscendC::SyncAll();

    // Phase 2: scatter pages.
    if (num_pages_max > 0 && num_regions > 0 && src_page_ptrs != nullptr) {
        ScatterStridedToPagedOp op;
        op.Init(src_page_ptrs, dst_index_tables, region_meta, num_pages_max, num_regions,
            page_tokens, /*num_shards=*/1ULL, /*rank_stride_bytes=*/0ULL, abort_flag, contig_flag);
        op.Process();
    }

    // Phase 3: write slot credit (or kDoorbellError on abort).
    if (write_credit != 0 && num_sources > 0) {
        AscendC::PipeBarrier<PIPE_ALL>();
        if (block_num > 1) AscendC::SyncAll();
        if (block_idx == 0) {
            const uint64_t credit_val =
                IsDeviceAborted(abort_flag) ? kDoorbellError : (layer + 1ULL);
            WriteU64StridedGM(
                flags_base, flag_stride_u64, credit_offset_u64, num_sources, credit_val);
        }
    }
}

extern "C" __global__ __aicore__ void rivus_ascend_wait_doorbell_kernel(
    GM_ADDR gm_base, uint64_t slot_idx, uint64_t target, __gm__ uint64_t* abort_flag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) return;
    PollDoorbellsAndAbort(
        gm_base, /*flag_stride_u64=*/0ULL, /*num_sources=*/1ULL, slot_idx, target, abort_flag);
}

// Writes a single uint32_t on stream (fallback for signal_layer_pd_transfer_ready).
extern "C" __global__ __aicore__ void rivus_ascend_write_u32_kernel(
    __gm__ uint32_t* dst, uint32_t value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, kFlagUBBytes);

    AscendC::GlobalTensor<uint32_t> dst_gm;
    dst_gm.SetGlobalBuffer(dst, 1);
    AscendC::LocalTensor<uint32_t> ub = q.AllocTensor<uint32_t>();
    ub.SetValue(0, value);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams copy_params{1, sizeof(uint32_t), 0, 0, 0};
    AscendC::DataCopyPad(dst_gm, ub, copy_params);
    AscendC::PipeBarrier<PIPE_ALL>();
    q.FreeTensor(ub);
}

extern "C" __global__ __aicore__ void rivus_ascend_write_u64_strided_kernel(GM_ADDR dst,
    uint64_t stride_u64, uint64_t offset_u64, uint64_t count, uint64_t value,
    __gm__ uint64_t* abort_flag, uint8_t has_abort_value, uint64_t abort_value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0 || count == 0) return;
    uint64_t write_val = value;
    if (IsDeviceAborted(abort_flag)) {
        if (!has_abort_value) return;
        write_val = abort_value;
    }
    WriteU64StridedGM(dst, stride_u64, offset_u64, count, write_val);
}

extern "C" void rivus_ascend_gather_paged_to_contiguous(void* stream, uint32_t block_dim,
    uint64_t* src_buf_ptrs, int64_t* src_page_ids, uint8_t* dst_contiguous, uint64_t num_pages,
    uint64_t num_layers, uint64_t full_page_bytes, uint64_t shard_bytes, uint64_t shard_index) {
    if (num_pages == 0 || num_layers == 0 || block_dim == 0) return;
    rivus_ascend_gather_paged_to_contiguous_kernel<<<block_dim, nullptr, stream>>>(src_buf_ptrs,
        src_page_ids, dst_contiguous, num_pages, num_layers, full_page_bytes, shard_bytes,
        shard_index);
}

extern "C" void rivus_ascend_scatter_contiguous_to_paged(void* stream, uint32_t block_dim,
    uint64_t* dst_buf_ptrs, int64_t* dst_page_ids, uint8_t* src_contiguous, uint64_t num_shards,
    uint64_t num_pages, uint64_t num_layers, uint64_t full_page_bytes, uint64_t shard_bytes,
    uint64_t rank_stride_bytes) {
    if (num_pages == 0 || num_layers == 0 || num_shards == 0 || block_dim == 0) return;
    rivus_ascend_scatter_contiguous_to_paged_kernel<<<block_dim, nullptr, stream>>>(dst_buf_ptrs,
        dst_page_ids, src_contiguous, num_shards, num_pages, num_layers, full_page_bytes,
        shard_bytes, rank_stride_bytes);
}

extern "C" void rivus_ascend_scatter_strided_to_paged(void* stream, uint32_t block_dim,
    uint64_t* src_page_ptrs, int64_t* dst_index_tables, int64_t* region_meta,
    uint64_t num_pages_max, uint64_t num_regions, uint64_t page_tokens, uint64_t num_shards,
    uint64_t rank_stride_bytes, uint64_t* abort_flag, uint64_t* contig_flag) {
    if (num_pages_max == 0 || num_regions == 0 || page_tokens == 0 || block_dim == 0) return;
    rivus_ascend_scatter_strided_to_paged_kernel<<<block_dim, nullptr, stream>>>(src_page_ptrs,
        dst_index_tables, region_meta, num_pages_max, num_regions, page_tokens, num_shards,
        rank_stride_bytes, abort_flag, contig_flag);
}

extern "C" void rivus_ascend_check_contiguous(void* stream, int64_t* dst_index_tables,
    int64_t* region_geometry, uint64_t num_pages_max, uint64_t num_regions, uint64_t page_tokens,
    uint64_t* contig_flag) {
    if (contig_flag == nullptr || num_regions == 0 || page_tokens == 0) return;
    rivus_ascend_check_contiguous_kernel<<<1, nullptr, stream>>>(
        dst_index_tables, region_geometry, num_pages_max, num_regions, page_tokens, contig_flag);
}

extern "C" void rivus_ascend_wait_scatter_credit(void* stream, uint32_t block_dim, void* flags_base,
    uint64_t flag_stride_u64, uint64_t num_sources, uint64_t layer, uint64_t credit_offset_u64,
    uint8_t write_credit, uint64_t* src_page_ptrs, int64_t* dst_index_tables, int64_t* region_meta,
    uint64_t num_pages_max, uint64_t num_regions, uint64_t page_tokens, uint64_t* abort_flag,
    uint64_t* contig_flag) {
    if (page_tokens == 0) return;
    const uint32_t launch_blocks = (block_dim == 0) ? 1U : block_dim;
    rivus_ascend_wait_scatter_credit_kernel<<<launch_blocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(flags_base), flag_stride_u64, num_sources, layer,
        credit_offset_u64, write_credit, src_page_ptrs, dst_index_tables, region_meta,
        num_pages_max, num_regions, page_tokens, abort_flag, contig_flag);
}

extern "C" void rivus_ascend_wait_doorbell(
    void* stream, void* gm_base, uint64_t slot_idx, uint64_t target, uint64_t* abort_flag) {
    rivus_ascend_wait_doorbell_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gm_base), slot_idx, target, abort_flag);
}

extern "C" void rivus_ascend_write_u32(void* stream, uint32_t* dst, uint32_t value) {
    rivus_ascend_write_u32_kernel<<<1, nullptr, stream>>>(dst, value);
}

extern "C" void rivus_ascend_write_u64_strided(void* stream, void* dst, uint64_t stride_u64,
    uint64_t offset_u64, uint64_t count, uint64_t value, uint64_t* abort_flag,
    uint8_t has_abort_value, uint64_t abort_value) {
    if (count == 0) return;
    rivus_ascend_write_u64_strided_kernel<<<1, nullptr, stream>>>(reinterpret_cast<uint8_t*>(dst),
        stride_u64, offset_u64, count, value, abort_flag, has_abort_value, abort_value);
}
