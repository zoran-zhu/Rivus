#include <cstdint>

#include "kernel_operator.h"

namespace {

constexpr uint32_t kBufferNum = 2;
constexpr uint32_t kUBAlignBytes = 32;
constexpr uint32_t kTileBytes = 64U * 1024U;
constexpr uint64_t kVec16AlignBytes = 16ULL;
// Matches rivus::kDoorbellError (INT64_MAX) in include/rivus/protocol.h.
constexpr uint64_t kDoorbellError = 0x7FFFFFFFFFFFFFFFULL;

// Reads a 32B-aligned uint64_t abort flag from GM via UB DataCopy (bypassing scalar cache).
__aicore__ inline bool IsDeviceAborted(__gm__ uint64_t* abort_flag) {
    if (abort_flag == nullptr) return false;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> q;
    pipe.InitBuffer(q, 1, 64);
    AscendC::GlobalTensor<uint64_t> flag_gm;
    flag_gm.SetGlobalBuffer(abort_flag, 4);
    AscendC::LocalTensor<uint64_t> ub = q.AllocTensor<uint64_t>();
    AscendC::DataCopy(ub, flag_gm, 4);
    AscendC::PipeBarrier<PIPE_ALL>();
    const bool aborted = (ub.GetValue(0) != 0ULL);
    q.FreeTensor(ub);
    return aborted;
}

__aicore__ inline uint64_t DivCeil(uint64_t num, uint64_t den) { return (num + den - 1ULL) / den; }

__aicore__ inline bool Is32BAligned(uint64_t addr, uint32_t len_bytes) {
    return ((addr & (kUBAlignBytes - 1U)) == 0U) && ((len_bytes & (kUBAlignBytes - 1U)) == 0U);
}

// Copies a contiguous byte range from GM to UB using fast 32B DataCopy when aligned and
// byte-granular DataCopyPad otherwise.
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

// Streams [src_ptr, src_ptr + total_bytes) -> [dst_ptr, dst_ptr + total_bytes) through a
// double-buffered UB queue so MTE2 and MTE3 overlap on large pages.
template <typename QueType>
__aicore__ inline void CopyRangeGMToGM(
    QueType& copy_q, __gm__ uint8_t* dst_ptr, __gm__ uint8_t* src_ptr, uint64_t total_bytes) {
    for (uint64_t off = 0; off < total_bytes; off += kTileBytes) {
        uint64_t rem = total_bytes - off;
        uint32_t len_bytes = (rem > kTileBytes) ? kTileBytes : static_cast<uint32_t>(rem);
        AscendC::LocalTensor<uint8_t> ub = copy_q.template AllocTensor<uint8_t>();
        CopyGMToUB(ub, src_ptr + off, len_bytes);
        copy_q.EnQue(ub);
        ub = copy_q.template DeQue<uint8_t>();
        CopyUBToGM(dst_ptr + off, ub, len_bytes);
        copy_q.FreeTensor(ub);
    }
}

// Zero-fills [dst_ptr, dst_ptr + total_bytes) where total_bytes is a multiple of 4.
template <typename QueType>
__aicore__ inline void ZeroRangeGM(QueType& copy_q, __gm__ uint8_t* dst_ptr, uint64_t total_bytes) {
    for (uint64_t off = 0; off < total_bytes; off += kTileBytes) {
        uint64_t rem = total_bytes - off;
        uint32_t len_bytes = (rem > kTileBytes) ? kTileBytes : static_cast<uint32_t>(rem);
        uint32_t aligned_len = (len_bytes + kUBAlignBytes - 1U) & ~(kUBAlignBytes - 1U);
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
            uint64_t rem = full_page_bytes_ - shard_base_bytes_;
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

// Scatters heterogeneous strided ring pages into arbitrary paged KV pools.
// Matches src/kernels/cuda/kv_ops.cu region_meta [num_regions, 5] and dst_index_tables
// [num_regions, 2] layouts bit-for-bit, with a whole-page burst fast path when a page's
// destination rows are contiguous in HBM.
class ScatterStridedToPagedOp {
public:
    __aicore__ inline void Init(__gm__ uint64_t* src_page_ptrs, __gm__ int64_t* dst_index_tables,
        __gm__ int64_t* region_meta, uint64_t num_pages_max, uint64_t num_regions,
        uint64_t page_tokens, uint64_t num_shards, uint64_t rank_stride_bytes,
        __gm__ uint64_t* abort_flag) {
        src_page_ptrs_.SetGlobalBuffer(src_page_ptrs, num_pages_max * num_regions);
        dst_index_tables_.SetGlobalBuffer(dst_index_tables, num_regions * 2);
        region_meta_.SetGlobalBuffer(region_meta, num_regions * 5);
        num_pages_max_ = num_pages_max;
        num_regions_ = num_regions;
        page_tokens_ = page_tokens;
        num_shards_ = num_shards;
        rank_stride_bytes_ = rank_stride_bytes;
        abort_flag_ = abort_flag;
        pipe_.InitBuffer(copy_q_, kBufferNum, kTileBytes);
    }

    __aicore__ inline void Process() {
        if (abort_flag_ != nullptr) {
            AscendC::GlobalTensor<uint64_t> flag_gm;
            flag_gm.SetGlobalBuffer(abort_flag_, 4);
            AscendC::LocalTensor<uint8_t> ub = copy_q_.AllocTensor<uint8_t>();
            AscendC::LocalTensor<uint64_t> ub_u64 = ub.ReinterpretCast<uint64_t>();
            AscendC::DataCopy(ub_u64, flag_gm, 4);
            AscendC::PipeBarrier<PIPE_ALL>();
            const bool aborted = (ub_u64.GetValue(0) != 0ULL);
            copy_q_.FreeTensor(ub);
            if (aborted) return;
        }
        const uint64_t block_idx = AscendC::GetBlockIdx();
        const uint64_t block_num = AscendC::GetBlockNum();
        const uint64_t total_tasks = num_pages_max_ * num_regions_;

        for (uint64_t task = block_idx; task < total_tasks; task += block_num) {
            const uint64_t page = task / num_regions_;
            const uint64_t region = task % num_regions_;

            const uint64_t dst_base = static_cast<uint64_t>(region_meta_.GetValue(region * 5 + 0));
            const int64_t raw_dst_row_stride = region_meta_.GetValue(region * 5 + 1);
            const int64_t raw_row_bytes = region_meta_.GetValue(region * 5 + 2);
            const int64_t raw_rows_per_page = region_meta_.GetValue(region * 5 + 3);
            const int64_t raw_index_divisor = region_meta_.GetValue(region * 5 + 4);

            const uint64_t idx_ptr_val =
                static_cast<uint64_t>(dst_index_tables_.GetValue(region * 2 + 0));
            const int64_t raw_num_pages = dst_index_tables_.GetValue(region * 2 + 1);
            if (dst_base == 0 || idx_ptr_val == 0 || raw_num_pages <= 0 ||
                raw_dst_row_stride <= 0 || raw_row_bytes <= 0 || raw_rows_per_page <= 0 ||
                raw_index_divisor <= 0) {
                continue;
            }

            uint64_t num_pages = static_cast<uint64_t>(raw_num_pages);
            if (num_pages > num_pages_max_) {
                num_pages = num_pages_max_;
            }
            if (page >= num_pages) continue;

            const uint64_t dst_row_stride = static_cast<uint64_t>(raw_dst_row_stride);
            const uint64_t row_bytes = static_cast<uint64_t>(raw_row_bytes);
            const uint64_t rows_per_page = static_cast<uint64_t>(raw_rows_per_page);
            const uint64_t index_divisor = static_cast<uint64_t>(raw_index_divisor);
            if (rows_per_page - 1ULL > (page_tokens_ - 1ULL) / index_divisor) {
                continue;
            }

            const uint64_t src_addr = src_page_ptrs_.GetValue(page * num_regions_ + region);
            if (src_addr == 0) continue;
            auto* src_base = reinterpret_cast<__gm__ uint8_t*>(src_addr);

            AscendC::GlobalTensor<int64_t> indices_gm;
            indices_gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ int64_t*>(idx_ptr_val), num_pages * page_tokens_);

            const uint64_t page_bytes = rows_per_page * row_bytes;
            const uint64_t shard_bytes = (num_shards_ > 1)
                ? (DivCeil(page_bytes, num_shards_ * kVec16AlignBytes) * kVec16AlignBytes)
                : 0;

            // Fast path: single-shard contiguous destination rows -> one whole-page burst copy.
            if (num_shards_ == 1 && dst_row_stride == row_bytes) {
                const int64_t raw_first_idx = indices_gm.GetValue(page * page_tokens_);
                bool contiguous_dst = (raw_first_idx >= 0);
                const uint64_t first_dst_row =
                    contiguous_dst ? (static_cast<uint64_t>(raw_first_idx) / index_divisor) : 0ULL;
                for (uint64_t r = 1; contiguous_dst && r < rows_per_page; ++r) {
                    const int64_t raw_idx =
                        indices_gm.GetValue(page * page_tokens_ + r * index_divisor);
                    if (raw_idx < 0 ||
                        static_cast<uint64_t>(raw_idx) / index_divisor != first_dst_row + r) {
                        contiguous_dst = false;
                        break;
                    }
                }
                if (contiguous_dst) {
                    auto* dst_ptr = reinterpret_cast<__gm__ uint8_t*>(
                        dst_base + first_dst_row * dst_row_stride);
                    CopyRangeGMToGM(copy_q_, dst_ptr, src_base, page_bytes);
                    continue;
                }
            }

            // General path: strided destination rows and/or multi-shard ring reconstruction.
            for (uint64_t r = 0; r < rows_per_page; ++r) {
                const int64_t raw_idx =
                    indices_gm.GetValue(page * page_tokens_ + r * index_divisor);
                if (raw_idx < 0) continue;
                const uint64_t dst_row = static_cast<uint64_t>(raw_idx) / index_divisor;
                auto* dst_ptr =
                    reinterpret_cast<__gm__ uint8_t*>(dst_base + dst_row * dst_row_stride);
                const uint64_t row_start = r * row_bytes;

                if (num_shards_ == 1) {
                    CopyRangeGMToGM(copy_q_, dst_ptr, src_base + row_start, row_bytes);
                } else {
                    uint64_t copied = 0;
                    while (copied < row_bytes) {
                        const uint64_t abs_off = row_start + copied;
                        const uint64_t shard = abs_off / shard_bytes;
                        const uint64_t in_shard = abs_off % shard_bytes;
                        const uint64_t shard_rem = shard_bytes - in_shard;
                        const uint64_t row_rem = row_bytes - copied;
                        const uint64_t piece = (shard_rem < row_rem) ? shard_rem : row_rem;
                        __gm__ uint8_t* piece_src =
                            src_base + shard * rank_stride_bytes_ + in_shard;
                        CopyRangeGMToGM(copy_q_, dst_ptr + copied, piece_src, piece);
                        copied += piece;
                    }
                }
            }
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, kBufferNum>
        copy_q_;
    AscendC::GlobalTensor<uint64_t> src_page_ptrs_;
    AscendC::GlobalTensor<int64_t> dst_index_tables_;
    AscendC::GlobalTensor<int64_t> region_meta_;
    uint64_t num_pages_max_{0};
    uint64_t num_regions_{0};
    uint64_t page_tokens_{0};
    uint64_t num_shards_{1};
    uint64_t rank_stride_bytes_{0};
    __gm__ uint64_t* abort_flag_{nullptr};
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
    uint64_t rank_stride_bytes, __gm__ uint64_t* abort_flag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScatterStridedToPagedOp op;
    op.Init(src_page_ptrs, dst_index_tables, region_meta, num_pages_max, num_regions, page_tokens,
        num_shards, rank_stride_bytes, abort_flag);
    op.Process();
}

// Stream-ordered HBM doorbell spin-wait bypassing scalar cache via 32B-aligned GM -> UB DataCopy.
// If the observed value equals kDoorbellError (INT64_MAX) and abort_flag is non-null, sets
// *abort_flag to 1 so downstream stream kernels skip without corrupting KV pools or credit slots.
extern "C" __global__ __aicore__ void rivus_ascend_wait_doorbell_kernel(
    GM_ADDR gm_base, uint64_t slot_idx, uint64_t target, __gm__ uint64_t* abort_flag) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, 64);

    const uint64_t aligned_off = (slot_idx & ~3ULL) * sizeof(uint64_t);
    const uint32_t lane = static_cast<uint32_t>(slot_idx & 3ULL);
    AscendC::GlobalTensor<uint64_t> flag_gm;
    flag_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(gm_base + aligned_off), 4);

    AscendC::LocalTensor<uint64_t> ub = q.AllocTensor<uint64_t>();
    uint64_t observed = 0;
    while (true) {
        AscendC::DataCopy(ub, flag_gm, 4);
        AscendC::PipeBarrier<PIPE_ALL>();
        observed = ub.GetValue(lane);
        if (observed >= target) break;
    }
    if (observed == kDoorbellError && abort_flag != nullptr) {
        ub.SetValue(0, 1ULL);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<uint8_t> abort_gm;
        abort_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(abort_flag), sizeof(uint64_t));
        AscendC::DataCopyExtParams copy_params{1, sizeof(uint64_t), 0, 0, 0};
        AscendC::DataCopyPad(abort_gm, ub.ReinterpretCast<uint8_t>(), copy_params);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    q.FreeTensor(ub);
}

// Writes a single uint32_t to HBM on stream (used as fallback by signal_layer_pd_transfer_ready
// when layer_id exceeds the pre-populated constant table).
extern "C" __global__ __aicore__ void rivus_ascend_write_u32_kernel(
    __gm__ uint32_t* dst, uint32_t value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, 64);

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

// Writes uint64_t `value` (or `abort_value` when aborted and `has_abort_value` is non-zero)
// to `dst + (i * stride_u64 + offset_u64) * sizeof(uint64_t)` for each `i in [0, count)`.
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

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> q;
    pipe.InitBuffer(q, 1, 64);

    AscendC::LocalTensor<uint64_t> ub = q.AllocTensor<uint64_t>();
    ub.SetValue(0, write_val);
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
    uint64_t rank_stride_bytes, uint64_t* abort_flag) {
    if (num_pages_max == 0 || num_regions == 0 || block_dim == 0) return;
    rivus_ascend_scatter_strided_to_paged_kernel<<<block_dim, nullptr, stream>>>(src_page_ptrs,
        dst_index_tables, region_meta, num_pages_max, num_regions, page_tokens, num_shards,
        rank_stride_bytes, abort_flag);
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
