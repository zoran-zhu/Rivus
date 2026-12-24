#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>

namespace rivus {
namespace {

constexpr int kBlockThreads = 256;
constexpr int64_t kTargetGridBlocks = 512;
constexpr int64_t kMaxGridDimYZ = 65535;
constexpr int64_t kWarpSize = 32;
constexpr int64_t kVec16Align = static_cast<int64_t>(sizeof(uint4));
constexpr int64_t kVec8Align = static_cast<int64_t>(sizeof(uint2));
// Matches rivus::kDoorbellError (INT64_MAX) in include/rivus/protocol.h.
constexpr uint64_t kDoorbellError = 0x7FFFFFFFFFFFFFFFULL;
constexpr int kMaxCachedCudaDevices = 64;

using CuStreamWaitValue64Fn = CUresult (*)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
using CuStreamWriteValue64Fn = CUresult (*)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
using CuDeviceGetFn = CUresult (*)(CUdevice*, int);
using CuDeviceGetAttributeFn = CUresult (*)(int*, CUdevice_attribute, CUdevice);
using CuPointerSetAttributeFn = CUresult (*)(const void*, CUpointer_attribute, CUdeviceptr);

struct CudaDriverMemOps {
    CuStreamWaitValue64Fn wait_value64 = nullptr;
    CuStreamWriteValue64Fn write_value64 = nullptr;
    CuDeviceGetFn device_get = nullptr;
    CuDeviceGetAttributeFn device_get_attr = nullptr;
    CuPointerSetAttributeFn pointer_set_attr = nullptr;
    std::atomic<int8_t> wait_flush_support[kMaxCachedCudaDevices];
    std::atomic<int8_t> memops64_support[kMaxCachedCudaDevices];
    std::atomic<int8_t> kernels_preloaded[kMaxCachedCudaDevices];

    CudaDriverMemOps() {
        for (int i = 0; i < kMaxCachedCudaDevices; ++i) {
            wait_flush_support[i].store(-1, std::memory_order_relaxed);
            memops64_support[i].store(-1, std::memory_order_relaxed);
            kernels_preloaded[i].store(0, std::memory_order_relaxed);
        }
    }
};

CudaDriverMemOps& GetCudaDriverMemOps() {
    static CudaDriverMemOps ops;
    static std::once_flag init_once;
    std::call_once(init_once, []() {
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = RTLD_DEFAULT;
        auto resolve = [lib](const char* primary, const char* fallback = nullptr) -> void* {
            void* sym = dlsym(lib, primary);
            if (!sym && fallback) sym = dlsym(lib, fallback);
            return sym;
        };
        ops.wait_value64 = reinterpret_cast<CuStreamWaitValue64Fn>(
            resolve("cuStreamWaitValue64_v2", "cuStreamWaitValue64"));
        ops.write_value64 = reinterpret_cast<CuStreamWriteValue64Fn>(
            resolve("cuStreamWriteValue64_v2", "cuStreamWriteValue64"));
        ops.device_get = reinterpret_cast<CuDeviceGetFn>(resolve("cuDeviceGet"));
        ops.device_get_attr =
            reinterpret_cast<CuDeviceGetAttributeFn>(resolve("cuDeviceGetAttribute"));
        ops.pointer_set_attr =
            reinterpret_cast<CuPointerSetAttributeFn>(resolve("cuPointerSetAttribute"));
    });
    return ops;
}

unsigned int ResolveWaitFlags(int device_index) {
    auto& ops = GetCudaDriverMemOps();
    TORCH_CHECK(ops.wait_value64 != nullptr,
        "cuStreamWaitValue64 is unavailable in libcuda.so.1; cannot use CUDA device doorbells");

    if (device_index >= 0 && device_index < kMaxCachedCudaDevices) {
        const int8_t cached_64 = ops.memops64_support[device_index].load(std::memory_order_acquire);
        if (cached_64 == 0) {
            TORCH_CHECK(false, "CUDA device ", device_index,
                " does not support 64-bit stream memory ops (cuStreamWaitValue64)");
        }
        const int8_t cached_flush =
            ops.wait_flush_support[device_index].load(std::memory_order_acquire);
        if (cached_64 == 1 && cached_flush >= 0) {
            return cached_flush ? (CU_STREAM_WAIT_VALUE_GEQ | CU_STREAM_WAIT_VALUE_FLUSH)
                                : CU_STREAM_WAIT_VALUE_GEQ;
        }
    }

    int can_64 = 0;
    int can_flush = 0;
    TORCH_CHECK(ops.device_get != nullptr && ops.device_get_attr != nullptr,
        "cuDeviceGet/cuDeviceGetAttribute unavailable in libcuda.so.1");
    CUdevice cu_dev = 0;
    const CUresult dev_rc = ops.device_get(&cu_dev, device_index);
    TORCH_CHECK(dev_rc == CUDA_SUCCESS, "cuDeviceGet(", device_index,
        ") failed with CUresult=", static_cast<int>(dev_rc));
    const CUresult attr_rc =
        ops.device_get_attr(&can_64, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, cu_dev);
    TORCH_CHECK(attr_rc == CUDA_SUCCESS,
        "cuDeviceGetAttribute(CAN_USE_64_BIT_STREAM_MEM_OPS) failed with CUresult=",
        static_cast<int>(attr_rc));
    if (ops.device_get_attr(&can_flush, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, cu_dev) !=
        CUDA_SUCCESS) {
        can_flush = 0;
    }
    if (device_index >= 0 && device_index < kMaxCachedCudaDevices) {
        ops.memops64_support[device_index].store(can_64 ? 1 : 0, std::memory_order_release);
        ops.wait_flush_support[device_index].store(can_flush ? 1 : 0, std::memory_order_release);
    }
    TORCH_CHECK(can_64 != 0, "CUDA device ", device_index,
        " does not support 64-bit stream memory ops (cuStreamWaitValue64)");
    return can_flush ? (CU_STREAM_WAIT_VALUE_GEQ | CU_STREAM_WAIT_VALUE_FLUSH)
                     : CU_STREAM_WAIT_VALUE_GEQ;
}

constexpr int64_t DivCeil(int64_t num, int64_t den) noexcept { return (num + den - 1) / den; }

int SelectBlockThreads(int64_t items_per_row) noexcept {
    int threads = static_cast<int>(kWarpSize);
    while (threads < kBlockThreads && threads < items_per_row) {
        threads <<= 1;
    }
    return threads;
}

int64_t SelectRowTiles(
    int64_t num_pages, int64_t num_layers, int64_t items_per_row, int threads) noexcept {
    const int64_t row_blocks = std::max<int64_t>(1, DivCeil(items_per_row, threads));
    const int64_t base_blocks = num_pages * num_layers;
    if (base_blocks >= kTargetGridBlocks) return 1;
    const int64_t needed = DivCeil(kTargetGridBlocks, base_blocks);
    return std::min<int64_t>({row_blocks, needed, kMaxGridDimYZ});
}

bool IsPointerDtype(torch::ScalarType dtype) noexcept {
    return dtype == torch::kInt64 || dtype == torch::kUInt64;
}

bool IsAligned(const void* ptr, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) % align) == 0;
}

__global__ void SignalLayerPDTransferReadyKernel(uint32_t* progress, uint32_t layer_id) {
    // Stream order places this store after all preceding writes on the same CUDA stream;
    // system-scope release makes those writes visible to the CPU RDMA worker before layer_id.
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(progress), "r"(layer_id) : "memory");
}

__global__ void CheckDoorbellErrorKernel(
    const uint64_t* __restrict__ doorbell_slot, int64_t* __restrict__ abort_flag) {
    uint64_t observed = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(observed) : "l"(doorbell_slot));
    if (observed == kDoorbellError) {
        *abort_flag = 1;
    }
}

__global__ void WriteU64StridedKernel(uint64_t* __restrict__ dst, int64_t stride_u64,
    int64_t offset_u64, int64_t count, uint64_t value, const int64_t* __restrict__ abort_flag,
    bool has_abort_value, uint64_t abort_value) {
    uint64_t write_val = value;
    if (abort_flag != nullptr && *abort_flag != 0) {
        if (!has_abort_value) return;
        write_val = abort_value;
    }
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
        uint64_t* target = dst + i * stride_u64 + offset_u64;
        asm volatile("st.release.sys.global.u64 [%0], %1;"
            :
            : "l"(target), "l"(write_val)
            : "memory");
    }
}

__global__ void GatherPagedToContiguousKernel(const uint64_t* __restrict__ src_buf_ptrs,
    const int64_t* __restrict__ src_page_ids, uint4* __restrict__ dst_contiguous, int64_t num_pages,
    int64_t num_layers, int64_t full_page_bytes, int64_t shard_bytes, int64_t shard_index) {
    const int64_t items_per_row = shard_bytes / kVec16Align;
    const int64_t shard_base = shard_index * shard_bytes;
    const int64_t remaining_items =
        shard_base < full_page_bytes ? (full_page_bytes - shard_base) / kVec16Align : 0;
    const int64_t valid_items = remaining_items < items_per_row ? remaining_items : items_per_row;
    const int64_t item_start = static_cast<int64_t>(blockIdx.z) * blockDim.x + threadIdx.x;
    const int64_t item_stride = static_cast<int64_t>(gridDim.z) * blockDim.x;

    for (int64_t page = blockIdx.x; page < num_pages; page += gridDim.x) {
        const int64_t page_byte_offset = src_page_ids[page] * full_page_bytes + shard_base;
        const int64_t dst_page_base = page * num_layers;
        for (int64_t layer = blockIdx.y; layer < num_layers; layer += gridDim.y) {
            const auto* src_vec = reinterpret_cast<const uint4*>(
                reinterpret_cast<const char*>(src_buf_ptrs[layer]) + page_byte_offset);
            uint4* dst_vec = dst_contiguous + (dst_page_base + layer) * items_per_row;
            for (int64_t item = item_start; item < items_per_row; item += item_stride) {
                dst_vec[item] = item < valid_items ? src_vec[item] : make_uint4(0, 0, 0, 0);
            }
        }
    }
}

__global__ void ScatterContiguousToPagedKernel(const uint64_t* __restrict__ dst_buf_ptrs,
    const int64_t* __restrict__ dst_page_ids, const char* __restrict__ src_contiguous,
    int64_t num_shards, int64_t num_pages, int64_t num_layers, int64_t full_page_bytes,
    int64_t shard_bytes, int64_t rank_stride_bytes) {
    const int64_t shard_items = shard_bytes / kVec16Align;
    const int64_t full_items = full_page_bytes / kVec16Align;
    const int64_t item_start = static_cast<int64_t>(blockIdx.z) * blockDim.x + threadIdx.x;
    const int64_t item_stride = static_cast<int64_t>(gridDim.z) * blockDim.x;

    for (int64_t page = blockIdx.x; page < num_pages; page += gridDim.x) {
        const int64_t page_byte_offset = dst_page_ids[page] * full_page_bytes;
        const int64_t row_base = page * num_layers;
        for (int64_t layer = blockIdx.y; layer < num_layers; layer += gridDim.y) {
            auto* dst_vec = reinterpret_cast<uint4*>(
                reinterpret_cast<char*>(dst_buf_ptrs[layer]) + page_byte_offset);
            const char* row_src = src_contiguous + (row_base + layer) * shard_bytes;
            for (int64_t shard = 0; shard < num_shards; ++shard) {
                const int64_t dst_item_base = shard * shard_items;
                if (dst_item_base >= full_items) break;
                const int64_t remaining = full_items - dst_item_base;
                const int64_t copy_items = shard_items < remaining ? shard_items : remaining;
                const auto* src_vec =
                    reinterpret_cast<const uint4*>(row_src + shard * rank_stride_bytes);
                for (int64_t item = item_start; item < copy_items; item += item_stride) {
                    dst_vec[dst_item_base + item] = src_vec[item];
                }
            }
        }
    }
}

// Scatters heterogeneous strided pages from GPU ring slots into arbitrary paged KV pools.
// region_meta layout per region (5 x int64):
//   [0] dst_base_ptr (0 skips the region)
//   [1] dst_row_stride_bytes
//   [2] row_bytes (multiple of 8)
//   [3] rows_per_page
//   [4] index_divisor (pool.page_tokens / rows_per_page, so each region's index stride is
//       rows_per_page * index_divisor, supporting heterogeneous page_tokens across pools)
// dst_index_tables layout per region (2 x int64): [indices_ptr, region_num_pages].
template <bool kMultiShard>
__global__ void ScatterStridedToPagedKernel(const uint64_t* __restrict__ src_page_ptrs,
    const int64_t* __restrict__ dst_index_tables, const int64_t* __restrict__ region_meta,
    int64_t num_regions, int64_t num_shards, int64_t rank_stride_bytes,
    const int64_t* __restrict__ abort_flag) {
    if (abort_flag != nullptr && *abort_flag != 0) return;
    const int64_t lane = threadIdx.x % kWarpSize;
    const int64_t warps_per_block = blockDim.x / kWarpSize;
    const int64_t worker = static_cast<int64_t>(blockIdx.x) * warps_per_block +
        static_cast<int64_t>(threadIdx.x) / kWarpSize;
    const int64_t num_workers = static_cast<int64_t>(gridDim.x) * warps_per_block;

    for (int64_t region = 0; region < num_regions; ++region) {
        const int64_t* meta = region_meta + region * 5;
        if (meta[0] == 0) continue;
        auto* dst_base = reinterpret_cast<char*>(meta[0]);
        const int64_t dst_row_stride = meta[1];
        const int64_t row_bytes = meta[2];
        const int64_t rows_per_page = meta[3];
        const int64_t index_divisor = meta[4];
        const int64_t region_page_tokens = rows_per_page * index_divisor;

        const auto* indices = reinterpret_cast<const int64_t*>(dst_index_tables[region * 2]);
        const int64_t num_pages = dst_index_tables[region * 2 + 1];
        const int64_t vec_items = row_bytes / kVec8Align;

        // Multi-shard layout splits each page's contiguous rows across num_shards with 16B
        // alignment per shard (matching gather_paged_to_contiguous / sharded AllGather packing).
        const int64_t shard_bytes = kMultiShard
            ? DivCeil(rows_per_page * row_bytes, num_shards * kVec16Align) * kVec16Align
            : 0;

        for (int64_t row = worker; row < num_pages * rows_per_page; row += num_workers) {
            const int64_t page = row / rows_per_page;
            const int64_t within_page = row % rows_per_page;
            const uint64_t src_addr = src_page_ptrs[page * num_regions + region];
            if (src_addr == 0) continue;
            const int64_t dst_row =
                indices[page * region_page_tokens + within_page * index_divisor] / index_divisor;
            const auto* src = reinterpret_cast<const char*>(src_addr);
            auto* dst = reinterpret_cast<uint2*>(dst_base + dst_row * dst_row_stride);
            const int64_t row_start = within_page * row_bytes;

            if constexpr (!kMultiShard) {
                const auto* row_src = reinterpret_cast<const uint2*>(src + row_start);
                for (int64_t item = lane; item < vec_items; item += kWarpSize) {
                    dst[item] = row_src[item];
                }
            } else {
                const int64_t first_shard = row_start / shard_bytes;
                const int64_t last_shard = (row_start + row_bytes - 1) / shard_bytes;
                if (first_shard == last_shard) {
                    const auto* row_src = reinterpret_cast<const uint2*>(src +
                        first_shard * rank_stride_bytes + (row_start - first_shard * shard_bytes));
                    for (int64_t item = lane; item < vec_items; item += kWarpSize) {
                        dst[item] = row_src[item];
                    }
                } else {
                    for (int64_t item = lane; item < vec_items; item += kWarpSize) {
                        const int64_t offset = row_start + item * kVec8Align;
                        const int64_t src_offset =
                            (offset / shard_bytes) * rank_stride_bytes + (offset % shard_bytes);
                        dst[item] = *reinterpret_cast<const uint2*>(src + src_offset);
                    }
                }
            }
        }
    }
}

void GatherPagedToContiguous(torch::Tensor src_buf_ptrs, torch::Tensor src_page_ids,
    torch::Tensor dst_contiguous, int64_t full_page_bytes, int64_t shard_index) {
    TORCH_CHECK(dst_contiguous.is_cuda() && dst_contiguous.is_contiguous(),
        "dst_contiguous must be a contiguous CUDA tensor");
    TORCH_CHECK(dst_contiguous.scalar_type() == torch::kUInt8 && dst_contiguous.dim() == 3,
        "dst_contiguous must be a 3D uint8 tensor [num_pages, num_layers, shard_bytes]");
    TORCH_CHECK(IsAligned(dst_contiguous.data_ptr(), kVec16Align),
        "dst_contiguous data pointer must be 16-byte aligned");

    const int64_t num_pages = dst_contiguous.size(0);
    const int64_t num_layers = dst_contiguous.size(1);
    const int64_t shard_bytes = dst_contiguous.size(2);
    const auto device = dst_contiguous.device();

    TORCH_CHECK(src_buf_ptrs.is_cuda() && src_buf_ptrs.is_contiguous() && src_buf_ptrs.dim() == 1 &&
            IsPointerDtype(src_buf_ptrs.scalar_type()) && src_buf_ptrs.device() == device &&
            src_buf_ptrs.size(0) == num_layers,
        "src_buf_ptrs must be a 1D int64/uint64 CUDA tensor of length num_layers on the same "
        "device");
    TORCH_CHECK(src_page_ids.is_cuda() && src_page_ids.is_contiguous() && src_page_ids.dim() == 1 &&
            src_page_ids.scalar_type() == torch::kInt64 && src_page_ids.device() == device &&
            src_page_ids.size(0) == num_pages,
        "src_page_ids must be a 1D int64 CUDA tensor of length num_pages on the same device");
    TORCH_CHECK(full_page_bytes > 0 && full_page_bytes % kVec16Align == 0,
        "full_page_bytes must be a positive multiple of 16");
    TORCH_CHECK(shard_bytes > 0 && shard_bytes % kVec16Align == 0,
        "shard_bytes must be a positive multiple of 16");
    TORCH_CHECK(num_layers > 0 && shard_index >= 0,
        "num_layers must be positive and shard_index must be non-negative");

    if (num_pages == 0) return;

    const at::cuda::CUDAGuard device_guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t items_per_row = shard_bytes / kVec16Align;
    const int threads = SelectBlockThreads(items_per_row);
    const int64_t tiles = SelectRowTiles(num_pages, num_layers, items_per_row, threads);
    const dim3 grid(static_cast<unsigned int>(num_pages),
        static_cast<unsigned int>(std::min<int64_t>(num_layers, kMaxGridDimYZ)),
        static_cast<unsigned int>(tiles));

    GatherPagedToContiguousKernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint64_t*>(src_buf_ptrs.data_ptr()), src_page_ids.data_ptr<int64_t>(),
        static_cast<uint4*>(dst_contiguous.data_ptr()), num_pages, num_layers, full_page_bytes,
        shard_bytes, shard_index);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ScatterContiguousToPaged(torch::Tensor dst_buf_ptrs, torch::Tensor dst_page_ids,
    torch::Tensor src_contiguous, int64_t full_page_bytes) {
    TORCH_CHECK(src_contiguous.is_cuda(), "src_contiguous must be a CUDA tensor");
    TORCH_CHECK(src_contiguous.scalar_type() == torch::kUInt8 && src_contiguous.dim() == 4,
        "src_contiguous must be a 4D uint8 tensor [num_shards, num_pages, num_layers, "
        "shard_bytes]");
    TORCH_CHECK(IsAligned(src_contiguous.data_ptr(), kVec16Align),
        "src_contiguous data pointer must be 16-byte aligned");

    const int64_t num_shards = src_contiguous.size(0);
    const int64_t num_pages = src_contiguous.size(1);
    const int64_t num_layers = src_contiguous.size(2);
    const int64_t shard_bytes = src_contiguous.size(3);
    const int64_t rank_stride_bytes = src_contiguous.stride(0);
    const auto device = src_contiguous.device();

    TORCH_CHECK(dst_buf_ptrs.is_cuda() && dst_buf_ptrs.is_contiguous() && dst_buf_ptrs.dim() == 1 &&
            IsPointerDtype(dst_buf_ptrs.scalar_type()) && dst_buf_ptrs.device() == device &&
            dst_buf_ptrs.size(0) == num_layers,
        "dst_buf_ptrs must be a 1D int64/uint64 CUDA tensor of length num_layers on the same "
        "device");
    TORCH_CHECK(dst_page_ids.is_cuda() && dst_page_ids.is_contiguous() && dst_page_ids.dim() == 1 &&
            dst_page_ids.scalar_type() == torch::kInt64 && dst_page_ids.device() == device &&
            dst_page_ids.size(0) == num_pages,
        "dst_page_ids must be a 1D int64 CUDA tensor of length num_pages on the same device");
    TORCH_CHECK(full_page_bytes > 0 && full_page_bytes % kVec16Align == 0,
        "full_page_bytes must be a positive multiple of 16");
    TORCH_CHECK(shard_bytes > 0 && shard_bytes % kVec16Align == 0,
        "shard_bytes must be a positive multiple of 16");
    TORCH_CHECK(num_layers > 0 && num_shards > 0 && num_shards * shard_bytes >= full_page_bytes,
        "num_shards * shard_bytes must cover full_page_bytes");
    TORCH_CHECK(src_contiguous.stride(3) == 1 && src_contiguous.stride(2) == shard_bytes &&
            src_contiguous.stride(1) == num_layers * shard_bytes &&
            rank_stride_bytes >= num_pages * num_layers * shard_bytes &&
            rank_stride_bytes % kVec16Align == 0,
        "src_contiguous must be contiguous within each shard with a 16-byte aligned rank stride");

    if (num_pages == 0) return;

    const at::cuda::CUDAGuard device_guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t shard_items = shard_bytes / kVec16Align;
    const int threads = SelectBlockThreads(shard_items);
    const int64_t tiles = SelectRowTiles(num_pages, num_layers, shard_items, threads);
    const dim3 grid(static_cast<unsigned int>(num_pages),
        static_cast<unsigned int>(std::min<int64_t>(num_layers, kMaxGridDimYZ)),
        static_cast<unsigned int>(tiles));

    ScatterContiguousToPagedKernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint64_t*>(dst_buf_ptrs.data_ptr()), dst_page_ids.data_ptr<int64_t>(),
        static_cast<const char*>(src_contiguous.data_ptr()), num_shards, num_pages, num_layers,
        full_page_bytes, shard_bytes, rank_stride_bytes);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t* ValidateAbortFlag(const std::optional<torch::Tensor>& abort_flag, torch::Device device) {
    if (!abort_flag.has_value()) return nullptr;
    TORCH_CHECK(abort_flag->is_cuda() && abort_flag->is_contiguous() && abort_flag->dim() == 1 &&
            IsPointerDtype(abort_flag->scalar_type()) && abort_flag->device() == device &&
            abort_flag->numel() >= 1,
        "abort_flag must be a non-empty 1D contiguous int64/uint64 CUDA tensor on the same device");
    return static_cast<int64_t*>(abort_flag->data_ptr());
}

void ValidateU64Buffer1D(const torch::Tensor& buf, const char* name) {
    TORCH_CHECK(
        buf.is_cuda() && buf.is_contiguous() && buf.dim() == 1 && IsPointerDtype(buf.scalar_type()),
        name, " must be a 1D contiguous int64/uint64 CUDA tensor");
    TORCH_CHECK(
        IsAligned(buf.data_ptr(), sizeof(uint64_t)), name, " data pointer must be 8-byte aligned");
}

cudaStream_t ResolveCudaStream(const std::optional<int64_t>& stream) {
    return stream.has_value() ? reinterpret_cast<cudaStream_t>(*stream)
                              : at::cuda::getCurrentCUDAStream().stream();
}

void ScatterStridedToPaged(torch::Tensor src_page_ptrs, torch::Tensor dst_index_tables,
    torch::Tensor region_meta, int64_t page_tokens, int64_t block_quota, int64_t num_shards,
    int64_t rank_stride_bytes, std::optional<torch::Tensor> abort_flag) {
    TORCH_CHECK(src_page_ptrs.is_cuda() && src_page_ptrs.is_contiguous() &&
            src_page_ptrs.dim() == 2 && IsPointerDtype(src_page_ptrs.scalar_type()),
        "src_page_ptrs must be a 2D contiguous int64/uint64 CUDA tensor [num_pages, num_regions]");
    const int64_t num_pages = src_page_ptrs.size(0);
    const int64_t num_regions = src_page_ptrs.size(1);
    const auto device = src_page_ptrs.device();

    TORCH_CHECK(dst_index_tables.is_cuda() && dst_index_tables.is_contiguous() &&
            dst_index_tables.dim() == 2 && dst_index_tables.scalar_type() == torch::kInt64 &&
            dst_index_tables.device() == device && dst_index_tables.size(0) == num_regions &&
            dst_index_tables.size(1) == 2,
        "dst_index_tables must be a 2D contiguous int64 CUDA tensor [num_regions, 2]");
    TORCH_CHECK(region_meta.is_cuda() && region_meta.is_contiguous() && region_meta.dim() == 2 &&
            region_meta.scalar_type() == torch::kInt64 && region_meta.device() == device &&
            region_meta.size(0) == num_regions && region_meta.size(1) == 5,
        "region_meta must be a 2D contiguous int64 CUDA tensor [num_regions, 5]");
    TORCH_CHECK(num_regions > 0 && page_tokens > 0 && block_quota > 0 && num_shards > 0 &&
            (num_shards == 1 || (rank_stride_bytes > 0 && rank_stride_bytes % kVec8Align == 0)),
        "invalid scatter_strided_to_paged dimensions or shard configuration");

    const int64_t* abort_ptr = ValidateAbortFlag(abort_flag, device);

    if (num_pages == 0) return;

    const at::cuda::CUDAGuard device_guard(device);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t warps_per_block = kBlockThreads / kWarpSize;
    const int64_t blocks =
        std::min<int64_t>(block_quota, DivCeil(num_pages * page_tokens, warps_per_block));

    if (num_shards == 1) {
        ScatterStridedToPagedKernel<false>
            <<<static_cast<unsigned int>(blocks), kBlockThreads, 0, stream>>>(
                static_cast<const uint64_t*>(src_page_ptrs.data_ptr()),
                dst_index_tables.data_ptr<int64_t>(), region_meta.data_ptr<int64_t>(), num_regions,
                num_shards, rank_stride_bytes, abort_ptr);
    } else {
        ScatterStridedToPagedKernel<true>
            <<<static_cast<unsigned int>(blocks), kBlockThreads, 0, stream>>>(
                static_cast<const uint64_t*>(src_page_ptrs.data_ptr()),
                dst_index_tables.data_ptr<int64_t>(), region_meta.data_ptr<int64_t>(), num_regions,
                num_shards, rank_stride_bytes, abort_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void PreloadStreamKernels(int device_index) {
    auto& ops = GetCudaDriverMemOps();
    if (device_index >= 0 && device_index < kMaxCachedCudaDevices &&
        ops.kernels_preloaded[device_index].load(std::memory_order_acquire) == 1) {
        return;
    }
    // Under CUDA_MODULE_LOADING=LAZY (default since CUDA 12), the first launch of a kernel
    // triggers driver module loading which can deadlock if a stream in the context is already
    // blocked on cuStreamWaitValue64. Preload every kernel in this TU beforehand.
    cudaFuncAttributes attr{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, CheckDoorbellErrorKernel));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, WriteU64StridedKernel));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, ScatterStridedToPagedKernel<false>));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, ScatterStridedToPagedKernel<true>));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, SignalLayerPDTransferReadyKernel));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, GatherPagedToContiguousKernel));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, ScatterContiguousToPagedKernel));
    if (device_index >= 0 && device_index < kMaxCachedCudaDevices) {
        ops.kernels_preloaded[device_index].store(1, std::memory_order_release);
    }
}

bool SupportsStreamMemOps64(int device_index) {
    auto& ops = GetCudaDriverMemOps();
    if (device_index >= 0 && device_index < kMaxCachedCudaDevices) {
        const int8_t cached = ops.memops64_support[device_index].load(std::memory_order_acquire);
        if (cached >= 0) return cached != 0;
    }
    if (ops.device_get == nullptr || ops.device_get_attr == nullptr) return false;
    CUdevice cu_dev = 0;
    if (ops.device_get(&cu_dev, device_index) != CUDA_SUCCESS) return false;
    int can_64 = 0;
    if (ops.device_get_attr(&can_64, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, cu_dev) !=
        CUDA_SUCCESS) {
        return false;
    }
    if (device_index >= 0 && device_index < kMaxCachedCudaDevices) {
        ops.memops64_support[device_index].store(can_64 ? 1 : 0, std::memory_order_release);
    }
    return can_64 != 0;
}

torch::Tensor AllocDoorbellU64(int64_t numel, int64_t device_index) {
    TORCH_CHECK(numel > 0, "numel must be positive");
    TORCH_CHECK(device_index >= 0, "device_index must be non-negative");
    const auto device = torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index));
    const at::cuda::CUDAGuard device_guard(device);
    const size_t bytes = static_cast<size_t>(numel) * sizeof(int64_t);

    // Allocate an isolated cudaMalloc buffer (outside PyTorch's shared small_pool / VMM) so
    // CU_POINTER_ATTRIBUTE_SYNC_MEMOPS applies strictly to this doorbell/credit region.
    void* raw_ptr = nullptr;
    C10_CUDA_CHECK(cudaMalloc(&raw_ptr, bytes));
    try {
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        C10_CUDA_CHECK(cudaMemsetAsync(raw_ptr, 0, bytes, stream));
        // Synchronize initialization zero-fill so non-blocking receiver streams never race with
        // pending work on the caller's stream and observe late zeroing of an active doorbell.
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto& ops = GetCudaDriverMemOps();
        TORCH_CHECK(ops.pointer_set_attr != nullptr,
            "cuPointerSetAttribute is unavailable in libcuda.so.1; cannot enable SYNC_MEMOPS");
        unsigned int enable = 1;
        const CUresult rc = ops.pointer_set_attr(
            &enable, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, reinterpret_cast<CUdeviceptr>(raw_ptr));
        TORCH_CHECK(rc == CUDA_SUCCESS,
            "cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS) failed with CUresult=",
            static_cast<int>(rc));
    } catch (...) {
        cudaFree(raw_ptr);
        throw;
    }

    // Non-throwing deleter so ~StorageImpl() never calls std::terminate() during Py_FinalizeEx
    // when CUDA runtime is already unloading (e.g. freeing _QUARANTINED_BUFFERS at exit).
    const int dev_idx = static_cast<int>(device_index);
    auto deleter = [dev_idx](void* ptr) noexcept {
        if (ptr == nullptr) return;
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (!had_dev || prev_dev != dev_idx) {
            if (cudaSetDevice(dev_idx) != cudaSuccess) return;
        }
        (void)cudaFree(ptr);
        if (had_dev && prev_dev != dev_idx) {
            (void)cudaSetDevice(prev_dev);
        }
    };
    const auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
    return torch::from_blob(raw_ptr, {numel}, deleter, options);
}

void WaitDoorbell(torch::Tensor doorbell, int64_t slot_idx, int64_t target,
    std::optional<int64_t> stream, std::optional<torch::Tensor> abort_flag) {
    ValidateU64Buffer1D(doorbell, "doorbell");
    TORCH_CHECK(
        slot_idx >= 0 && slot_idx < doorbell.size(0), "slot_idx out of bounds for doorbell tensor");
    TORCH_CHECK(target > 0, "target must be a positive int64");

    int64_t* abort_ptr = ValidateAbortFlag(abort_flag, doorbell.device());

    const at::cuda::CUDAGuard device_guard(doorbell.device());
    PreloadStreamKernels(doorbell.device().index());
    const unsigned int wait_flags = ResolveWaitFlags(doorbell.device().index());
    const cudaStream_t cuda_stream = ResolveCudaStream(stream);
    const CUdeviceptr addr = reinterpret_cast<CUdeviceptr>(doorbell.data_ptr()) +
        static_cast<size_t>(slot_idx) * sizeof(uint64_t);
    auto& ops = GetCudaDriverMemOps();
    const CUresult rc = ops.wait_value64(
        reinterpret_cast<CUstream>(cuda_stream), addr, static_cast<cuuint64_t>(target), wait_flags);
    TORCH_CHECK(
        rc == CUDA_SUCCESS, "cuStreamWaitValue64 failed with CUresult=", static_cast<int>(rc));

    if (abort_ptr != nullptr) {
        CheckDoorbellErrorKernel<<<1, 1, 0, cuda_stream>>>(
            reinterpret_cast<const uint64_t*>(addr), abort_ptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void WriteU64Strided(torch::Tensor dst, int64_t stride_u64, int64_t offset_u64, int64_t count,
    int64_t value, std::optional<int64_t> stream, std::optional<torch::Tensor> abort_flag,
    std::optional<int64_t> abort_value) {
    ValidateU64Buffer1D(dst, "dst");
    TORCH_CHECK(count >= 0 && stride_u64 >= 0 && offset_u64 >= 0,
        "count, stride_u64, and offset_u64 must be non-negative");

    const int64_t* abort_ptr = ValidateAbortFlag(abort_flag, dst.device());

    if (count == 0) return;
    TORCH_CHECK(count == 1 || stride_u64 > 0, "stride_u64 must be positive when count > 1");
    const int64_t numel = dst.size(0);
    TORCH_CHECK(offset_u64 < numel &&
            (count - 1) <= (numel - 1 - offset_u64) / std::max<int64_t>(1, stride_u64),
        "strided uint64 write exceeds dst tensor bounds");

    const at::cuda::CUDAGuard device_guard(dst.device());
    const cudaStream_t cuda_stream = ResolveCudaStream(stream);

    // Fast path: single unguarded write uses hardware cuStreamWriteValue64 (0 SMs + system fence).
    auto& ops = GetCudaDriverMemOps();
    if (abort_ptr == nullptr && count == 1 && ops.write_value64 != nullptr &&
        SupportsStreamMemOps64(dst.device().index())) {
        const CUdeviceptr addr = reinterpret_cast<CUdeviceptr>(dst.data_ptr()) +
            static_cast<size_t>(offset_u64) * sizeof(uint64_t);
        const CUresult rc = ops.write_value64(reinterpret_cast<CUstream>(cuda_stream), addr,
            static_cast<cuuint64_t>(value), CU_STREAM_WRITE_VALUE_DEFAULT);
        TORCH_CHECK(
            rc == CUDA_SUCCESS, "cuStreamWriteValue64 failed with CUresult=", static_cast<int>(rc));
        return;
    }

    const int threads = static_cast<int>(std::min<int64_t>(count, kBlockThreads));
    WriteU64StridedKernel<<<1, threads, 0, cuda_stream>>>(static_cast<uint64_t*>(dst.data_ptr()),
        stride_u64, offset_u64, count, static_cast<uint64_t>(value), abort_ptr,
        abort_value.has_value(), static_cast<uint64_t>(abort_value.value_or(0)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void SignalLayerPDTransferReady(
    torch::Tensor host_progress, int64_t layer_id, std::optional<int64_t> stream) {
    TORCH_CHECK(host_progress.is_cpu() && host_progress.is_contiguous() &&
            host_progress.scalar_type() == torch::kInt32 && host_progress.numel() == 1,
        "host_progress must be a 1-element contiguous pinned CPU int32 tensor");
    TORCH_CHECK(layer_id > 0 && layer_id <= std::numeric_limits<int32_t>::max(),
        "layer_id must fit in a positive int32");

    // When an explicit stream is passed, the caller must already have selected its device
    // (guaranteed by PDLayerSignal.publish via device_module(stream.device).device(stream.device)).
    const cudaStream_t cuda_stream = ResolveCudaStream(stream);
    void* dev_ptr = nullptr;
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, host_progress.data_ptr(), 0));
    SignalLayerPDTransferReadyKernel<<<1, 1, 0, cuda_stream>>>(
        static_cast<uint32_t*>(dev_ptr), static_cast<uint32_t>(layer_id));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace rivus

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Rivus layer-agnostic CUDA KV memory/signaling primitives";

    m.def("gather_paged_to_contiguous", &rivus::GatherPagedToContiguous,
        "Gather scattered GPU KV pages (full page or 1/N shard) into contiguous staging",
        py::arg("src_buf_ptrs"), py::arg("src_page_ids"), py::arg("dst_contiguous"),
        py::arg("full_page_bytes"), py::arg("shard_index") = 0,
        py::call_guard<py::gil_scoped_release>());

    m.def("scatter_contiguous_to_paged", &rivus::ScatterContiguousToPaged,
        "Scatter rank-major AllGather page shards back into full GPU KV pages",
        py::arg("dst_buf_ptrs"), py::arg("dst_page_ids"), py::arg("src_contiguous"),
        py::arg("full_page_bytes"), py::call_guard<py::gil_scoped_release>());

    m.def("scatter_strided_to_paged", &rivus::ScatterStridedToPaged,
        "Scatter heterogeneous strided GPU ring pages back into arbitrary paged KV pools",
        py::arg("src_page_ptrs"), py::arg("dst_index_tables"), py::arg("region_meta"),
        py::arg("page_tokens"), py::arg("block_quota") = 32, py::arg("num_shards") = 1,
        py::arg("rank_stride_bytes") = 0, py::arg("abort_flag") = std::nullopt,
        py::call_guard<py::gil_scoped_release>());

    m.def("signal_layer_pd_transfer_ready", &rivus::SignalLayerPDTransferReady,
        "Publish a 1-based stream-ordered completed-layer count to pinned mapped host memory",
        py::arg("host_progress"), py::arg("layer_id"), py::arg("stream") = std::nullopt,
        py::call_guard<py::gil_scoped_release>());

    m.def("alloc_doorbell_u64", &rivus::AllocDoorbellU64,
        "Allocate an isolated zeroed int64 CUDA doorbell buffer with SYNC_MEMOPS enabled",
        py::arg("numel"), py::arg("device_index"), py::call_guard<py::gil_scoped_release>());

    m.def("wait_doorbell", &rivus::WaitDoorbell,
        "Block a CUDA stream via cuStreamWaitValue64 until doorbell[slot_idx] >= target",
        py::arg("doorbell"), py::arg("slot_idx"), py::arg("target"),
        py::arg("stream") = std::nullopt, py::arg("abort_flag") = std::nullopt,
        py::call_guard<py::gil_scoped_release>());

    m.def("write_u64_strided", &rivus::WriteU64Strided,
        "Write value (or abort_value when aborted) to count strided uint64 slots on a CUDA stream",
        py::arg("dst"), py::arg("stride_u64"), py::arg("offset_u64"), py::arg("count"),
        py::arg("value"), py::arg("stream") = std::nullopt, py::arg("abort_flag") = std::nullopt,
        py::arg("abort_value") = std::nullopt, py::call_guard<py::gil_scoped_release>());
}
