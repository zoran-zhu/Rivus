#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "rivus/status.h"

namespace rivus {

using SegmentHandle = uint64_t;
using BatchHandle = uint64_t;

inline constexpr SegmentHandle kInvalidSegmentHandle = std::numeric_limits<uint64_t>::max();
inline constexpr BatchHandle kInvalidBatchHandle = std::numeric_limits<uint64_t>::max();

enum class TransferOpCode : uint8_t {
    kWrite = 0,
    kRead = 1,
};

enum class TransferPollState : uint8_t {
    kPending = 0,
    kCompleted = 1,
    kFailed = 2,
    kTimeout = 3,
};

struct TransferOp {
    TransferOpCode opcode = TransferOpCode::kWrite;
    void* local_addr = nullptr;
    SegmentHandle target_segment = kInvalidSegmentHandle;
    uint64_t remote_addr = 0;
    size_t length_bytes = 0;
    int local_device_hint = -1;
};

struct NicDeviceInfo {
    std::string name;
    int device_index = -1;
    int numa_node = -1;
};

// Registered local readable memory range used for O(1) source bounds validation.
struct RegisteredRegion {
    uint64_t base_addr = 0;
    uint64_t size_bytes = 0;

    bool Contains(uint64_t addr, uint64_t len_bytes) const noexcept {
        if (len_bytes == 0 || size_bytes == 0) return false;
        if (addr < base_addr) return false;
        const uint64_t offset = addr - base_addr;
        return offset <= size_bytes && len_bytes <= size_bytes - offset;
    }
};

// Narrow one-sided memory transfer abstraction isolating Rivus core from
// concrete backends (Mooncake TransferEngine, Ascend URMA, or future NIXL/UCX backends).
class TransferBackend {
public:
    virtual ~TransferBackend() = default;

    virtual std::string LocalEndpoint() const = 0;

    // Optional backend-owned host staging buffer allocator (e.g. SVM-pinned memory on Ascend).
    // Returning nullptr falls back to the runtime's default NUMA/aligned host allocator.
    virtual void* AllocHostBuffer(size_t size_bytes, int numa_node) {
        (void)size_bytes;
        (void)numa_node;
        return nullptr;
    }
    virtual void FreeHostBuffer(void* ptr, size_t size_bytes) noexcept {
        (void)ptr;
        (void)size_bytes;
    }

    // Registers [ptr, ptr + bytes) with the backend.
    // Canonical location tags: "*" or "" (backend auto-detect), "cpu" or "cpu:<numa>" (host
    // memory), "device", "cuda[:<idx>]", or "npu[:<idx>]" (accelerator memory).
    virtual Status RegisterMemory(
        void* ptr, size_t bytes, const std::string& location, bool remote_accessible) = 0;
    virtual Status UnregisterMemory(void* ptr) = 0;

    virtual Expected<SegmentHandle> OpenSegment(const std::string& endpoint) = 0;
    virtual Status CloseSegment(SegmentHandle handle) = 0;
    virtual void InvalidatePeer(const std::string& endpoint) = 0;

    virtual Expected<BatchHandle> SubmitTransfers(std::span<const TransferOp> ops) = 0;
    virtual Expected<TransferPollState> PollBatch(BatchHandle batch) = 0;
    virtual Status FreeBatch(BatchHandle batch) = 0;

    virtual std::vector<NicDeviceInfo> ListLocalNics() const = 0;
    virtual std::vector<RegisteredRegion> ListLocalMemoryRegions() const = 0;
};

}  // namespace rivus
