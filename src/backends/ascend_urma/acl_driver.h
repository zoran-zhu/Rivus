#pragma once

#include <ub/umdk/urma/urma_api.h>

#include <cstddef>
#include <cstdint>

#include "rivus/status.h"

namespace rivus::ascend_urma {

struct DriverHbmSeg {
    uint64_t base_addr = 0;
    uint64_t size_bytes = 0;
    urma_target_seg_t* tseg = nullptr;
    uint32_t token_value = 0;
};

struct DeviceHbmInfo {
    urma_context_t* ctx = nullptr;
    DriverHbmSeg default_hbm_seg{};
    urma_target_jetty_t* npu_tjetty = nullptr;
    urma_rjfr_t npu_rjfr{};
    uint32_t npu_jfr_token_value = 0;
};

// Process-wide ref-counted guard for urma_init()/urma_uninit().
// Keeps URMA initialized once DiscoverDeviceHbm populates its process-wide driver cache,
// and never calls urma_uninit() when CANN initialized URMA first (URMA_EEXIST).
class UrmaRuntimeGuard {
public:
    static Status Acquire();
    static void Release() noexcept;
    static void PinForProcessCache() noexcept;
};

// Discovers and caches the driver-owned URMA context, default HBM target segment, and NPU
// target JFR for device_id via a one-time 64B probe (no LD_PRELOAD required).
Expected<DeviceHbmInfo> DiscoverDeviceHbm(int32_t device_id, uint32_t set_device_retry_ms);

// Queries the driver-registered HBM segment backing [addr, addr + size_bytes).
// Returns ErrorCode::kNotFound if the address is not backed by a driver HBM segment on
// expected_ctx, or an error status if device binding or HAL lookup fails.
Expected<DriverHbmSeg> QueryDriverHbmSeg(
    int32_t device_id, urma_context_t* expected_ctx, uint64_t addr, size_t size_bytes);

// Returns true iff ptr is recognized by ACL as NPU device memory (covers both aclrtMalloc
// and PyTorch expandable_segments VMM allocations without misclassifying aclrtMallocHost).
bool IsAclDevicePointer(void* ptr, int32_t device_id);

// Allocates NUMA-local Ascend SVM-pinned host staging memory (one-time rail setup only).
void* AllocSvmHostBuffer(int32_t device_id, size_t size_bytes, int numa_node);
void FreeSvmHostBuffer(void* ptr) noexcept;

}  // namespace rivus::ascend_urma
