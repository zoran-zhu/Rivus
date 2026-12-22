#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "rivus/rdma_backend.h"

namespace rivus {

struct AscendBackendConfig {
    // Local NPU device settings (CANN ACL async DMA over intra-node UB).
    int32_t device_id = 0;
    int numa_node = -1;
    std::string rail_name;
    size_t event_pool_size = 64;
    // Bounded retry window for aclrtSetDevice to absorb kernel UB jetty reclamation
    // immediately after a process restart.
    uint32_t set_device_retry_ms = 1000;

    // Optional inter-node UB/URMA transport (activated when urma_enabled is true or
    // urma_device_name is non-empty). Local endpoints still use the zero-copy ACL fast path;
    // remote endpoints automatically route through UMDK URMA.
    bool urma_enabled = false;
    std::string urma_device_name;
    uint32_t urma_eid_index = 0;
    std::string urma_bind_host = "0.0.0.0";
    uint16_t urma_listen_port = 0;
    std::string urma_advertise_host;
    uint32_t urma_jfs_depth = 2048;
    uint32_t urma_jfr_depth = 256;
    uint32_t urma_jfc_depth = 4096;
    uint32_t urma_connect_timeout_ms = 5000;
};

// Creates a unified Huawei Ascend RdmaBackend that routes intra-node transfers
// through CANN ACL async DMA (H2D/D2H/D2D) and inter-node transfers through
// UMDK URMA over UnifiedBus when enabled. Requires process-level ACL
// initialization (e.g. via torch_npu or aclInit) before creation.
Expected<std::shared_ptr<RdmaBackend>> CreateAscendBackend(const AscendBackendConfig& config);

}  // namespace rivus
