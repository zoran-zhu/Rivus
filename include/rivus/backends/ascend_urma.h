#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "rivus/status.h"
#include "rivus/transfer_backend.h"

namespace rivus {

// Configuration for the pure user-space URMA Ascend 950DT backend.
struct AscendUrmaBackendConfig {
    int32_t device_id = 0;
    int numa_node = -1;
    // Logical rail name exposed via ListLocalNics() (defaults to "npu<device_id>").
    std::string rail_name;
    // Retry window for aclrtSetDevice() during process startup.
    uint32_t set_device_retry_ms = 5000;

    // Embedded TCP OOB metadata server for peer JFR / segment exchange over UnifiedBus.
    // connect_timeout_ms applies to both TCP connect and metadata I/O timeouts (> 0).
    std::string bind_host = "0.0.0.0";
    uint16_t listen_port = 0;
    std::string advertise_host;
    uint32_t connect_timeout_ms = 5000;

    // URMA RM queue depths (require jfs_depth >= 64, jfr_depth > 0, jfc_depth >= jfs_depth).
    uint32_t jfs_depth = 4096;
    uint32_t jfr_depth = 256;
    uint32_t jfc_depth = 4096;
};

// Creates a unified pure-URMA TransferBackend bound to a single Ascend 950DT NPU.
// Handles local Host <-> NPU HBM and remote Host <-> Host/HBM transfers over one RM pipeline.
// Requires UMDK liburma and Ascend HAL SVM-URMA support; fails fast if unavailable.
Expected<std::shared_ptr<TransferBackend>> CreateAscendUrmaBackend(
    const AscendUrmaBackendConfig& config = {});

}  // namespace rivus
