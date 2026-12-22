#pragma once

#include <memory>

#include "rivus/backends/ascend.h"

namespace rivus::internal {

// Internal inter-node UMDK URMA transport used by AscendBackend for remote peers.
Expected<std::shared_ptr<RdmaBackend>> CreateAscendUrmaTransport(const AscendBackendConfig& config);

}  // namespace rivus::internal
