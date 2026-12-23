#pragma once

#include <cstdint>
#include <memory>

#include "rivus/transfer_backend.h"

namespace mooncake {
class TransferEngine;
}

namespace rivus {

// Wraps an unmodified upstream mooncake::TransferEngine.
// When constructed from a raw handle (e.g. Python TransferEngine.get_engine_ptr()),
// ownership stays with the caller.
std::shared_ptr<TransferBackend> CreateMooncakeTransferBackend(
    std::shared_ptr<mooncake::TransferEngine> engine);

std::shared_ptr<TransferBackend> CreateMooncakeTransferBackendFromPtr(uint64_t engine_ptr);

}  // namespace rivus
