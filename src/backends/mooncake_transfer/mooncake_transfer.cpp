#include "rivus/backends/mooncake_transfer.h"

#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "transfer_engine.h"

namespace rivus {
namespace {

int ReadNicNuma(const std::string& device_name) {
    if (device_name.empty() || device_name == "." || device_name == ".." ||
        device_name.find('/') != std::string::npos) {
        return -1;
    }
    std::ifstream node_file("/sys/class/infiniband/" + device_name + "/device/numa_node");
    int node = -1;
    return (node_file >> node) ? node : -1;
}

class MooncakeTransferBackend final : public TransferBackend {
public:
    explicit MooncakeTransferBackend(std::shared_ptr<mooncake::TransferEngine> engine)
        : engine_(std::move(engine)) {}

    std::string LocalEndpoint() const override { return engine_->getLocalIpAndPort(); }

    Status RegisterMemory(
        void* ptr, size_t bytes, const std::string& location, bool remote_accessible) override {
        // Map generic host/CUDA tags to wildcard so Mooncake auto-detects exact GPU/HIP/NUMA
        // topology (matching TransferEngine.register_memory), while passing explicit overrides
        // such as "cpu:<numa>" or "npu:<idx>" through verbatim.
        const bool use_wildcard = location.empty() || location == "cpu" || location == "cuda" ||
            location == "device" || location.starts_with("cuda:");
        const std::string& loc = use_wildcard ? mooncake::kWildcardLocation : location;
        const int rc = engine_->registerLocalMemory(ptr, bytes, loc, remote_accessible,
            /*update_metadata=*/remote_accessible);
        if (rc != 0) {
            return Status::Error(ErrorCode::kTransferFailed,
                "mooncake registerLocalMemory failed with code " + std::to_string(rc));
        }
        std::lock_guard<std::mutex> lock(mutex_);
        mr_remote_flags_[ptr] = remote_accessible;
        return Status::Ok();
    }

    Status UnregisterMemory(void* ptr) override {
        bool update_metadata = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = mr_remote_flags_.find(ptr);
            if (it != mr_remote_flags_.end()) {
                update_metadata = it->second;
            }
        }
        const int rc = engine_->unregisterLocalMemory(ptr, update_metadata);
        if (rc != 0) {
            return Status::Error(ErrorCode::kTransferFailed,
                "mooncake unregisterLocalMemory failed with code " + std::to_string(rc));
        }
        std::lock_guard<std::mutex> lock(mutex_);
        mr_remote_flags_.erase(ptr);
        return Status::Ok();
    }

    Expected<SegmentHandle> OpenSegment(const std::string& endpoint) override {
        const auto handle = engine_->openSegment(endpoint);
        if (static_cast<intptr_t>(handle) < 0) {
            return Status::Error(
                ErrorCode::kTransferFailed, "mooncake openSegment failed for " + endpoint);
        }
        return static_cast<SegmentHandle>(handle);
    }

    Status CloseSegment(SegmentHandle handle) override {
        const int rc = engine_->closeSegment(static_cast<mooncake::SegmentHandle>(handle));
        if (rc != 0) {
            return Status::Error(ErrorCode::kTransferFailed, "mooncake closeSegment failed");
        }
        return Status::Ok();
    }

    void InvalidatePeer(const std::string& endpoint) override {
        // Guard local segment so unmodified upstream Mooncake never evicts LOCAL_SEGMENT_ID.
        if (endpoint == LocalEndpoint()) return;
        (void)engine_->syncSegmentCache(endpoint);
    }

    Expected<BatchHandle> SubmitTransfers(std::span<const TransferOp> ops) override {
        if (ops.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "empty transfer batch");
        }
        const auto batch = engine_->allocateBatchID(ops.size());
        if (batch == mooncake::INVALID_BATCH_ID) {
            return Status::Error(ErrorCode::kTransferFailed, "mooncake allocateBatchID failed");
        }
        // Reuse thread-local request storage to avoid per-transfer heap allocations on the hot
        // path; upstream mooncake::TransferEngine::submitTransfer consumes entries synchronously.
        thread_local std::vector<mooncake::TransferRequest> reqs;
        reqs.clear();
        reqs.reserve(ops.size());
        for (const auto& op : ops) {
            mooncake::TransferRequest req;
            req.opcode = op.opcode == TransferOpCode::kWrite ? mooncake::TransferRequest::WRITE
                                                             : mooncake::TransferRequest::READ;
            req.source = op.local_addr;
            req.target_id = static_cast<mooncake::SegmentHandle>(op.target_segment);
            req.target_offset = op.remote_addr;
            req.length = op.length_bytes;
            reqs.push_back(req);
        }
        const auto status = engine_->submitTransfer(batch, reqs);
        if (!status.ok()) {
            (void)engine_->freeBatchID(batch);
            return Status::Error(ErrorCode::kTransferFailed,
                "mooncake submitTransfer failed: " + std::string(status.message()));
        }
        const auto handle = static_cast<BatchHandle>(batch);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            batch_sizes_[handle] = ops.size();
        }
        return handle;
    }

    Expected<TransferPollState> PollBatch(BatchHandle batch) override {
        size_t op_count = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = batch_sizes_.find(batch);
            if (it == batch_sizes_.end()) {
                return Status::Error(ErrorCode::kInvalidArgument, "unknown mooncake batch handle");
            }
            op_count = it->second;
        }
        bool all_completed = true;
        for (size_t i = 0; i < op_count; ++i) {
            mooncake::TransferStatus status;
            const auto result =
                engine_->getTransferStatus(static_cast<mooncake::BatchID>(batch), i, status);
            if (!result.ok()) {
                return Status::Error(ErrorCode::kTransferFailed,
                    "mooncake getTransferStatus failed: " + std::string(result.message()));
            }
            switch (status.s) {
                case mooncake::TransferStatusEnum::COMPLETED:
                    break;
                case mooncake::TransferStatusEnum::FAILED:
                    return TransferPollState::kFailed;
                case mooncake::TransferStatusEnum::TIMEOUT:
                    return TransferPollState::kTimeout;
                default:
                    all_completed = false;
                    break;
            }
        }
        return all_completed ? TransferPollState::kCompleted : TransferPollState::kPending;
    }

    Status FreeBatch(BatchHandle batch) override {
        const auto status = engine_->freeBatchID(static_cast<mooncake::BatchID>(batch));
        if (!status.ok()) {
            return Status::Error(ErrorCode::kTransferFailed,
                "mooncake freeBatchID busy/failed: " + std::string(status.message()));
        }
        std::lock_guard<std::mutex> lock(mutex_);
        batch_sizes_.erase(batch);
        return Status::Ok();
    }

    std::vector<NicDeviceInfo> ListLocalNics() const override {
        std::vector<NicDeviceInfo> nics;
        auto meta = engine_->getMetadata();
        if (!meta) return nics;
        const auto desc = meta->getSegmentDescByID(mooncake::LOCAL_SEGMENT_ID);
        if (!desc) return nics;
        nics.reserve(desc->devices.size());
        for (size_t i = 0; i < desc->devices.size(); ++i) {
            nics.push_back(NicDeviceInfo{
                desc->devices[i].name,
                static_cast<int>(i),
                ReadNicNuma(desc->devices[i].name),
            });
        }
        return nics;
    }

    std::vector<RegisteredRegion> ListLocalMemoryRegions() const override {
        std::vector<RegisteredRegion> regions;
        auto meta = engine_->getMetadata();
        if (!meta) return regions;
        const auto desc = meta->getSegmentDescByID(mooncake::LOCAL_SEGMENT_ID);
        if (!desc) return regions;
        regions.reserve(desc->buffers.size());
        for (const auto& buf : desc->buffers) {
            if (buf.addr != 0 && buf.length > 0) {
                regions.push_back(RegisteredRegion{buf.addr, buf.length});
            }
        }
        return regions;
    }

private:
    std::shared_ptr<mooncake::TransferEngine> engine_;
    std::mutex mutex_;
    std::unordered_map<BatchHandle, size_t> batch_sizes_;
    std::unordered_map<void*, bool> mr_remote_flags_;
};

}  // namespace

std::shared_ptr<TransferBackend> CreateMooncakeTransferBackend(
    std::shared_ptr<mooncake::TransferEngine> engine) {
    if (!engine) return nullptr;
    return std::make_shared<MooncakeTransferBackend>(std::move(engine));
}

std::shared_ptr<TransferBackend> CreateMooncakeTransferBackendFromPtr(uint64_t engine_ptr) {
    if (engine_ptr == 0) return nullptr;
    auto* raw = reinterpret_cast<mooncake::TransferEngine*>(engine_ptr);
    std::shared_ptr<mooncake::TransferEngine> non_owning(raw, [](mooncake::TransferEngine*) {});
    return std::make_shared<MooncakeTransferBackend>(std::move(non_owning));
}

}  // namespace rivus
