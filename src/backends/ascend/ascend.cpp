#include "rivus/backends/ascend.h"

#include <acl/acl.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef RIVUS_WITH_URMA
#include "urma_transport.h"
#endif

#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rivus {
namespace {

constexpr uint64_t kRemoteHandleBit = 1ULL << 62;
constexpr size_t kInlineOps = 64;

bool IsRemoteHandle(uint64_t handle) noexcept { return (handle & kRemoteHandleBit) != 0; }
uint64_t TagRemoteHandle(uint64_t handle) noexcept { return handle | kRemoteHandleBit; }
uint64_t UntagRemoteHandle(uint64_t handle) noexcept { return handle & ~kRemoteHandleBit; }

#ifdef __linux__
constexpr int kMpolDefault = 0;
constexpr int kMpolPreferred = 1;

void SetThreadPreferredNuma(int numa_node) noexcept {
    if (numa_node < 0 || numa_node >= 64) return;
    unsigned long nodemask = 1UL << numa_node;
    (void)syscall(SYS_set_mempolicy, kMpolPreferred, &nodemask, 64UL);
}

void ResetThreadNumaPolicy() noexcept {
    (void)syscall(SYS_set_mempolicy, kMpolDefault, nullptr, 0UL);
}
#else
void SetThreadPreferredNuma(int) noexcept {}
void ResetThreadNumaPolicy() noexcept {}
#endif

aclError BindDevice(int32_t device_id, uint32_t retry_ms = 0, bool force = false) {
    thread_local int32_t bound_device_id = -1;
    if (!force && bound_device_id == device_id) return ACL_SUCCESS;

    aclError rc = aclrtSetDevice(device_id);
    if (rc == ACL_SUCCESS) {
        bound_device_id = device_id;
        return ACL_SUCCESS;
    }
    if (retry_ms == 0) return rc;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(retry_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        rc = aclrtSetDevice(device_id);
        if (rc == ACL_SUCCESS) {
            bound_device_id = device_id;
            return ACL_SUCCESS;
        }
    }
    return rc;
}

bool IsDeviceLocation(const std::string& location) {
    return location == "npu" || location == "device" || location.rfind("npu:", 0) == 0;
}

void ExecuteHostOp(const TransferOp& op) {
    if (op.opcode == TransferOpCode::kWrite) {
        if (op.length_bytes == sizeof(uint64_t) && (op.remote_addr % alignof(uint64_t)) == 0) {
            uint64_t val = 0;
            std::memcpy(&val, op.local_addr, sizeof(val));
            __atomic_store_n(reinterpret_cast<uint64_t*>(op.remote_addr), val, __ATOMIC_RELEASE);
            return;
        }
        std::memcpy(reinterpret_cast<void*>(op.remote_addr), op.local_addr, op.length_bytes);
        return;
    }

    if (op.length_bytes % sizeof(uint64_t) == 0 && (op.remote_addr % alignof(uint64_t)) == 0) {
        const size_t count = op.length_bytes / sizeof(uint64_t);
        auto* dst = static_cast<uint64_t*>(op.local_addr);
        const auto* src = reinterpret_cast<const uint64_t*>(op.remote_addr);
        for (size_t i = 0; i < count; ++i) {
            dst[i] = __atomic_load_n(src + i, __ATOMIC_ACQUIRE);
        }
        return;
    }
    std::memcpy(op.local_addr, reinterpret_cast<const void*>(op.remote_addr), op.length_bytes);
}

class AscendBackend final : public RdmaBackend {
public:
    static Expected<std::shared_ptr<RdmaBackend>> Create(const AscendBackendConfig& config) {
        if (config.device_id < 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "device_id must be non-negative");
        }
        if (config.event_pool_size == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "event_pool_size must be positive");
        }

        aclError rc = BindDevice(config.device_id, config.set_device_retry_ms, /*force=*/true);
        if (rc != ACL_SUCCESS) {
            return Status::Error(ErrorCode::kInternal,
                "aclrtSetDevice(" + std::to_string(config.device_id) +
                    ") failed: " + std::to_string(rc));
        }

        const bool want_urma = config.urma_enabled || !config.urma_device_name.empty();
        std::shared_ptr<RdmaBackend> remote_urma;
        if (want_urma) {
#ifdef RIVUS_WITH_URMA
            auto urma_res = internal::CreateAscendUrmaTransport(config);
            if (!urma_res) return urma_res.status();
            remote_urma = std::move(*urma_res);
#else
            return Status::Error(ErrorCode::kInvalidArgument,
                "urma_enabled requires building Rivus with UMDK liburma (RIVUS_WITH_URMA)");
#endif
        }

        // FAST_LAUNCH | FAST_SYNC avoids default stream launch/sync overhead on Ascend 950 UB.
        aclrtStream stream = nullptr;
        rc = aclrtCreateStreamWithConfig(
            &stream, /*priority=*/0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC);
        if (rc != ACL_SUCCESS) {
            rc = aclrtCreateStream(&stream);
        }
        if (rc != ACL_SUCCESS) {
            return Status::Error(
                ErrorCode::kInternal, "aclrtCreateStream failed: " + std::to_string(rc));
        }

        // Pre-allocate ACL_EVENT_SYNC events; reusing without aclrtResetEvent eliminates the
        // ~260 us per-batch event bubble observed with default ACL events.
        std::vector<aclrtEvent> events;
        events.reserve(config.event_pool_size);
        for (size_t i = 0; i < config.event_pool_size; ++i) {
            aclrtEvent ev = nullptr;
            rc = aclrtCreateEventExWithFlag(&ev, ACL_EVENT_SYNC);
            if (rc != ACL_SUCCESS) {
                rc = aclrtCreateEvent(&ev);
            }
            if (rc != ACL_SUCCESS) {
                for (aclrtEvent created : events) {
                    (void)aclrtDestroyEvent(created);
                }
                (void)aclrtDestroyStream(stream);
                return Status::Error(ErrorCode::kResourceExhausted,
                    "aclrtCreateEvent failed: " + std::to_string(rc));
            }
            events.push_back(ev);
        }

        const std::string rail_name = config.rail_name.empty()
            ? ("npu" + std::to_string(config.device_id))
            : config.rail_name;
        return std::shared_ptr<RdmaBackend>(new AscendBackend(config.device_id, config.numa_node,
            rail_name, stream, std::move(events), std::move(remote_urma)));
    }

    ~AscendBackend() override {
        // Tear down remote URMA transport before local ACL stream/events.
        remote_urma_.reset();
        (void)BindDevice(device_id_, /*retry_ms=*/0, /*force=*/true);
        {
            std::lock_guard<std::mutex> lock(stream_mutex_);
            if (stream_) {
                (void)aclrtSynchronizeStream(stream_);
            }
        }
        {
            std::lock_guard<std::mutex> lock(region_mutex_);
            host_regions_.clear();
            device_regions_.clear();
            urma_registered_addrs_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(batch_mutex_);
            for (const auto& [_, ev] : active_batches_) {
                if (ev) (void)aclrtDestroyEvent(ev);
            }
            active_batches_.clear();
            for (aclrtEvent ev : free_events_) {
                if (ev) (void)aclrtDestroyEvent(ev);
            }
            free_events_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(stream_mutex_);
            if (stream_) {
                (void)aclrtDestroyStream(stream_);
                stream_ = nullptr;
            }
        }
    }

    std::string LocalEndpoint() const override { return local_endpoint_; }

    void* AllocHostBuffer(size_t size_bytes, int numa_node) override {
        if (size_bytes == 0) return nullptr;
        if (BindDevice(device_id_, /*retry_ms=*/0, /*force=*/true) != ACL_SUCCESS) return nullptr;
        const int target_node = numa_node >= 0 ? numa_node : rail_.numa_node;
        // Allocate SVM-pinned host memory on the preferred NUMA node; aclrtHostRegister is
        // rejected by halAsyncDmaCreate under Ascend 950 UB async DMA, while aclrtMallocHost
        // works with both local ACL H2D and UMDK URMA segment registration.
        SetThreadPreferredNuma(target_node);
        void* ptr = nullptr;
        const aclError rc = aclrtMallocHost(&ptr, size_bytes);
        if (rc == ACL_SUCCESS && ptr) {
            std::memset(ptr, 0, size_bytes);
        }
        ResetThreadNumaPolicy();
        return rc == ACL_SUCCESS ? ptr : nullptr;
    }

    void FreeHostBuffer(void* ptr, size_t size_bytes) noexcept override {
        (void)size_bytes;
        if (!ptr) return;
        (void)BindDevice(device_id_, /*retry_ms=*/0, /*force=*/true);
        (void)aclrtFreeHost(ptr);
    }

    Status RegisterMemory(
        void* ptr, size_t bytes, const std::string& location, bool remote_accessible) override {
        if (!ptr || bytes == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "invalid memory region");
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        const bool is_device = IsDeviceLocation(location);

        if (!is_device && remote_urma_) {
            Status s = remote_urma_->RegisterMemory(ptr, bytes, location, remote_accessible);
            if (!s.ok()) return s;
        }

        std::lock_guard<std::mutex> lock(region_mutex_);
        if (is_device) {
            device_regions_[addr] = bytes;
        } else {
            host_regions_[addr] = bytes;
            if (remote_urma_) {
                urma_registered_addrs_.insert(addr);
            }
        }
        return Status::Ok();
    }

    Status UnregisterMemory(void* ptr) override {
        if (!ptr) {
            return Status::Error(ErrorCode::kInvalidArgument, "null memory pointer");
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        bool unregister_urma = false;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(region_mutex_);
            if (device_regions_.erase(addr) > 0) {
                found = true;
            } else if (host_regions_.erase(addr) > 0) {
                found = true;
                unregister_urma = urma_registered_addrs_.erase(addr) > 0;
            }
        }
        if (!found) {
            return Status::Error(ErrorCode::kNotFound, "memory region not registered");
        }
        if (unregister_urma && remote_urma_) {
            return remote_urma_->UnregisterMemory(ptr);
        }
        return Status::Ok();
    }

    Expected<SegmentHandle> OpenSegment(const std::string& endpoint) override {
        if (endpoint.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "endpoint must be non-empty");
        }
        if (IsLocalEndpoint(endpoint)) {
            std::lock_guard<std::mutex> lock(segment_mutex_);
            const SegmentHandle handle = next_segment_++;
            open_local_segments_.insert(handle);
            return handle;
        }
        if (!remote_urma_) {
            return Status::Error(ErrorCode::kInvalidArgument,
                "remote endpoint " + endpoint + " requires AscendBackendConfig::urma_enabled=true");
        }
        auto remote_handle = remote_urma_->OpenSegment(endpoint);
        if (!remote_handle) return remote_handle.status();
        return TagRemoteHandle(*remote_handle);
    }

    Status CloseSegment(SegmentHandle handle) override {
        if (IsRemoteHandle(handle)) {
            if (!remote_urma_) {
                return Status::Error(ErrorCode::kNotFound, "unknown Ascend segment handle");
            }
            return remote_urma_->CloseSegment(UntagRemoteHandle(handle));
        }
        std::lock_guard<std::mutex> lock(segment_mutex_);
        if (open_local_segments_.erase(handle) == 0) {
            return Status::Error(ErrorCode::kNotFound, "unknown Ascend segment handle");
        }
        return Status::Ok();
    }

    void InvalidatePeer(const std::string& endpoint) override {
        if (remote_urma_ && !IsLocalEndpoint(endpoint)) {
            remote_urma_->InvalidatePeer(endpoint);
        }
    }

    Expected<BatchHandle> SubmitTransfers(std::span<const TransferOp> ops) override {
        if (ops.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "empty transfer batch");
        }

        const bool first_remote = IsRemoteHandle(ops[0].target_segment);
        for (size_t i = 1; i < ops.size(); ++i) {
            if (IsRemoteHandle(ops[i].target_segment) != first_remote) {
                return Status::Error(ErrorCode::kInvalidArgument,
                    "cannot mix local and remote segment handles in one batch");
            }
        }
        if (first_remote) {
            if (!remote_urma_) {
                return Status::Error(ErrorCode::kInvalidArgument, "unknown remote segment handle");
            }
            std::array<TransferOp, kInlineOps> inline_ops{};
            std::vector<TransferOp> overflow_ops;
            TransferOp* forwarded = inline_ops.data();
            if (ops.size() > kInlineOps) {
                overflow_ops.resize(ops.size());
                forwarded = overflow_ops.data();
            }
            for (size_t i = 0; i < ops.size(); ++i) {
                forwarded[i] = ops[i];
                forwarded[i].target_segment = UntagRemoteHandle(ops[i].target_segment);
            }
            auto batch =
                remote_urma_->SubmitTransfers(std::span<const TransferOp>(forwarded, ops.size()));
            if (!batch) return batch.status();
            return TagRemoteHandle(*batch);
        }

        return SubmitLocalAclTransfers(ops);
    }

    Expected<TransferPollState> PollBatch(BatchHandle batch) override {
        if (IsRemoteHandle(batch)) {
            if (!remote_urma_) {
                return Status::Error(ErrorCode::kNotFound, "unknown Ascend batch handle");
            }
            return remote_urma_->PollBatch(UntagRemoteHandle(batch));
        }

        aclrtEvent ev = nullptr;
        {
            std::lock_guard<std::mutex> lock(batch_mutex_);
            auto it = active_batches_.find(batch);
            if (it == active_batches_.end()) {
                return Status::Error(ErrorCode::kNotFound, "unknown Ascend batch handle");
            }
            ev = it->second;
        }
        if (!ev) return TransferPollState::kCompleted;
        if (const aclError brc = BindDevice(device_id_); brc != ACL_SUCCESS) {
            return Status::Error(
                ErrorCode::kTransferFailed, "aclrtSetDevice failed: " + std::to_string(brc));
        }

        aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        const aclError rc = aclrtQueryEventStatus(ev, &status);
        if (rc != ACL_SUCCESS) {
            return Status::Error(
                ErrorCode::kTransferFailed, "aclrtQueryEventStatus failed: " + std::to_string(rc));
        }
        return status == ACL_EVENT_RECORDED_STATUS_COMPLETE ? TransferPollState::kCompleted
                                                            : TransferPollState::kPending;
    }

    Status FreeBatch(BatchHandle batch) override {
        if (IsRemoteHandle(batch)) {
            if (!remote_urma_) {
                return Status::Error(ErrorCode::kNotFound, "unknown Ascend batch handle");
            }
            return remote_urma_->FreeBatch(UntagRemoteHandle(batch));
        }

        aclrtEvent ev = nullptr;
        {
            std::lock_guard<std::mutex> lock(batch_mutex_);
            auto it = active_batches_.find(batch);
            if (it == active_batches_.end()) {
                return Status::Error(ErrorCode::kNotFound, "unknown Ascend batch handle");
            }
            ev = it->second;
        }
        if (ev) {
            if (const aclError brc = BindDevice(device_id_); brc != ACL_SUCCESS) {
                return Status::Error(
                    ErrorCode::kTransferFailed, "aclrtSetDevice failed: " + std::to_string(brc));
            }
            aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
            const aclError qrc = aclrtQueryEventStatus(ev, &status);
            if (qrc != ACL_SUCCESS || status != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
                return Status::Error(ErrorCode::kTransferFailed, "Ascend batch still in flight");
            }
        }
        {
            std::lock_guard<std::mutex> lock(batch_mutex_);
            auto it = active_batches_.find(batch);
            if (it == active_batches_.end()) {
                return Status::Error(ErrorCode::kNotFound, "unknown Ascend batch handle");
            }
            active_batches_.erase(it);
            if (ev) free_events_.push_back(ev);
        }
        return Status::Ok();
    }

    std::vector<NicDeviceInfo> ListLocalNics() const override { return {rail_}; }

    std::vector<RegisteredRegion> ListLocalMemoryRegions() const override {
        std::lock_guard<std::mutex> lock(region_mutex_);
        std::vector<RegisteredRegion> out;
        out.reserve(host_regions_.size());
        for (const auto& [addr, size_bytes] : host_regions_) {
            out.push_back(RegisteredRegion{addr, size_bytes});
        }
        return out;
    }

private:
    AscendBackend(int32_t device_id, int numa_node, std::string rail_name, aclrtStream stream,
        std::vector<aclrtEvent> events, std::shared_ptr<RdmaBackend> remote_urma)
        : device_id_(device_id),
          rail_{std::move(rail_name), device_id, numa_node},
          local_alias_("ascend:" + rail_.name),
          local_endpoint_(remote_urma ? remote_urma->LocalEndpoint() : local_alias_),
          stream_(stream),
          free_events_(std::move(events)),
          remote_urma_(std::move(remote_urma)) {}

    bool IsLocalEndpoint(const std::string& endpoint) const noexcept {
        return endpoint == local_endpoint_ || endpoint == local_alias_;
    }

    Expected<BatchHandle> SubmitLocalAclTransfers(std::span<const TransferOp> ops) {
        {
            std::lock_guard<std::mutex> lock(segment_mutex_);
            for (const auto& op : ops) {
                if (open_local_segments_.find(op.target_segment) == open_local_segments_.end()) {
                    return Status::Error(ErrorCode::kInvalidArgument, "unknown segment handle");
                }
                if (!op.local_addr || op.remote_addr == 0 || op.length_bytes == 0) {
                    return Status::Error(ErrorCode::kInvalidArgument, "invalid transfer op");
                }
            }
        }

        // Classify each op under a single region_mutex_ acquisition (stack-buffered for common
        // batches) so H2D, D2H (including DirectPush offload where local_addr is NPU HBM), D2D,
        // and host-only flag ops all route cleanly without per-op mutex traffic or heap allocs.
        enum class OpRoute : uint8_t { kHost = 0, kH2D = 1, kD2H = 2, kD2D = 3 };
        std::array<OpRoute, kInlineOps> inline_routes{};
        std::vector<OpRoute> overflow_routes;
        OpRoute* routes = inline_routes.data();
        if (ops.size() > kInlineOps) {
            overflow_routes.resize(ops.size());
            routes = overflow_routes.data();
        }

        bool has_device_op = false;
        {
            std::lock_guard<std::mutex> lock(region_mutex_);
            for (size_t i = 0; i < ops.size(); ++i) {
                const auto& op = ops[i];
                const uint64_t src_addr = op.opcode == TransferOpCode::kWrite
                    ? reinterpret_cast<uint64_t>(op.local_addr)
                    : op.remote_addr;
                const uint64_t dst_addr = op.opcode == TransferOpCode::kWrite
                    ? op.remote_addr
                    : reinterpret_cast<uint64_t>(op.local_addr);
                const bool src_dev = IsDeviceAddress(src_addr, op.length_bytes);
                const bool dst_dev = IsDeviceAddress(dst_addr, op.length_bytes);
                if (!src_dev && !dst_dev) {
                    routes[i] = OpRoute::kHost;
                } else {
                    has_device_op = true;
                    routes[i] = (src_dev && dst_dev) ? OpRoute::kD2D
                        : dst_dev                    ? OpRoute::kH2D
                                                     : OpRoute::kD2H;
                }
            }
        }

        if (!has_device_op) {
            for (const auto& op : ops) {
                ExecuteHostOp(op);
            }
            const BatchHandle handle = next_batch_.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(batch_mutex_);
            active_batches_.emplace(handle, nullptr);
            return handle;
        }

        aclrtEvent ev = AcquireEvent();
        if (!ev) {
            return Status::Error(ErrorCode::kResourceExhausted, "Ascend ACL event pool exhausted");
        }

        {
            std::lock_guard<std::mutex> lock(stream_mutex_);
            aclError rc = BindDevice(device_id_);
            if (rc != ACL_SUCCESS) {
                ReleaseEvent(ev);
                return Status::Error(
                    ErrorCode::kTransferFailed, "aclrtSetDevice failed: " + std::to_string(rc));
            }
            for (size_t i = 0; i < ops.size(); ++i) {
                const auto& op = ops[i];
                if (routes[i] == OpRoute::kHost) {
                    ExecuteHostOp(op);
                    continue;
                }
                const uint64_t src_addr = op.opcode == TransferOpCode::kWrite
                    ? reinterpret_cast<uint64_t>(op.local_addr)
                    : op.remote_addr;
                const uint64_t dst_addr = op.opcode == TransferOpCode::kWrite
                    ? op.remote_addr
                    : reinterpret_cast<uint64_t>(op.local_addr);
                const aclrtMemcpyKind kind = routes[i] == OpRoute::kD2D
                    ? ACL_MEMCPY_DEVICE_TO_DEVICE
                    : (routes[i] == OpRoute::kH2D ? ACL_MEMCPY_HOST_TO_DEVICE
                                                  : ACL_MEMCPY_DEVICE_TO_HOST);
                // All H2D/D2H/D2D transfers run asynchronously on the dedicated stream so
                // concurrent D2H never collides on synchronous aclrtMemcpy's shared URMA channel.
                rc = aclrtMemcpyAsync(reinterpret_cast<void*>(dst_addr), op.length_bytes,
                    reinterpret_cast<const void*>(src_addr), op.length_bytes, kind, stream_);
                if (rc != ACL_SUCCESS) {
                    ReleaseEvent(ev);
                    return Status::Error(ErrorCode::kTransferFailed,
                        "aclrtMemcpyAsync failed: " + std::to_string(rc));
                }
            }
            rc = aclrtRecordEvent(ev, stream_);
            if (rc != ACL_SUCCESS) {
                ReleaseEvent(ev);
                return Status::Error(
                    ErrorCode::kTransferFailed, "aclrtRecordEvent failed: " + std::to_string(rc));
            }
        }

        const BatchHandle handle = next_batch_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(batch_mutex_);
        active_batches_.emplace(handle, ev);
        return handle;
    }

    // requires region_mutex_
    bool IsDeviceAddress(uint64_t addr, size_t len) const {
        for (const auto& [base, size] : device_regions_) {
            if (RegisteredRegion{base, size}.Contains(addr, len)) return true;
        }
        return false;
    }

    aclrtEvent AcquireEvent() {
        std::lock_guard<std::mutex> lock(batch_mutex_);
        if (free_events_.empty()) return nullptr;
        aclrtEvent ev = free_events_.back();
        free_events_.pop_back();
        return ev;
    }

    void ReleaseEvent(aclrtEvent ev) {
        std::lock_guard<std::mutex> lock(batch_mutex_);
        free_events_.push_back(ev);
    }

    int32_t device_id_ = 0;
    NicDeviceInfo rail_;
    std::string local_alias_;
    std::string local_endpoint_;
    aclrtStream stream_ = nullptr;
    std::mutex stream_mutex_;

    mutable std::mutex region_mutex_;
    std::unordered_map<uint64_t, size_t> host_regions_;
    std::unordered_map<uint64_t, size_t> device_regions_;
    std::unordered_set<uint64_t> urma_registered_addrs_;

    std::mutex segment_mutex_;
    std::unordered_set<SegmentHandle> open_local_segments_;
    SegmentHandle next_segment_ = 1;

    std::atomic<BatchHandle> next_batch_{1};
    std::mutex batch_mutex_;
    std::unordered_map<BatchHandle, aclrtEvent> active_batches_;
    std::vector<aclrtEvent> free_events_;

    std::shared_ptr<RdmaBackend> remote_urma_;
};

}  // namespace

Expected<std::shared_ptr<RdmaBackend>> CreateAscendBackend(const AscendBackendConfig& config) {
    return AscendBackend::Create(config);
}

}  // namespace rivus
