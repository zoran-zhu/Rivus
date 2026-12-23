#pragma once

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rivus/transfer_backend.h"

namespace rivus::testing {

// In-memory TransferBackend that executes WRITE/READ via memcpy on process
// virtual addresses, with deterministic batch lifecycle tracking and fault injection.
class MockTransferBackend final : public TransferBackend {
public:
    explicit MockTransferBackend(std::string local_endpoint = "127.0.0.1:15000")
        : local_endpoint_(std::move(local_endpoint)) {}

    std::string LocalEndpoint() const override { return local_endpoint_; }

    void* AllocHostBuffer(size_t size_bytes, int numa_node) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!use_custom_host_alloc_ || size_bytes == 0) return nullptr;
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 64, size_bytes) != 0) return nullptr;
        std::memset(ptr, 0, size_bytes);
        ++alloc_host_calls_;
        last_alloc_numa_ = numa_node;
        host_buffers_[reinterpret_cast<uint64_t>(ptr)] = size_bytes;
        return ptr;
    }

    void FreeHostBuffer(void* ptr, size_t size_bytes) noexcept override {
        if (!ptr) return;
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (registered_mrs_.find(addr) != registered_mrs_.end()) {
                freed_while_registered_ = true;
            }
            auto it = host_buffers_.find(addr);
            if (it != host_buffers_.end() && it->second == size_bytes) {
                host_buffers_.erase(it);
            }
            ++free_host_calls_;
        }
        std::free(ptr);
    }

    Status RegisterMemory(
        void* ptr, size_t bytes, const std::string& location, bool remote_accessible) override {
        (void)location;
        (void)remote_accessible;
        if (!ptr || bytes == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "invalid memory region");
        }
        std::lock_guard<std::mutex> lock(mutex_);
        registered_mrs_[reinterpret_cast<uint64_t>(ptr)] = bytes;
        return Status::Ok();
    }

    Status UnregisterMemory(void* ptr) override {
        std::lock_guard<std::mutex> lock(mutex_);
        registered_mrs_.erase(reinterpret_cast<uint64_t>(ptr));
        return Status::Ok();
    }

    Expected<SegmentHandle> OpenSegment(const std::string& endpoint) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (endpoint.empty()) {
            return Expected<SegmentHandle>(ErrorCode::kInvalidArgument, "empty endpoint");
        }
        const SegmentHandle h = next_segment_++;
        open_segments_[h] = endpoint;
        return h;
    }

    Status CloseSegment(SegmentHandle handle) override {
        std::lock_guard<std::mutex> lock(mutex_);
        open_segments_.erase(handle);
        return Status::Ok();
    }

    void InvalidatePeer(const std::string& endpoint) override {
        if (endpoint == local_endpoint_) return;
        std::lock_guard<std::mutex> lock(mutex_);
        invalidated_peers_.push_back(endpoint);
    }

    Expected<BatchHandle> SubmitTransfers(std::span<const TransferOp> ops) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (fail_next_submit_) {
            fail_next_submit_ = false;
            return Expected<BatchHandle>(ErrorCode::kTransferFailed, "injected submit failure");
        }
        if (ops.empty()) {
            return Expected<BatchHandle>(ErrorCode::kInvalidArgument, "empty ops");
        }
        for (const auto& op : ops) {
            if (open_segments_.find(op.target_segment) == open_segments_.end()) {
                return Expected<BatchHandle>(
                    ErrorCode::kInvalidArgument, "submit on closed or unknown segment handle");
            }
        }
        const bool inject_fail = fail_next_poll_;
        if (fail_next_poll_) fail_next_poll_ = false;

        if (!inject_fail) {
            for (const auto& op : ops) {
                if (op.opcode == TransferOpCode::kWrite) {
                    if (op.length_bytes == sizeof(uint64_t) &&
                        (op.remote_addr % alignof(uint64_t)) == 0) {
                        uint64_t val = 0;
                        std::memcpy(&val, op.local_addr, sizeof(val));
                        __atomic_store_n(
                            reinterpret_cast<uint64_t*>(op.remote_addr), val, __ATOMIC_RELEASE);
                    } else {
                        std::memcpy(reinterpret_cast<void*>(op.remote_addr), op.local_addr,
                            op.length_bytes);
                    }
                    ++write_count_;
                    write_bytes_ += op.length_bytes;
                } else {
                    if (op.length_bytes % sizeof(uint64_t) == 0 &&
                        (op.remote_addr % alignof(uint64_t)) == 0) {
                        const size_t n = op.length_bytes / sizeof(uint64_t);
                        auto* dst = static_cast<uint64_t*>(op.local_addr);
                        const auto* src = reinterpret_cast<const uint64_t*>(op.remote_addr);
                        for (size_t i = 0; i < n; ++i) {
                            dst[i] = __atomic_load_n(src + i, __ATOMIC_ACQUIRE);
                        }
                    } else {
                        std::memcpy(op.local_addr, reinterpret_cast<const void*>(op.remote_addr),
                            op.length_bytes);
                    }
                    ++read_count_;
                }
            }
        }
        const BatchHandle batch = next_batch_++;
        ++submit_count_;
        batches_[batch] = BatchState{
            pending_polls_before_complete_,
            inject_fail ? TransferPollState::kFailed : TransferPollState::kCompleted,
        };
        return batch;
    }

    Expected<TransferPollState> PollBatch(BatchHandle batch) override {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = batches_.find(batch);
        if (it == batches_.end()) {
            return Expected<TransferPollState>(ErrorCode::kNotFound, "unknown batch");
        }
        if (it->second.remaining_pending > 0) {
            --it->second.remaining_pending;
            return TransferPollState::kPending;
        }
        return it->second.terminal_state;
    }

    Status FreeBatch(BatchHandle batch) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (batches_.erase(batch) == 0) {
            return Status::Error(ErrorCode::kNotFound, "batch already freed");
        }
        return Status::Ok();
    }

    std::vector<NicDeviceInfo> ListLocalNics() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return nics_;
    }

    std::vector<RegisteredRegion> ListLocalMemoryRegions() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return local_regions_;
    }

    // --- Test helpers ---
    void EnableCustomHostAlloc() {
        std::lock_guard<std::mutex> lock(mutex_);
        use_custom_host_alloc_ = true;
    }

    size_t alloc_host_calls() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return alloc_host_calls_;
    }

    size_t free_host_calls() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return free_host_calls_;
    }

    size_t live_host_buffers() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return host_buffers_.size();
    }

    bool freed_while_registered() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return freed_while_registered_;
    }

    int last_alloc_numa() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return last_alloc_numa_;
    }

    void AddNic(NicDeviceInfo nic) {
        std::lock_guard<std::mutex> lock(mutex_);
        nics_.push_back(std::move(nic));
    }

    void AddLocalRegion(uint64_t base_addr, uint64_t size_bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        local_regions_.push_back(RegisteredRegion{base_addr, size_bytes});
    }

    void InjectNextSubmitFailure() {
        std::lock_guard<std::mutex> lock(mutex_);
        fail_next_submit_ = true;
    }

    void InjectNextPollFailure() {
        std::lock_guard<std::mutex> lock(mutex_);
        fail_next_poll_ = true;
    }

    void SetPendingPolls(int count) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_polls_before_complete_ = count;
    }

    size_t active_batches() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return batches_.size();
    }

    size_t registered_mr_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return registered_mrs_.size();
    }

    uint64_t write_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return write_count_;
    }

    uint64_t submit_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return submit_count_;
    }

    uint64_t write_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return write_bytes_;
    }

    std::vector<std::string> invalidated_peers() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return invalidated_peers_;
    }

private:
    struct BatchState {
        int remaining_pending = 0;
        TransferPollState terminal_state = TransferPollState::kCompleted;
    };

    std::string local_endpoint_;
    mutable std::mutex mutex_;
    std::vector<NicDeviceInfo> nics_;
    std::vector<RegisteredRegion> local_regions_;
    std::unordered_map<uint64_t, size_t> registered_mrs_;
    std::unordered_map<SegmentHandle, std::string> open_segments_;
    std::unordered_map<BatchHandle, BatchState> batches_;
    std::vector<std::string> invalidated_peers_;
    SegmentHandle next_segment_ = 1;
    BatchHandle next_batch_ = 1;
    uint64_t write_count_ = 0;
    uint64_t submit_count_ = 0;
    uint64_t read_count_ = 0;
    uint64_t write_bytes_ = 0;
    int pending_polls_before_complete_ = 0;
    bool fail_next_submit_ = false;
    bool fail_next_poll_ = false;
    bool use_custom_host_alloc_ = false;
    bool freed_while_registered_ = false;
    size_t alloc_host_calls_ = 0;
    size_t free_host_calls_ = 0;
    int last_alloc_numa_ = -1;
    std::unordered_map<uint64_t, size_t> host_buffers_;
};

}  // namespace rivus::testing
