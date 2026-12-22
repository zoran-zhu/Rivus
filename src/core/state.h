#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/buffer_pool.h"
#include "core/constants.h"
#include "core/copy.h"
#include "core/rate_controller.h"
#include "rivus/transport_runtime.h"

namespace rivus {

template <typename T>
class FlightQueue {
public:
    explicit FlightQueue(size_t capacity) : slots_(std::max<size_t>(1, capacity)) {}

    bool empty() const noexcept { return size_ == 0; }
    T& front() { return slots_[head_]; }

    void push_back(const T& value) {
        assert(size_ < slots_.size());
        slots_[tail_] = value;
        if (++tail_ == slots_.size()) tail_ = 0;
        ++size_;
    }

    void pop_front() {
        assert(size_ > 0);
        if (++head_ == slots_.size()) head_ = 0;
        --size_;
    }

private:
    std::vector<T> slots_;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t size_ = 0;
};

inline uint64_t NowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline void RelaxCpu() {
#if defined(__x86_64__)
    for (int i = 0; i < 64; ++i) __builtin_ia32_pause();
#elif defined(__aarch64__)
    for (int i = 0; i < 64; ++i) asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Move-only RAII wrapper for NUMA-local RDMA-registered host memory of one rail (gather buffer
// pool + per-session control scratch), sized by HardwareProfile to stay resident in the local
// NUMA LLC.
class RailArena {
public:
    using FreeFn = void (*)(void* ctx, void* ptr, size_t size_bytes) noexcept;

    RailArena() = default;
    RailArena(
        void* ptr, size_t size_bytes, FreeFn free_fn = nullptr, void* free_ctx = nullptr) noexcept
        : ptr_(ptr), size_bytes_(size_bytes), free_fn_(free_fn), free_ctx_(free_ctx) {}
    ~RailArena() { Reset(); }

    RailArena(const RailArena&) = delete;
    RailArena& operator=(const RailArena&) = delete;

    RailArena(RailArena&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_bytes_(std::exchange(other.size_bytes_, 0)),
          free_fn_(std::exchange(other.free_fn_, nullptr)),
          free_ctx_(std::exchange(other.free_ctx_, nullptr)) {}

    RailArena& operator=(RailArena&& other) noexcept {
        if (this != &other) {
            Reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_bytes_ = std::exchange(other.size_bytes_, 0);
            free_fn_ = std::exchange(other.free_fn_, nullptr);
            free_ctx_ = std::exchange(other.free_ctx_, nullptr);
        }
        return *this;
    }

    void* data() const noexcept { return ptr_; }
    size_t size_bytes() const noexcept { return size_bytes_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void Reset() noexcept {
        if (!ptr_) return;
        if (free_fn_) {
            free_fn_(free_ctx_, ptr_, size_bytes_);
        } else {
            std::free(ptr_);
        }
        ptr_ = nullptr;
        size_bytes_ = 0;
        free_fn_ = nullptr;
        free_ctx_ = nullptr;
    }

private:
    void* ptr_ = nullptr;
    size_t size_bytes_ = 0;
    FreeFn free_fn_ = nullptr;
    void* free_ctx_ = nullptr;
};

struct TransportRuntime::GatherWorker {
    std::thread thread;
    std::atomic<bool> busy{false};
    std::atomic<uint64_t> task_sequence{0};
    // Written by rail runner before task_sequence release-increment; read by worker after acquire.
    GatherSession* session = nullptr;
    uint64_t first_chunk = 0;
    uint64_t end_chunk = 0;
    uint64_t chunk_stride = 1;
};

struct TransportRuntime::DirectSession {
    uint64_t session_id = 0;
    std::string peer_endpoint;
    Rail* rail = nullptr;
    TrafficPriority priority = TrafficPriority::kForeground;

    std::atomic<uint64_t> requested_bytes_per_sec{0};
    std::atomic<uint64_t> effective_bytes_per_sec{0};
    std::atomic<bool> cancel_requested{false};

    // Protected by TransportRuntime::mutex_.
    size_t active_calls = 0;
    bool closed = false;

    // Protected by push_mutex (serializes PushRanges on the same session).
    std::mutex push_mutex;
    SegmentHandle target_segment = kInvalidSegmentHandle;
    TokenBucket bucket;
    std::vector<TransferOp> batch_ops;
};

struct TransportRuntime::Rail {
    // Immutable after rail creation (GetOrCreateRail).
    std::string name;
    int numa_node = -1;
    int nic_index = -1;
    int runner_cpu = -1;
    std::vector<int> gather_cpus;
    size_t chunk_bytes = 0;

    // Lazily initialized on first StartGatherPushSession (protected by TransportRuntime::mutex_).
    bool gather_ready = false;
    RailArena arena;
    size_t pool_chunks = 0;
    size_t doorbell_scratch_bytes = 0;
    size_t scratch_stride_bytes = 0;
    std::unique_ptr<GatherBufferPool> buffer_pool;
    size_t max_layers = 0;
    size_t max_chunks_per_write = 1;
    size_t chunks_per_worker_task = 4;
    size_t burst_bytes = 0;

    // Owned exclusively by the rail runner thread once started.
    size_t submit_cursor = 0;
    size_t gather_cursor = 0;
    bool rates_need_update = false;
    TokenBucket total_bucket;
    std::vector<std::unique_ptr<GatherWorker>> workers;
    std::thread runner;

    // Protected by control_mutex (shared between control plane and rail runner).
    std::mutex control_mutex;
    std::condition_variable cv;
    RateController rate_controller;
    std::vector<BufferShare> buffer_shares;
    std::vector<RateAllocation> rate_shares;
    std::vector<GatherSession*> session_slots;
    std::vector<GatherSession*> active_sessions;
    std::vector<DirectSession*> direct_sessions;
    bool direct_rates_pending = false;
    uint64_t direct_rate_generation = 0;
    uint64_t direct_rate_applied = 0;

    // Serializes background direct pushes on this rail when rate limiting is enabled.
    std::mutex background_mutex;

    // Cross-thread atomics.
    std::atomic<uint64_t> remaining_bandwidth_bytes_per_sec{0};
    std::atomic<bool> control_pending{false};
    std::atomic<bool> shutdown{false};
};

struct TransportRuntime::TransferState {
    struct DataTransfer {
        BatchHandle batch = kInvalidBatchHandle;
        uint64_t end_chunk = 0;
    };

    const GatherChunkLayout& chunk_layout;
    size_t total_chunks = 0;
    // Monotonic prefix cursors starting at 0 (number of chunks advanced through each stage).
    uint64_t reserved_chunks = 0;
    uint64_t gathered_chunks = 0;
    uint64_t submitted_chunks = 0;
    uint64_t completed_chunks = 0;
    uint64_t submitted_bytes = 0;
    std::vector<uint64_t> next_chunk_by_worker;
    size_t next_doorbell_layer = 0;
    // Initialized to ring_slots so the receiver starts with a full ring of free slots, and so
    // (credited_layers - ring_slots) never underflows unsigned arithmetic.
    size_t credited_layers = 0;
    std::atomic<size_t> gather_tasks{0};
    FlightQueue<DataTransfer> data_transfers;
    FlightQueue<BatchHandle> doorbell_transfers;
    SegmentHandle target_segment = kInvalidSegmentHandle;
    TokenBucket rate_bucket;
    uint64_t effective_bytes_per_sec = 0;
    bool can_submit_data = true;
    uint64_t gather_ahead_bytes = 0;
    uint64_t credit_wait_ns = 0;
    bool stopping = false;
    bool error_published = false;
    uint64_t started_ns = 0;
    GatherBuffer gather_buffer;

    explicit TransferState(const GatherSession& session);
};

struct TransportRuntime::GatherSession {
    ~GatherSession();

    // Immutable after StartGatherPushSession initializes the slot.
    uint64_t session_id = 0;
    std::string receiver_endpoint;
    GatherLayout layout;
    GatherChunkLayout chunk_layout;
    size_t num_layers = 0;
    size_t slot_bytes = 0;
    std::vector<uint64_t> layer_offsets;
    uint64_t ring_base_addr = 0;
    uint64_t warmup_addr = 0;
    uint64_t doorbell_base_addr = 0;
    uint32_t ring_slots = 0;
    int nic_index = -1;
    Rail* rail = nullptr;
    size_t session_slot = 0;
    void* doorbell_scratch = nullptr;
    void* credit_scratch = nullptr;

    // Owned by rail runner once activated (credit_read_batch / transfer_state internals).
    std::unique_ptr<TransferState> transfer_state;
    BatchHandle credit_read_batch = kInvalidBatchHandle;
    Status failure;

    // Protected by TransportRuntime::mutex_.
    bool slot_released = false;

    // Protected by rail->control_mutex.
    bool activation_pending = false;
    bool activation_applied = false;
    std::optional<uint64_t> pending_rate;
    RateStatus rate_status{kUnlimitedRate, 0};

    // Cross-thread atomics.
    std::atomic<bool> transfer_done{false};
    std::atomic<bool> cancel_requested{false};
};

}  // namespace rivus
