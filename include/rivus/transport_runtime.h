#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rivus/protocol.h"
#include "rivus/status.h"
#include "rivus/transfer_backend.h"

namespace rivus {

// Per-NIC CPU core placement plan (typically computed by LoadHardwareProfile).
struct RailCpuPlan {
    std::string nic;
    int numa_node = -1;
    std::vector<int> gather_cpus;
    int runner_cpu = -1;
    // Consumed externally (Mooncake RDMA worker env and inference process affinity), not by
    // TransportRuntime threads.
    int rdma_cpu = -1;
    std::vector<int> inference_cpus;
};

// CPU gather worker pool and per-rail LLC-bounded GatherBufferPool settings.
struct GatherConfig {
    // Number of CPU gather worker threads spawned per NIC rail.
    size_t num_workers = 4;
    // Unit transfer chunk size in bytes for gathering and RDMA WRITE splitting.
    size_t chunk_bytes = 1024ULL * 1024;
    // Total gather buffer pool capacity in bytes per NIC rail (bounded to fit LLC).
    size_t pool_bytes = 64ULL * 1024 * 1024;
    // Dynamic allocation granularity in chunks per block in GatherBufferPool.
    size_t chunks_per_block = 2;
    // Maximum chunks claimed by a single gather worker per wakeup.
    size_t chunks_per_worker_task = 4;
    // Microseconds an idle gather worker spins before sleeping.
    uint64_t idle_spin_us = 200;
    // Enables AVX-512 vectorized copy for 256-byte strided rows on x86_64.
    bool avx512_enabled = false;
};

// Default per-rail transmit bandwidth cap (50 GB/s = 400 Gbps).
inline constexpr uint64_t kDefaultRailBandwidthBytesPerSec = 50'000'000'000ULL;

// Per-rail bandwidth allocation and token-bucket rate control settings.
struct RateConfig {
    // Enables per-rail rate allocation and token-bucket rate control.
    bool enabled = true;
    // Aggregate transmit bandwidth cap per NIC rail in bytes per second (50 GB/s = 400 Gbps).
    uint64_t rail_bandwidth_bytes_per_sec = kDefaultRailBandwidthBytesPerSec;
    // Token-bucket burst allowance in bytes for rate-limited flows.
    size_t burst_bytes = 2ULL * 1024 * 1024;
};

// Thread CPU core affinity settings for rail runners and gather workers.
struct AffinityConfig {
    // Pins rail runner and gather worker threads to physical cores in rail_cpu_plans.
    bool enabled = false;
    // Per-NIC CPU placement plans (typically produced by LoadHardwareProfile).
    std::vector<RailCpuPlan> rail_cpu_plans;
};

struct TransportRuntimeConfig {
    // Maximum concurrent prefix push sessions allowed on a single NIC rail.
    size_t max_sessions_per_rail = 8;
    // Maximum layer (or virtual sub-layer) count supported for pre-allocated doorbell/credit
    // scratch buffers.
    size_t max_layers = 4096;
    // Maximum physically contiguous chunks coalesced into one RDMA WRITE.
    size_t max_chunks_per_write = 1;
    // Timeout in milliseconds waiting for receiver GPU ring credits before aborting a session.
    uint64_t credit_timeout_ms = 120'000;
    // Optional 128-bit process epoch guarding against stale peer addresses; nullopt auto-generates.
    std::optional<Epoch> source_epoch;

    GatherConfig gather;
    RateConfig rate;
    AffinityConfig affinity;
};

// Single-rank, multi-rail C++ KV data-plane runtime.
// Manages per-rail gather worker pools, bounded LLC GatherBufferPools,
// RateController allocation across Prefix/PD/Offload flows, source memory
// bounds validation, and doorbell/credit streaming to receiver GPU rings.
class TransportRuntime {
public:
    TransportRuntime(
        std::shared_ptr<TransferBackend> backend, const TransportRuntimeConfig& config = {});
    ~TransportRuntime();

    TransportRuntime(const TransportRuntime&) = delete;
    TransportRuntime& operator=(const TransportRuntime&) = delete;

    // Local source memory region registration (bounds validation + optional MR).
    Status RegisterSourceRegion(uint64_t base_addr, uint64_t size_bytes, bool register_mr = true);
    Status UnregisterSourceRegion(uint64_t base_addr);

    // Remaining rail bandwidth (bytes/s) not allocated to active foreground sessions.
    uint64_t RemainingBandwidth(const std::string& rail_hint = {}) const;

    // Gather push session (scattered host pages -> GatherBufferPool -> GPU ring).
    Expected<SessionReply> StartGatherPushSession(const GatherPushRequest& request);

    // Direct push session (contiguous GPU/CPU blocks -> peer, zero CPU gather).
    Expected<SessionReply> StartDirectPushSession(const DirectPushConfig& config);
    // Pushes contiguous blocks synchronously; timeout_ms == 0 uses the runtime default (120 s).
    Status PushRanges(
        uint64_t session_id, std::span<const TransferRange> ranges, uint64_t timeout_ms = 0);
    // One-shot convenience wrapper: StartDirectPushSession + PushRanges + EndSession.
    Status DirectPush(const DirectPushRequest& request);

    // Unified session control (applies to both GatherPush and DirectPush sessions).
    Expected<RateStatus> SetSessionRate(uint64_t session_id, uint64_t bytes_per_sec);
    Status EndSession(uint64_t session_id);

    // Lifecycle and peer recovery.
    Status ResetPeer(const std::string& peer_endpoint);
    void DrainAllSessions();
    void Close();

    Epoch source_epoch() const noexcept { return source_epoch_; }
    const TransportRuntimeConfig& config() const noexcept { return config_; }
    std::shared_ptr<TransferBackend> backend() const noexcept { return backend_; }

private:
    struct GatherSession;
    struct TransferState;
    struct DirectSession;
    struct Rail;
    struct GatherWorker;

    Status ValidateSourcePages(const SourcePages& source) const;
    bool IsRangeAllowed(uint64_t addr, uint64_t len, bool* backend_refreshed = nullptr) const;
    std::string ResolveRailName(const std::string& rail_hint) const;
    Expected<Rail*> GetOrCreateRail(const std::string& rail_hint);  // requires mutex_
    Status EnsureGatherResources(Rail& rail);                       // requires mutex_
    void StartRail(Rail& rail);
    void StopRailThreads(Rail& rail);
    void ReleaseRailResources(Rail& rail);
    void RunRail(Rail& rail);
    void ApplySessionControls(Rail& rail, uint64_t now_ns);
    void AllocateBufferShares(Rail& rail);                 // requires rail.control_mutex
    void AllocateRateShares(Rail& rail, uint64_t now_ns);  // requires rail.control_mutex
    void SyncDirectRates(Rail& rail);
    void FailGatherSession(GatherSession& session, Status failure, bool invalidate_peer = false);
    bool PollGatherTransfers(GatherSession& session);
    bool PollGatherCredits(GatherSession& session);
    bool PublishReadyDoorbells(GatherSession& session);
    bool SubmitGatheredData(GatherSession& session, uint64_t now_ns);
    bool AdvanceGatherSession(GatherSession& session, uint64_t now_ns);
    bool DispatchGather(Rail& rail);
    void RunGatherWorker(Rail& rail, GatherWorker& worker);
    void FinishGatherSession(Rail& rail, GatherSession& session);

    Expected<SegmentHandle> AcquireSegment(const std::string& endpoint);
    void ReleaseSegment(SegmentHandle handle);
    void InvalidateSegment(const std::string& endpoint);
    Status WarmupConnection(GatherSession& session, SegmentHandle segment);
    Expected<BatchHandle> SubmitDoorbell(GatherSession& session, SegmentHandle segment,
        size_t layer_index, uint64_t value, size_t count = 1);
    Expected<bool> PollCredits(
        GatherSession& session, SegmentHandle segment, uint64_t target_addr, size_t count);
    Status FreeTransferBatch(BatchHandle batch);

    std::shared_ptr<TransferBackend> backend_;
    TransportRuntimeConfig config_;
    Epoch source_epoch_;

    std::unordered_map<std::string, NicDeviceInfo> nic_info_;

    mutable std::mutex region_mutex_;
    std::vector<RegisteredRegion> explicit_regions_;
    std::unordered_set<uint64_t> mr_registered_bases_;
    mutable std::vector<RegisteredRegion> cached_backend_regions_;

    mutable std::mutex mutex_;
    std::condition_variable session_done_cv_;
    // Declared before gather_sessions_ and direct_sessions_ so rails outlive sessions on teardown.
    std::map<std::string, std::unique_ptr<Rail>> rails_;
    std::unordered_map<uint64_t, std::shared_ptr<GatherSession>> gather_sessions_;
    std::unordered_map<uint64_t, std::shared_ptr<DirectSession>> direct_sessions_;
    std::map<std::string, SegmentHandle> segment_cache_;
    std::unordered_map<SegmentHandle, size_t> segment_refs_;
    std::unordered_set<SegmentHandle> retired_segments_;
    std::map<std::string, std::unordered_set<int>> warmed_endpoints_;
    std::atomic<uint64_t> next_session_id_{1};
    std::atomic<bool> closed_{false};
};

}  // namespace rivus
