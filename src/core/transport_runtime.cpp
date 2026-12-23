#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <limits>
#include <random>
#include <thread>

#include "core/state.h"

namespace rivus {
namespace {

Epoch GenerateEpoch() {
    std::random_device rd;
    std::mt19937_64 gen(rd());
    uint64_t hi = gen();
    uint64_t lo = gen();
    if (hi == 0 && lo == 0) lo = 1;
    return {hi, lo};
}

bool ContainsInRegions(const std::vector<RegisteredRegion>& regions, uint64_t addr, uint64_t len) {
    for (const auto& region : regions) {
        if (region.Contains(addr, len)) return true;
    }
    return false;
}

}  // namespace

TransportRuntime::TransportRuntime(
    std::shared_ptr<TransferBackend> backend, const TransportRuntimeConfig& config)
    : backend_(std::move(backend)), config_(config) {
    assert(backend_ != nullptr);
    if (!config_.source_epoch.has_value() || config_.source_epoch->IsZero()) {
        source_epoch_ = GenerateEpoch();
    } else {
        source_epoch_ = *config_.source_epoch;
    }
    for (const auto& nic : backend_->ListLocalNics()) {
        nic_info_.emplace(nic.name, nic);
    }
    cached_backend_regions_ = backend_->ListLocalMemoryRegions();
}

TransportRuntime::~TransportRuntime() { Close(); }

void TransportRuntime::Close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_.exchange(true, std::memory_order_acq_rel)) return;
    }
    DrainAllSessions();
    std::map<std::string, std::unique_ptr<Rail>> rails_to_destroy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        rails_to_destroy.swap(rails_);
    }
    for (auto& [_, rail] : rails_to_destroy) {
        StopRailThreads(*rail);
    }
    // Clear any sessions that timed out during DrainAllSessions while worker/runner threads are
    // stopped and rails (with their GatherBufferPools) are still alive.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [_, session] : gather_sessions_) {
            if (session->transfer_state) {
                session->transfer_state->gather_buffer.ReleaseAll();
                session->transfer_state->target_segment = kInvalidSegmentHandle;
            }
        }
        gather_sessions_.clear();
        direct_sessions_.clear();
    }
    for (auto& [_, rail] : rails_to_destroy) {
        ReleaseRailResources(*rail);
    }
    rails_to_destroy.clear();

    std::unordered_set<SegmentHandle> to_close;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& [_, handle] : segment_cache_) to_close.insert(handle);
        for (SegmentHandle handle : retired_segments_) to_close.insert(handle);
        segment_cache_.clear();
        retired_segments_.clear();
        segment_refs_.clear();
        warmed_endpoints_.clear();
    }
    for (SegmentHandle handle : to_close) {
        (void)backend_->CloseSegment(handle);
    }

    std::lock_guard<std::mutex> lock(region_mutex_);
    for (uint64_t base : mr_registered_bases_) {
        (void)backend_->UnregisterMemory(reinterpret_cast<void*>(base));
    }
    mr_registered_bases_.clear();
    explicit_regions_.clear();
    cached_backend_regions_.clear();
}

Status TransportRuntime::RegisterSourceRegion(
    uint64_t base_addr, uint64_t size_bytes, bool register_mr) {
    if (closed_.load(std::memory_order_acquire)) {
        return Status::Error(ErrorCode::kCancelled, "transport runtime is closed");
    }
    if (base_addr == 0 || size_bytes == 0) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "source region base_addr and size_bytes must be non-zero");
    }
    if (base_addr > std::numeric_limits<uint64_t>::max() - size_bytes) {
        return Status::Error(ErrorCode::kInvalidArgument, "source region address range overflows");
    }
    // Check duplicates BEFORE calling backend_->RegisterMemory so a duplicate call never
    // rolls back and unregisters an already-active MR for the same base_addr.
    std::lock_guard<std::mutex> lock(region_mutex_);
    if (closed_.load(std::memory_order_acquire)) {
        return Status::Error(ErrorCode::kCancelled, "transport runtime is closed");
    }
    for (const auto& existing : explicit_regions_) {
        if (existing.base_addr == base_addr) {
            return Status::Error(
                ErrorCode::kInvalidArgument, "source region already registered at base_addr");
        }
    }
    if (register_mr) {
        Status s = backend_->RegisterMemory(
            reinterpret_cast<void*>(base_addr), size_bytes, "*", /*remote_accessible=*/false);
        if (!s.ok()) return s;
    }
    explicit_regions_.push_back(RegisteredRegion{base_addr, size_bytes});
    if (register_mr) {
        mr_registered_bases_.insert(base_addr);
    }
    return Status::Ok();
}

Status TransportRuntime::UnregisterSourceRegion(uint64_t base_addr) {
    bool should_unregister_mr = false;
    {
        std::lock_guard<std::mutex> lock(region_mutex_);
        auto it = std::find_if(explicit_regions_.begin(), explicit_regions_.end(),
            [base_addr](const RegisteredRegion& r) { return r.base_addr == base_addr; });
        if (it == explicit_regions_.end()) {
            return Status::Error(ErrorCode::kNotFound, "source region not registered");
        }
        explicit_regions_.erase(it);
        should_unregister_mr = mr_registered_bases_.erase(base_addr) > 0;
    }
    if (should_unregister_mr) {
        return backend_->UnregisterMemory(reinterpret_cast<void*>(base_addr));
    }
    return Status::Ok();
}

bool TransportRuntime::IsRangeAllowed(uint64_t addr, uint64_t len, bool* backend_refreshed) const {
    if (addr == 0 || len == 0) return false;
    {
        std::lock_guard<std::mutex> lock(region_mutex_);
        if (ContainsInRegions(explicit_regions_, addr, len)) return true;
        if (ContainsInRegions(cached_backend_regions_, addr, len)) return true;
    }
    if (backend_refreshed && *backend_refreshed) return false;
    // Refresh backend regions outside region_mutex_ to avoid stalling region registrations.
    auto refreshed = backend_->ListLocalMemoryRegions();
    if (backend_refreshed) *backend_refreshed = true;
    std::lock_guard<std::mutex> lock(region_mutex_);
    cached_backend_regions_ = std::move(refreshed);
    return ContainsInRegions(explicit_regions_, addr, len) ||
        ContainsInRegions(cached_backend_regions_, addr, len);
}

Expected<RateStatus> TransportRuntime::SetSessionRate(uint64_t session_id, uint64_t bytes_per_sec) {
    if (bytes_per_sec == 0) {
        return Status::Error(ErrorCode::kInvalidArgument, "bytes_per_sec must be non-zero");
    }

    std::shared_ptr<GatherSession> gather_session;
    std::shared_ptr<DirectSession> direct_session;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = gather_sessions_.find(session_id); it != gather_sessions_.end()) {
            gather_session = it->second;
        } else if (auto dit = direct_sessions_.find(session_id); dit != direct_sessions_.end()) {
            direct_session = dit->second;
        } else {
            return Status::Error(ErrorCode::kNotFound, "session not found");
        }
    }

    if (gather_session) {
        auto& rail = *gather_session->rail;
        std::unique_lock<std::mutex> lock(rail.control_mutex);
        if (gather_session->transfer_done.load(std::memory_order_acquire) ||
            gather_session->cancel_requested.load(std::memory_order_acquire)) {
            return RateStatus{gather_session->rate_status.requested_bytes_per_sec, 0};
        }
        gather_session->pending_rate = bytes_per_sec;
        rail.control_pending.store(true, std::memory_order_release);
        rail.cv.notify_all();
        const bool woken =
            rail.cv.wait_for(lock, std::chrono::milliseconds(kDefaultControlTimeoutMs), [&] {
                return !gather_session->pending_rate.has_value() ||
                    gather_session->transfer_done.load(std::memory_order_acquire) ||
                    gather_session->cancel_requested.load(std::memory_order_acquire) ||
                    rail.shutdown.load(std::memory_order_acquire);
            });
        if (!woken) {
            return Status::Error(
                ErrorCode::kTimeout, "timed out waiting for gather session rate update");
        }
        if (gather_session->transfer_done.load(std::memory_order_acquire) ||
            gather_session->cancel_requested.load(std::memory_order_acquire) ||
            rail.shutdown.load(std::memory_order_acquire)) {
            return RateStatus{gather_session->rate_status.requested_bytes_per_sec, 0};
        }
        return gather_session->rate_status;
    }

    // DirectSession rate update.
    if (direct_session->priority == TrafficPriority::kBackground) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "cannot set explicit rate on a background session");
    }
    if (direct_session->cancel_requested.load(std::memory_order_acquire)) {
        return RateStatus{
            direct_session->requested_bytes_per_sec.load(std::memory_order_acquire), 0};
    }
    direct_session->requested_bytes_per_sec.store(bytes_per_sec, std::memory_order_release);
    SyncDirectRates(*direct_session->rail);
    return RateStatus{
        bytes_per_sec, direct_session->effective_bytes_per_sec.load(std::memory_order_acquire)};
}

Status TransportRuntime::EndSession(uint64_t session_id) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (auto it = gather_sessions_.find(session_id); it != gather_sessions_.end()) {
        auto session = it->second;
        session->cancel_requested.store(true, std::memory_order_release);
        session->rail->cv.notify_all();
        const bool drained = session_done_cv_.wait_for(
            lock, std::chrono::milliseconds(kDefaultControlTimeoutMs), [&] {
                return session->transfer_done.load(std::memory_order_acquire) ||
                    session->rail->shutdown.load(std::memory_order_acquire);
            });
        if (!drained || !session->transfer_done.load(std::memory_order_acquire)) {
            return Status::Error(
                ErrorCode::kTimeout, "timed out waiting for gather session to drain");
        }
        Status session_status = Status::Ok();
        if (!session->slot_released) {
            {
                std::lock_guard<std::mutex> control(session->rail->control_mutex);
                session->rail->session_slots[session->session_slot] = nullptr;
                session->slot_released = true;
                session_status = session->failure;
            }
            session->rail->cv.notify_all();
            gather_sessions_.erase(session->session_id);
        }
        return session_status;
    }

    auto dit = direct_sessions_.find(session_id);
    if (dit == direct_sessions_.end()) return Status::Ok();
    auto session = dit->second;
    session->closed = true;
    session->cancel_requested.store(true, std::memory_order_release);
    const bool drained =
        session_done_cv_.wait_for(lock, std::chrono::milliseconds(kDefaultControlTimeoutMs),
            [&] { return session->active_calls == 0; });
    if (!drained) {
        return Status::Error(
            ErrorCode::kTimeout, "timed out waiting for direct push session to drain");
    }
    direct_sessions_.erase(session->session_id);
    lock.unlock();

    if (session->target_segment != kInvalidSegmentHandle) {
        const SegmentHandle handle = std::exchange(session->target_segment, kInvalidSegmentHandle);
        ReleaseSegment(handle);
    }

    if (session->priority == TrafficPriority::kForeground) {
        {
            std::lock_guard<std::mutex> control(session->rail->control_mutex);
            auto it = std::find(session->rail->direct_sessions.begin(),
                session->rail->direct_sessions.end(), session.get());
            if (it != session->rail->direct_sessions.end()) {
                session->rail->direct_sessions.erase(it);
            }
        }
        SyncDirectRates(*session->rail);
    }
    return Status::Ok();
}

Status TransportRuntime::ResetPeer(const std::string& peer_endpoint) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& [_, session] : gather_sessions_) {
            if (session->receiver_endpoint == peer_endpoint &&
                !session->transfer_done.load(std::memory_order_acquire)) {
                return Status::Error(
                    ErrorCode::kInvalidArgument, "cannot reset peer with active gather session");
            }
        }
        for (const auto& [_, session] : direct_sessions_) {
            if (session->peer_endpoint == peer_endpoint && !session->closed) {
                return Status::Error(
                    ErrorCode::kInvalidArgument, "cannot reset peer with active direct session");
            }
        }
    }
    InvalidateSegment(peer_endpoint);
    backend_->InvalidatePeer(peer_endpoint);
    return Status::Ok();
}

void TransportRuntime::DrainAllSessions() {
    std::vector<uint64_t> session_ids;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        session_ids.reserve(direct_sessions_.size() + gather_sessions_.size());
        for (const auto& [sid, _] : direct_sessions_) session_ids.push_back(sid);
        for (const auto& [sid, _] : gather_sessions_) session_ids.push_back(sid);
    }
    for (uint64_t sid : session_ids) {
        (void)EndSession(sid);
    }
}

Expected<SegmentHandle> TransportRuntime::AcquireSegment(const std::string& endpoint) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto it = segment_cache_.find(endpoint); it != segment_cache_.end()) {
        ++segment_refs_[it->second];
        return it->second;
    }
    auto opened = backend_->OpenSegment(endpoint);
    if (!opened) return opened.status();
    segment_cache_[endpoint] = *opened;
    ++segment_refs_[*opened];
    return *opened;
}

void TransportRuntime::ReleaseSegment(SegmentHandle handle) {
    if (handle == kInvalidSegmentHandle) return;
    bool should_close = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto ref_it = segment_refs_.find(handle);
        if (ref_it != segment_refs_.end()) {
            if (ref_it->second > 1) {
                --ref_it->second;
                return;
            }
            segment_refs_.erase(ref_it);
        }
        should_close = retired_segments_.erase(handle) > 0;
    }
    if (should_close) {
        (void)backend_->CloseSegment(handle);
    }
}

void TransportRuntime::InvalidateSegment(const std::string& endpoint) {
    SegmentHandle to_close = kInvalidSegmentHandle;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        warmed_endpoints_.erase(endpoint);
        auto it = segment_cache_.find(endpoint);
        if (it == segment_cache_.end()) return;
        const SegmentHandle handle = it->second;
        segment_cache_.erase(it);
        auto ref_it = segment_refs_.find(handle);
        if (ref_it == segment_refs_.end() || ref_it->second == 0) {
            to_close = handle;
        } else {
            // Defer CloseSegment until all in-flight sessions referencing this handle drain.
            retired_segments_.insert(handle);
        }
    }
    if (to_close != kInvalidSegmentHandle) {
        (void)backend_->CloseSegment(to_close);
    }
}

Status TransportRuntime::FreeTransferBatch(BatchHandle batch) {
    if (batch == kInvalidBatchHandle) return Status::Ok();
    const uint64_t started_ns = NowNs();
    const uint64_t deadline_ns = started_ns + kDefaultControlTimeoutMs * 1'000'000ULL;
    while (!backend_->FreeBatch(batch).ok()) {
        (void)backend_->PollBatch(batch);
        const uint64_t now = NowNs();
        if (now >= deadline_ns) {
            return Status::Error(ErrorCode::kTimeout, "timed out waiting to free RDMA batch");
        }
        if (now - started_ns < kFreeBatchSpinThresholdNs) {
            RelaxCpu();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    return Status::Ok();
}

}  // namespace rivus
