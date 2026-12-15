#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <limits>
#include <random>
#include <thread>

#include "runtime/state.h"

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

TransportRuntime::TransferState::TransferState(const GatherSession& session)
    : chunk_layout(session.chunk_layout),
      total_chunks(chunk_layout.total_chunks()),
      next_chunk_by_worker(session.rail->workers.size()),
      credited_layers(session.ring_slots),
      data_transfers(session.rail->pool_chunks),
      doorbell_transfers(session.num_layers + 1),
      gather_buffer(*session.rail->buffer_pool) {
    for (size_t i = 0; i < next_chunk_by_worker.size(); ++i) {
        next_chunk_by_worker[i] = i;
    }
}

TransportRuntime::GatherSession::~GatherSession() {
    if (!rail || slot_released) return;
    {
        std::lock_guard<std::mutex> control(rail->control_mutex);
        rail->session_slots[session_slot] = nullptr;
    }
    rail->cv.notify_all();
}

TransportRuntime::TransportRuntime(
    std::shared_ptr<RdmaBackend> backend, const TransportRuntimeConfig& config)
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

TransportRuntime::~TransportRuntime() {
    DrainAllSessions();
    for (auto& [_, rail] : rails_) {
        StopRail(*rail);
    }

    for (const auto& [_, handle] : segment_cache_) {
        (void)backend_->CloseSegment(handle);
    }
    segment_cache_.clear();

    std::lock_guard<std::mutex> lock(region_mutex_);
    for (uint64_t base : mr_registered_bases_) {
        (void)backend_->UnregisterMemory(reinterpret_cast<void*>(base));
    }
    mr_registered_bases_.clear();
}

Status TransportRuntime::RegisterSourceRegion(
    uint64_t base_addr, uint64_t size_bytes, bool register_mr) {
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

Status TransportRuntime::ValidateSourcePages(const SourcePages& source) const {
    if (!source.expected_epoch.IsZero() && source.expected_epoch != source_epoch_) {
        return Status::Error(ErrorCode::kEpochMismatch, "source epoch mismatch");
    }
    const auto& layout = source.layout;
    if (layout.num_layers() == 0) {
        return Status::Error(ErrorCode::kInvalidArgument, "layer_layouts must be non-empty");
    }
    const size_t num_components = layout.components.size();
    if (num_components == 0) {
        return Status::Error(ErrorCode::kInvalidArgument, "components must be non-empty");
    }

    for (const auto& layer : layout.layer_layouts) {
        for (const auto& slice : layer.slices) {
            if (slice.component >= num_components) {
                return Status::Error(
                    ErrorCode::kInvalidArgument, "slice component index out of range");
            }
            uint64_t max_end = 0;
            if (!MaxSliceEnd(slice, &max_end)) {
                return Status::Error(ErrorCode::kInvalidArgument, "invalid component slice bounds");
            }
            if (max_end > layout.components[slice.component].object_bytes) {
                return Status::Error(
                    ErrorCode::kOutOfBounds, "component slice exceeds component object_bytes");
            }
        }
    }

    bool backend_refreshed = false;
    for (const auto& comp : layout.components) {
        if (comp.object_bytes == 0 && !comp.addrs.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "object_bytes must be non-zero");
        }
        for (uint64_t addr : comp.addrs) {
            if (!IsRangeAllowed(addr, comp.object_bytes, &backend_refreshed)) {
                return Status::Error(ErrorCode::kOutOfBounds,
                    "source address falls outside registered local regions");
            }
        }
    }
    return Status::Ok();
}

Expected<SessionReply> TransportRuntime::StartGatherPushSession(const GatherPushRequest& request) {
    const auto& source = request.source;
    const auto& target = request.target_ring;
    const auto& rail_hint = request.rail_hint;
    const uint64_t requested_bytes_per_sec = request.requested_bytes_per_sec;

    if (target.receiver_endpoint.empty() || target.ring_base_addr == 0 ||
        target.doorbell_base_addr == 0 || target.ring_slots == 0) {
        return Status::Error(ErrorCode::kInvalidArgument, "invalid ReceiveRing parameters");
    }
    if (Status s = ValidateSourcePages(source); !s.ok()) {
        return s;
    }

    auto session = std::make_shared<GatherSession>();
    session->session_id = next_session_id_.fetch_add(1, std::memory_order_relaxed);
    session->receiver_endpoint = target.receiver_endpoint;
    session->layout = source.layout;
    session->num_layers = session->layout.num_layers();
    session->ring_base_addr = target.ring_base_addr;
    session->warmup_addr = target.warmup_addr;
    session->doorbell_base_addr = target.doorbell_base_addr;
    session->ring_slots = target.ring_slots;
    session->rate_status.requested_bytes_per_sec = requested_bytes_per_sec;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto rail_res = GetOrCreateRail(rail_hint);
        if (!rail_res) return rail_res.status();
        Rail* rail = *rail_res;
        if (Status gs = EnsureGatherResources(*rail); !gs.ok()) return gs;
        if (session->num_layers > rail->max_layers) {
            return Status::Error(ErrorCode::kInvalidArgument, "num_layers exceeds rail max_layers");
        }
        try {
            session->chunk_layout = GatherChunkLayout(session->layout, rail->chunk_bytes);
        } catch (const std::exception& e) {
            return Status::Error(ErrorCode::kInvalidArgument, e.what());
        }

        session->slot_bytes =
            target.slot_bytes ? target.slot_bytes : session->chunk_layout.max_layer_bytes();
        if (session->slot_bytes < session->chunk_layout.max_layer_bytes()) {
            return Status::Error(
                ErrorCode::kInvalidArgument, "slot_bytes smaller than max_layer_bytes");
        }

        session->layer_offsets = target.layer_offsets;
        if (session->layer_offsets.empty()) {
            session->layer_offsets.resize(session->num_layers, 0);
        }
        if (session->layer_offsets.size() != session->num_layers) {
            return Status::Error(ErrorCode::kInvalidArgument, "layer_offsets size mismatch");
        }
        for (size_t layer = 0; layer < session->num_layers; ++layer) {
            const size_t layer_bytes = session->chunk_layout.LayerBytes(layer);
            if (session->layer_offsets[layer] > session->slot_bytes - layer_bytes) {
                return Status::Error(
                    ErrorCode::kInvalidArgument, "layer_offsets exceeds slot_bytes");
            }
        }

        std::lock_guard<std::mutex> control(rail->control_mutex);
        auto free_slot = std::find(rail->session_slots.begin(), rail->session_slots.end(), nullptr);
        if (free_slot == rail->session_slots.end()) {
            return Status::Error(ErrorCode::kResourceExhausted, "no free session slots on rail");
        }
        const auto promised = std::count_if(
            rail->session_slots.begin(), rail->session_slots.end(), [](const GatherSession* other) {
                return other && other->rate_status.requested_bytes_per_sec > 0 &&
                    !other->transfer_done.load(std::memory_order_acquire);
            });
        if (session->rate_status.requested_bytes_per_sec > 0 &&
            static_cast<size_t>(promised) >= rail->buffer_pool->total_blocks()) {
            return Status::Error(
                ErrorCode::kResourceExhausted, "gather buffer blocks exhausted on rail");
        }

        session->rail = rail;
        session->session_slot = static_cast<size_t>(free_slot - rail->session_slots.begin());
        session->nic_index = rail->nic_index;
        session->doorbell_scratch = static_cast<char*>(rail->arena.ptr) +
            rail->pool_chunks * rail->chunk_bytes +
            session->session_slot * rail->scratch_stride_bytes;
        session->credit_scratch =
            static_cast<char*>(session->doorbell_scratch) + rail->doorbell_scratch_bytes;
        *free_slot = session.get();
    }

    auto seg = GetOrOpenSegment(session->receiver_endpoint);
    if (!seg) return seg.status();
    if (Status ws = WarmupConnection(*session, *seg); !ws.ok()) {
        return ws;
    }

    auto transfer_state = std::make_unique<TransferState>(*session);
    transfer_state->target_segment = *seg;

    auto& rail = *session->rail;
    {
        std::lock_guard<std::mutex> control(rail.control_mutex);
        session->transfer_state = std::move(transfer_state);
    }
    // Register before activation so concurrent ResetPeer never misses an in-flight transfer.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        gather_sessions_.emplace(session->session_id, session);
    }

    RateStatus initial_rate;
    {
        std::unique_lock<std::mutex> control(rail.control_mutex);
        session->activation_pending = true;
        rail.control_pending.store(true, std::memory_order_release);
        rail.cv.notify_all();
        (void)rail.cv.wait_for(control, std::chrono::milliseconds(kDefaultControlTimeoutMs), [&] {
            return session->activation_applied ||
                session->transfer_done.load(std::memory_order_acquire) ||
                rail.shutdown.load(std::memory_order_acquire);
        });
        if (!session->activation_applied &&
            !session->transfer_done.load(std::memory_order_acquire)) {
            session->activation_pending = false;
            session->cancel_requested.store(true, std::memory_order_release);
            rail.session_slots[session->session_slot] = nullptr;
            const bool is_shutdown = rail.shutdown.load(std::memory_order_acquire);
            control.unlock();
            rail.cv.notify_all();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                session->slot_released = true;
                session->transfer_done.store(true, std::memory_order_release);
                gather_sessions_.erase(session->session_id);
            }
            session_done_cv_.notify_all();
            return Status::Error(is_shutdown ? ErrorCode::kCancelled : ErrorCode::kTimeout,
                is_shutdown ? "rail shutting down before session activation"
                            : "timed out waiting for gather session activation");
        }
        initial_rate = session->rate_status;
    }
    return SessionReply{session->session_id, initial_rate};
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
        if (gather_session->rate_status.requested_bytes_per_sec == 0) {
            return Status::Error(
                ErrorCode::kInvalidArgument, "cannot raise rate on a zero-demand session");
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

Expected<SegmentHandle> TransportRuntime::GetOrOpenSegment(const std::string& endpoint) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto it = segment_cache_.find(endpoint); it != segment_cache_.end()) {
        return it->second;
    }
    auto opened = backend_->OpenSegment(endpoint);
    if (!opened) return opened.status();
    segment_cache_[endpoint] = *opened;
    return *opened;
}

void TransportRuntime::InvalidateSegment(const std::string& endpoint) {
    std::lock_guard<std::mutex> lock(mutex_);
    warmed_endpoints_.erase(endpoint);
    auto it = segment_cache_.find(endpoint);
    if (it == segment_cache_.end()) return;
    (void)backend_->CloseSegment(it->second);
    segment_cache_.erase(it);
}

Status TransportRuntime::WarmupConnection(GatherSession& session, SegmentHandle segment) {
    if (session.warmup_addr == 0) return Status::Ok();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = warmed_endpoints_.find(session.receiver_endpoint);
        if (it != warmed_endpoints_.end() && it->second.count(session.nic_index) > 0) {
            return Status::Ok();
        }
    }
    std::memset(session.doorbell_scratch, 0, sizeof(uint64_t));
    TransferOp op;
    op.opcode = TransferOpCode::kWrite;
    op.local_addr = session.doorbell_scratch;
    op.target_segment = segment;
    op.remote_addr = session.warmup_addr;
    op.length_bytes = sizeof(uint64_t);
    op.local_device_hint = session.nic_index;

    auto batch = backend_->SubmitTransfers(std::span<const TransferOp>(&op, 1));
    if (!batch) return batch.status();

    const uint64_t deadline_ns = NowNs() + kDefaultControlTimeoutMs * 1'000'000ULL;
    Status final_status = Status::Ok();
    while (true) {
        auto state = backend_->PollBatch(*batch);
        if (!state) {
            final_status = state.status();
            break;
        }
        if (*state == TransferPollState::kCompleted) break;
        if (*state == TransferPollState::kFailed || *state == TransferPollState::kTimeout ||
            NowNs() >= deadline_ns) {
            final_status = Status::Error(ErrorCode::kTransferFailed, "warmup transfer failed");
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    Status free_status = FreeTransferBatch(*batch);
    if (!final_status.ok()) return final_status;
    if (!free_status.ok()) return free_status;

    std::lock_guard<std::mutex> lock(mutex_);
    warmed_endpoints_[session.receiver_endpoint].insert(session.nic_index);
    return Status::Ok();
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
