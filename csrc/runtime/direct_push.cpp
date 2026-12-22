#include <algorithm>
#include <chrono>
#include <thread>

#include "runtime/state.h"

namespace rivus {
namespace {

// Chunk size used for background direct pushes (e.g. offload) to yield smoothly to foreground
// traffic.
constexpr size_t kBackgroundDirectChunkBytes = 1ULL << 20;
// Upper bound on scatter-gather ops per RDMA batch to stay within QP/backend batch limits.
constexpr size_t kMaxDirectOpsPerBatch = 512;

}  // namespace

Expected<SessionReply> TransportRuntime::StartDirectPushSession(const DirectPushConfig& config) {
    if (config.peer_endpoint.empty()) {
        return Status::Error(ErrorCode::kInvalidArgument, "peer_endpoint must be non-empty");
    }

    const bool foreground = config.priority == TrafficPriority::kForeground;
    if (foreground && config.requested_bytes_per_sec == 0) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "requested_bytes_per_sec must be non-zero");
    }

    Rail* rail = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto rail_res = GetOrCreateRail(config.rail_hint);
        if (!rail_res) return rail_res.status();
        rail = *rail_res;
    }

    auto seg = AcquireSegment(config.peer_endpoint);
    if (!seg) return seg.status();

    auto session = std::make_shared<DirectSession>();
    session->session_id = next_session_id_.fetch_add(1, std::memory_order_relaxed);
    session->peer_endpoint = config.peer_endpoint;
    session->rail = rail;
    session->priority = config.priority;
    session->target_segment = *seg;

    const uint64_t req_rate = foreground ? config.requested_bytes_per_sec : 0;
    session->requested_bytes_per_sec.store(req_rate, std::memory_order_release);

    {
        // Register in direct_sessions_ and rail->direct_sessions together under global lock order
        // (mutex_ -> rail->control_mutex) so concurrent EndSession/DrainAllSessions cannot race.
        std::lock_guard<std::mutex> lock(mutex_);
        direct_sessions_.emplace(session->session_id, session);
        if (foreground) {
            std::lock_guard<std::mutex> control(rail->control_mutex);
            rail->direct_sessions.push_back(session.get());
        }
    }

    if (foreground) {
        SyncDirectRates(*rail);
    }

    const uint64_t eff_rate = foreground
        ? session->effective_bytes_per_sec.load(std::memory_order_acquire)
        : rail->remaining_bandwidth_bytes_per_sec.load(std::memory_order_acquire);
    return SessionReply{session->session_id, RateStatus{req_rate, eff_rate}};
}

Status TransportRuntime::PushRanges(
    uint64_t session_id, std::span<const TransferRange> ranges, uint64_t timeout_ms) {
    std::shared_ptr<DirectSession> session;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = direct_sessions_.find(session_id);
        if (it == direct_sessions_.end()) {
            return Status::Error(ErrorCode::kNotFound, "direct push session not found");
        }
        session = it->second;
        if (session->closed || session->cancel_requested.load(std::memory_order_acquire)) {
            return Status::Error(ErrorCode::kCancelled, "direct push session cancelled");
        }
        ++session->active_calls;
    }

    struct ActiveCallGuard {
        TransportRuntime* rt;
        DirectSession* s;
        ~ActiveCallGuard() {
            {
                std::lock_guard<std::mutex> lock(rt->mutex_);
                --s->active_calls;
            }
            rt->session_done_cv_.notify_all();
        }
    } call_guard{this, session.get()};

    if (ranges.empty()) return Status::Ok();

    std::lock_guard<std::mutex> push_lock(session->push_mutex);
    auto& rail = *session->rail;
    const bool is_background = session->priority == TrafficPriority::kBackground;
    std::unique_lock<std::mutex> bg_lock(rail.background_mutex, std::defer_lock);
    if (is_background && config_.rate.enabled) bg_lock.lock();

    if (session->target_segment == kInvalidSegmentHandle) {
        auto seg = AcquireSegment(session->peer_endpoint);
        if (!seg) return seg.status();
        session->target_segment = *seg;
    }

    auto& effective_atom =
        is_background ? rail.remaining_bandwidth_bytes_per_sec : session->effective_bytes_per_sec;
    const size_t chunk_bytes = is_background ? kBackgroundDirectChunkBytes : rail.chunk_bytes;
    const uint64_t timeout_ns =
        (timeout_ms > 0 ? timeout_ms : kDefaultDirectPushTimeoutMs) * 1'000'000ULL;
    const uint64_t started_ns = NowNs();

    auto check_abort = [&](uint64_t now_ns) -> Status {
        if (session->cancel_requested.load(std::memory_order_acquire) ||
            rail.shutdown.load(std::memory_order_acquire)) {
            return Status::Error(ErrorCode::kCancelled, "direct push session cancelled");
        }
        if (now_ns - started_ns >= timeout_ns) {
            return Status::Error(ErrorCode::kTimeout, "direct push timed out");
        }
        return Status::Ok();
    };

    auto spin_or_sleep = [&] {
        if (is_background) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        } else {
            RelaxCpu();
        }
    };

    auto& batch_ops = session->batch_ops;
    batch_ops.clear();
    const size_t target_cap = std::min(ranges.size(), kMaxDirectOpsPerBatch);
    if (batch_ops.capacity() < target_cap) {
        batch_ops.reserve(target_cap);
    }
    uint64_t batch_bytes = 0;

    auto flush_batch = [&]() -> Status {
        if (batch_ops.empty()) return Status::Ok();
        while (true) {
            const uint64_t now = NowNs();
            if (Status abort = check_abort(now); !abort.ok()) return abort;
            if (!config_.rate.enabled) break;
            session->bucket.SetRate(
                now, effective_atom.load(std::memory_order_acquire), chunk_bytes);
            if (session->bucket.AvailableBytes(now) >= batch_bytes) break;
            spin_or_sleep();
        }

        auto batch = backend_->SubmitTransfers(batch_ops);
        if (!batch) {
            InvalidateSegment(session->peer_endpoint);
            ReleaseSegment(std::exchange(session->target_segment, kInvalidSegmentHandle));
            return batch.status();
        }
        session->bucket.Commit(batch_bytes);

        Status xfer_status = Status::Ok();
        while (true) {
            auto state = backend_->PollBatch(*batch);
            if (!state) {
                xfer_status = state.status();
                break;
            }
            if (*state == TransferPollState::kCompleted) break;
            if (*state == TransferPollState::kFailed || *state == TransferPollState::kTimeout) {
                xfer_status = Status::Error(ErrorCode::kTransferFailed, "direct push DMA failed");
                break;
            }
            if (Status abort = check_abort(NowNs()); !abort.ok()) {
                xfer_status = abort;
                break;
            }
            spin_or_sleep();
        }
        // Wait until physical DMA finishes before freeing batch and returning buffers.
        Status free_status = FreeTransferBatch(*batch);
        if (!free_status.ok()) {
            // Never mask an undrained DMA timeout behind a local cancellation status.
            xfer_status = free_status;
        }
        if (!xfer_status.ok()) {
            if (xfer_status.code() != ErrorCode::kCancelled &&
                xfer_status.code() != ErrorCode::kTimeout) {
                InvalidateSegment(session->peer_endpoint);
                ReleaseSegment(std::exchange(session->target_segment, kInvalidSegmentHandle));
            }
            return xfer_status;
        }
        batch_ops.clear();
        batch_bytes = 0;
        return Status::Ok();
    };

    for (const auto& range : ranges) {
        for (uint64_t offset = 0; offset < range.size_bytes;) {
            if (batch_bytes >= chunk_bytes || batch_ops.size() >= kMaxDirectOpsPerBatch) {
                if (Status st = flush_batch(); !st.ok()) return st;
            }
            const uint64_t count =
                std::min<uint64_t>(chunk_bytes - batch_bytes, range.size_bytes - offset);
            TransferOp op;
            op.opcode = TransferOpCode::kWrite;
            op.local_addr = reinterpret_cast<void*>(range.src_addr + offset);
            op.target_segment = session->target_segment;
            op.remote_addr = range.dst_addr + offset;
            op.length_bytes = static_cast<size_t>(count);
            op.local_device_hint = rail.nic_index;
            batch_ops.push_back(op);
            batch_bytes += count;
            offset += count;
        }
    }
    return flush_batch();
}

Status TransportRuntime::DirectPush(const DirectPushRequest& request) {
    if (request.ranges.empty()) return Status::Ok();

    auto reply = StartDirectPushSession(request.config);
    if (!reply) return reply.status();

    Status status = PushRanges(reply->session_id, request.ranges, request.timeout_ms);
    Status end_status = EndSession(reply->session_id);
    return status.ok() ? end_status : status;
}

}  // namespace rivus
