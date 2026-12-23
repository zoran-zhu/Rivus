#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

#include "core/state.h"

namespace rivus {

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
    if (requested_bytes_per_sec == 0) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "requested_bytes_per_sec must be non-zero");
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
                return other && !other->transfer_done.load(std::memory_order_acquire);
            });
        if (static_cast<size_t>(promised) >= rail->buffer_pool->total_blocks()) {
            return Status::Error(
                ErrorCode::kResourceExhausted, "gather buffer blocks exhausted on rail");
        }

        session->rail = rail;
        session->session_slot = static_cast<size_t>(free_slot - rail->session_slots.begin());
        session->nic_index = rail->nic_index;
        session->doorbell_scratch = static_cast<char*>(rail->arena.data()) +
            rail->pool_chunks * rail->chunk_bytes +
            session->session_slot * rail->scratch_stride_bytes;
        session->credit_scratch =
            static_cast<char*>(session->doorbell_scratch) + rail->doorbell_scratch_bytes;
        *free_slot = session.get();
    }

    auto seg = AcquireSegment(session->receiver_endpoint);
    if (!seg) return seg.status();
    if (Status ws = WarmupConnection(*session, *seg); !ws.ok()) {
        ReleaseSegment(*seg);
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
            if (session->transfer_state &&
                session->transfer_state->target_segment != kInvalidSegmentHandle) {
                const SegmentHandle handle =
                    std::exchange(session->transfer_state->target_segment, kInvalidSegmentHandle);
                ReleaseSegment(handle);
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

Expected<BatchHandle> TransportRuntime::SubmitDoorbell(GatherSession& session,
    SegmentHandle segment, size_t layer_index, uint64_t value, size_t count) {
    assert(count > 0 && layer_index + count <= session.num_layers);
    char* base = static_cast<char*>(session.doorbell_scratch) + layer_index * sizeof(uint64_t);
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(base + i * sizeof(uint64_t), &value, sizeof(value));
    }

    TransferOp op;
    op.opcode = TransferOpCode::kWrite;
    op.local_addr = base;
    op.target_segment = segment;
    op.remote_addr = session.doorbell_base_addr + layer_index * sizeof(uint64_t);
    op.length_bytes = count * sizeof(uint64_t);
    op.local_device_hint = session.nic_index;
    return backend_->SubmitTransfers(std::span<const TransferOp>(&op, 1));
}

Expected<bool> TransportRuntime::PollCredits(
    GatherSession& session, SegmentHandle segment, uint64_t target_addr, size_t count) {
    if (session.credit_read_batch == kInvalidBatchHandle) {
        TransferOp op;
        op.opcode = TransferOpCode::kRead;
        op.local_addr = session.credit_scratch;
        op.target_segment = segment;
        op.remote_addr = target_addr;
        op.length_bytes = count * sizeof(uint64_t);
        op.local_device_hint = session.nic_index;
        auto batch = backend_->SubmitTransfers(std::span<const TransferOp>(&op, 1));
        if (!batch) return batch.status();
        session.credit_read_batch = *batch;
    }

    auto state = backend_->PollBatch(session.credit_read_batch);
    if (state && *state == TransferPollState::kPending) return false;

    Status free_status = FreeTransferBatch(session.credit_read_batch);
    session.credit_read_batch = kInvalidBatchHandle;
    if (!state) return state.status();
    if (*state != TransferPollState::kCompleted) {
        return Status::Error(ErrorCode::kTransferFailed, "credit read failed");
    }
    if (!free_status.ok()) return free_status;
    return true;
}

void TransportRuntime::FailGatherSession(
    GatherSession& session, Status failure, bool invalidate_peer) {
    auto& state = *session.transfer_state;
    auto& rail = *session.rail;
    if (session.failure.ok() && !failure.ok()) {
        session.failure = std::move(failure);
    }
    state.stopping = true;
    state.gather_buffer.Cancel();
    rail.rates_need_update = true;
    if (invalidate_peer) {
        InvalidateSegment(session.receiver_endpoint);
    }
}

bool TransportRuntime::PollGatherTransfers(GatherSession& session) {
    auto& state = *session.transfer_state;
    auto& gather_buf = state.gather_buffer;
    bool progress = false;

    auto poll_queue = [&](auto& queue, auto get_batch, const char* err_msg, bool invalidate_peer,
                          auto on_complete) {
        while (!queue.empty()) {
            const auto item = queue.front();
            const BatchHandle batch = get_batch(item);
            auto polled = backend_->PollBatch(batch);
            if (polled && *polled == TransferPollState::kPending) break;
            Status free_status = FreeTransferBatch(batch);
            queue.pop_front();
            if (!polled) {
                FailGatherSession(session, polled.status(), invalidate_peer);
            } else if (*polled != TransferPollState::kCompleted) {
                FailGatherSession(
                    session, Status::Error(ErrorCode::kTransferFailed, err_msg), invalidate_peer);
            } else if (!free_status.ok()) {
                FailGatherSession(session, free_status, invalidate_peer);
            } else {
                on_complete(item);
            }
            progress = true;
        }
    };

    poll_queue(
        state.data_transfers, [](const TransferState::DataTransfer& dt) { return dt.batch; },
        "gather data DMA failed", /*invalidate_peer=*/true,
        [&](const TransferState::DataTransfer& dt) {
            state.completed_chunks = dt.end_chunk;
            gather_buf.ReleaseCompleted(state.completed_chunks, state.total_chunks);
        });

    poll_queue(
        state.doorbell_transfers, [](BatchHandle b) { return b; }, "doorbell DMA failed",
        /*invalidate_peer=*/false, [](BatchHandle) {});

    return progress;
}

bool TransportRuntime::PollGatherCredits(GatherSession& session) {
    auto& state = *session.transfer_state;
    // Invariant: credited_layers is initialized to ring_slots and only increases, so the unsigned
    // subtraction below never underflows.
    const bool should_read_credit = !state.stopping && state.credited_layers < session.num_layers &&
        state.next_doorbell_layer > state.credited_layers - session.ring_slots;
    if (session.credit_read_batch == kInvalidBatchHandle && !should_read_credit) {
        return false;
    }

    const size_t layer_index = state.credited_layers;
    const size_t first_slot =
        session.ring_slots <= kMaxCreditsPerRead ? 0 : layer_index % session.ring_slots;
    const size_t num_credits =
        std::min<size_t>(session.ring_slots - first_slot, kMaxCreditsPerRead);
    auto ready = PollCredits(session, state.target_segment,
        session.doorbell_base_addr + sizeof(uint64_t) * (session.num_layers + first_slot),
        num_credits);
    if (!ready) {
        FailGatherSession(session, ready.status());
        return true;
    }
    if (!*ready || state.stopping) return false;

    bool progress = false;
    const auto* credit_values = static_cast<const uint64_t*>(session.credit_scratch);
    const size_t check_count = std::min<size_t>(num_credits, session.num_layers - layer_index);
    for (size_t i = 0; i < check_count; ++i) {
        const uint64_t credit_value =
            credit_values[((layer_index + i) % session.ring_slots) - first_slot];
        if (credit_value == std::numeric_limits<uint64_t>::max()) {
            FailGatherSession(
                session, Status::Error(ErrorCode::kCancelled, "receiver aborted gather session"));
            break;
        }
        if (credit_value < layer_index + i - session.ring_slots + 1) break;
        ++state.credited_layers;
        progress = true;
    }
    return progress;
}

bool TransportRuntime::PublishReadyDoorbells(GatherSession& session) {
    auto& state = *session.transfer_state;
    bool progress = false;
    while (state.next_doorbell_layer < session.num_layers &&
        state.completed_chunks >=
            state.chunk_layout.LayerStartChunk(state.next_doorbell_layer + 1)) {
        const size_t layer_index = state.next_doorbell_layer;
        auto result = SubmitDoorbell(session, state.target_segment, layer_index, layer_index + 1);
        if (!result) {
            FailGatherSession(session, result.status());
            return true;
        }
        state.doorbell_transfers.push_back(*result);
        ++state.next_doorbell_layer;
        progress = true;
    }
    return progress;
}

bool TransportRuntime::SubmitGatheredData(GatherSession& session, uint64_t now_ns) {
    auto& state = *session.transfer_state;
    auto& rail = *session.rail;
    auto& gather_buf = state.gather_buffer;

    while (state.gathered_chunks < state.total_chunks &&
        gather_buf.IsGathered(state.gathered_chunks)) {
        ++state.gathered_chunks;
    }

    const bool can_submit_data = state.submitted_chunks < state.total_chunks &&
        state.chunk_layout.LayerForChunk(state.submitted_chunks) < state.credited_layers;
    if (state.can_submit_data != can_submit_data) {
        state.can_submit_data = can_submit_data;
        rail.rates_need_update = true;
    }
    if (!can_submit_data && state.submitted_chunks < state.total_chunks) {
        if (state.credit_wait_ns == 0) {
            state.credit_wait_ns = now_ns;
        }
        if (state.credit_wait_ns > 0 && config_.credit_timeout_ms > 0 &&
            now_ns - state.credit_wait_ns > config_.credit_timeout_ms * 1'000'000ULL) {
            FailGatherSession(
                session, Status::Error(ErrorCode::kTimeout, "timed out waiting for ring credits"));
        }
        return false;
    }
    state.credit_wait_ns = 0;

    if (state.submitted_chunks == state.total_chunks ||
        state.gathered_chunks == state.submitted_chunks || state.effective_bytes_per_sec == 0) {
        return false;
    }

    const uint64_t chunk_index = state.submitted_chunks;
    const auto& chunk_layout = state.chunk_layout;
    const size_t layer_index = chunk_layout.LayerForChunk(chunk_index);
    const uint64_t available_bytes = !config_.rate.enabled
        ? std::numeric_limits<uint64_t>::max()
        : std::min(
              state.rate_bucket.AvailableBytes(now_ns), rail.total_bucket.AvailableBytes(now_ns));

    uint64_t submit_chunks = std::min<uint64_t>({
        rail.max_chunks_per_write,            // Cap per single RDMA WRITE.
        state.gathered_chunks - chunk_index,  // Only already-gathered chunks.
        chunk_layout.LayerStartChunk(layer_index + 1) - chunk_index,  // Stay within one layer.
        rail.pool_chunks - chunk_index % rail.pool_chunks,            // Do not wrap physical pool.
    });
    submit_chunks = gather_buf.ContiguousChunks(chunk_index, static_cast<size_t>(submit_chunks));
    uint64_t submit_bytes =
        chunk_layout.BytesBeforeChunk(chunk_index + submit_chunks) - state.submitted_bytes;
    if (available_bytes < submit_bytes) {
        submit_chunks = std::min<uint64_t>(submit_chunks, available_bytes / rail.chunk_bytes);
        if (submit_chunks == 0) {
            const uint64_t next_chunk_bytes =
                chunk_layout.BytesBeforeChunk(chunk_index + 1) - state.submitted_bytes;
            if (available_bytes < next_chunk_bytes) return false;
            submit_chunks = 1;
        }
        submit_bytes =
            chunk_layout.BytesBeforeChunk(chunk_index + submit_chunks) - state.submitted_bytes;
    }

    TransferOp op;
    op.opcode = TransferOpCode::kWrite;
    op.local_addr = gather_buf.ChunkData(chunk_index);
    op.target_segment = state.target_segment;
    op.remote_addr = session.ring_base_addr +
        static_cast<uint64_t>(layer_index % session.ring_slots) * session.slot_bytes +
        session.layer_offsets[layer_index] +
        (chunk_index - chunk_layout.LayerStartChunk(layer_index)) * rail.chunk_bytes;
    op.length_bytes = static_cast<size_t>(submit_bytes);
    op.local_device_hint = session.nic_index;

    auto batch = backend_->SubmitTransfers(std::span<const TransferOp>(&op, 1));
    if (!batch) {
        FailGatherSession(session, batch.status());
        return true;
    }
    state.rate_bucket.Commit(submit_bytes);
    rail.total_bucket.Commit(submit_bytes);
    state.submitted_chunks += submit_chunks;
    state.submitted_bytes += submit_bytes;
    state.data_transfers.push_back({*batch, state.submitted_chunks});
    return true;
}

bool TransportRuntime::AdvanceGatherSession(GatherSession& session, uint64_t now_ns) {
    auto& state = *session.transfer_state;
    auto& rail = *session.rail;
    auto& gather_buf = state.gather_buffer;

    if (session.cancel_requested.load(std::memory_order_acquire) && !state.stopping) {
        const bool delivered = state.completed_chunks == state.total_chunks &&
            state.next_doorbell_layer == session.num_layers;
        if (!delivered) {
            // Caller-initiated cancellation must NOT record into session.failure so EndSession
            // returns Ok rather than a spurious error.
            state.stopping = true;
            gather_buf.Cancel();
            std::lock_guard<std::mutex> lock(rail.control_mutex);
            AllocateBufferShares(rail);
            AllocateRateShares(rail, now_ns);
        }
    }

    bool progress = PollGatherTransfers(session);

    if (!state.stopping && gather_buf.owned_blocks() > gather_buf.target_blocks() &&
        state.gather_tasks.load(std::memory_order_acquire) == 0) {
        const uint64_t old_reserved = state.reserved_chunks;
        const uint64_t new_reserved = gather_buf.TrimTail(old_reserved, state.submitted_chunks);
        if (new_reserved < old_reserved) {
            state.reserved_chunks = new_reserved;
            state.gathered_chunks = std::min(state.gathered_chunks, new_reserved);
            RewindGatherCursors(state.next_chunk_by_worker, new_reserved);
            progress = true;
        }
    }

    progress |= PollGatherCredits(session);

    if (state.stopping) {
        if (state.gather_tasks.load(std::memory_order_acquire) > 0 ||
            !state.data_transfers.empty() || !state.doorbell_transfers.empty() ||
            session.credit_read_batch != kInvalidBatchHandle) {
            return progress;
        }
        if (!state.error_published) {
            // Broadcast DOORBELL_ERROR across every unpublished layer slot in one contiguous
            // write so both host pollers and device-side wait_doorbell kernels unblock immediately.
            const size_t first_err_layer =
                std::min(state.next_doorbell_layer, session.num_layers - 1);
            const size_t err_count = session.num_layers - first_err_layer;
            auto result = SubmitDoorbell(session, state.target_segment, first_err_layer,
                std::numeric_limits<uint64_t>::max(), err_count);
            if (result) {
                state.doorbell_transfers.push_back(*result);
            }
            state.error_published = true;
            return true;
        }
        return progress;
    }

    progress |= PublishReadyDoorbells(session);
    if (state.stopping) return true;
    progress |= SubmitGatheredData(session, now_ns);
    return progress;
}

bool TransportRuntime::DispatchGather(Rail& rail) {
    if (rail.active_sessions.empty()) return false;
    bool dispatched = false;
    const size_t num_workers = rail.workers.size();
    for (size_t worker_index = 0; worker_index < num_workers; ++worker_index) {
        auto& worker = *rail.workers[worker_index];
        if (worker.busy.load(std::memory_order_acquire)) continue;
        for (size_t attempt = 0; attempt < rail.active_sessions.size(); ++attempt) {
            auto* session =
                rail.active_sessions[rail.gather_cursor++ % rail.active_sessions.size()];
            auto& state = *session->transfer_state;
            if (state.stopping || session->cancel_requested.load(std::memory_order_relaxed) ||
                state.effective_bytes_per_sec == 0) {
                continue;
            }
            const uint64_t allowed_bytes = state.submitted_bytes + state.gather_ahead_bytes;
            const uint64_t chunk_limit = std::min<uint64_t>({
                state.total_chunks,
                state.completed_chunks + rail.pool_chunks,
                state.chunk_layout.ChunksWithinBytes(allowed_bytes),
            });
            const uint64_t first_chunk = state.next_chunk_by_worker[worker_index];
            if (chunk_limit > state.reserved_chunks) {
                state.reserved_chunks =
                    state.gather_buffer.Reserve(state.reserved_chunks, chunk_limit);
            }
            if (first_chunk >= state.reserved_chunks) continue;

            const uint64_t end_chunk = std::min<uint64_t>(
                first_chunk + rail.chunks_per_worker_task * num_workers, state.reserved_chunks);
            state.next_chunk_by_worker[worker_index] =
                first_chunk + ((end_chunk - first_chunk - 1) / num_workers + 1) * num_workers;
            state.gather_tasks.fetch_add(1, std::memory_order_relaxed);

            worker.session = session;
            worker.first_chunk = first_chunk;
            worker.end_chunk = end_chunk;
            worker.chunk_stride = num_workers;
            worker.busy.store(true, std::memory_order_relaxed);
            worker.task_sequence.fetch_add(1, std::memory_order_release);
            worker.task_sequence.notify_one();
            dispatched = true;
            break;
        }
    }
    return dispatched;
}

void TransportRuntime::FinishGatherSession(Rail& rail, GatherSession& session) {
    auto& state = *session.transfer_state;
    state.gather_buffer.ReleaseAll();
    const SegmentHandle seg = std::exchange(state.target_segment, kInvalidSegmentHandle);
    {
        // Acquire mutex_ before rail.control_mutex (global lock order) so transfer_done is
        // published atomically with respect to both EndSession (mutex_ / session_done_cv_) and
        // SetSessionRate (control_mutex / rail.cv), preventing lost wakeups on either CV.
        std::lock_guard<std::mutex> lock(mutex_);
        std::lock_guard<std::mutex> control(rail.control_mutex);
        auto it = std::find(rail.active_sessions.begin(), rail.active_sessions.end(), &session);
        if (it != rail.active_sessions.end()) {
            *it = rail.active_sessions.back();
            rail.active_sessions.pop_back();
        }
        session.rate_status.effective_bytes_per_sec = 0;
        AllocateBufferShares(rail);
        AllocateRateShares(rail, NowNs());
        session.transfer_done.store(true, std::memory_order_release);
    }
    ReleaseSegment(seg);
    session_done_cv_.notify_all();
    rail.cv.notify_all();
}

void TransportRuntime::RunGatherWorker(Rail& rail, GatherWorker& worker) {
    const bool use_vector_copy = HostSupportsVectorCopy(config_.gather.avx512_enabled);
    uint64_t last_seq = 0;
    const auto spin_time = std::chrono::microseconds(config_.gather.idle_spin_us);
    while (!rail.shutdown.load(std::memory_order_acquire)) {
        const auto deadline = std::chrono::steady_clock::now() + spin_time;
        while (worker.task_sequence.load(std::memory_order_acquire) == last_seq) {
            if (rail.shutdown.load(std::memory_order_acquire)) return;
            if (std::chrono::steady_clock::now() >= deadline) {
                worker.task_sequence.wait(last_seq, std::memory_order_acquire);
            } else {
                RelaxCpu();
            }
        }
        last_seq = worker.task_sequence.load(std::memory_order_acquire);
        if (rail.shutdown.load(std::memory_order_acquire)) return;

        auto& session = *worker.session;
        auto& state = *session.transfer_state;
        auto& gather_buf = state.gather_buffer;
        for (uint64_t chunk = worker.first_chunk; chunk < worker.end_chunk;
            chunk += worker.chunk_stride) {
            if (gather_buf.IsCancelled()) break;
            const auto& chunk_layout = state.chunk_layout;
            const size_t layer_index = chunk_layout.LayerForChunk(chunk);
            const size_t layer_offset =
                static_cast<size_t>(chunk - chunk_layout.LayerStartChunk(layer_index)) *
                rail.chunk_bytes;
            const size_t bytes =
                std::min(rail.chunk_bytes, chunk_layout.LayerBytes(layer_index) - layer_offset);
            CopyGatherChunk(session.layout, layer_index, layer_offset, bytes,
                static_cast<char*>(gather_buf.ChunkData(chunk)), use_vector_copy);
            gather_buf.MarkGathered(chunk);
        }
        state.gather_tasks.fetch_sub(1, std::memory_order_release);
        worker.busy.store(false, std::memory_order_release);
    }
}

}  // namespace rivus
