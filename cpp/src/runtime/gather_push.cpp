#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

#include "runtime/state.h"

namespace rivus {

Expected<BatchHandle> TransportRuntime::SubmitDoorbell(
    GatherSession& session, SegmentHandle segment, size_t layer_index, uint64_t value) {
    void* source = static_cast<char*>(session.doorbell_scratch) + layer_index * sizeof(uint64_t);
    std::memcpy(source, &value, sizeof(value));

    TransferOp op;
    op.opcode = TransferOpCode::kWrite;
    op.local_addr = source;
    op.target_segment = segment;
    op.remote_addr = session.doorbell_base_addr + layer_index * sizeof(uint64_t);
    op.length_bytes = sizeof(uint64_t);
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
    const bool should_read_credit = !state.stopping &&
        session.rate_status.requested_bytes_per_sec > 0 &&
        state.credited_layers < session.num_layers &&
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
        if (session.rate_status.requested_bytes_per_sec > 0 && state.credit_wait_ns == 0) {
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
            auto result = SubmitDoorbell(session, state.target_segment, session.num_layers - 1,
                std::numeric_limits<uint64_t>::max());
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
    session_done_cv_.notify_all();
    rail.cv.notify_all();
}

void TransportRuntime::RunGatherWorker(Rail& rail, GatherWorker& worker) {
#if defined(__x86_64__)
    const bool use_avx = config_.gather.avx512_enabled && __builtin_cpu_supports("avx512f");
#else
    const bool use_avx = false;
#endif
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
                static_cast<char*>(gather_buf.ChunkData(chunk)), use_avx);
            gather_buf.MarkGathered(chunk);
        }
        state.gather_tasks.fetch_sub(1, std::memory_order_release);
        worker.busy.store(false, std::memory_order_release);
    }
}

}  // namespace rivus
