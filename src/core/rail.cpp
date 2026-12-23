#include <pthread.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>

#include "core/state.h"

#ifdef __linux__
#include <dlfcn.h>
#include <sched.h>
#endif

namespace rivus {
namespace {

#ifdef __linux__
void* LibNumaHandle() {
    static void* handle = dlopen("libnuma.so.1", RTLD_NOW | RTLD_GLOBAL);
    return handle;
}

void FreeLibNumaBuffer(void* /*ctx*/, void* ptr, size_t size_bytes) noexcept {
    using FreeFn = void (*)(void*, size_t);
    static const auto free_fn = []() -> FreeFn {
        void* libnuma = LibNumaHandle();
        return libnuma ? reinterpret_cast<FreeFn>(dlsym(libnuma, "numa_free")) : nullptr;
    }();
    if (free_fn) free_fn(ptr, size_bytes);
}
#endif

void FreeBackendHostBuffer(void* ctx, void* ptr, size_t size_bytes) noexcept {
    static_cast<TransferBackend*>(ctx)->FreeHostBuffer(ptr, size_bytes);
}

RailArena AllocArena(TransferBackend& backend, size_t size_bytes, int numa_node) {
    if (void* ptr = backend.AllocHostBuffer(size_bytes, numa_node)) {
        return RailArena(ptr, size_bytes, &FreeBackendHostBuffer, &backend);
    }
#if defined(__linux__)
    if (numa_node >= 0) {
        using AllocFn = void* (*)(size_t, int);
        static void* libnuma = LibNumaHandle();
        static auto alloc_onnode =
            libnuma ? reinterpret_cast<AllocFn>(dlsym(libnuma, "numa_alloc_onnode")) : nullptr;
        static auto has_free = libnuma && dlsym(libnuma, "numa_free") != nullptr;
        if (alloc_onnode && has_free) {
            if (void* ptr = alloc_onnode(size_bytes, numa_node)) {
                return RailArena(ptr, size_bytes, &FreeLibNumaBuffer, nullptr);
            }
        }
    }
#else
    (void)numa_node;
#endif
    void* mem = nullptr;
    if (posix_memalign(&mem, kScratchAlignBytes, size_bytes) != 0) return {};
    return RailArena(mem, size_bytes);
}

void SetThreadName(const char* name) {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), name);
#elif defined(__APPLE__)
    pthread_setname_np(name);
#else
    (void)name;
#endif
}

bool PinThreadCpu(int cpu) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) == 0;
#else
    (void)cpu;
    return false;
#endif
}

void PinThreadNuma(int node) {
#if defined(__linux__)
    if (node < 0) return;
    using RunFn = int (*)(int);
    static const auto numa_run_on_node = []() -> RunFn {
        void* libnuma = LibNumaHandle();
        return libnuma ? reinterpret_cast<RunFn>(dlsym(libnuma, "numa_run_on_node")) : nullptr;
    }();
    if (numa_run_on_node) {
        // libnuma's internal node_cpu_mask cache is lazily initialized without locking.
        static std::mutex numa_mutex;
        std::lock_guard<std::mutex> lock(numa_mutex);
        (void)numa_run_on_node(node);
    }
#else
    (void)node;
#endif
}

}  // namespace

std::string TransportRuntime::ResolveRailName(const std::string& rail_hint) const {
    if (!rail_hint.empty()) return rail_hint;
    if (!nic_info_.empty()) return nic_info_.begin()->first;
    return "default";
}

uint64_t TransportRuntime::RemainingBandwidth(const std::string& rail_hint) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string name = ResolveRailName(rail_hint);
    auto it = rails_.find(name);
    if (it == rails_.end()) {
        return config_.rate.rail_bandwidth_bytes_per_sec;
    }
    return it->second->remaining_bandwidth_bytes_per_sec.load(std::memory_order_acquire);
}

Expected<TransportRuntime::Rail*> TransportRuntime::GetOrCreateRail(const std::string& rail_hint) {
    if (closed_.load(std::memory_order_acquire)) {
        return Status::Error(ErrorCode::kCancelled, "transport runtime is closed");
    }
    const std::string name = ResolveRailName(rail_hint);
    if (!rail_hint.empty() && !nic_info_.empty() && nic_info_.find(name) == nic_info_.end()) {
        return Status::Error(ErrorCode::kInvalidArgument, "unknown rail_hint: " + rail_hint);
    }
    if (auto it = rails_.find(name); it != rails_.end()) {
        return it->second.get();
    }
    const auto& gather = config_.gather;
    const auto& rate = config_.rate;
    if (gather.chunk_bytes == 0 || gather.chunk_bytes > kMaxChunkBytes) {
        return Status::Error(ErrorCode::kInvalidArgument, "gather chunk_bytes out of valid range");
    }
    if (rate.rail_bandwidth_bytes_per_sec == 0) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "rail_bandwidth_bytes_per_sec must be non-zero");
    }

    auto rail = std::make_unique<Rail>();
    rail->name = name;
    rail->chunk_bytes = gather.chunk_bytes;
    if (auto it = nic_info_.find(name); it != nic_info_.end()) {
        rail->numa_node = it->second.numa_node;
        rail->nic_index = it->second.device_index;
    }

    for (const auto& plan : config_.affinity.rail_cpu_plans) {
        if (plan.nic == name) {
            rail->gather_cpus = plan.gather_cpus;
            rail->runner_cpu = plan.runner_cpu;
            if (rail->numa_node < 0) rail->numa_node = plan.numa_node;
            break;
        }
    }

    rail->rate_controller.SetCapacity(rate.rail_bandwidth_bytes_per_sec);
    rail->remaining_bandwidth_bytes_per_sec.store(
        rate.rail_bandwidth_bytes_per_sec, std::memory_order_release);

    auto* result = rail.get();
    rails_.emplace(name, std::move(rail));
    return result;
}

Status TransportRuntime::EnsureGatherResources(Rail& rail) {
    if (rail.gather_ready) return Status::Ok();

    const auto& gather = config_.gather;
    const auto& rate = config_.rate;
    if (config_.max_sessions_per_rail == 0 || config_.max_sessions_per_rail > kMaxSessionsPerRail) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "max_sessions_per_rail out of valid range");
    }
    if (gather.chunk_bytes == 0 || gather.chunk_bytes > kMaxChunkBytes ||
        gather.pool_bytes < gather.chunk_bytes) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "gather chunk_bytes or pool_bytes out of valid range");
    }
    if (config_.max_layers == 0 || config_.max_layers > kMaxLayers || gather.num_workers == 0) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "max_layers or gather.num_workers out of valid range");
    }

    const size_t raw_pool_chunks = gather.pool_bytes / gather.chunk_bytes;
    const size_t chunks_per_block =
        std::min(raw_pool_chunks, std::max<size_t>(1, gather.chunks_per_block));
    // Align pool_chunks to a multiple of both chunks_per_block and num_workers when the pool is
    // large enough so strided gather workers wrap onto the same arena slots across rounds,
    // avoiding cross-LLC-slice dirty cache-line migrations on multi-cluster CPUs.
    const size_t worker_align = std::lcm(chunks_per_block, gather.num_workers);
    const size_t pool_align =
        (worker_align > 0 && raw_pool_chunks >= worker_align) ? worker_align : chunks_per_block;
    const size_t pool_chunks = raw_pool_chunks - (raw_pool_chunks % pool_align);
    if (pool_chunks == 0) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "gather pool_bytes cannot hold one block");
    }

    const size_t doorbell_bytes = DoorbellScratchBytes(config_.max_layers);
    const size_t scratch_stride = ScratchStrideBytes(config_.max_layers);
    const size_t total_arena_bytes =
        pool_chunks * rail.chunk_bytes + scratch_stride * config_.max_sessions_per_rail;

    RailArena arena = AllocArena(*backend_, total_arena_bytes, rail.numa_node);
    if (!arena) {
        return Status::Error(ErrorCode::kResourceExhausted,
            "failed to allocate gather buffer arena for " + rail.name);
    }

    if (Status reg = backend_->RegisterMemory(
            arena.data(), arena.size_bytes(), "*", /*remote_accessible=*/false);
        !reg.ok()) {
        return reg;
    }

    rail.pool_chunks = pool_chunks;
    rail.max_layers = config_.max_layers;
    rail.doorbell_scratch_bytes = doorbell_bytes;
    rail.scratch_stride_bytes = scratch_stride;
    rail.arena = std::move(arena);
    rail.buffer_pool = std::make_unique<GatherBufferPool>(
        PoolGeometry{rail.pool_chunks, chunks_per_block, rail.chunk_bytes}, rail.arena.data());
    rail.max_chunks_per_write =
        std::min(std::max<size_t>(1, config_.max_chunks_per_write), rail.pool_chunks);
    rail.chunks_per_worker_task = std::min(std::max<size_t>(1, gather.chunks_per_worker_task),
        std::max<size_t>(1, rail.pool_chunks / gather.num_workers));
    rail.burst_bytes =
        std::clamp(rate.burst_bytes, rail.chunk_bytes, rail.pool_chunks * rail.chunk_bytes);

    {
        std::lock_guard<std::mutex> control(rail.control_mutex);
        rail.session_slots.resize(config_.max_sessions_per_rail, nullptr);
        rail.rate_shares.resize(config_.max_sessions_per_rail);
        rail.buffer_shares.resize(config_.max_sessions_per_rail);
        rail.active_sessions.reserve(config_.max_sessions_per_rail);
    }

    const uint64_t total_burst = rail.chunk_bytes * rail.max_chunks_per_write;
    rail.total_bucket.Start(NowNs(), rail.rate_controller.capacity(), total_burst);

    StartRail(rail);
    rail.gather_ready = true;
    return Status::Ok();
}

void TransportRuntime::StartRail(Rail& rail) {
    const size_t num_workers = config_.gather.num_workers;
    for (size_t worker_index = 0; worker_index < num_workers; ++worker_index) {
        auto worker_ptr = std::make_unique<GatherWorker>();
        auto* worker = worker_ptr.get();
        worker->thread = std::thread([this, &rail, worker, worker_index] {
            const int pin_cpu = (config_.affinity.enabled && worker_index < rail.gather_cpus.size())
                ? rail.gather_cpus[worker_index]
                : -1;
            if (!PinThreadCpu(pin_cpu)) {
                PinThreadNuma(rail.numa_node);
            }
            SetThreadName("rivus_gather");
            RunGatherWorker(rail, *worker);
        });
        rail.workers.push_back(std::move(worker_ptr));
    }
    rail.runner = std::thread([this, &rail] { RunRail(rail); });
}

void TransportRuntime::StopRailThreads(Rail& rail) {
    {
        // Lock control_mutex before setting shutdown so RunRail's rail.cv.wait cannot lose the
        // wakeup and deadlock on runner.join().
        std::lock_guard<std::mutex> lock(rail.control_mutex);
        rail.shutdown.store(true, std::memory_order_release);
    }
    if (!rail.gather_ready) return;
    rail.cv.notify_all();
    for (auto& worker : rail.workers) {
        worker->task_sequence.fetch_add(1, std::memory_order_release);
        worker->task_sequence.notify_one();
    }
    if (rail.runner.joinable()) rail.runner.join();
    for (auto& worker : rail.workers) {
        if (worker->thread.joinable()) worker->thread.join();
    }
}

void TransportRuntime::ReleaseRailResources(Rail& rail) {
    if (!rail.gather_ready) return;
    assert(rail.buffer_pool->free_blocks() == rail.buffer_pool->total_blocks());
    (void)backend_->UnregisterMemory(rail.arena.data());
    rail.arena.Reset();
    rail.gather_ready = false;
}

void TransportRuntime::AllocateBufferShares(Rail& rail) {
    if (rail.active_sessions.empty()) return;
    const uint64_t capacity = rail.rate_controller.capacity();
    for (size_t i = 0; i < rail.active_sessions.size(); ++i) {
        const auto& session = *rail.active_sessions[i];
        rail.buffer_shares[i].weight = session.transfer_state->stopping
            ? 0
            : std::min(session.rate_status.requested_bytes_per_sec, capacity);
    }
    const bool ok = AllocateBufferBlocks(
        std::span<BufferShare>(rail.buffer_shares).first(rail.active_sessions.size()),
        rail.buffer_pool->total_blocks());
    assert(ok);
    if (ok) {
        for (size_t i = 0; i < rail.active_sessions.size(); ++i) {
            rail.active_sessions[i]->transfer_state->gather_buffer.SetTargetBlocks(
                rail.buffer_shares[i].target_blocks);
        }
    }
}

void TransportRuntime::AllocateRateShares(Rail& rail, uint64_t now_ns) {
    const size_t gather_count = rail.active_sessions.size();
    rail.rate_shares.resize(gather_count + rail.direct_sessions.size());
    for (size_t i = 0; i < gather_count; ++i) {
        const auto& session = *rail.active_sessions[i];
        const auto& state = *session.transfer_state;
        rail.rate_shares[i].requested_bytes_per_sec = (state.stopping || !state.can_submit_data)
            ? 0
            : session.rate_status.requested_bytes_per_sec;
    }
    for (size_t i = 0; i < rail.direct_sessions.size(); ++i) {
        auto* ds = rail.direct_sessions[i];
        rail.rate_shares[gather_count + i].requested_bytes_per_sec =
            ds->cancel_requested.load(std::memory_order_acquire)
            ? 0
            : ds->requested_bytes_per_sec.load(std::memory_order_acquire);
    }

    const uint64_t remaining = rail.rate_controller.Allocate(rail.rate_shares);
    rail.remaining_bandwidth_bytes_per_sec.store(remaining, std::memory_order_release);

    for (size_t i = 0; i < rail.direct_sessions.size(); ++i) {
        rail.direct_sessions[i]->effective_bytes_per_sec.store(
            rail.rate_shares[gather_count + i].effective_bytes_per_sec, std::memory_order_release);
    }

    for (size_t i = 0; i < gather_count; ++i) {
        auto& session = *rail.active_sessions[i];
        auto& state = *session.transfer_state;
        const uint64_t requested = session.rate_status.requested_bytes_per_sec;
        state.effective_bytes_per_sec = rail.rate_shares[i].effective_bytes_per_sec;
        const uint64_t burst_bytes = requested == kUnlimitedRate
            ? rail.chunk_bytes * rail.max_chunks_per_write
            : rail.burst_bytes;
        state.rate_bucket.SetRate(now_ns, state.effective_bytes_per_sec, burst_bytes);
        state.gather_ahead_bytes = state.effective_bytes_per_sec == 0
            ? 0
            : state.gather_buffer.target_blocks() * rail.buffer_pool->chunks_per_block() *
                rail.chunk_bytes;
        session.rate_status.effective_bytes_per_sec = state.effective_bytes_per_sec;
    }
    rail.rates_need_update = false;
}

void TransportRuntime::ApplySessionControls(Rail& rail, uint64_t now_ns) {
    if (!rail.control_pending.exchange(false, std::memory_order_acq_rel)) return;
    std::lock_guard<std::mutex> lock(rail.control_mutex);
    const bool direct_changed = std::exchange(rail.direct_rates_pending, false);
    bool rates_changed = direct_changed;
    for (auto* session : rail.session_slots) {
        if (!session || !session->transfer_state ||
            session->transfer_done.load(std::memory_order_acquire)) {
            continue;
        }
        if (session->pending_rate.has_value()) {
            if (!session->cancel_requested.load(std::memory_order_acquire)) {
                session->rate_status.requested_bytes_per_sec = *session->pending_rate;
                rates_changed = true;
            }
            session->pending_rate.reset();
        }
        if (!session->activation_pending) continue;
        session->activation_pending = false;
        session->activation_applied = true;
        session->transfer_state->started_ns = now_ns;
        rail.active_sessions.push_back(session);
        rates_changed = true;
    }
    if (rates_changed) {
        AllocateBufferShares(rail);
        AllocateRateShares(rail, now_ns);
    }
    if (direct_changed) {
        rail.direct_rate_applied = rail.direct_rate_generation;
    }
    rail.cv.notify_all();
}

void TransportRuntime::SyncDirectRates(Rail& rail) {
    std::unique_lock<std::mutex> control(rail.control_mutex);
    if (rail.active_sessions.empty()) {
        AllocateRateShares(rail, NowNs());
        return;
    }
    const uint64_t target_gen = ++rail.direct_rate_generation;
    rail.direct_rates_pending = true;
    rail.control_pending.store(true, std::memory_order_release);
    rail.cv.notify_all();
    rail.cv.wait(control, [&] {
        return rail.direct_rate_applied >= target_gen ||
            rail.shutdown.load(std::memory_order_acquire) || rail.active_sessions.empty();
    });
    if (rail.direct_rate_applied < target_gen && rail.active_sessions.empty()) {
        AllocateRateShares(rail, NowNs());
        rail.direct_rate_applied = target_gen;
    }
}

void TransportRuntime::RunRail(Rail& rail) {
    if (!config_.affinity.enabled || !PinThreadCpu(rail.runner_cpu)) {
        PinThreadNuma(rail.numa_node);
    }
    SetThreadName("rivus_runner");

    while (!rail.shutdown.load(std::memory_order_acquire)) {
        const uint64_t now = NowNs();
        ApplySessionControls(rail, now);
        if (rail.active_sessions.empty()) {
            std::unique_lock<std::mutex> lock(rail.control_mutex);
            rail.cv.wait(lock, [&] {
                return rail.shutdown.load(std::memory_order_acquire) ||
                    rail.control_pending.load(std::memory_order_acquire);
            });
            continue;
        }

        bool progress = false;
        const size_t num_sessions = rail.active_sessions.size();
        for (size_t i = 0; i < num_sessions; ++i) {
            auto* session = rail.active_sessions[(rail.submit_cursor + i) % num_sessions];
            progress |= AdvanceGatherSession(*session, now);
        }
        ++rail.submit_cursor;

        if (rail.rates_need_update) {
            std::lock_guard<std::mutex> lock(rail.control_mutex);
            AllocateRateShares(rail, now);
        }

        progress |= DispatchGather(rail);

        for (size_t i = 0; i < rail.active_sessions.size();) {
            auto* session = rail.active_sessions[i];
            auto& state = *session->transfer_state;
            const bool stopped = state.stopping && state.error_published;
            const bool complete = state.completed_chunks == state.total_chunks &&
                state.next_doorbell_layer == session->num_layers;
            if ((stopped || complete) && state.data_transfers.empty() &&
                state.doorbell_transfers.empty() &&
                state.gather_tasks.load(std::memory_order_acquire) == 0 &&
                session->credit_read_batch == kInvalidBatchHandle) {
                FinishGatherSession(rail, *session);
                progress = true;
            } else {
                ++i;
            }
        }

        if (!progress) {
            const bool paused = std::all_of(rail.active_sessions.begin(),
                rail.active_sessions.end(), [](const GatherSession* session) {
                    const auto& state = *session->transfer_state;
                    return state.effective_bytes_per_sec == 0 && state.data_transfers.empty() &&
                        state.doorbell_transfers.empty() &&
                        state.gather_tasks.load(std::memory_order_acquire) == 0;
                });
            if (paused) {
                std::unique_lock<std::mutex> lock(rail.control_mutex);
                rail.cv.wait_for(lock, std::chrono::microseconds(100));
            } else {
                RelaxCpu();
            }
        }
    }
}

}  // namespace rivus
