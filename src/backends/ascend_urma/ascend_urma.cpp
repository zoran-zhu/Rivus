#include "rivus/backends/ascend_urma.h"

#include <ub/umdk/urma/urma_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "acl_driver.h"
#include "peer_metadata.h"

namespace rivus {
namespace {

using ascend_urma::DeviceHbmInfo;
using ascend_urma::DriverHbmSeg;
using ascend_urma::MetadataServer;
using ascend_urma::PeerMetadata;
using ascend_urma::UrmaRuntimeGuard;

constexpr size_t kMaxWrBytes = 4ULL * 1024 * 1024;
constexpr size_t kSignalInterval = 64;
constexpr size_t kInlineWrs = 64;
constexpr size_t kMaxDriverHbmSegs = 64;
constexpr int kPollBurst = 64;
constexpr SegmentHandle kLocalSegmentHandle = 0;

// Bit layout for BatchHandle / URMA wr.user_ctx:
//   bit 63: kImmediateBatchBit (pure local Host<->Host batch completed synchronously)
//   bit 62: kSignaledWrBit     (set only in wr.user_ctx for signaled WRs; never in BatchHandle)
//   bits 0..61: monotonically increasing batch ID
constexpr BatchHandle kImmediateBatchBit = 1ULL << 63;
constexpr uint64_t kSignaledWrBit = 1ULL << 62;
constexpr uint64_t kBatchIdMask = ~(kImmediateBatchBit | kSignaledWrBit);

bool IsDeviceLocation(const std::string& location) {
    return location == "npu" || location == "device" || location.starts_with("npu:");
}

bool IsHostLocation(const std::string& location) {
    return location == "cpu" || location.starts_with("cpu:");
}

size_t OsPageSize() {
    static const size_t kPageSize = [] {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return ps > 0 ? static_cast<size_t>(ps) : size_t{4096};
    }();
    return kPageSize;
}

struct TransportParams {
    urma_tp_type_t tp_type = URMA_CTP;
    uint8_t priority = 0;
};

TransportParams SelectTransportParams(urma_device_t* dev) {
    TransportParams out;
    if (!dev) return out;
    urma_device_attr_t attr{};
    if (urma_query_device(dev, &attr) != URMA_SUCCESS) return out;
    for (uint32_t prio = 0; prio < URMA_MAX_PRIORITY_CNT; ++prio) {
        const uint32_t mask = attr.dev_cap.priority_info[prio].tp_type.value;
        if (mask == 0) continue;
        if (mask & (1U << URMA_CTP)) {
            out.tp_type = URMA_CTP;
            out.priority = static_cast<uint8_t>(prio);
            return out;
        }
        if (mask & (1U << URMA_RTP)) {
            out.tp_type = URMA_RTP;
            out.priority = static_cast<uint8_t>(prio);
            return out;
        }
    }
    return out;
}

// Executes local Host <-> Host control/data ops (e.g. CPU-pinned doorbell/credit flags).
// Uses memcpy around 8B atomic stores/loads so unaligned local_addr never triggers UB.
void ExecuteLocalHostOp(const TransferOp& op) {
    if (op.length_bytes == 0) return;
    if (op.opcode == TransferOpCode::kWrite) {
        if (op.length_bytes % sizeof(uint64_t) == 0 && (op.remote_addr % alignof(uint64_t)) == 0) {
            const size_t count = op.length_bytes / sizeof(uint64_t);
            const auto* src = static_cast<const uint8_t*>(op.local_addr);
            auto* dst = reinterpret_cast<uint64_t*>(op.remote_addr);
            for (size_t i = 0; i < count; ++i) {
                uint64_t val = 0;
                std::memcpy(&val, src + i * sizeof(uint64_t), sizeof(uint64_t));
                __atomic_store_n(dst + i, val, __ATOMIC_RELEASE);
            }
            return;
        }
        std::memcpy(reinterpret_cast<void*>(op.remote_addr), op.local_addr, op.length_bytes);
        return;
    }

    if (op.length_bytes % sizeof(uint64_t) == 0 && (op.remote_addr % alignof(uint64_t)) == 0) {
        const size_t count = op.length_bytes / sizeof(uint64_t);
        auto* dst = static_cast<uint8_t*>(op.local_addr);
        const auto* src = reinterpret_cast<const uint64_t*>(op.remote_addr);
        for (size_t i = 0; i < count; ++i) {
            const uint64_t val = __atomic_load_n(src + i, __ATOMIC_ACQUIRE);
            std::memcpy(dst + i * sizeof(uint64_t), &val, sizeof(uint64_t));
        }
        return;
    }
    std::memcpy(op.local_addr, reinterpret_cast<const void*>(op.remote_addr), op.length_bytes);
}

// Unified pure user-space URMA TransferBackend for Huawei Ascend 950DT.
// Handles local Host <-> NPU HBM and remote Host <-> Host/HBM over one RM JFS/JFC pipeline.
class AscendUrmaBackend final : public TransferBackend {
public:
    static Expected<std::shared_ptr<TransferBackend>> Create(
        const AscendUrmaBackendConfig& config) {
        if (config.device_id < 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "device_id must be non-negative");
        }
        if (config.jfs_depth < 64 || config.jfr_depth == 0 || config.jfc_depth < config.jfs_depth) {
            return Status::Error(ErrorCode::kInvalidArgument,
                "invalid URMA queue depths (require jfs_depth >= 64, jfr_depth > 0, "
                "jfc_depth >= jfs_depth)");
        }
        if (config.connect_timeout_ms == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "connect_timeout_ms must be > 0");
        }

        if (Status s = UrmaRuntimeGuard::Acquire(); !s.ok()) {
            return s;
        }
        auto hbm_res = ascend_urma::DiscoverDeviceHbm(config.device_id, config.set_device_retry_ms);
        if (!hbm_res) {
            UrmaRuntimeGuard::Release();
            return hbm_res.status();
        }

        auto backend = std::shared_ptr<AscendUrmaBackend>(new AscendUrmaBackend(config, *hbm_res));
        if (Status s = backend->Init(); !s.ok()) {
            return s;
        }
        return std::static_pointer_cast<TransferBackend>(backend);
    }

    ~AscendUrmaBackend() override {
        Shutdown();
        UrmaRuntimeGuard::Release();
    }

    std::string LocalEndpoint() const override { return metadata_server_.endpoint(); }

    void* AllocHostBuffer(size_t size_bytes, int numa_node) override {
        const int target_numa = numa_node >= 0 ? numa_node : rail_.numa_node;
        return ascend_urma::AllocSvmHostBuffer(config_.device_id, size_bytes, target_numa);
    }

    void FreeHostBuffer(void* ptr, size_t /*size_bytes*/) noexcept override {
        ascend_urma::FreeSvmHostBuffer(ptr);
    }

    Status RegisterMemory(
        void* ptr, size_t bytes, const std::string& location, bool remote_accessible) override {
        if (!ptr || bytes == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "ptr and bytes must be non-zero");
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        const bool explicit_dev = IsDeviceLocation(location);
        const bool explicit_host = IsHostLocation(location);
        // Wildcard ("*" / "") uses aclrtPointerGetAttributes so SVM Host buffers (aclrtMallocHost)
        // are never misclassified as HBM, while both aclrtMalloc and expandable_segments VMM HBM
        // pointers are detected accurately.
        const bool is_hbm = explicit_dev ||
            (!explicit_host &&
                (FindDriverHbmSeg(addr, bytes) != nullptr ||
                    ascend_urma::IsAclDevicePointer(ptr, config_.device_id)));

        if (is_hbm) {
            auto seg_res = EnsureDriverHbmSeg(addr, bytes);
            if (!seg_res) return seg_res.status();
            std::lock_guard<std::mutex> lock(region_mutex_);
            hbm_regions_[addr] = HbmRegion{*seg_res, remote_accessible};
            local_regions_[addr] = bytes;
            return Status::Ok();
        }

        const uint64_t page_size = static_cast<uint64_t>(OsPageSize());
        if (bytes > std::numeric_limits<uint64_t>::max() - addr ||
            (addr + bytes) > std::numeric_limits<uint64_t>::max() - (page_size - 1)) {
            return Status::Error(
                ErrorCode::kInvalidArgument, "memory range overflows address space");
        }
        const uint64_t aligned_va = addr & ~(page_size - 1);
        const uint64_t aligned_end = (addr + bytes + page_size - 1) & ~(page_size - 1);

        urma_seg_cfg_t scfg{};
        scfg.va = aligned_va;
        scfg.len = aligned_end - aligned_va;
        scfg.flag.bs.token_policy = URMA_TOKEN_NONE;
        scfg.flag.bs.cacheable = URMA_NON_CACHEABLE;
        scfg.flag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE | URMA_ACCESS_ATOMIC;
        urma_target_seg_t* tseg = urma_register_seg(ctx_, &scfg);
        if (!tseg) {
            return Status::Error(ErrorCode::kInternal, "Ascend URMA: urma_register_seg failed");
        }

        urma_target_seg_t* replaced_tseg = nullptr;
        {
            std::lock_guard<std::mutex> lock(region_mutex_);
            auto it = host_segs_.find(addr);
            if (it != host_segs_.end()) {
                replaced_tseg = it->second.tseg;
                it->second = HostSeg{addr, bytes, tseg, remote_accessible};
            } else {
                host_segs_.emplace(addr, HostSeg{addr, bytes, tseg, remote_accessible});
            }
            local_regions_[addr] = bytes;
        }
        if (replaced_tseg) {
            (void)urma_unregister_seg(replaced_tseg);
        }
        return Status::Ok();
    }

    Status UnregisterMemory(void* ptr) override {
        if (!ptr) return Status::Ok();
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        urma_target_seg_t* tseg_to_free = nullptr;
        {
            std::lock_guard<std::mutex> lock(region_mutex_);
            local_regions_.erase(addr);
            hbm_regions_.erase(addr);
            auto it = host_segs_.find(addr);
            if (it != host_segs_.end()) {
                tseg_to_free = it->second.tseg;
                host_segs_.erase(it);
            }
        }
        if (tseg_to_free) {
            const urma_status_t rc = urma_unregister_seg(tseg_to_free);
            if (rc != URMA_SUCCESS) {
                return Status::Error(ErrorCode::kInternal,
                    "Ascend URMA: urma_unregister_seg failed: " + std::to_string(rc));
            }
        }
        return Status::Ok();
    }

    Expected<SegmentHandle> OpenSegment(const std::string& endpoint) override {
        if (IsLocalEndpoint(endpoint)) {
            return kLocalSegmentHandle;
        }
        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            auto it = endpoint_to_handle_.find(endpoint);
            if (it != endpoint_to_handle_.end()) {
                return it->second;
            }
        }
        auto peer_res = ImportPeer(endpoint);
        if (!peer_res) return peer_res.status();

        std::shared_ptr<RemotePeer> discarded_peer;
        SegmentHandle result_handle = kInvalidSegmentHandle;
        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            auto it = endpoint_to_handle_.find(endpoint);
            if (it != endpoint_to_handle_.end()) {
                discarded_peer = std::move(*peer_res);
                result_handle = it->second;
            } else {
                result_handle = next_peer_handle_++;
                endpoint_to_handle_.emplace(endpoint, result_handle);
                peers_.emplace(result_handle, std::move(*peer_res));
            }
        }
        // discarded_peer releases outside peer_mutex_ if another thread raced ahead.
        return result_handle;
    }

    Status CloseSegment(SegmentHandle handle) override {
        if (handle == kLocalSegmentHandle) return Status::Ok();
        std::shared_ptr<RemotePeer> removed_peer;
        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            auto it = peers_.find(handle);
            if (it == peers_.end()) return Status::Ok();
            auto ep_it = endpoint_to_handle_.find(it->second->endpoint);
            if (ep_it != endpoint_to_handle_.end() && ep_it->second == handle) {
                endpoint_to_handle_.erase(ep_it);
            }
            removed_peer = std::move(it->second);
            peers_.erase(it);
        }
        // removed_peer destroys outside peer_mutex_ once no in-flight batches pin it.
        return Status::Ok();
    }

    void InvalidatePeer(const std::string& endpoint) override {
        if (IsLocalEndpoint(endpoint)) return;
        // Evict only the endpoint -> handle mapping so future OpenSegment() calls re-import
        // fresh metadata; open handles and in-flight batches keep their shared_ptr alive safely.
        std::lock_guard<std::mutex> lock(peer_mutex_);
        endpoint_to_handle_.erase(endpoint);
    }

    Expected<BatchHandle> SubmitTransfers(std::span<const TransferOp> ops) override {
        if (ops.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "empty transfer batch");
        }

        // Single-pass validation & resolution into stack scratch (spilling to vector if >64 WRs).
        ResolvedBatch resolved;
        if (Status s = ResolveBatchOps(ops, &resolved); !s.ok()) {
            return s;
        }

        if (!resolved.relay_ops.empty()) {
            if (resolved.total_wrs > 0 || resolved.has_local_host_op) {
                return Status::Error(ErrorCode::kInvalidArgument,
                    "Ascend URMA: cannot mix HBM relay and direct ops in one batch");
            }
            if (Status s = ExecuteHbmRelayOps(resolved.relay_ops); !s.ok()) {
                return s;
            }
            return kImmediateBatchBit | NextBatchId();
        }
        if (resolved.total_wrs == 0) {
            for (const auto& op : ops) {
                ExecuteLocalHostOp(op);
            }
            return kImmediateBatchBit | NextBatchId();
        }
        if (resolved.has_local_host_op) {
            return Status::Error(ErrorCode::kInvalidArgument,
                "Ascend URMA: cannot mix local Host<->Host and URMA ops in one batch");
        }

        const ResolvedWr* wr_ptr = resolved.overflow_wrs.empty() ? resolved.inline_wrs.data()
                                                                 : resolved.overflow_wrs.data();
        return PostResolvedWrs(wr_ptr, resolved.total_wrs, std::move(resolved.pinned_peers));
    }

    Expected<TransferPollState> PollBatch(BatchHandle batch) override {
        if ((batch & kImmediateBatchBit) != 0) {
            return TransferPollState::kCompleted;
        }
        std::lock_guard<std::mutex> lock(jfc_mutex_);
        PollJfc();
        auto it = active_batches_.find(batch);
        if (it == active_batches_.end()) {
            return Status::Error(ErrorCode::kInvalidArgument, "unknown URMA batch handle");
        }
        if (it->second.remaining_cqes == 0) {
            return it->second.failed ? TransferPollState::kFailed : TransferPollState::kCompleted;
        }
        return TransferPollState::kPending;
    }

    Status FreeBatch(BatchHandle batch) override {
        if ((batch & kImmediateBatchBit) != 0) return Status::Ok();
        std::lock_guard<std::mutex> lock(jfc_mutex_);
        PollJfc();
        auto it = active_batches_.find(batch);
        if (it == active_batches_.end()) return Status::Ok();
        if (it->second.remaining_cqes > 0) {
            return Status::Error(ErrorCode::kTransferFailed, "Ascend URMA batch still in flight");
        }
        active_batches_.erase(it);
        return Status::Ok();
    }

    std::vector<NicDeviceInfo> ListLocalNics() const override { return {rail_}; }

    std::vector<RegisteredRegion> ListLocalMemoryRegions() const override {
        std::lock_guard<std::mutex> lock(region_mutex_);
        std::vector<RegisteredRegion> out;
        out.reserve(local_regions_.size());
        for (const auto& [base_addr, size_bytes] : local_regions_) {
            out.push_back(RegisteredRegion{base_addr, size_bytes});
        }
        return out;
    }

private:
    struct HostSeg {
        uint64_t base_addr = 0;
        size_t size_bytes = 0;
        urma_target_seg_t* tseg = nullptr;
        bool remote_accessible = false;
    };

    struct HbmRegion {
        const DriverHbmSeg* seg = nullptr;
        bool remote_accessible = false;
    };

    struct ImportedSeg {
        uint64_t base_addr = 0;
        uint64_t size_bytes = 0;
        uint32_t token_id = 0;
        uint32_t token_value = 0;
        urma_target_seg_t* tseg = nullptr;
        bool is_hbm = false;
    };

    struct RemotePeer {
        std::string endpoint;
        urma_target_jetty_t* host_tjetty = nullptr;
        urma_target_jetty_t* npu_tjetty = nullptr;
        std::vector<ImportedSeg> segs;

        ~RemotePeer() {
            for (const auto& s : segs) {
                if (s.tseg) (void)urma_unimport_seg(s.tseg);
            }
            if (npu_tjetty) (void)urma_unimport_jfr(npu_tjetty);
            if (host_tjetty) (void)urma_unimport_jfr(host_tjetty);
        }
    };

    struct RemoteTarget {
        std::shared_ptr<RemotePeer> peer;
        urma_target_jetty_t* tjetty = nullptr;
        urma_target_seg_t* tseg = nullptr;
    };

    struct ResolvedWr {
        urma_opcode_t opcode;
        urma_target_jetty_t* tjetty;
        uint64_t src_va;
        urma_target_seg_t* src_tseg;
        uint64_t dst_va;
        urma_target_seg_t* dst_tseg;
        uint32_t length_bytes;
    };

    struct HbmRelayOp {
        TransferOpCode opcode;
        uint64_t local_addr;
        urma_target_seg_t* local_tseg;
        uint64_t remote_addr;
        urma_target_seg_t* remote_tseg;
        urma_target_jetty_t* remote_tjetty;
        std::shared_ptr<RemotePeer> remote_peer;
        size_t length_bytes;
    };

    struct ResolvedBatch {
        std::array<ResolvedWr, kInlineWrs> inline_wrs{};
        std::vector<ResolvedWr> overflow_wrs;
        std::vector<HbmRelayOp> relay_ops;
        std::vector<std::shared_ptr<RemotePeer>> pinned_peers;
        size_t total_wrs = 0;
        bool has_local_host_op = false;
    };

    struct RelayBuffer {
        void* ptr = nullptr;
        urma_target_seg_t* tseg = nullptr;
    };

    static constexpr size_t kRelaySlotBytes = 2ULL * 1024 * 1024;
    static constexpr size_t kRelayBufferBytes = 2 * kRelaySlotBytes;

    struct BatchState {
        size_t remaining_cqes = 0;
        size_t total_wrs = 0;
        bool failed = false;
        bool abandoned = false;
        std::vector<std::shared_ptr<RemotePeer>> pinned_peers;
    };

    AscendUrmaBackend(const AscendUrmaBackendConfig& config, const DeviceHbmInfo& hbm)
        : config_(config),
          ctx_(hbm.ctx),
          npu_tjetty_(hbm.npu_tjetty),
          npu_rjfr_(hbm.npu_rjfr),
          npu_jfr_token_value_(hbm.npu_jfr_token_value) {
        if (hbm.default_hbm_seg.tseg) {
            hbm_segs_[0] = hbm.default_hbm_seg;
            hbm_seg_count_.store(1, std::memory_order_release);
        }
        rail_.name = config.rail_name.empty() ? ("npu" + std::to_string(config.device_id))
                                              : config.rail_name;
        rail_.device_index = config.device_id;
        rail_.numa_node = config.numa_node;
    }

    Status Init() {
        const TransportParams params = SelectTransportParams(ctx_->dev);
        tp_type_ = params.tp_type;

        urma_jfc_cfg_t ccfg{};
        ccfg.depth = config_.jfc_depth;
        jfc_ = urma_create_jfc(ctx_, &ccfg);
        if (!jfc_) {
            return Status::Error(ErrorCode::kInternal, "Ascend URMA: urma_create_jfc failed");
        }

        urma_jfs_cfg_t scfg{};
        scfg.depth = config_.jfs_depth;
        scfg.trans_mode = URMA_TM_RM;
        scfg.priority = params.priority;
        scfg.max_sge = 4;
        scfg.max_rsge = 4;
        scfg.rnr_retry = 7;
        scfg.err_timeout = 18;
        scfg.jfc = jfc_;
        jfs_ = urma_create_jfs(ctx_, &scfg);
        if (!jfs_) {
            return Status::Error(ErrorCode::kInternal, "Ascend URMA: urma_create_jfs failed");
        }

        urma_jfr_cfg_t rcfg{};
        rcfg.depth = config_.jfr_depth;
        rcfg.flag.bs.token_policy = URMA_TOKEN_NONE;
        rcfg.trans_mode = URMA_TM_RM;
        rcfg.max_sge = 1;
        rcfg.min_rnr_timer = 19;
        rcfg.jfc = jfc_;
        jfr_ = urma_create_jfr(ctx_, &rcfg);
        if (!jfr_) {
            return Status::Error(ErrorCode::kInternal, "Ascend URMA: urma_create_jfr failed");
        }

        // Pre-advise local NPU target JFR so the first H2D/D2H batch avoids setup latency.
        (void)urma_advise_jfr(jfs_, npu_tjetty_);

        return metadata_server_.Start(config_.bind_host, config_.listen_port,
            config_.advertise_host, config_.connect_timeout_ms,
            [this]() { return BuildMetadataSnapshot(); });
    }

    BatchHandle NextBatchId() noexcept {
        BatchHandle id = next_batch_id_.fetch_add(1, std::memory_order_relaxed) & kBatchIdMask;
        if (id == 0) {
            id = next_batch_id_.fetch_add(1, std::memory_order_relaxed) & kBatchIdMask;
        }
        return id;
    }

    Status ResolveBatchOps(std::span<const TransferOp> ops, ResolvedBatch* resolved) {
        auto push_wr = [&](const ResolvedWr& w) {
            if (resolved->overflow_wrs.empty() && resolved->total_wrs < kInlineWrs) {
                resolved->inline_wrs[resolved->total_wrs++] = w;
                return;
            }
            if (resolved->overflow_wrs.empty()) {
                resolved->overflow_wrs.reserve(std::max<size_t>(kInlineWrs * 2, ops.size()));
                resolved->overflow_wrs.insert(resolved->overflow_wrs.end(),
                    resolved->inline_wrs.begin(),
                    resolved->inline_wrs.begin() + resolved->total_wrs);
            }
            resolved->overflow_wrs.push_back(w);
            ++resolved->total_wrs;
        };
        auto append_split = [&](urma_opcode_t opc, urma_target_jetty_t* tjetty, uint64_t src_va,
                                urma_target_seg_t* src_tseg, uint64_t dst_va,
                                urma_target_seg_t* dst_tseg, size_t total_len) {
            size_t off = 0;
            while (off < total_len) {
                const size_t chunk = std::min(total_len - off, kMaxWrBytes);
                push_wr({opc, tjetty, src_va + off, src_tseg, dst_va + off, dst_tseg,
                    static_cast<uint32_t>(chunk)});
                off += chunk;
            }
        };
        auto pin_peer = [&](const std::shared_ptr<RemotePeer>& peer) {
            for (const auto& existing : resolved->pinned_peers) {
                if (existing.get() == peer.get()) return;
            }
            resolved->pinned_peers.push_back(peer);
        };

        // Single-entry cache avoids re-locking region_mutex_ across chunks in the same staging
        // slab.
        HostSeg cached_host{};
        auto find_host_seg = [&](uint64_t addr, size_t len) -> urma_target_seg_t* {
            if (cached_host.tseg &&
                RegisteredRegion{cached_host.base_addr, cached_host.size_bytes}.Contains(
                    addr, len)) {
                return cached_host.tseg;
            }
            if (FindLocalHostSeg(addr, len, &cached_host)) {
                return cached_host.tseg;
            }
            return nullptr;
        };

        for (const auto& op : ops) {
            if (op.length_bytes == 0) continue;
            if (!op.local_addr || op.remote_addr == 0) {
                return Status::Error(ErrorCode::kInvalidArgument, "null transfer address");
            }
            const uint64_t laddr = reinterpret_cast<uint64_t>(op.local_addr);
            const DriverHbmSeg* local_hbm = FindDriverHbmSeg(laddr, op.length_bytes);

            if (op.target_segment == kLocalSegmentHandle) {
                const DriverHbmSeg* remote_hbm = FindDriverHbmSeg(op.remote_addr, op.length_bytes);
                if (!local_hbm && !remote_hbm) {
                    resolved->has_local_host_op = true;
                    continue;
                }
                if (local_hbm && remote_hbm) {
                    resolved->relay_ops.push_back({op.opcode, laddr, local_hbm->tseg,
                        op.remote_addr, remote_hbm->tseg, npu_tjetty_, nullptr, op.length_bytes});
                    continue;
                }
                if (!local_hbm && remote_hbm) {
                    // Local Host <-> Local NPU HBM: URMA src is always data source, dst is sink.
                    urma_target_seg_t* host_tseg = find_host_seg(laddr, op.length_bytes);
                    if (!host_tseg) {
                        return Status::Error(ErrorCode::kInvalidArgument,
                            "Ascend URMA: local host buffer is not registered");
                    }
                    if (op.opcode == TransferOpCode::kWrite) {
                        append_split(URMA_OPC_WRITE, npu_tjetty_, laddr, host_tseg, op.remote_addr,
                            remote_hbm->tseg, op.length_bytes);
                    } else {
                        append_split(URMA_OPC_READ, npu_tjetty_, op.remote_addr, remote_hbm->tseg,
                            laddr, host_tseg, op.length_bytes);
                    }
                } else {
                    // local_hbm && !remote_hbm: e.g. DirectPush D2H offload (kWrite from
                    // local NPU HBM to local Host buffer) -> URMA_OPC_READ with src=HBM, dst=Host.
                    urma_target_seg_t* host_tseg = find_host_seg(op.remote_addr, op.length_bytes);
                    if (!host_tseg) {
                        return Status::Error(ErrorCode::kInvalidArgument,
                            "Ascend URMA: local destination host buffer is not registered");
                    }
                    if (op.opcode == TransferOpCode::kWrite) {
                        append_split(URMA_OPC_READ, npu_tjetty_, laddr, local_hbm->tseg,
                            op.remote_addr, host_tseg, op.length_bytes);
                    } else {
                        append_split(URMA_OPC_WRITE, npu_tjetty_, op.remote_addr, host_tseg, laddr,
                            local_hbm->tseg, op.length_bytes);
                    }
                }
                continue;
            }

            // Remote peer segment (Host DRAM or remote NPU HBM via unified imported tjetty/tseg).
            auto dst_res = ResolveRemoteTarget(op.target_segment, op.remote_addr, op.length_bytes);
            if (!dst_res) return dst_res.status();

            if (local_hbm) {
                // Host UDMA JFS cannot use an imported local NPU HBM tseg directly as a remote
                // WR source; relay through a NUMA-local SVM host buffer in 2 pipelined URMA hops.
                resolved->relay_ops.push_back({op.opcode, laddr, local_hbm->tseg, op.remote_addr,
                    dst_res->tseg, dst_res->tjetty, std::move(dst_res->peer), op.length_bytes});
                continue;
            }
            urma_target_seg_t* local_tseg = find_host_seg(laddr, op.length_bytes);
            if (!local_tseg) {
                return Status::Error(ErrorCode::kInvalidArgument,
                    "Ascend URMA: local host buffer is not registered");
            }
            pin_peer(dst_res->peer);

            if (op.opcode == TransferOpCode::kWrite) {
                append_split(URMA_OPC_WRITE, dst_res->tjetty, laddr, local_tseg, op.remote_addr,
                    dst_res->tseg, op.length_bytes);
            } else {
                append_split(URMA_OPC_READ, dst_res->tjetty, op.remote_addr, dst_res->tseg, laddr,
                    local_tseg, op.length_bytes);
            }
        }
        return Status::Ok();
    }

    // Lazily allocates a NUMA-local SVM host relay slab for local HBM <-> local/remote transfers.
    // requires relay_mutex_
    Status EnsureRelayBuffer() {
        if (relay_buf_.ptr && relay_buf_.tseg) return Status::Ok();
        void* buf = AllocHostBuffer(kRelayBufferBytes, rail_.numa_node);
        if (!buf) {
            return Status::Error(
                ErrorCode::kResourceExhausted, "Ascend URMA: failed to allocate SVM relay buffer");
        }
        urma_seg_cfg_t scfg{};
        scfg.va = reinterpret_cast<uint64_t>(buf);
        scfg.len = kRelayBufferBytes;
        scfg.flag.bs.token_policy = URMA_TOKEN_NONE;
        scfg.flag.bs.cacheable = URMA_NON_CACHEABLE;
        scfg.flag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE | URMA_ACCESS_ATOMIC;
        urma_target_seg_t* tseg = urma_register_seg(ctx_, &scfg);
        if (!tseg) {
            FreeHostBuffer(buf, kRelayBufferBytes);
            return Status::Error(
                ErrorCode::kInternal, "Ascend URMA: urma_register_seg failed for relay buffer");
        }
        relay_buf_ = {buf, tseg};
        return Status::Ok();
    }

    // Detaches the active relay slab into quarantine so undrained DMA can never be overwritten.
    // requires relay_mutex_
    void QuarantineRelayBuffer() {
        if (relay_buf_.ptr || relay_buf_.tseg) {
            quarantined_relay_bufs_.push_back(relay_buf_);
            relay_buf_ = {};
        }
    }

    // Marks an undrained batch abandoned so PollJfc erases it when late CQEs arrive.
    // Returns true if hardware DMA WRs are still in flight.
    bool AbandonBatch(BatchHandle h) {
        if ((h & kImmediateBatchBit) != 0) return false;
        std::lock_guard<std::mutex> lock(jfc_mutex_);
        PollJfc();
        auto it = active_batches_.find(h);
        if (it == active_batches_.end()) return false;
        if (it->second.remaining_cqes == 0) {
            active_batches_.erase(it);
            return false;
        }
        it->second.abandoned = true;
        return true;
    }

    Status WaitAndFreeRelayBatch(BatchHandle* batch, bool* still_in_flight) {
        if (*batch == kInvalidBatchHandle) return Status::Ok();
        const BatchHandle h = *batch;
        *batch = kInvalidBatchHandle;

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        Status status = Status::Ok();
        while (true) {
            auto st = PollBatch(h);
            if (!st) {
                status = st.status();
                break;
            }
            if (*st == TransferPollState::kCompleted) break;
            if (*st != TransferPollState::kPending) {
                status = Status::Error(ErrorCode::kTransferFailed, "Ascend URMA relay hop failed");
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                status = Status::Error(ErrorCode::kTimeout, "Ascend URMA relay hop timed out");
                break;
            }
            std::this_thread::yield();
        }
        Status free_s = FreeBatch(h);
        if (!free_s.ok()) {
            if (AbandonBatch(h)) {
                *still_in_flight = true;
            }
            return status.ok() ? free_s : status;
        }
        return status;
    }

    // Streams local HBM <-> local/remote ops across 2 ping-pong SVM slots so hop-1 READ (RX)
    // and hop-2 WRITE (TX) overlap on UnifiedBus.
    Status ExecuteHbmRelayOps(const std::vector<HbmRelayOp>& ops) {
        std::lock_guard<std::mutex> lock(relay_mutex_);
        if (Status s = EnsureRelayBuffer(); !s.ok()) return s;

        const uint64_t relay_base = reinterpret_cast<uint64_t>(relay_buf_.ptr);
        urma_target_seg_t* const relay_tseg = relay_buf_.tseg;
        std::vector<ResolvedWr> hop1;
        std::vector<ResolvedWr> hop2;
        std::vector<std::shared_ptr<RemotePeer>> hop1_peers;
        std::vector<std::shared_ptr<RemotePeer>> hop2_peers;
        size_t slot_idx = 0;
        size_t used = 0;
        BatchHandle prev_hop2_batch = kInvalidBatchHandle;
        bool undrained_dma = false;

        auto pin = [](std::vector<std::shared_ptr<RemotePeer>>& vec,
                       const std::shared_ptr<RemotePeer>& p) {
            if (!p) return;
            for (const auto& existing : vec) {
                if (existing.get() == p.get()) return;
            }
            vec.push_back(p);
        };
        auto flush_slot = [&]() -> Status {
            if (hop1.empty()) return Status::Ok();
            // Post current slot's hop-1 READ while previous slot's hop-2 WRITE is still in flight.
            auto hop1_res = PostResolvedWrs(hop1.data(), hop1.size(), std::move(hop1_peers));
            if (!hop1_res) {
                undrained_dma = true;
                (void)WaitAndFreeRelayBatch(&prev_hop2_batch, &undrained_dma);
                return hop1_res.status();
            }
            BatchHandle hop1_batch = *hop1_res;

            Status s1 = WaitAndFreeRelayBatch(&hop1_batch, &undrained_dma);
            Status s2 = WaitAndFreeRelayBatch(&prev_hop2_batch, &undrained_dma);
            if (!s1.ok()) return s1;
            if (!s2.ok()) return s2;

            auto hop2_res = PostResolvedWrs(hop2.data(), hop2.size(), std::move(hop2_peers));
            if (!hop2_res) {
                undrained_dma = true;
                return hop2_res.status();
            }
            prev_hop2_batch = *hop2_res;

            hop1.clear();
            hop2.clear();
            hop1_peers.clear();
            hop2_peers.clear();
            used = 0;
            slot_idx ^= 1U;
            return Status::Ok();
        };

        const size_t max_wrs_per_hop = std::max<size_t>(1, config_.jfs_depth / 4);
        Status final_status = Status::Ok();
        for (const auto& op : ops) {
            size_t off = 0;
            while (off < op.length_bytes) {
                if (used >= kRelaySlotBytes || hop1.size() >= max_wrs_per_hop ||
                    hop2.size() >= max_wrs_per_hop) {
                    final_status = flush_slot();
                    if (!final_status.ok()) break;
                }
                const size_t chunk =
                    std::min({op.length_bytes - off, kRelaySlotBytes - used, kMaxWrBytes});
                const uint64_t rva = relay_base + slot_idx * kRelaySlotBytes + used;
                if (op.opcode == TransferOpCode::kWrite) {
                    hop1.push_back({URMA_OPC_READ, npu_tjetty_, op.local_addr + off, op.local_tseg,
                        rva, relay_tseg, static_cast<uint32_t>(chunk)});
                    hop2.push_back({URMA_OPC_WRITE, op.remote_tjetty, rva, relay_tseg,
                        op.remote_addr + off, op.remote_tseg, static_cast<uint32_t>(chunk)});
                    pin(hop2_peers, op.remote_peer);
                } else {
                    hop1.push_back({URMA_OPC_READ, op.remote_tjetty, op.remote_addr + off,
                        op.remote_tseg, rva, relay_tseg, static_cast<uint32_t>(chunk)});
                    hop2.push_back({URMA_OPC_WRITE, npu_tjetty_, rva, relay_tseg,
                        op.local_addr + off, op.local_tseg, static_cast<uint32_t>(chunk)});
                    pin(hop1_peers, op.remote_peer);
                }
                used += chunk;
                off += chunk;
            }
            if (!final_status.ok()) break;
        }
        if (final_status.ok()) {
            final_status = flush_slot();
        }
        Status tail_s = WaitAndFreeRelayBatch(&prev_hop2_batch, &undrained_dma);
        if (undrained_dma) {
            QuarantineRelayBuffer();
        }
        return final_status.ok() ? tail_s : final_status;
    }

    Expected<BatchHandle> PostResolvedWrs(const ResolvedWr* wr_ptr, size_t total_wrs,
        std::vector<std::shared_ptr<RemotePeer>> pinned_peers) {
        if (total_wrs > config_.jfs_depth) {
            return Status::Error(ErrorCode::kResourceExhausted,
                "Ascend URMA: batch WR count (" + std::to_string(total_wrs) +
                    ") exceeds jfs_depth (" + std::to_string(config_.jfs_depth) + ")");
        }

        const BatchHandle batch_id = NextBatchId();
        const size_t signaled_count = (total_wrs + kSignalInterval - 1) / kSignalInterval;

        std::lock_guard<std::mutex> jfs_lock(jfs_mutex_);

        // Backpressure if JFS queue is near full to guarantee space before reserving slots.
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (in_flight_wrs_.load(std::memory_order_acquire) + total_wrs > config_.jfs_depth) {
            {
                std::lock_guard<std::mutex> lock(jfc_mutex_);
                PollJfc();
            }
            if (in_flight_wrs_.load(std::memory_order_acquire) + total_wrs <= config_.jfs_depth) {
                break;
            }
            if (std::chrono::steady_clock::now() > wait_deadline) {
                return Status::Error(
                    ErrorCode::kTimeout, "Ascend URMA: timed out waiting for JFS queue space");
            }
            std::this_thread::yield();
        }

        // Reserve JFS slots and register batch state BEFORE posting any WR so concurrent
        // PollBatch() calls can never underflow in_flight_wrs_ on a fast completion.
        in_flight_wrs_.fetch_add(total_wrs, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> lock(jfc_mutex_);
            active_batches_.emplace(batch_id,
                BatchState{signaled_count, total_wrs, /*failed=*/false, /*abandoned=*/false,
                    std::move(pinned_peers)});
        }

        size_t posted = 0;
        for (size_t i = 0; i < total_wrs; ++i) {
            const auto& rw = wr_ptr[i];
            const bool signal = ((i + 1) % kSignalInterval == 0) || (i + 1 == total_wrs);
            urma_sge_t src_sge{};
            src_sge.addr = rw.src_va;
            src_sge.len = rw.length_bytes;
            src_sge.tseg = rw.src_tseg;
            urma_sge_t dst_sge{};
            dst_sge.addr = rw.dst_va;
            dst_sge.len = rw.length_bytes;
            dst_sge.tseg = rw.dst_tseg;
            urma_jfs_wr_t wr{};
            wr.opcode = rw.opcode;
            wr.flag.bs.complete_enable = signal ? 1U : 0U;
            wr.tjetty = rw.tjetty;
            wr.user_ctx = signal ? (batch_id | kSignaledWrBit) : batch_id;
            wr.rw.src.sge = &src_sge;
            wr.rw.src.num_sge = 1;
            wr.rw.dst.sge = &dst_sge;
            wr.rw.dst.num_sge = 1;

            urma_jfs_wr_t* bad_wr = nullptr;
            const urma_status_t rc = urma_post_jfs_wr(jfs_, &wr, &bad_wr);
            if (rc != URMA_SUCCESS) {
                ReconcilePartialPostFailure(batch_id, total_wrs, posted, signaled_count);
                return Status::Error(ErrorCode::kTransferFailed,
                    "Ascend URMA: urma_post_jfs_wr failed: " + std::to_string(rc));
            }
            ++posted;
        }
        return batch_id;
    }

    // Reconciles JFS slot accounting and drains any already-posted WRs on partial post failure
    // so callers cannot release buffers or peers while hardware DMA is still active.
    // requires jfs_mutex_
    void ReconcilePartialPostFailure(
        BatchHandle batch_id, size_t total_wrs, size_t posted, size_t signaled_count) noexcept {
        const size_t unposted = total_wrs - posted;
        const size_t posted_signals = posted / kSignalInterval;
        const size_t dropped_signals = signaled_count - posted_signals;

        bool need_drain = false;
        {
            std::lock_guard<std::mutex> lock(jfc_mutex_);
            PollJfc();
            auto it = active_batches_.find(batch_id);
            if (it == active_batches_.end()) {
                return;
            }
            if (unposted > 0) {
                in_flight_wrs_.fetch_sub(unposted, std::memory_order_acq_rel);
                it->second.total_wrs = posted;
            }
            it->second.failed = true;
            it->second.abandoned = true;
            if (it->second.remaining_cqes > dropped_signals) {
                it->second.remaining_cqes -= dropped_signals;
                need_drain = true;
            } else if (posted > 0 && (posted % kSignalInterval) != 0) {
                // Unsignaled WRs remain in hardware JFS with no trailing CQE: keep pinned_peers
                // and in_flight_wrs_ accounted so Shutdown() quarantines buffers rather than UAF.
                it->second.remaining_cqes = 0;
            } else {
                it->second.remaining_cqes = 0;
                if (posted > 0) {
                    in_flight_wrs_.fetch_sub(posted, std::memory_order_acq_rel);
                }
                active_batches_.erase(it);
            }
        }

        if (!need_drain) return;
        const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < drain_deadline) {
            {
                std::lock_guard<std::mutex> lock(jfc_mutex_);
                PollJfc();
                if (active_batches_.find(batch_id) == active_batches_.end()) {
                    return;
                }
            }
            std::this_thread::yield();
        }
    }

    PeerMetadata BuildMetadataSnapshot() const {
        PeerMetadata snap;
        snap.host_rjfr.jfr_id = jfr_->jfr_id;
        snap.host_rjfr.trans_mode = URMA_TM_RM;
        snap.host_rjfr.tp_type = tp_type_;

        bool export_hbm = false;
        std::lock_guard<std::mutex> lock(region_mutex_);
        snap.segments.reserve(host_segs_.size() + 2);
        for (const auto& [_, hs] : host_segs_) {
            if (!hs.remote_accessible || !hs.tseg) continue;
            PeerMetadata::SegEntry entry;
            entry.seg = hs.tseg->seg;
            entry.token.token = 0;
            entry.is_hbm = false;
            snap.segments.push_back(entry);
        }
        for (const auto& [_, hr] : hbm_regions_) {
            if (!hr.remote_accessible || !hr.seg || !hr.seg->tseg) continue;
            const urma_target_seg_t* tseg = hr.seg->tseg;
            bool dup = false;
            for (const auto& existing : snap.segments) {
                if (existing.is_hbm && existing.seg.ubva.va == tseg->seg.ubva.va &&
                    existing.seg.len == tseg->seg.len) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            PeerMetadata::SegEntry entry;
            entry.seg = tseg->seg;
            entry.token.token = hr.seg->token_value;
            entry.is_hbm = true;
            snap.segments.push_back(entry);
            export_hbm = true;
        }
        if (export_hbm) {
            snap.has_npu_jfr = true;
            snap.npu_rjfr = npu_rjfr_;
            snap.npu_jfr_token.token = npu_jfr_token_value_;
        }
        return snap;
    }

    Expected<std::shared_ptr<RemotePeer>> ImportPeer(const std::string& endpoint) {
        auto meta_res = ascend_urma::FetchPeerMetadata(endpoint, config_.connect_timeout_ms);
        if (!meta_res) return meta_res.status();

        auto peer = std::make_shared<RemotePeer>();
        peer->endpoint = endpoint;
        if (Status s = PopulatePeerFromMetadata(peer.get(), *meta_res); !s.ok()) {
            return s;
        }
        return peer;
    }

    Status PopulatePeerFromMetadata(RemotePeer* peer, const PeerMetadata& meta) {
        urma_rjfr_t host_rjfr = meta.host_rjfr;
        urma_token_t host_tok = meta.host_jfr_token;
        if (!peer->host_tjetty) {
            peer->host_tjetty = urma_import_jfr(ctx_, &host_rjfr, &host_tok);
            if (!peer->host_tjetty) {
                return Status::Error(ErrorCode::kTransferFailed,
                    "Ascend URMA: urma_import_jfr(host) failed for " + peer->endpoint);
            }
            (void)urma_advise_jfr(jfs_, peer->host_tjetty);
        }

        if (meta.has_npu_jfr && !peer->npu_tjetty) {
            urma_rjfr_t npu_rjfr = meta.npu_rjfr;
            urma_token_t npu_tok = meta.npu_jfr_token;
            peer->npu_tjetty = urma_import_jfr(ctx_, &npu_rjfr, &npu_tok);
            if (!peer->npu_tjetty) {
                return Status::Error(ErrorCode::kTransferFailed,
                    "Ascend URMA: urma_import_jfr(npu) failed for " + peer->endpoint);
            }
            (void)urma_advise_jfr(jfs_, peer->npu_tjetty);
        }

        urma_import_seg_flag_t iflag{};
        iflag.bs.cacheable = URMA_NON_CACHEABLE;
        iflag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE | URMA_ACCESS_ATOMIC;
        iflag.bs.mapping = URMA_SEG_NOMAP;

        for (const auto& entry : meta.segments) {
            ImportedSeg* match = nullptr;
            for (auto& existing : peer->segs) {
                if (existing.base_addr == entry.seg.ubva.va &&
                    existing.size_bytes == entry.seg.len && existing.is_hbm == entry.is_hbm) {
                    match = &existing;
                    break;
                }
            }
            if (match && match->token_id == entry.seg.token_id &&
                match->token_value == entry.token.token) {
                continue;
            }

            urma_seg_t seg = entry.seg;
            urma_token_t tok = entry.token;
            urma_target_seg_t* imp = urma_import_seg(ctx_, &seg, &tok, 0, iflag);
            if (!imp) {
                return Status::Error(ErrorCode::kTransferFailed,
                    "Ascend URMA: urma_import_seg failed for " + peer->endpoint);
            }
            if (match) {
                if (match->tseg) (void)urma_unimport_seg(match->tseg);
                match->token_id = entry.seg.token_id;
                match->token_value = entry.token.token;
                match->tseg = imp;
            } else {
                peer->segs.push_back(ImportedSeg{entry.seg.ubva.va, entry.seg.len,
                    entry.seg.token_id, entry.token.token, imp, entry.is_hbm});
            }
        }
        return Status::Ok();
    }

    Expected<RemoteTarget> ResolveRemoteTarget(
        SegmentHandle handle, uint64_t remote_addr, size_t len) {
        std::string endpoint;
        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            auto it = peers_.find(handle);
            if (it == peers_.end()) {
                return Status::Error(ErrorCode::kInvalidArgument, "unknown URMA segment handle");
            }
            if (auto found = FindInPeer(it->second, remote_addr, len); found.tseg) {
                return found;
            }
            endpoint = it->second->endpoint;
        }

        // Lazy one-shot refresh in case the peer registered new memory after OpenSegment().
        auto meta_res = ascend_urma::FetchPeerMetadata(endpoint, config_.connect_timeout_ms);
        if (!meta_res) return meta_res.status();

        std::lock_guard<std::mutex> lock(peer_mutex_);
        auto it = peers_.find(handle);
        if (it == peers_.end()) {
            return Status::Error(ErrorCode::kInvalidArgument, "URMA peer closed during refresh");
        }
        if (Status s = PopulatePeerFromMetadata(it->second.get(), *meta_res); !s.ok()) {
            return s;
        }
        if (auto found = FindInPeer(it->second, remote_addr, len); found.tseg) {
            return found;
        }
        return Status::Error(ErrorCode::kOutOfBounds,
            "remote address is not in any exported URMA segment of " + endpoint);
    }

    static RemoteTarget FindInPeer(
        const std::shared_ptr<RemotePeer>& peer, uint64_t addr, size_t len) {
        for (const auto& s : peer->segs) {
            if (RegisteredRegion{s.base_addr, s.size_bytes}.Contains(addr, len)) {
                urma_target_jetty_t* tjetty = s.is_hbm ? peer->npu_tjetty : peer->host_tjetty;
                if (tjetty && s.tseg) return RemoteTarget{peer, tjetty, s.tseg};
            }
        }
        return {};
    }

    bool IsLocalEndpoint(const std::string& endpoint) const {
        return endpoint.empty() || endpoint == metadata_server_.endpoint();
    }

    // Lock-free lookup across the append-only driver HBM segment table.
    const DriverHbmSeg* FindDriverHbmSeg(uint64_t addr, size_t len) const noexcept {
        if (len == 0) return nullptr;
        const size_t n = hbm_seg_count_.load(std::memory_order_acquire);
        for (size_t i = 0; i < n; ++i) {
            const DriverHbmSeg& seg = hbm_segs_[i];
            if (RegisteredRegion{seg.base_addr, seg.size_bytes}.Contains(addr, len)) {
                return &seg;
            }
        }
        return nullptr;
    }

    Expected<const DriverHbmSeg*> EnsureDriverHbmSeg(uint64_t addr, size_t len) {
        if (const DriverHbmSeg* existing = FindDriverHbmSeg(addr, len)) {
            return existing;
        }
        auto queried = ascend_urma::QueryDriverHbmSeg(config_.device_id, ctx_, addr, len);
        if (!queried) return queried.status();

        std::lock_guard<std::mutex> lock(region_mutex_);
        const size_t n = hbm_seg_count_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i) {
            if (hbm_segs_[i].base_addr == queried->base_addr &&
                hbm_segs_[i].size_bytes == queried->size_bytes) {
                hbm_segs_[i].tseg = queried->tseg;
                hbm_segs_[i].token_value = queried->token_value;
                return &hbm_segs_[i];
            }
        }
        if (n >= kMaxDriverHbmSegs) {
            return Status::Error(ErrorCode::kResourceExhausted,
                "Ascend URMA: exceeded maximum cached driver HBM segments");
        }
        hbm_segs_[n] = *queried;
        hbm_seg_count_.store(n + 1, std::memory_order_release);
        return &hbm_segs_[n];
    }

    bool FindLocalHostSeg(uint64_t addr, size_t len, HostSeg* out) const {
        std::lock_guard<std::mutex> lock(region_mutex_);
        for (const auto& [_, hs] : host_segs_) {
            if (RegisteredRegion{hs.base_addr, hs.size_bytes}.Contains(addr, len)) {
                *out = hs;
                return true;
            }
        }
        return false;
    }

    // requires jfc_mutex_
    void PollJfc() {
        std::array<urma_cr_t, kPollBurst> crs;
        while (true) {
            const int n = urma_poll_jfc(jfc_, kPollBurst, crs.data());
            if (n <= 0) break;
            for (int i = 0; i < n; ++i) {
                const uint64_t ctx_val = static_cast<uint64_t>(crs[i].user_ctx);
                const bool is_signaled = (ctx_val & kSignaledWrBit) != 0;
                const BatchHandle bid = static_cast<BatchHandle>(ctx_val & kBatchIdMask);
                auto it = active_batches_.find(bid);
                if (it == active_batches_.end()) continue;
                if (crs[i].status != URMA_CR_SUCCESS) {
                    it->second.failed = true;
                }
                if (is_signaled && it->second.remaining_cqes > 0) {
                    --it->second.remaining_cqes;
                    if (it->second.remaining_cqes == 0) {
                        in_flight_wrs_.fetch_sub(it->second.total_wrs, std::memory_order_acq_rel);
                        it->second.pinned_peers.clear();
                        if (it->second.abandoned) {
                            active_batches_.erase(it);
                        }
                    }
                }
            }
            if (n < kPollBurst) break;
        }
    }

    void Shutdown() noexcept {
        // 1. Stop serving new metadata connections first.
        metadata_server_.Stop();

        // 2. Bounded drain of any in-flight WRs before tearing down queues or segments.
        if (jfc_ && in_flight_wrs_.load(std::memory_order_acquire) > 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (in_flight_wrs_.load(std::memory_order_acquire) > 0 &&
                std::chrono::steady_clock::now() < deadline) {
                {
                    std::lock_guard<std::mutex> lock(jfc_mutex_);
                    PollJfc();
                }
                std::this_thread::yield();
            }
        }

        // 3. Delete JFS/JFR before releasing any peer imports or local host MRs.
        bool jfs_deleted = true;
        if (jfs_) {
            jfs_deleted = (urma_delete_jfs(jfs_) == URMA_SUCCESS);
            jfs_ = nullptr;
        }
        if (jfr_) {
            (void)urma_delete_jfr(jfr_);
            jfr_ = nullptr;
        }
        const bool dma_drained =
            jfs_deleted && (in_flight_wrs_.load(std::memory_order_acquire) == 0);

        // 4. Release pinned batch peers, peer table, relay buffers, and local host MRs.
        // If hardware DMA remained undrained, quarantine relay/host MRs rather than risking UAF.
        {
            std::lock_guard<std::mutex> lock(jfc_mutex_);
            active_batches_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(relay_mutex_);
            if (dma_drained) {
                auto release_relay = [this](RelayBuffer& rb) {
                    if (rb.tseg) (void)urma_unregister_seg(rb.tseg);
                    if (rb.ptr) FreeHostBuffer(rb.ptr, kRelayBufferBytes);
                    rb = {};
                };
                release_relay(relay_buf_);
                for (auto& rb : quarantined_relay_bufs_) {
                    release_relay(rb);
                }
                quarantined_relay_bufs_.clear();
            }
        }
        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            peers_.clear();
            endpoint_to_handle_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(region_mutex_);
            for (const auto& [_, hs] : host_segs_) {
                if (hs.tseg) (void)urma_unregister_seg(hs.tseg);
            }
            host_segs_.clear();
            hbm_regions_.clear();
            local_regions_.clear();
        }

        // 5. Delete JFC last after JFS/JFR are gone.
        if (jfc_) {
            (void)urma_delete_jfc(jfc_);
            jfc_ = nullptr;
        }
    }

    AscendUrmaBackendConfig config_;
    NicDeviceInfo rail_;

    // Driver-owned URMA context, NPU target JFR, and append-only HBM segments (not freed here).
    // hbm_segs_ writes are serialized by region_mutex_ and published via release store on
    // hbm_seg_count_ so SubmitTransfers reads lock-free.
    urma_context_t* ctx_ = nullptr;
    urma_target_jetty_t* npu_tjetty_ = nullptr;
    urma_rjfr_t npu_rjfr_{};
    uint32_t npu_jfr_token_value_ = 0;
    urma_tp_type_t tp_type_ = URMA_CTP;
    std::array<DriverHbmSeg, kMaxDriverHbmSegs> hbm_segs_{};
    std::atomic<size_t> hbm_seg_count_{0};

    // Backend-owned URMA queues (one unified RM pipeline for both local HBM and remote peers).
    urma_jfc_t* jfc_ = nullptr;
    urma_jfs_t* jfs_ = nullptr;
    urma_jfr_t* jfr_ = nullptr;

    // Lock order: relay_mutex_ -> jfs_mutex_ -> jfc_mutex_. region_mutex_ and peer_mutex_ are
    // leaf locks.
    std::mutex relay_mutex_;
    // Guarded by relay_mutex_.
    RelayBuffer relay_buf_{};
    std::vector<RelayBuffer> quarantined_relay_bufs_;

    std::mutex jfs_mutex_;
    std::mutex jfc_mutex_;
    std::atomic<size_t> in_flight_wrs_{0};
    std::atomic<BatchHandle> next_batch_id_{1};
    // Guarded by jfc_mutex_.
    std::unordered_map<BatchHandle, BatchState> active_batches_;

    mutable std::mutex region_mutex_;
    // Guarded by region_mutex_.
    std::unordered_map<uint64_t, HostSeg> host_segs_;
    std::unordered_map<uint64_t, HbmRegion> hbm_regions_;
    std::unordered_map<uint64_t, uint64_t> local_regions_;

    std::mutex peer_mutex_;
    // Guarded by peer_mutex_.
    SegmentHandle next_peer_handle_ = 1;
    std::unordered_map<std::string, SegmentHandle> endpoint_to_handle_;
    std::unordered_map<SegmentHandle, std::shared_ptr<RemotePeer>> peers_;

    MetadataServer metadata_server_;
};

}  // namespace

Expected<std::shared_ptr<TransferBackend>> CreateAscendUrmaBackend(
    const AscendUrmaBackendConfig& config) {
    return AscendUrmaBackend::Create(config);
}

}  // namespace rivus
