#include "acl_driver.h"

#include <acl/acl.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <ub/umdk/urma/urma_provider.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "rivus/transfer_backend.h"

namespace rivus::ascend_urma {
namespace {

constexpr int kMpolDefault = 0;
constexpr int kMpolPreferred = 1;

struct SvmDstVa {
    uint32_t devid;
    uint32_t task_type;
    uint64_t va;
    uint64_t size;
};

struct SvmUrmaChanSubmitPara {
    uint64_t src;
    uint64_t dst;
    uint64_t size;
    urma_opcode_t opcode;
    urma_target_seg_t* src_tseg;
    urma_target_seg_t* dst_tseg;
};

using FnSvmGetTseg = int (*)(uint32_t, SvmDstVa*, urma_target_seg_t**);
using FnSvmGetToken = int (*)(uint32_t, SvmDstVa*, uint32_t*, uint32_t*);
using FnSvmChanAlloc = int (*)(uint32_t, uint32_t*);
using FnSvmChanFree = void (*)(uint32_t, uint32_t);
using FnSvmChanSubmit = int (*)(uint32_t, uint32_t, SvmUrmaChanSubmitPara*, uint32_t*);
using FnSvmChanWait = int (*)(uint32_t, uint32_t, int, int);

struct HalSymbols {
    FnSvmGetTseg get_tseg = nullptr;
    FnSvmGetToken get_token = nullptr;
    FnSvmChanAlloc chan_alloc = nullptr;
    FnSvmChanFree chan_free = nullptr;
    FnSvmChanSubmit chan_submit = nullptr;
    FnSvmChanWait chan_wait = nullptr;
};

Expected<const HalSymbols*> LoadHalSymbols() {
    static std::mutex sym_mutex;
    static bool loaded = false;
    static HalSymbols syms{};

    std::lock_guard<std::mutex> lock(sym_mutex);
    if (loaded) return &syms;

    void* hal = ::dlopen("libascend_hal.so", RTLD_LAZY | RTLD_GLOBAL);
    if (!hal) {
        hal = ::dlopen(
            "/usr/local/Ascend/driver/lib64/driver/libascend_hal.so", RTLD_LAZY | RTLD_GLOBAL);
    }
    if (!hal) {
        return Status::Error(
            ErrorCode::kInternal, "Ascend URMA: failed to dlopen libascend_hal.so");
    }

    syms.get_tseg = reinterpret_cast<FnSvmGetTseg>(::dlsym(hal, "svm_urma_get_tseg"));
    syms.get_token = reinterpret_cast<FnSvmGetToken>(::dlsym(hal, "svm_urma_get_token_info"));
    syms.chan_alloc = reinterpret_cast<FnSvmChanAlloc>(::dlsym(hal, "svm_urma_chan_alloc"));
    syms.chan_free = reinterpret_cast<FnSvmChanFree>(::dlsym(hal, "svm_urma_chan_free"));
    syms.chan_submit = reinterpret_cast<FnSvmChanSubmit>(::dlsym(hal, "svm_urma_chan_submit"));
    syms.chan_wait = reinterpret_cast<FnSvmChanWait>(::dlsym(hal, "svm_urma_chan_wait"));
    if (!syms.get_tseg || !syms.chan_alloc || !syms.chan_free || !syms.chan_submit ||
        !syms.chan_wait) {
        return Status::Error(ErrorCode::kInternal,
            "Ascend URMA: missing required svm_urma symbols in libascend_hal");
    }

    loaded = true;
    return &syms;
}

// Static/immortal hook state for capturing driver-created NPU target_jetty without LD_PRELOAD.
// The hooked urma_ops_t table lives in immortal storage keyed by original ops pointer so
// concurrent driver threads reading ctx->ops can never observe a dangling stack address.
using FnPostJfsWr = urma_status_t (*)(urma_jfs_t*, urma_jfs_wr_t*, urma_jfs_wr_t**);

thread_local bool g_capture_enabled = false;
thread_local urma_target_jetty_t* g_captured_tjetty = nullptr;
std::atomic<FnPostJfsWr> g_real_post_jfs_wr{nullptr};

urma_status_t CapturePostJfsWrHook(urma_jfs_t* jfs, urma_jfs_wr_t* wr, urma_jfs_wr_t** bad_wr) {
    if (g_capture_enabled && wr && wr->tjetty) {
        g_captured_tjetty = wr->tjetty;
    }
    FnPostJfsWr real_fn = g_real_post_jfs_wr.load(std::memory_order_acquire);
    return real_fn(jfs, wr, bad_wr);
}

// Installs the immortal pass-through hook table once per distinct driver ops table.
void InstallImmortalCaptureHook(urma_context_t* ctx) {
    static std::mutex hook_mutex;
    // Immortal map of original ops table -> hooked copy (intentionally never freed).
    static auto* hooked_tables = new std::unordered_map<urma_ops_t*, urma_ops_t*>();

    std::lock_guard<std::mutex> lock(hook_mutex);
    urma_ops_t* cur_ops = __atomic_load_n(&ctx->ops, __ATOMIC_ACQUIRE);
    if (cur_ops->post_jfs_wr == CapturePostJfsWrHook) {
        return;
    }
    auto it = hooked_tables->find(cur_ops);
    urma_ops_t* hooked = nullptr;
    if (it != hooked_tables->end()) {
        hooked = it->second;
    } else {
        g_real_post_jfs_wr.store(cur_ops->post_jfs_wr, std::memory_order_release);
        hooked = new urma_ops_t(*cur_ops);
        hooked->post_jfs_wr = CapturePostJfsWrHook;
        hooked_tables->emplace(cur_ops, hooked);
    }
    __atomic_store_n(&ctx->ops, hooked, __ATOMIC_RELEASE);
}

Status BindDevice(int32_t device_id, uint32_t retry_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(retry_ms);
    aclError rc = aclrtSetDevice(device_id);
    while (rc != ACL_SUCCESS && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        rc = aclrtSetDevice(device_id);
    }
    if (rc != ACL_SUCCESS) {
        return Status::Error(ErrorCode::kInternal,
            "aclrtSetDevice(" + std::to_string(device_id) + ") failed with code " +
                std::to_string(rc));
    }
    return Status::Ok();
}

// RAII guard that binds an ACL device for setup calls and restores the caller's previous
// device context on exit (important in multi-NPU processes).
class ScopedAclDeviceGuard {
public:
    ScopedAclDeviceGuard(int32_t device_id, uint32_t retry_ms) {
        int32_t cur = -1;
        if (aclrtGetDevice(&cur) == ACL_SUCCESS) {
            had_prev_ = true;
            prev_device_ = cur;
            if (cur == device_id) return;
        }
        status_ = BindDevice(device_id, retry_ms);
        switched_ = status_.ok();
    }

    ~ScopedAclDeviceGuard() {
        if (switched_ && had_prev_) {
            (void)aclrtSetDevice(prev_device_);
        }
    }

    const Status& status() const noexcept { return status_; }

private:
    Status status_ = Status::Ok();
    int32_t prev_device_ = -1;
    bool had_prev_ = false;
    bool switched_ = false;
};

template <typename Fn>
class ScopeExit {
public:
    explicit ScopeExit(Fn fn) : fn_(std::move(fn)) {}
    ~ScopeExit() {
        if (active_) fn_();
    }
    void Dismiss() noexcept { active_ = false; }

private:
    Fn fn_;
    bool active_ = true;
};

bool ParseNumaCpuList(int numa_node, cpu_set_t* out_set) {
    CPU_ZERO(out_set);
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist");
    std::string line;
    if (!std::getline(f, line) || line.empty()) return false;
    bool any = false;
    size_t pos = 0;
    while (pos < line.size()) {
        size_t comma = line.find(',', pos);
        if (comma == std::string::npos) comma = line.size();
        const std::string token = line.substr(pos, comma - pos);
        const size_t dash = token.find('-');
        int lo = -1;
        int hi = -1;
        if (dash == std::string::npos) {
            lo = hi = std::atoi(token.c_str());
        } else {
            lo = std::atoi(token.substr(0, dash).c_str());
            hi = std::atoi(token.substr(dash + 1).c_str());
        }
        for (int cpu = lo; cpu <= hi && cpu >= 0 && cpu < CPU_SETSIZE; ++cpu) {
            CPU_SET(cpu, out_set);
            any = true;
        }
        pos = comma + 1;
    }
    return any;
}

struct RuntimeGuardState {
    std::mutex mutex;
    size_t ref_count = 0;
    bool owned_init = false;
    bool pinned_for_cache = false;
};

RuntimeGuardState& GetRuntimeGuardState() {
    static RuntimeGuardState state;
    return state;
}

}  // namespace

Status UrmaRuntimeGuard::Acquire() {
    auto& st = GetRuntimeGuardState();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.ref_count > 0) {
        ++st.ref_count;
        return Status::Ok();
    }
    urma_init_attr_t attr{};
    const urma_status_t rc = urma_init(&attr);
    if (rc == URMA_SUCCESS) {
        st.owned_init = true;
        st.ref_count = 1;
        return Status::Ok();
    }
    if (rc == URMA_EEXIST) {
        st.owned_init = false;
        st.ref_count = 1;
        return Status::Ok();
    }
    return Status::Error(ErrorCode::kInternal, "urma_init failed: " + std::to_string(rc));
}

void UrmaRuntimeGuard::Release() noexcept {
    auto& st = GetRuntimeGuardState();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.ref_count == 0) return;
    if (--st.ref_count == 0 && st.owned_init && !st.pinned_for_cache) {
        (void)urma_uninit();
        st.owned_init = false;
    }
}

void UrmaRuntimeGuard::PinForProcessCache() noexcept {
    auto& st = GetRuntimeGuardState();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.pinned_for_cache = true;
}

Expected<DeviceHbmInfo> DiscoverDeviceHbm(int32_t device_id, uint32_t set_device_retry_ms) {
    static std::mutex cache_mutex;
    static std::unordered_map<int32_t, DeviceHbmInfo> cache;

    std::lock_guard<std::mutex> lock(cache_mutex);
    if (auto it = cache.find(device_id); it != cache.end()) {
        return it->second;
    }

    ScopedAclDeviceGuard dev_guard(device_id, set_device_retry_ms);
    if (!dev_guard.status().ok()) return dev_guard.status();

    auto syms_res = LoadHalSymbols();
    if (!syms_res) return syms_res.status();
    const HalSymbols& syms = **syms_res;

    void* probe_hbm = nullptr;
    if (aclrtMalloc(&probe_hbm, 4096, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !probe_hbm) {
        return Status::Error(ErrorCode::kInternal, "Ascend URMA: probe aclrtMalloc failed");
    }
    ScopeExit free_hbm([&] { (void)aclrtFree(probe_hbm); });

    void* probe_host = nullptr;
    if (::posix_memalign(&probe_host, 4096, 4096) != 0 || !probe_host) {
        return Status::Error(ErrorCode::kInternal, "Ascend URMA: probe posix_memalign failed");
    }
    ScopeExit free_host([&] { std::free(probe_host); });
    std::memset(probe_host, 0, 4096);

    SvmDstVa dst_va{
        static_cast<uint32_t>(device_id), 0, reinterpret_cast<uint64_t>(probe_hbm), 4096};
    urma_target_seg_t* hbm_tseg = nullptr;
    const int tseg_rc = syms.get_tseg(static_cast<uint32_t>(device_id), &dst_va, &hbm_tseg);
    if (tseg_rc != 0 || !hbm_tseg || !hbm_tseg->urma_ctx || !hbm_tseg->urma_ctx->ops ||
        !hbm_tseg->urma_ctx->ops->post_jfs_wr) {
        return Status::Error(ErrorCode::kInternal,
            "Ascend URMA: svm_urma_get_tseg failed rc=" + std::to_string(tseg_rc));
    }

    uint32_t token_id = 0;
    uint32_t token_value = 0;
    if (syms.get_token) {
        (void)syms.get_token(static_cast<uint32_t>(device_id), &dst_va, &token_id, &token_value);
    }

    urma_context_t* ctx = hbm_tseg->urma_ctx;
    urma_seg_cfg_t probe_cfg{};
    probe_cfg.va = reinterpret_cast<uint64_t>(probe_host);
    probe_cfg.len = 4096;
    probe_cfg.flag.bs.token_policy = URMA_TOKEN_NONE;
    probe_cfg.flag.bs.cacheable = URMA_NON_CACHEABLE;
    probe_cfg.flag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE;
    urma_target_seg_t* probe_host_tseg = urma_register_seg(ctx, &probe_cfg);
    if (!probe_host_tseg) {
        return Status::Error(
            ErrorCode::kInternal, "Ascend URMA: probe urma_register_seg(host) failed");
    }
    ScopeExit unreg_host([&] { (void)urma_unregister_seg(probe_host_tseg); });

    uint32_t probe_chan = 0;
    if (syms.chan_alloc(static_cast<uint32_t>(device_id), &probe_chan) != 0) {
        return Status::Error(ErrorCode::kInternal, "Ascend URMA: svm_urma_chan_alloc failed");
    }
    ScopeExit free_chan([&] { syms.chan_free(static_cast<uint32_t>(device_id), probe_chan); });

    InstallImmortalCaptureHook(ctx);
    g_captured_tjetty = nullptr;
    g_capture_enabled = true;
    ScopeExit disable_capture([&] { g_capture_enabled = false; });

    SvmUrmaChanSubmitPara submit_para{reinterpret_cast<uint64_t>(probe_host),
        reinterpret_cast<uint64_t>(probe_hbm), 64, URMA_OPC_WRITE, probe_host_tseg, hbm_tseg};
    uint32_t wr_num = 0;
    const int submit_rc =
        syms.chan_submit(static_cast<uint32_t>(device_id), probe_chan, &submit_para, &wr_num);
    g_capture_enabled = false;
    urma_target_jetty_t* tjetty = g_captured_tjetty;
    g_captured_tjetty = nullptr;

    if (submit_rc != 0) {
        return Status::Error(ErrorCode::kInternal,
            "Ascend URMA: probe svm_urma_chan_submit failed rc=" + std::to_string(submit_rc));
    }
    const int wait_rc =
        syms.chan_wait(static_cast<uint32_t>(device_id), probe_chan, static_cast<int>(wr_num),
            /*timeout_ms=*/5000);
    if (wait_rc != 0) {
        return Status::Error(ErrorCode::kInternal,
            "Ascend URMA: probe svm_urma_chan_wait failed rc=" + std::to_string(wait_rc));
    }
    if (!tjetty) {
        return Status::Error(
            ErrorCode::kInternal, "Ascend URMA: failed to capture NPU target_jfr from probe");
    }

    DeviceHbmInfo info;
    info.ctx = ctx;
    info.default_hbm_seg =
        DriverHbmSeg{hbm_tseg->seg.ubva.va, hbm_tseg->seg.len, hbm_tseg, token_value};
    info.npu_tjetty = tjetty;
    info.npu_rjfr.jfr_id = tjetty->id;
    info.npu_rjfr.trans_mode = tjetty->trans_mode;
    info.npu_rjfr.tp_type = tjetty->tp_type;
    info.npu_rjfr.flag = tjetty->flag;
    info.npu_jfr_token_value = token_value;

    // Keep URMA runtime alive for the process once driver-owned handles are cached.
    UrmaRuntimeGuard::PinForProcessCache();
    cache.emplace(device_id, info);
    return info;
}

Expected<DriverHbmSeg> QueryDriverHbmSeg(
    int32_t device_id, urma_context_t* expected_ctx, uint64_t addr, size_t size_bytes) {
    auto syms_res = LoadHalSymbols();
    if (!syms_res) return syms_res.status();
    const HalSymbols& syms = **syms_res;

    ScopedAclDeviceGuard dev_guard(device_id, /*retry_ms=*/0);
    if (!dev_guard.status().ok()) return dev_guard.status();

    SvmDstVa dst_va{static_cast<uint32_t>(device_id), 0, addr, size_bytes};
    urma_target_seg_t* tseg = nullptr;
    const int rc = syms.get_tseg(static_cast<uint32_t>(device_id), &dst_va, &tseg);
    if (rc != 0 || !tseg || tseg->urma_ctx != expected_ctx) {
        return Status::Error(ErrorCode::kNotFound,
            "NPU memory range is not backed by a driver HBM segment on this device");
    }
    const RegisteredRegion seg_region{tseg->seg.ubva.va, tseg->seg.len};
    if (!seg_region.Contains(addr, size_bytes)) {
        return Status::Error(ErrorCode::kOutOfBounds,
            "NPU memory range exceeds driver-registered HBM segment bounds");
    }

    uint32_t token_id = 0;
    uint32_t token_value = 0;
    if (syms.get_token) {
        (void)syms.get_token(static_cast<uint32_t>(device_id), &dst_va, &token_id, &token_value);
    }
    return DriverHbmSeg{tseg->seg.ubva.va, tseg->seg.len, tseg, token_value};
}

bool IsAclDevicePointer(void* ptr, int32_t device_id) {
    if (!ptr) return false;
    ScopedAclDeviceGuard dev_guard(device_id, /*retry_ms=*/0);
    if (!dev_guard.status().ok()) return false;
    aclrtPtrAttributes attr{};
    if (aclrtPointerGetAttributes(ptr, &attr) != ACL_SUCCESS) return false;
    return attr.location.type == ACL_MEM_LOCATION_TYPE_DEVICE;
}

void* AllocSvmHostBuffer(int32_t device_id, size_t size_bytes, int numa_node) {
    if (size_bytes == 0) return nullptr;
    ScopedAclDeviceGuard dev_guard(device_id, /*retry_ms=*/0);
    if (!dev_guard.status().ok()) return nullptr;

    // Ascend SVM kernel driver allocates aclrtMallocHost pages on the calling CPU's NUMA node
    // (giving udmac contiguous SVM SMMU mappings for ~49.5 GB/s/card URMA DMA). Pin thread
    // affinity + MPOL_PREFERRED across both allocation and first-touch zeroing.
    cpu_set_t prev_set{};
    bool affinity_pinned = false;
    const bool valid_numa_mask = (numa_node >= 0 && numa_node < 63);
    if (numa_node >= 0) {
        cpu_set_t node_set{};
        if (ParseNumaCpuList(numa_node, &node_set) &&
            ::pthread_getaffinity_np(::pthread_self(), sizeof(prev_set), &prev_set) == 0 &&
            ::pthread_setaffinity_np(::pthread_self(), sizeof(node_set), &node_set) == 0) {
            affinity_pinned = true;
        }
        if (valid_numa_mask) {
            unsigned long nodemask = 1UL << numa_node;
            (void)::syscall(SYS_set_mempolicy, kMpolPreferred, &nodemask, 64UL);
        }
    }

    void* ptr = nullptr;
    const aclError rc = aclrtMallocHost(&ptr, size_bytes);
    if (rc == ACL_SUCCESS && ptr) {
        std::memset(ptr, 0, size_bytes);
    }

    if (valid_numa_mask) {
        (void)::syscall(SYS_set_mempolicy, kMpolDefault, nullptr, 0UL);
    }
    if (affinity_pinned) {
        (void)::pthread_setaffinity_np(::pthread_self(), sizeof(prev_set), &prev_set);
    }
    return (rc == ACL_SUCCESS) ? ptr : nullptr;
}

void FreeSvmHostBuffer(void* ptr) noexcept {
    if (!ptr) return;
    (void)aclrtFreeHost(ptr);
}

}  // namespace rivus::ascend_urma
