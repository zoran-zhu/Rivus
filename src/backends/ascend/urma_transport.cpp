#include "urma_transport.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <ub/umdk/urma/urma_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rivus {
namespace {

constexpr uint32_t kMetaMagic = 0x5255524DU;  // "RURM"
constexpr uint32_t kMetaVersion = 1;
constexpr uint32_t kMaxRemoteSegments = 4096;
constexpr int kPollBurst = 16;

// Process-wide ref-counted guard for urma_init()/urma_uninit().
class UrmaRuntimeGuard {
public:
    static Status Acquire() {
        std::lock_guard<std::mutex> lock(Mutex());
        if (RefCount() > 0) {
            ++RefCount();
            return Status::Ok();
        }
        urma_init_attr_t attr{};
        const urma_status_t rc = urma_init(&attr);
        if (rc == URMA_SUCCESS) {
            OwnedInit() = true;
            RefCount() = 1;
            return Status::Ok();
        }
        if (rc == URMA_EEXIST) {
            OwnedInit() = false;
            RefCount() = 1;
            return Status::Ok();
        }
        return Status::Error(ErrorCode::kInternal, "urma_init failed: " + std::to_string(rc));
    }

    static void Release() noexcept {
        std::lock_guard<std::mutex> lock(Mutex());
        if (RefCount() == 0) return;
        if (--RefCount() == 0 && OwnedInit()) {
            (void)urma_uninit();
            OwnedInit() = false;
        }
    }

private:
    static std::mutex& Mutex() {
        static std::mutex m;
        return m;
    }
    static size_t& RefCount() {
        static size_t count = 0;
        return count;
    }
    static bool& OwnedInit() {
        static bool owned = false;
        return owned;
    }
};

struct ExportedSegWire {
    uint8_t eid[URMA_EID_SIZE];
    uint32_t uasid;
    uint64_t va;
    uint64_t len;
    uint32_t attr_value;
    uint32_t token_id;
    uint32_t token_value;
};

struct PeerMetaHeader {
    uint32_t magic;
    uint32_t version;
    uint8_t jfr_eid[URMA_EID_SIZE];
    uint32_t jfr_uasid;
    uint32_t jfr_id;
    uint32_t trans_mode;
    uint32_t tp_type;
    uint32_t jfr_token;
    uint32_t seg_count;
};

struct PeerMetadata {
    urma_rjfr_t rjfr{};
    urma_token_t jfr_token{};
    std::vector<std::pair<urma_seg_t, urma_token_t>> segments;
};

bool SendAll(int fd, const void* data, size_t len) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool RecvAll(int fd, void* data, size_t len) {
    auto* ptr = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < len) {
        const ssize_t n = ::recv(fd, ptr + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

void SetSocketTimeouts(int fd, uint32_t timeout_ms) {
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000) * 1000);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

bool SplitHostPort(const std::string& endpoint, std::string* host, std::string* port) {
    if (endpoint.empty()) return false;
    if (endpoint.front() == '[') {
        const auto close = endpoint.find("]:");
        if (close == std::string::npos || close + 2 >= endpoint.size()) return false;
        *host = endpoint.substr(1, close - 1);
        *port = endpoint.substr(close + 2);
        return !host->empty() && !port->empty();
    }
    const auto colon = endpoint.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= endpoint.size()) return false;
    *host = endpoint.substr(0, colon);
    *port = endpoint.substr(colon + 1);
    return true;
}

std::string DetectAdvertiseHost(const std::string& bind_host, const std::string& advertise_host) {
    if (!advertise_host.empty()) return advertise_host;
    if (!bind_host.empty() && bind_host != "0.0.0.0" && bind_host != "::") return bind_host;
    ifaddrs* ifas = nullptr;
    if (::getifaddrs(&ifas) == 0 && ifas) {
        std::string found;
        for (ifaddrs* it = ifas; it != nullptr; it = it->ifa_next) {
            if (!it->ifa_addr || it->ifa_addr->sa_family != AF_INET) continue;
            auto* sin = reinterpret_cast<sockaddr_in*>(it->ifa_addr);
            char buf[INET_ADDRSTRLEN]{};
            if (!::inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) continue;
            if (std::strncmp(buf, "127.", 4) != 0) {
                found = buf;
                break;
            }
        }
        ::freeifaddrs(ifas);
        if (!found.empty()) return found;
    }
    return "127.0.0.1";
}

Expected<int> ConnectWithTimeout(const std::string& endpoint, uint32_t timeout_ms) {
    std::string host;
    std::string port;
    if (!SplitHostPort(endpoint, &host, &port)) {
        return Status::Error(ErrorCode::kInvalidArgument,
            "invalid URMA peer endpoint (expected host:port): " + endpoint);
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        return Status::Error(ErrorCode::kRpcError,
            "failed to resolve URMA peer " + endpoint + ": " + ::gai_strerror(gai));
    }

    int connected_fd = -1;
    int last_err = 0;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        const int fd = ::socket(p->ai_family, p->ai_socktype | SOCK_NONBLOCK, p->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            continue;
        }
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        if (rc != 0 && errno == EINPROGRESS) {
            pollfd pfd{fd, POLLOUT, 0};
            const int prc = ::poll(&pfd, 1, static_cast<int>(timeout_ms));
            if (prc > 0) {
                int so_err = 0;
                socklen_t err_len = sizeof(so_err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) == 0 && so_err == 0) {
                    rc = 0;
                } else {
                    last_err = so_err ? so_err : ECONNREFUSED;
                }
            } else {
                last_err = prc == 0 ? ETIMEDOUT : errno;
            }
        } else if (rc != 0) {
            last_err = errno;
        }
        if (rc == 0) {
            // Switch back to blocking mode with bounded send/recv timeouts.
            const int flags = ::fcntl(fd, F_GETFL, 0);
            if (flags >= 0) (void)::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
            SetSocketTimeouts(fd, timeout_ms);
            connected_fd = fd;
            break;
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);

    if (connected_fd < 0) {
        return Status::Error(ErrorCode::kRpcError,
            "failed to connect to URMA peer " + endpoint + ": " + std::strerror(last_err));
    }
    return connected_fd;
}

Expected<PeerMetadata> FetchPeerMetadata(const std::string& endpoint, uint32_t timeout_ms) {
    auto fd_res = ConnectWithTimeout(endpoint, timeout_ms);
    if (!fd_res) return fd_res.status();
    const int fd = *fd_res;
    struct FdGuard {
        int fd;
        ~FdGuard() {
            if (fd >= 0) ::close(fd);
        }
    } guard{fd};

    const uint8_t req = 'M';
    if (!SendAll(fd, &req, 1)) {
        return Status::Error(
            ErrorCode::kRpcError, "failed to send URMA metadata request to " + endpoint);
    }

    PeerMetaHeader hdr{};
    if (!RecvAll(fd, &hdr, sizeof(hdr))) {
        return Status::Error(
            ErrorCode::kRpcError, "failed to receive URMA metadata header from " + endpoint);
    }
    if (hdr.magic != kMetaMagic || hdr.version != kMetaVersion) {
        return Status::Error(
            ErrorCode::kRpcError, "unexpected URMA metadata protocol header from " + endpoint);
    }
    if (hdr.seg_count > kMaxRemoteSegments) {
        return Status::Error(ErrorCode::kRpcError, "URMA peer reported too many segments");
    }

    PeerMetadata out;
    std::memcpy(out.rjfr.jfr_id.eid.raw, hdr.jfr_eid, URMA_EID_SIZE);
    out.rjfr.jfr_id.uasid = hdr.jfr_uasid;
    out.rjfr.jfr_id.id = hdr.jfr_id;
    out.rjfr.trans_mode = static_cast<urma_transport_mode_t>(hdr.trans_mode);
    out.rjfr.tp_type = static_cast<urma_tp_type_t>(hdr.tp_type);
    out.rjfr.flag.bs.token_policy = hdr.jfr_token != 0 ? URMA_TOKEN_PLAIN_TEXT : URMA_TOKEN_NONE;
    out.jfr_token.token = hdr.jfr_token;

    out.segments.reserve(hdr.seg_count);
    for (uint32_t i = 0; i < hdr.seg_count; ++i) {
        ExportedSegWire wire{};
        if (!RecvAll(fd, &wire, sizeof(wire))) {
            return Status::Error(
                ErrorCode::kRpcError, "truncated URMA segment metadata from " + endpoint);
        }
        urma_seg_t seg{};
        std::memcpy(seg.ubva.eid.raw, wire.eid, URMA_EID_SIZE);
        seg.ubva.uasid = wire.uasid;
        seg.ubva.va = wire.va;
        seg.len = wire.len;
        seg.attr.value = wire.attr_value;
        seg.token_id = wire.token_id;
        urma_token_t tok{wire.token_value};
        out.segments.emplace_back(seg, tok);
    }
    return out;
}

// Auto-select transport path type (CTP vs RTP) and JFS priority from device capabilities.
void SelectTransportParams(
    const urma_device_attr_t& attr, urma_tp_type_t* tp_type, uint8_t* priority) {
    // Prefer priority 0 when it supports CTP (Ascend 950DT udmac devices use CTP across all
    // priorities and require priority == 0 for CTP).
    for (uint8_t p = 0; p < URMA_MAX_PRIORITY_CNT; ++p) {
        if (attr.dev_cap.priority_info[p].tp_type.bs.ctp) {
            *tp_type = URMA_CTP;
            *priority = p;
            return;
        }
    }
    for (uint8_t p = 0; p < URMA_MAX_PRIORITY_CNT; ++p) {
        if (attr.dev_cap.priority_info[p].tp_type.bs.rtp) {
            *tp_type = URMA_RTP;
            *priority = p;
            return;
        }
    }
    if (attr.dev_cap.rm_tp_cap.bs.ctp) {
        *tp_type = URMA_CTP;
        *priority = 0;
    } else {
        *tp_type = URMA_RTP;
        *priority = 0;
    }
}

class UrmaTransport final : public RdmaBackend {
public:
    static Expected<std::shared_ptr<RdmaBackend>> Create(const AscendBackendConfig& config) {
        if (config.urma_jfs_depth == 0 || config.urma_jfc_depth == 0 ||
            config.urma_jfr_depth == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "URMA queue depths must be positive");
        }
        if (Status init = UrmaRuntimeGuard::Acquire(); !init.ok()) {
            return init;
        }

        auto release_guard = [] { UrmaRuntimeGuard::Release(); };

        // 1. Discover target UB device.
        int num_devs = 0;
        urma_device_t** devs = urma_get_device_list(&num_devs);
        if (!devs || num_devs <= 0) {
            release_guard();
            return Status::Error(ErrorCode::kNotFound, "no URMA devices found");
        }

        urma_device_t* chosen_dev = nullptr;
        std::string chosen_name;
        for (int i = 0; i < num_devs; ++i) {
            if (!devs[i]) continue;
            if (!config.urma_device_name.empty()) {
                if (config.urma_device_name == devs[i]->name) {
                    chosen_dev = devs[i];
                    chosen_name = devs[i]->name;
                    break;
                }
            } else if (devs[i]->type == URMA_TRANSPORT_UB) {
                uint32_t eid_cnt = 0;
                urma_eid_info_t* eids = urma_get_eid_list(devs[i], &eid_cnt);
                if (eids) {
                    urma_free_eid_list(eids);
                }
                if (eid_cnt > config.urma_eid_index) {
                    chosen_dev = devs[i];
                    chosen_name = devs[i]->name;
                    break;
                }
            }
        }
        if (!chosen_dev) {
            urma_free_device_list(devs);
            release_guard();
            return Status::Error(ErrorCode::kNotFound,
                config.urma_device_name.empty()
                    ? "no active UB URMA device with valid EID"
                    : ("URMA device not found: " + config.urma_device_name));
        }

        urma_device_attr_t dev_attr{};
        const urma_status_t qrc = urma_query_device(chosen_dev, &dev_attr);
        if (qrc != URMA_SUCCESS) {
            urma_free_device_list(devs);
            release_guard();
            return Status::Error(
                ErrorCode::kInternal, "urma_query_device failed: " + std::to_string(qrc));
        }

        urma_context_t* ctx = urma_create_context(chosen_dev, config.urma_eid_index);
        urma_free_device_list(devs);
        if (!ctx) {
            release_guard();
            return Status::Error(ErrorCode::kInternal,
                "urma_create_context failed on " + chosen_name +
                    " eid_index=" + std::to_string(config.urma_eid_index));
        }

        // 2. Create JFC, JFS, and JFR in simplex URMA_TM_RM mode.
        urma_tp_type_t tp_type = URMA_CTP;
        uint8_t priority = 0;
        SelectTransportParams(dev_attr, &tp_type, &priority);

        const uint32_t jfc_depth =
            std::min(config.urma_jfc_depth, std::max<uint32_t>(1, dev_attr.dev_cap.max_jfc_depth));
        const uint32_t jfs_depth =
            std::min(config.urma_jfs_depth, std::max<uint32_t>(1, dev_attr.dev_cap.max_jfs_depth));
        const uint32_t jfr_depth =
            std::min(config.urma_jfr_depth, std::max<uint32_t>(1, dev_attr.dev_cap.max_jfr_depth));

        urma_jfc_cfg_t jfc_cfg{};
        jfc_cfg.depth = jfc_depth;
        urma_jfc_t* jfc = urma_create_jfc(ctx, &jfc_cfg);
        if (!jfc) {
            (void)urma_delete_context(ctx);
            release_guard();
            return Status::Error(ErrorCode::kInternal, "urma_create_jfc failed");
        }

        urma_jfs_cfg_t jfs_cfg{};
        jfs_cfg.depth = jfs_depth;
        jfs_cfg.trans_mode = URMA_TM_RM;
        jfs_cfg.priority = priority;
        jfs_cfg.max_sge = 1;
        jfs_cfg.max_rsge = 1;
        jfs_cfg.max_inline_data = 0;
        jfs_cfg.rnr_retry = URMA_TYPICAL_RNR_RETRY;
        jfs_cfg.err_timeout = URMA_TYPICAL_ERR_TIMEOUT;
        jfs_cfg.jfc = jfc;
        urma_jfs_t* jfs = urma_create_jfs(ctx, &jfs_cfg);
        if (!jfs) {
            (void)urma_delete_jfc(jfc);
            (void)urma_delete_context(ctx);
            release_guard();
            return Status::Error(ErrorCode::kInternal, "urma_create_jfs failed");
        }

        urma_jfr_cfg_t jfr_cfg{};
        jfr_cfg.depth = jfr_depth;
        jfr_cfg.flag.bs.token_policy = URMA_TOKEN_NONE;
        jfr_cfg.trans_mode = URMA_TM_RM;
        jfr_cfg.max_sge = 1;
        jfr_cfg.min_rnr_timer = URMA_TYPICAL_MIN_RNR_TIMER;
        jfr_cfg.jfc = jfc;
        jfr_cfg.token_value.token = 0;
        urma_jfr_t* jfr = urma_create_jfr(ctx, &jfr_cfg);
        if (!jfr) {
            (void)urma_delete_jfs(jfs);
            (void)urma_delete_jfc(jfc);
            (void)urma_delete_context(ctx);
            release_guard();
            return Status::Error(ErrorCode::kInternal, "urma_create_jfr failed");
        }

        // 3. Bind embedded TCP metadata exchange listener.
        const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            (void)urma_delete_jfr(jfr);
            (void)urma_delete_jfs(jfs);
            (void)urma_delete_jfc(jfc);
            (void)urma_delete_context(ctx);
            release_guard();
            return Status::Error(ErrorCode::kInternal, "failed to create URMA metadata socket");
        }
        int reuse = 1;
        (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config.urma_listen_port);
        if (config.urma_bind_host.empty() || config.urma_bind_host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, config.urma_bind_host.c_str(), &addr.sin_addr) != 1) {
            ::close(listen_fd);
            (void)urma_delete_jfr(jfr);
            (void)urma_delete_jfs(jfs);
            (void)urma_delete_jfc(jfc);
            (void)urma_delete_context(ctx);
            release_guard();
            return Status::Error(ErrorCode::kInvalidArgument,
                "invalid urma_bind_host IPv4 address: " + config.urma_bind_host);
        }

        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(listen_fd, 64) != 0) {
            const int err = errno;
            ::close(listen_fd);
            (void)urma_delete_jfr(jfr);
            (void)urma_delete_jfs(jfs);
            (void)urma_delete_jfc(jfc);
            (void)urma_delete_context(ctx);
            release_guard();
            return Status::Error(ErrorCode::kInternal,
                "failed to bind/listen URMA metadata socket: " + std::string(std::strerror(err)));
        }

        sockaddr_in bound{};
        socklen_t bound_len = sizeof(bound);
        if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&bound), &bound_len) != 0) {
            ::close(listen_fd);
            (void)urma_delete_jfr(jfr);
            (void)urma_delete_jfs(jfs);
            (void)urma_delete_jfc(jfc);
            (void)urma_delete_context(ctx);
            release_guard();
            return Status::Error(
                ErrorCode::kInternal, "getsockname failed on URMA metadata socket");
        }
        const uint16_t bound_port = ntohs(bound.sin_port);
        const std::string adv_host =
            DetectAdvertiseHost(config.urma_bind_host, config.urma_advertise_host);
        const std::string endpoint = adv_host + ":" + std::to_string(bound_port);

        const uint32_t max_write = dev_attr.dev_cap.max_write_size > 0
            ? dev_attr.dev_cap.max_write_size
            : (256U * 1024U * 1024U);
        const uint32_t max_read = dev_attr.dev_cap.max_read_size > 0
            ? dev_attr.dev_cap.max_read_size
            : (256U * 1024U * 1024U);

        auto backend = std::shared_ptr<UrmaTransport>(
            new UrmaTransport(chosen_name, config.numa_node, endpoint, ctx, jfc, jfs, jfr, tp_type,
                jfs_depth, max_write, max_read, config.urma_connect_timeout_ms, listen_fd));
        backend->StartMetadataServer();
        return std::static_pointer_cast<RdmaBackend>(std::move(backend));
    }

    ~UrmaTransport() override {
        stop_server_.store(true, std::memory_order_release);
        if (listen_fd_ >= 0) {
            (void)::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (server_thread_.joinable()) {
            server_thread_.join();
        }

        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            for (auto& [_, peer] : peers_) {
                UnimportPeerResources(*peer);
            }
            peers_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(local_seg_mutex_);
            for (const auto& [_, seg] : local_segments_) {
                if (seg.tseg) (void)urma_unregister_seg(seg.tseg);
            }
            local_segments_.clear();
        }
        if (jfr_) {
            (void)urma_delete_jfr(jfr_);
            jfr_ = nullptr;
        }
        if (jfs_) {
            (void)urma_delete_jfs(jfs_);
            jfs_ = nullptr;
        }
        if (jfc_) {
            (void)urma_delete_jfc(jfc_);
            jfc_ = nullptr;
        }
        if (ctx_) {
            (void)urma_delete_context(ctx_);
            ctx_ = nullptr;
        }
        UrmaRuntimeGuard::Release();
    }

    std::string LocalEndpoint() const override { return local_endpoint_; }

    Status RegisterMemory(
        void* ptr, size_t bytes, const std::string& location, bool remote_accessible) override {
        (void)location;
        if (!ptr || bytes == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "invalid memory region");
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        // UMDK URMA requires page-aligned segment VA and length. Expand [addr, addr + bytes)
        // to OS page boundaries for hardware registration while tracking the caller's exact range.
        static const uint64_t kPageSize = [] {
            const long ps = ::sysconf(_SC_PAGESIZE);
            return ps > 0 ? static_cast<uint64_t>(ps) : 4096ULL;
        }();
        const uint64_t aligned_va = addr & ~(kPageSize - 1);
        const uint64_t end = addr + bytes;
        if (end < addr) {
            return Status::Error(ErrorCode::kInvalidArgument, "memory region address overflows");
        }
        const uint64_t aligned_end = (end + kPageSize - 1) & ~(kPageSize - 1);
        if (aligned_end < end) {
            return Status::Error(ErrorCode::kInvalidArgument, "memory region alignment overflows");
        }

        urma_seg_cfg_t seg_cfg{};
        seg_cfg.va = aligned_va;
        seg_cfg.len = aligned_end - aligned_va;
        seg_cfg.flag.bs.token_policy = URMA_TOKEN_NONE;
        seg_cfg.flag.bs.cacheable = URMA_NON_CACHEABLE;
        seg_cfg.flag.bs.access =
            remote_accessible ? (URMA_ACCESS_READ | URMA_ACCESS_WRITE) : URMA_ACCESS_LOCAL_ONLY;
        seg_cfg.token_value.token = 0;

        urma_target_seg_t* tseg = urma_register_seg(ctx_, &seg_cfg);
        if (!tseg) {
            return Status::Error(ErrorCode::kInternal,
                "urma_register_seg failed (errno=" + std::to_string(errno) + ")");
        }

        std::lock_guard<std::mutex> lock(local_seg_mutex_);
        auto [it, inserted] =
            local_segments_.emplace(addr, LocalSegment{addr, bytes, tseg, remote_accessible, 0});
        if (!inserted) {
            (void)urma_unregister_seg(tseg);
            return Status::Error(
                ErrorCode::kInvalidArgument, "memory region already registered at address");
        }
        return Status::Ok();
    }

    Status UnregisterMemory(void* ptr) override {
        if (!ptr) {
            return Status::Error(ErrorCode::kInvalidArgument, "null memory pointer");
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        urma_target_seg_t* tseg = nullptr;
        {
            std::lock_guard<std::mutex> lock(local_seg_mutex_);
            auto it = local_segments_.find(addr);
            if (it == local_segments_.end()) {
                return Status::Error(ErrorCode::kNotFound, "memory region not registered");
            }
            tseg = it->second.tseg;
            local_segments_.erase(it);
        }
        const urma_status_t rc = urma_unregister_seg(tseg);
        if (rc != URMA_SUCCESS) {
            return Status::Error(
                ErrorCode::kInternal, "urma_unregister_seg failed: " + std::to_string(rc));
        }
        return Status::Ok();
    }

    Expected<SegmentHandle> OpenSegment(const std::string& endpoint) override {
        auto meta = FetchPeerMetadata(endpoint, connect_timeout_ms_);
        if (!meta) return meta.status();

        auto peer = std::make_unique<PeerState>();
        peer->endpoint = endpoint;
        if (Status s = ImportPeerMetadata(*meta, *peer); !s.ok()) {
            UnimportPeerResources(*peer);
            return s;
        }

        std::lock_guard<std::mutex> lock(peer_mutex_);
        const SegmentHandle handle = next_segment_++;
        peers_.emplace(handle, std::move(peer));
        return handle;
    }

    Status CloseSegment(SegmentHandle handle) override {
        std::unique_ptr<PeerState> peer;
        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            auto it = peers_.find(handle);
            if (it == peers_.end()) {
                return Status::Error(ErrorCode::kNotFound, "unknown URMA segment handle");
            }
            peer = std::move(it->second);
            peers_.erase(it);
        }
        UnimportPeerResources(*peer);
        return Status::Ok();
    }

    void InvalidatePeer(const std::string& endpoint) override { (void)endpoint; }

    Expected<BatchHandle> SubmitTransfers(std::span<const TransferOp> ops) override {
        if (ops.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument, "empty transfer batch");
        }

        // Resolve local and remote target segments before posting any WRs.
        struct ResolvedOp {
            TransferOpCode opcode;
            urma_target_jetty_t* target_jfr = nullptr;
            urma_target_seg_t* local_tseg = nullptr;
            urma_target_seg_t* remote_tseg = nullptr;
            uint64_t local_addr = 0;
            uint64_t remote_addr = 0;
            size_t length_bytes = 0;
        };

        constexpr size_t kInlineOps = 64;
        std::array<ResolvedOp, kInlineOps> inline_resolved{};
        std::vector<ResolvedOp> overflow_resolved;
        ResolvedOp* resolved = inline_resolved.data();
        if (ops.size() > kInlineOps) {
            overflow_resolved.resize(ops.size());
            resolved = overflow_resolved.data();
        }
        size_t total_wrs = 0;

        for (size_t i = 0; i < ops.size(); ++i) {
            const auto& op = ops[i];
            if (!op.local_addr || op.remote_addr == 0 || op.length_bytes == 0) {
                return Status::Error(ErrorCode::kInvalidArgument, "invalid transfer op");
            }
            const uint64_t local_addr = reinterpret_cast<uint64_t>(op.local_addr);
            urma_target_seg_t* local_tseg = FindLocalSeg(local_addr, op.length_bytes);
            if (!local_tseg) {
                return Status::Error(
                    ErrorCode::kOutOfBounds, "local address not in any registered URMA segment");
            }

            urma_target_jetty_t* target_jfr = nullptr;
            urma_target_seg_t* remote_tseg = nullptr;
            Status rstatus = ResolveRemoteSeg(
                op.target_segment, op.remote_addr, op.length_bytes, &target_jfr, &remote_tseg);
            if (!rstatus.ok()) return rstatus;

            const uint32_t max_chunk =
                op.opcode == TransferOpCode::kWrite ? max_write_bytes_ : max_read_bytes_;
            total_wrs += (op.length_bytes + max_chunk - 1) / max_chunk;
            resolved[i] = ResolvedOp{op.opcode, target_jfr, local_tseg, remote_tseg, local_addr,
                op.remote_addr, op.length_bytes};
        }

        const BatchHandle batch = next_batch_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(jfc_mutex_);
            PollJfc();
            if (in_flight_wrs_ + total_wrs > jfs_depth_) {
                return Status::Error(
                    ErrorCode::kResourceExhausted, "URMA JFS queue depth exhausted");
            }
            active_batches_.emplace(batch, BatchState{total_wrs, false});
            in_flight_wrs_ += total_wrs;
        }

        urma_jfs_wr_flag_t wr_flag{};
        wr_flag.bs.complete_enable = URMA_COMPLETE_ENABLE;

        size_t posted_wrs = 0;
        urma_status_t post_err = URMA_SUCCESS;
        {
            std::lock_guard<std::mutex> lock(jfs_mutex_);
            for (size_t i = 0; i < ops.size(); ++i) {
                const auto& rop = resolved[i];
                const uint32_t max_chunk =
                    rop.opcode == TransferOpCode::kWrite ? max_write_bytes_ : max_read_bytes_;
                size_t offset = 0;
                while (offset < rop.length_bytes) {
                    const uint32_t chunk = static_cast<uint32_t>(
                        std::min<size_t>(max_chunk, rop.length_bytes - offset));
                    if (rop.opcode == TransferOpCode::kWrite) {
                        post_err = urma_write(jfs_, rop.target_jfr, rop.remote_tseg, rop.local_tseg,
                            rop.remote_addr + offset, rop.local_addr + offset, chunk, wr_flag,
                            batch);
                    } else {
                        post_err = urma_read(jfs_, rop.target_jfr, rop.local_tseg, rop.remote_tseg,
                            rop.local_addr + offset, rop.remote_addr + offset, chunk, wr_flag,
                            batch);
                    }
                    if (post_err != URMA_SUCCESS) break;
                    ++posted_wrs;
                    offset += chunk;
                }
                if (post_err != URMA_SUCCESS) break;
            }
        }

        if (post_err != URMA_SUCCESS) {
            std::lock_guard<std::mutex> lock(jfc_mutex_);
            const size_t unposted = total_wrs - posted_wrs;
            in_flight_wrs_ -= unposted;
            active_batches_.erase(batch);
            // Any already-posted WRs for this batch will drain harmlessly in PollJfc()
            // and release their in_flight_wrs_ slots when completed.
            return Status::Error(
                ErrorCode::kTransferFailed, "urma_write/read failed: " + std::to_string(post_err));
        }

        return batch;
    }

    Expected<TransferPollState> PollBatch(BatchHandle batch) override {
        std::lock_guard<std::mutex> lock(jfc_mutex_);
        PollJfc();
        auto it = active_batches_.find(batch);
        if (it == active_batches_.end()) {
            return Status::Error(ErrorCode::kNotFound, "unknown URMA batch handle");
        }
        if (it->second.remaining_wrs > 0) {
            return TransferPollState::kPending;
        }
        return it->second.failed ? TransferPollState::kFailed : TransferPollState::kCompleted;
    }

    Status FreeBatch(BatchHandle batch) override {
        std::lock_guard<std::mutex> lock(jfc_mutex_);
        PollJfc();
        auto it = active_batches_.find(batch);
        if (it == active_batches_.end()) {
            return Status::Error(ErrorCode::kNotFound, "unknown URMA batch handle");
        }
        if (it->second.remaining_wrs > 0) {
            return Status::Error(ErrorCode::kTransferFailed, "URMA batch still in flight");
        }
        active_batches_.erase(it);
        return Status::Ok();
    }

    std::vector<NicDeviceInfo> ListLocalNics() const override { return {rail_}; }

    std::vector<RegisteredRegion> ListLocalMemoryRegions() const override {
        std::lock_guard<std::mutex> lock(local_seg_mutex_);
        std::vector<RegisteredRegion> out;
        out.reserve(local_segments_.size());
        for (const auto& [_, seg] : local_segments_) {
            out.push_back(RegisteredRegion{seg.base_addr, seg.size_bytes});
        }
        return out;
    }

private:
    struct LocalSegment {
        uint64_t base_addr = 0;
        size_t size_bytes = 0;
        urma_target_seg_t* tseg = nullptr;
        bool remote_accessible = false;
        uint32_t token_value = 0;
    };

    struct RemoteSegment {
        uint64_t base_addr = 0;
        size_t size_bytes = 0;
        urma_target_seg_t* tseg = nullptr;
    };

    struct PeerState {
        std::string endpoint;
        urma_target_jetty_t* target_jfr = nullptr;
        std::vector<RemoteSegment> segments;
    };

    struct BatchState {
        size_t remaining_wrs = 0;
        bool failed = false;
    };

    UrmaTransport(std::string dev_name, int numa_node, std::string endpoint, urma_context_t* ctx,
        urma_jfc_t* jfc, urma_jfs_t* jfs, urma_jfr_t* jfr, urma_tp_type_t tp_type,
        uint32_t jfs_depth, uint32_t max_write_bytes, uint32_t max_read_bytes,
        uint32_t connect_timeout_ms, int listen_fd)
        : rail_{std::move(dev_name), 0, numa_node},
          local_endpoint_(std::move(endpoint)),
          ctx_(ctx),
          jfc_(jfc),
          jfs_(jfs),
          jfr_(jfr),
          tp_type_(tp_type),
          jfs_depth_(jfs_depth),
          max_write_bytes_(max_write_bytes),
          max_read_bytes_(max_read_bytes),
          connect_timeout_ms_(connect_timeout_ms),
          listen_fd_(listen_fd) {}

    void StartMetadataServer() {
        server_thread_ = std::thread([this] { RunMetadataServer(); });
    }

    void RunMetadataServer() {
        while (!stop_server_.load(std::memory_order_acquire)) {
            sockaddr_storage peer_addr{};
            socklen_t peer_len = sizeof(peer_addr);
            const int client_fd =
                ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer_addr), &peer_len);
            if (client_fd < 0) {
                if (errno == EINTR) continue;
                if (stop_server_.load(std::memory_order_acquire)) break;
                continue;
            }
            SetSocketTimeouts(client_fd, connect_timeout_ms_);
            uint8_t req = 0;
            if (RecvAll(client_fd, &req, 1) && req == 'M') {
                ServeMetadata(client_fd);
            }
            ::close(client_fd);
        }
    }

    void ServeMetadata(int client_fd) {
        std::vector<ExportedSegWire> exported;
        {
            std::lock_guard<std::mutex> lock(local_seg_mutex_);
            exported.reserve(local_segments_.size());
            for (const auto& [_, seg] : local_segments_) {
                if (!seg.remote_accessible || !seg.tseg) continue;
                ExportedSegWire wire{};
                std::memcpy(wire.eid, seg.tseg->seg.ubva.eid.raw, URMA_EID_SIZE);
                wire.uasid = seg.tseg->seg.ubva.uasid;
                wire.va = seg.tseg->seg.ubva.va;
                wire.len = seg.tseg->seg.len;
                wire.attr_value = seg.tseg->seg.attr.value;
                wire.token_id = seg.tseg->seg.token_id;
                wire.token_value = seg.token_value;
                exported.push_back(wire);
            }
        }

        PeerMetaHeader hdr{};
        hdr.magic = kMetaMagic;
        hdr.version = kMetaVersion;
        std::memcpy(hdr.jfr_eid, jfr_->jfr_id.eid.raw, URMA_EID_SIZE);
        hdr.jfr_uasid = jfr_->jfr_id.uasid;
        hdr.jfr_id = jfr_->jfr_id.id;
        hdr.trans_mode = static_cast<uint32_t>(URMA_TM_RM);
        hdr.tp_type = static_cast<uint32_t>(tp_type_);
        hdr.jfr_token = 0;
        hdr.seg_count = static_cast<uint32_t>(exported.size());

        if (!SendAll(client_fd, &hdr, sizeof(hdr))) return;
        if (!exported.empty()) {
            (void)SendAll(client_fd, exported.data(), exported.size() * sizeof(ExportedSegWire));
        }
    }

    Status ImportPeerMetadata(const PeerMetadata& meta, PeerState& peer) {
        urma_rjfr_t rjfr = meta.rjfr;
        urma_token_t jfr_tok = meta.jfr_token;
        peer.target_jfr = urma_import_jfr(ctx_, &rjfr, &jfr_tok);
        if (!peer.target_jfr) {
            return Status::Error(
                ErrorCode::kInternal, "urma_import_jfr failed for " + peer.endpoint);
        }

        urma_import_seg_flag_t flag{};
        flag.bs.cacheable = URMA_NON_CACHEABLE;
        flag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE;
        flag.bs.mapping = URMA_SEG_NOMAP;

        peer.segments.reserve(meta.segments.size());
        for (const auto& [seg, tok] : meta.segments) {
            urma_seg_t seg_copy = seg;
            urma_token_t tok_copy = tok;
            urma_target_seg_t* tseg = urma_import_seg(ctx_, &seg_copy, &tok_copy, 0, flag);
            if (!tseg) {
                return Status::Error(
                    ErrorCode::kInternal, "urma_import_seg failed for " + peer.endpoint);
            }
            peer.segments.push_back(RemoteSegment{seg.ubva.va, static_cast<size_t>(seg.len), tseg});
        }
        return Status::Ok();
    }

    void UnimportPeerResources(PeerState& peer) noexcept {
        for (auto& seg : peer.segments) {
            if (seg.tseg) {
                (void)urma_unimport_seg(seg.tseg);
                seg.tseg = nullptr;
            }
        }
        peer.segments.clear();
        if (peer.target_jfr) {
            (void)urma_unimport_jfr(peer.target_jfr);
            peer.target_jfr = nullptr;
        }
    }

    urma_target_seg_t* FindLocalSeg(uint64_t addr, size_t len) const {
        std::lock_guard<std::mutex> lock(local_seg_mutex_);
        for (const auto& [_, seg] : local_segments_) {
            if (RegisteredRegion{seg.base_addr, seg.size_bytes}.Contains(addr, len)) {
                return seg.tseg;
            }
        }
        return nullptr;
    }

    Status ResolveRemoteSeg(SegmentHandle handle, uint64_t addr, size_t len,
        urma_target_jetty_t** target_jfr, urma_target_seg_t** remote_tseg) {
        std::string peer_endpoint;
        {
            std::lock_guard<std::mutex> lock(peer_mutex_);
            auto it = peers_.find(handle);
            if (it == peers_.end()) {
                return Status::Error(ErrorCode::kInvalidArgument, "unknown URMA segment handle");
            }
            auto& peer = *it->second;
            for (const auto& seg : peer.segments) {
                if (RegisteredRegion{seg.base_addr, seg.size_bytes}.Contains(addr, len)) {
                    *target_jfr = peer.target_jfr;
                    *remote_tseg = seg.tseg;
                    return Status::Ok();
                }
            }
            peer_endpoint = peer.endpoint;
        }

        // Lazy one-shot refresh in case the remote peer registered a new segment after OpenSegment.
        auto refreshed = FetchPeerMetadata(peer_endpoint, connect_timeout_ms_);
        if (!refreshed) {
            return Status::Error(
                ErrorCode::kOutOfBounds, "remote address not in any imported URMA segment");
        }

        urma_import_seg_flag_t flag{};
        flag.bs.cacheable = URMA_NON_CACHEABLE;
        flag.bs.access = URMA_ACCESS_READ | URMA_ACCESS_WRITE;
        flag.bs.mapping = URMA_SEG_NOMAP;

        std::lock_guard<std::mutex> lock(peer_mutex_);
        auto it = peers_.find(handle);
        if (it == peers_.end()) {
            return Status::Error(ErrorCode::kInvalidArgument, "unknown URMA segment handle");
        }
        auto& peer = *it->second;
        for (const auto& [seg, tok] : refreshed->segments) {
            const bool already_imported = std::any_of(
                peer.segments.begin(), peer.segments.end(), [&](const RemoteSegment& existing) {
                    return existing.base_addr == seg.ubva.va && existing.size_bytes == seg.len;
                });
            if (already_imported) continue;
            urma_seg_t seg_copy = seg;
            urma_token_t tok_copy = tok;
            urma_target_seg_t* tseg = urma_import_seg(ctx_, &seg_copy, &tok_copy, 0, flag);
            if (tseg) {
                peer.segments.push_back(
                    RemoteSegment{seg.ubva.va, static_cast<size_t>(seg.len), tseg});
            }
        }
        for (const auto& seg : peer.segments) {
            if (RegisteredRegion{seg.base_addr, seg.size_bytes}.Contains(addr, len)) {
                *target_jfr = peer.target_jfr;
                *remote_tseg = seg.tseg;
                return Status::Ok();
            }
        }
        return Status::Error(
            ErrorCode::kOutOfBounds, "remote address not in any imported URMA segment");
    }

    // requires jfc_mutex_
    void PollJfc() {
        std::array<urma_cr_t, kPollBurst> crs{};
        while (true) {
            const int n = urma_poll_jfc(jfc_, kPollBurst, crs.data());
            if (n <= 0) break;
            for (int i = 0; i < n; ++i) {
                if (in_flight_wrs_ > 0) --in_flight_wrs_;
                auto it = active_batches_.find(crs[i].user_ctx);
                if (it == active_batches_.end()) continue;
                if (crs[i].status != URMA_CR_SUCCESS) {
                    it->second.failed = true;
                }
                if (it->second.remaining_wrs > 0) {
                    --it->second.remaining_wrs;
                }
            }
            if (n < kPollBurst) break;
        }
    }

    NicDeviceInfo rail_;
    std::string local_endpoint_;
    urma_context_t* ctx_ = nullptr;
    urma_jfc_t* jfc_ = nullptr;
    urma_jfs_t* jfs_ = nullptr;
    urma_jfr_t* jfr_ = nullptr;
    urma_tp_type_t tp_type_ = URMA_CTP;
    uint32_t jfs_depth_ = 0;
    uint32_t max_write_bytes_ = 0;
    uint32_t max_read_bytes_ = 0;
    uint32_t connect_timeout_ms_ = 5000;

    int listen_fd_ = -1;
    std::atomic<bool> stop_server_{false};
    std::thread server_thread_;

    mutable std::mutex local_seg_mutex_;
    std::unordered_map<uint64_t, LocalSegment> local_segments_;

    std::mutex peer_mutex_;
    SegmentHandle next_segment_ = 1;
    std::unordered_map<SegmentHandle, std::unique_ptr<PeerState>> peers_;

    std::mutex jfs_mutex_;
    std::mutex jfc_mutex_;
    std::atomic<BatchHandle> next_batch_{1};
    size_t in_flight_wrs_ = 0;
    std::unordered_map<BatchHandle, BatchState> active_batches_;
};

}  // namespace

namespace internal {

Expected<std::shared_ptr<RdmaBackend>> CreateAscendUrmaTransport(
    const AscendBackendConfig& config) {
    return UrmaTransport::Create(config);
}

}  // namespace internal
}  // namespace rivus
