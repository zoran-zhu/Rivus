#include "peer_metadata.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

namespace rivus::ascend_urma {
namespace {

constexpr uint32_t kMetaMagic = 0x5255524DU;  // "RURM"
constexpr uint32_t kMetaVersion = 2;
constexpr uint32_t kMaxRemoteSegments = 4096;

struct WireJfr {
    uint8_t eid[URMA_EID_SIZE];
    uint32_t uasid;
    uint32_t id;
    uint32_t trans_mode;
    uint32_t tp_type;
    uint32_t flag_value;
    uint32_t token_value;
};

struct WireSegment {
    uint8_t eid[URMA_EID_SIZE];
    uint32_t uasid;
    uint32_t reserved;
    uint64_t base_addr;
    uint64_t size_bytes;
    uint32_t attr_value;
    uint32_t token_id;
    uint32_t token_value;
    uint32_t is_hbm;
};

struct WirePeerMetaHeader {
    uint32_t magic;
    uint32_t version;
    WireJfr host_jfr;
    WireJfr npu_jfr;
    uint32_t has_npu_jfr;
    uint32_t seg_count;
};

static_assert(sizeof(WireJfr) == URMA_EID_SIZE + 24, "unexpected padding in WireJfr");
static_assert(sizeof(WireSegment) == URMA_EID_SIZE + 40, "unexpected padding in WireSegment");
static_assert(
    sizeof(WirePeerMetaHeader) == 16 + 2 * sizeof(WireJfr), "unexpected WirePeerMetaHeader size");

WireJfr PackWireJfr(const urma_rjfr_t& rjfr, uint32_t token_value) {
    WireJfr w{};
    std::memcpy(w.eid, rjfr.jfr_id.eid.raw, URMA_EID_SIZE);
    w.uasid = rjfr.jfr_id.uasid;
    w.id = rjfr.jfr_id.id;
    w.trans_mode = static_cast<uint32_t>(rjfr.trans_mode);
    w.tp_type = static_cast<uint32_t>(rjfr.tp_type);
    w.flag_value = rjfr.flag.value;
    w.token_value = token_value;
    return w;
}

void UnpackWireJfr(const WireJfr& w, urma_rjfr_t* out_rjfr, urma_token_t* out_token) {
    *out_rjfr = {};
    std::memcpy(out_rjfr->jfr_id.eid.raw, w.eid, URMA_EID_SIZE);
    out_rjfr->jfr_id.uasid = w.uasid;
    out_rjfr->jfr_id.id = w.id;
    out_rjfr->trans_mode = static_cast<urma_transport_mode_t>(w.trans_mode);
    out_rjfr->tp_type = static_cast<urma_tp_type_t>(w.tp_type);
    out_rjfr->flag.value = w.flag_value;
    *out_token = {};
    out_token->token = w.token_value;
}

bool SendAll(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool RecvAll(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        const ssize_t n = ::recv(fd, p + got, len - got, 0);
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
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000U);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000U) * 1000U);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

bool SplitHostPort(const std::string& endpoint, std::string* host, std::string* port) {
    if (endpoint.empty()) return false;
    if (endpoint.front() == '[') {
        const size_t rb = endpoint.find(']');
        if (rb == std::string::npos || rb + 2 > endpoint.size() || endpoint[rb + 1] != ':') {
            return false;
        }
        *host = endpoint.substr(1, rb - 1);
        *port = endpoint.substr(rb + 2);
        return !host->empty() && !port->empty();
    }
    const size_t colon = endpoint.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= endpoint.size()) {
        return false;
    }
    // Reject unbracketed IPv6 literals containing multiple colons.
    if (endpoint.find(':') != colon) {
        return false;
    }
    *host = endpoint.substr(0, colon);
    *port = endpoint.substr(colon + 1);
    return true;
}

std::string DetectAdvertiseHost(const std::string& bind_host, const std::string& advertise_host) {
    if (!advertise_host.empty()) return advertise_host;
    if (!bind_host.empty() && bind_host != "0.0.0.0" && bind_host != "::") {
        return bind_host;
    }
    const bool prefer_v6 = (bind_host == "::");
    ifaddrs* ifas = nullptr;
    if (::getifaddrs(&ifas) == 0 && ifas) {
        std::string found_v4;
        std::string found_v6;
        for (ifaddrs* it = ifas; it != nullptr; it = it->ifa_next) {
            if (!it->ifa_addr) continue;
            if ((it->ifa_flags & IFF_UP) == 0 || (it->ifa_flags & IFF_LOOPBACK) != 0) continue;
            if (it->ifa_addr->sa_family == AF_INET && found_v4.empty()) {
                char buf[INET_ADDRSTRLEN] = {};
                const auto* sin = reinterpret_cast<const sockaddr_in*>(it->ifa_addr);
                if (::inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) {
                    found_v4 = buf;
                }
            } else if (it->ifa_addr->sa_family == AF_INET6 && found_v6.empty()) {
                const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(it->ifa_addr);
                if (IN6_IS_ADDR_LINKLOCAL(&sin6->sin6_addr)) continue;
                char buf[INET6_ADDRSTRLEN] = {};
                if (::inet_ntop(AF_INET6, &sin6->sin6_addr, buf, sizeof(buf))) {
                    found_v6 = buf;
                }
            }
        }
        ::freeifaddrs(ifas);
        if (prefer_v6 && !found_v6.empty()) return found_v6;
        if (!found_v4.empty()) return found_v4;
        if (!found_v6.empty()) return found_v6;
    }
    return prefer_v6 ? "::1" : "127.0.0.1";
}

Expected<int> ConnectWithTimeout(const std::string& endpoint, uint32_t timeout_ms) {
    std::string host;
    std::string port;
    if (!SplitHostPort(endpoint, &host, &port)) {
        return Status::Error(ErrorCode::kInvalidArgument,
            "invalid Ascend URMA peer endpoint (expected host:port): " + endpoint);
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
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        const int fd = ::socket(p->ai_family, p->ai_socktype | SOCK_NONBLOCK, p->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            continue;
        }
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        if (rc != 0 && errno == EINPROGRESS) {
            while (true) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    last_err = ETIMEDOUT;
                    break;
                }
                const auto rem_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                const int poll_ms = static_cast<int>(std::min<int64_t>(
                    std::max<int64_t>(1, rem_ms), std::numeric_limits<int>::max()));
                pollfd pfd{fd, POLLOUT, 0};
                const int prc = ::poll(&pfd, 1, poll_ms);
                if (prc < 0 && errno == EINTR) continue;
                if (prc > 0) {
                    int so_err = 0;
                    socklen_t err_len = sizeof(so_err);
                    if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) == 0 &&
                        so_err == 0) {
                        rc = 0;
                    } else {
                        last_err = so_err ? so_err : ECONNREFUSED;
                    }
                } else {
                    last_err = (prc == 0) ? ETIMEDOUT : errno;
                }
                break;
            }
        } else if (rc != 0) {
            last_err = errno;
        }
        if (rc == 0) {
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

}  // namespace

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

    WirePeerMetaHeader hdr{};
    if (!RecvAll(fd, &hdr, sizeof(hdr))) {
        return Status::Error(ErrorCode::kRpcError, "failed reading URMA peer metadata header");
    }
    if (hdr.magic != kMetaMagic || hdr.version != kMetaVersion) {
        return Status::Error(ErrorCode::kRpcError, "invalid URMA peer metadata header");
    }
    if (hdr.seg_count > kMaxRemoteSegments) {
        return Status::Error(ErrorCode::kInvalidArgument, "peer exported too many URMA segments");
    }

    std::vector<WireSegment> wire_segs(hdr.seg_count);
    if (hdr.seg_count > 0 &&
        !RecvAll(fd, wire_segs.data(), wire_segs.size() * sizeof(WireSegment))) {
        return Status::Error(ErrorCode::kRpcError, "failed reading URMA peer segment table");
    }

    PeerMetadata meta;
    UnpackWireJfr(hdr.host_jfr, &meta.host_rjfr, &meta.host_jfr_token);
    meta.has_npu_jfr = hdr.has_npu_jfr != 0;
    if (meta.has_npu_jfr) {
        UnpackWireJfr(hdr.npu_jfr, &meta.npu_rjfr, &meta.npu_jfr_token);
    }
    meta.segments.reserve(wire_segs.size());
    for (const auto& w : wire_segs) {
        PeerMetadata::SegEntry entry;
        std::memcpy(entry.seg.ubva.eid.raw, w.eid, URMA_EID_SIZE);
        entry.seg.ubva.uasid = w.uasid;
        entry.seg.ubva.va = w.base_addr;
        entry.seg.len = w.size_bytes;
        entry.seg.attr.value = w.attr_value;
        entry.seg.token_id = w.token_id;
        entry.token.token = w.token_value;
        entry.is_hbm = w.is_hbm != 0;
        meta.segments.push_back(entry);
    }
    return meta;
}

MetadataServer::~MetadataServer() { Stop(); }

Status MetadataServer::Start(const std::string& bind_host, uint16_t listen_port,
    const std::string& advertise_host, uint32_t io_timeout_ms, SnapshotFn snapshot_fn) {
    Stop();
    snapshot_fn_ = std::move(snapshot_fn);
    io_timeout_ms_ = io_timeout_ms;

    const std::string eff_bind = bind_host.empty() ? "0.0.0.0" : bind_host;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port_str = std::to_string(listen_port);
    const int gai = ::getaddrinfo(eff_bind.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        return Status::Error(ErrorCode::kRpcError,
            "Ascend URMA metadata bind resolve failed: " + std::string(::gai_strerror(gai)));
    }

    int fd = -1;
    int last_err = 0;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype | SOCK_NONBLOCK, p->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            continue;
        }
        int one = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, p->ai_addr, p->ai_addrlen) == 0 && ::listen(fd, 64) == 0) {
            break;
        }
        last_err = errno;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        return Status::Error(ErrorCode::kRpcError,
            "Ascend URMA metadata listen failed: " + std::string(std::strerror(last_err)));
    }

    sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &slen) != 0) {
        ::close(fd);
        return Status::Error(ErrorCode::kRpcError, "getsockname failed on URMA metadata socket");
    }
    uint16_t bound_port = 0;
    if (ss.ss_family == AF_INET) {
        bound_port = ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
    } else if (ss.ss_family == AF_INET6) {
        bound_port = ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port);
    }

    const std::string adv_host = DetectAdvertiseHost(eff_bind, advertise_host);
    if (adv_host.find(':') != std::string::npos && adv_host.front() != '[') {
        endpoint_ = "[" + adv_host + "]:" + std::to_string(bound_port);
    } else {
        endpoint_ = adv_host + ":" + std::to_string(bound_port);
    }

    listen_fd_ = fd;
    running_.store(true, std::memory_order_release);
    accept_thread_ = std::thread(&MetadataServer::AcceptLoop, this);
    return Status::Ok();
}

void MetadataServer::Stop() noexcept {
    running_.store(false, std::memory_order_release);
    if (listen_fd_ >= 0) {
        (void)::shutdown(listen_fd_, SHUT_RDWR);
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void MetadataServer::AcceptLoop() {
    while (running_.load(std::memory_order_acquire)) {
        pollfd pfd{listen_fd_, POLLIN, 0};
        const int rc = ::poll(&pfd, 1, 100);
        if (rc <= 0) continue;
        const int client_fd = ::accept(listen_fd_, nullptr, nullptr);
        if (client_fd < 0) continue;
        const int flags = ::fcntl(client_fd, F_GETFL, 0);
        if (flags >= 0) (void)::fcntl(client_fd, F_SETFL, flags & ~O_NONBLOCK);
        SetSocketTimeouts(client_fd, io_timeout_ms_);
        ServeClient(client_fd);
        ::close(client_fd);
    }
}

void MetadataServer::ServeClient(int client_fd) {
    if (!snapshot_fn_) return;
    const PeerMetadata snap = snapshot_fn_();

    std::vector<WireSegment> wire_segs;
    wire_segs.reserve(snap.segments.size());
    for (const auto& entry : snap.segments) {
        WireSegment w{};
        std::memcpy(w.eid, entry.seg.ubva.eid.raw, URMA_EID_SIZE);
        w.uasid = entry.seg.ubva.uasid;
        w.reserved = 0;
        w.base_addr = entry.seg.ubva.va;
        w.size_bytes = entry.seg.len;
        w.attr_value = entry.seg.attr.value;
        w.token_id = entry.seg.token_id;
        w.token_value = entry.token.token;
        w.is_hbm = entry.is_hbm ? 1U : 0U;
        wire_segs.push_back(w);
    }

    WirePeerMetaHeader hdr{};
    hdr.magic = kMetaMagic;
    hdr.version = kMetaVersion;
    hdr.host_jfr = PackWireJfr(snap.host_rjfr, snap.host_jfr_token.token);
    hdr.has_npu_jfr = snap.has_npu_jfr ? 1U : 0U;
    if (hdr.has_npu_jfr) {
        hdr.npu_jfr = PackWireJfr(snap.npu_rjfr, snap.npu_jfr_token.token);
    }
    hdr.seg_count = static_cast<uint32_t>(wire_segs.size());

    if (!SendAll(client_fd, &hdr, sizeof(hdr))) return;
    if (!wire_segs.empty()) {
        (void)SendAll(client_fd, wire_segs.data(), wire_segs.size() * sizeof(WireSegment));
    }
}

}  // namespace rivus::ascend_urma
