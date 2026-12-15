#include "rivus/rpc_server.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <exception>
#include <utility>

#include "rivus/transport_runtime.h"

namespace rivus {
namespace {

constexpr uint32_t kRpcMagic = 0x52565331U;  // "RVS1"
constexpr uint32_t kMaxPayloadBytes = 64U * 1024U * 1024U;
constexpr size_t kMaxConcurrentClients = 128;

// Minimum encoded wire sizes for repeated SourcePages fields (bounds check before resize).
constexpr size_t kMinComponentWireBytes = sizeof(uint64_t) + sizeof(uint32_t);
constexpr size_t kMinLayerWireBytes = sizeof(uint32_t);
constexpr size_t kSliceWireBytes = sizeof(uint32_t) + 4 * sizeof(uint64_t);

enum RpcOp : uint16_t {
    kOpStartGatherPushSession = 1,
    kOpSetSessionRate = 2,
    kOpEndSession = 3,
    kOpResetPeer = 4,
};

// Wire frame header in host byte order (homogeneous little-endian cluster protocol).
struct FrameHeader {
    uint32_t magic;
    uint16_t op;
    uint16_t reserved;
    uint32_t payload_len;
};
static_assert(sizeof(FrameHeader) == 12);

class ByteWriter {
public:
    void WriteU32(uint32_t v) { WriteRaw(&v, sizeof(v)); }
    void WriteU64(uint64_t v) { WriteRaw(&v, sizeof(v)); }

    void WriteString(const std::string& s) {
        WriteU32(static_cast<uint32_t>(s.size()));
        if (!s.empty()) WriteRaw(s.data(), s.size());
    }

    void WriteStatus(const Status& s) {
        WriteU32(static_cast<uint32_t>(s.code()));
        WriteString(s.message());
    }

    void WriteRateStatus(const RateStatus& r) {
        WriteU64(r.requested_bytes_per_sec);
        WriteU64(r.effective_bytes_per_sec);
    }

    void WriteSourcePages(const SourcePages& b) {
        WriteString(b.source_rpc_addr);
        WriteU64(b.expected_epoch.hi);
        WriteU64(b.expected_epoch.lo);

        WriteU32(static_cast<uint32_t>(b.layout.components.size()));
        for (const auto& comp : b.layout.components) {
            WriteU64(comp.object_bytes);
            WriteU32(static_cast<uint32_t>(comp.addrs.size()));
            if (!comp.addrs.empty()) {
                WriteRaw(comp.addrs.data(), comp.addrs.size() * sizeof(uint64_t));
            }
        }

        WriteU32(static_cast<uint32_t>(b.layout.layer_layouts.size()));
        for (const auto& layer : b.layout.layer_layouts) {
            WriteU32(static_cast<uint32_t>(layer.slices.size()));
            for (const auto& slice : layer.slices) {
                WriteU32(slice.component);
                WriteU64(slice.source_offset_bytes);
                WriteU64(slice.slice_bytes);
                WriteU64(slice.row_bytes);
                WriteU64(slice.source_stride_bytes);
            }
        }
    }

    void WriteReceiveRing(const ReceiveRing& r) {
        WriteString(r.receiver_endpoint);
        WriteU64(r.ring_base_addr);
        WriteU64(r.warmup_addr);
        WriteU64(r.doorbell_base_addr);
        WriteU32(r.ring_slots);
        WriteU64(r.slot_bytes);
        WriteU32(static_cast<uint32_t>(r.layer_offsets.size()));
        if (!r.layer_offsets.empty()) {
            WriteRaw(r.layer_offsets.data(), r.layer_offsets.size() * sizeof(uint64_t));
        }
    }

    std::vector<uint8_t> Take() { return std::move(buf_); }

private:
    void WriteRaw(const void* data, size_t len) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), bytes, bytes + len);
    }

    std::vector<uint8_t> buf_;
};

class ByteReader {
public:
    ByteReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}

    bool ReadU32(uint32_t* out) { return ReadRaw(out, sizeof(*out)); }
    bool ReadU64(uint64_t* out) { return ReadRaw(out, sizeof(*out)); }

    bool ReadString(std::string* out) {
        uint32_t n = 0;
        if (!ReadU32(&n) || n > remaining()) return false;
        out->assign(reinterpret_cast<const char*>(data_ + pos_), n);
        pos_ += n;
        return true;
    }

    bool ReadStatus(Status* out) {
        uint32_t code = 0;
        std::string msg;
        if (!ReadU32(&code) || !ReadString(&msg)) return false;
        *out = Status(static_cast<ErrorCode>(code), std::move(msg));
        return true;
    }

    bool ReadRateStatus(RateStatus* out) {
        return ReadU64(&out->requested_bytes_per_sec) && ReadU64(&out->effective_bytes_per_sec);
    }

    bool ReadSourcePages(SourcePages* b) {
        if (!ReadString(&b->source_rpc_addr) || !ReadU64(&b->expected_epoch.hi) ||
            !ReadU64(&b->expected_epoch.lo)) {
            return false;
        }
        uint32_t num_comp = 0;
        if (!ReadU32(&num_comp) || num_comp > remaining() / kMinComponentWireBytes) return false;
        b->layout.components.resize(num_comp);
        for (uint32_t c = 0; c < num_comp; ++c) {
            uint32_t n = 0;
            if (!ReadU64(&b->layout.components[c].object_bytes) || !ReadU32(&n) ||
                n > remaining() / sizeof(uint64_t)) {
                return false;
            }
            b->layout.components[c].addrs.resize(n);
            if (n > 0 && !ReadRaw(b->layout.components[c].addrs.data(), n * sizeof(uint64_t))) {
                return false;
            }
        }

        uint32_t num_layers = 0;
        if (!ReadU32(&num_layers) || num_layers > remaining() / kMinLayerWireBytes) return false;
        b->layout.layer_layouts.resize(num_layers);
        for (uint32_t l = 0; l < num_layers; ++l) {
            uint32_t num_slices = 0;
            if (!ReadU32(&num_slices) || num_slices > remaining() / kSliceWireBytes) return false;
            b->layout.layer_layouts[l].slices.resize(num_slices);
            for (uint32_t s = 0; s < num_slices; ++s) {
                auto& slice = b->layout.layer_layouts[l].slices[s];
                if (!ReadU32(&slice.component) || !ReadU64(&slice.source_offset_bytes) ||
                    !ReadU64(&slice.slice_bytes) || !ReadU64(&slice.row_bytes) ||
                    !ReadU64(&slice.source_stride_bytes)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool ReadReceiveRing(ReceiveRing* r) {
        if (!ReadString(&r->receiver_endpoint) || !ReadU64(&r->ring_base_addr) ||
            !ReadU64(&r->warmup_addr) || !ReadU64(&r->doorbell_base_addr) ||
            !ReadU32(&r->ring_slots) || !ReadU64(&r->slot_bytes)) {
            return false;
        }
        uint32_t num_offsets = 0;
        if (!ReadU32(&num_offsets) || num_offsets > remaining() / sizeof(uint64_t)) {
            return false;
        }
        r->layer_offsets.resize(num_offsets);
        if (num_offsets > 0 && !ReadRaw(r->layer_offsets.data(), num_offsets * sizeof(uint64_t))) {
            return false;
        }
        return true;
    }

private:
    size_t remaining() const noexcept { return len_ - pos_; }

    bool ReadRaw(void* dst, size_t n) {
        if (n > remaining()) return false;
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }

    const uint8_t* data_ = nullptr;
    size_t len_ = 0;
    size_t pos_ = 0;
};

bool WriteAll(int fd, const void* data, size_t len) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    while (len > 0) {
#ifdef MSG_NOSIGNAL
        const ssize_t n = ::send(fd, ptr, len, MSG_NOSIGNAL);
#else
        const ssize_t n = ::send(fd, ptr, len, 0);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        ptr += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool ReadAll(int fd, void* data, size_t len) {
    auto* ptr = static_cast<uint8_t*>(data);
    while (len > 0) {
        const ssize_t n = ::recv(fd, ptr, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        ptr += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool SendFrame(int fd, uint16_t op, const std::vector<uint8_t>& payload) {
    if (payload.size() > kMaxPayloadBytes) return false;
    FrameHeader hdr{kRpcMagic, op, 0, static_cast<uint32_t>(payload.size())};
    if (!WriteAll(fd, &hdr, sizeof(hdr))) return false;
    if (!payload.empty() && !WriteAll(fd, payload.data(), payload.size())) return false;
    return true;
}

bool RecvFrame(int fd, uint16_t* op, std::vector<uint8_t>* payload) {
    FrameHeader hdr{};
    if (!ReadAll(fd, &hdr, sizeof(hdr))) return false;
    if (hdr.magic != kRpcMagic || hdr.payload_len > kMaxPayloadBytes) return false;
    *op = hdr.op;
    payload->resize(hdr.payload_len);
    if (hdr.payload_len > 0 && !ReadAll(fd, payload->data(), hdr.payload_len)) return false;
    return true;
}

void ConfigureSocket(int fd, uint32_t timeout_ms) {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    if (timeout_ms > 0) {
        struct timeval tv;
        tv.tv_sec = static_cast<time_t>(timeout_ms / 1000);
        tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000) * 1000);
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
}

bool SplitHostPort(const std::string& addr, std::string* host, std::string* port) {
    const auto pos = addr.rfind(':');
    if (pos == std::string::npos || pos == 0 || pos + 1 >= addr.size()) return false;
    *host = addr.substr(0, pos);
    *port = addr.substr(pos + 1);
    return true;
}

std::vector<uint8_t> EncodeStatus(const Status& status) {
    ByteWriter writer;
    writer.WriteStatus(status);
    return writer.Take();
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    int Release() noexcept { return std::exchange(fd, -1); }
};

}  // namespace

RpcServer::RpcServer(
    std::shared_ptr<TransportRuntime> runtime, std::string bind_host, uint16_t port)
    : runtime_(std::move(runtime)), bind_host_(std::move(bind_host)), requested_port_(port) {}

RpcServer::~RpcServer() { Stop(); }

Status RpcServer::Start() {
    if (running_.load(std::memory_order_acquire)) return Status::Ok();
    ScopedFd fd(::socket(AF_INET, SOCK_STREAM, 0));
    if (fd.fd < 0) {
        return Status::Error(ErrorCode::kRpcError, "failed to create RPC listen socket");
    }
    int one = 1;
    (void)::setsockopt(fd.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(requested_port_);
    if (bind_host_.empty() || bind_host_ == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_host_.c_str(), &addr.sin_addr) != 1) {
        return Status::Error(ErrorCode::kInvalidArgument, "invalid bind_host: " + bind_host_);
    }

    if (::bind(fd.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        return Status::Error(ErrorCode::kRpcError, "failed to bind RPC socket");
    }
    if (::listen(fd.fd, 64) != 0) {
        return Status::Error(ErrorCode::kRpcError, "failed to listen on RPC socket");
    }

    sockaddr_in actual{};
    socklen_t actual_len = sizeof(actual);
    if (::getsockname(fd.fd, reinterpret_cast<sockaddr*>(&actual), &actual_len) == 0) {
        bound_port_ = ntohs(actual.sin_port);
    }

    listen_fd_ = fd.Release();
    running_.store(true, std::memory_order_release);
    accept_thread_ = std::thread([this] { AcceptLoop(); });
    return Status::Ok();
}

void RpcServer::Stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
    }
    if (accept_thread_.joinable()) accept_thread_.join();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }

    std::unique_lock<std::mutex> lock(clients_mutex_);
    for (int fd : active_client_fds_) {
        ::shutdown(fd, SHUT_RDWR);
    }
    clients_cv_.wait(lock, [this] { return active_clients_ == 0; });
}

std::string RpcServer::address() const {
    const std::string host =
        bind_host_.empty() || bind_host_ == "0.0.0.0" ? "127.0.0.1" : bind_host_;
    return host + ":" + std::to_string(bound_port_);
}

size_t RpcServer::active_clients() const {
    std::lock_guard<std::mutex> lock(clients_mutex_);
    return active_clients_;
}

void RpcServer::AcceptLoop() {
    while (running_.load(std::memory_order_acquire)) {
        pollfd pfd{listen_fd_, POLLIN, 0};
        const int rc = ::poll(&pfd, 1, 100);
        if (rc <= 0) continue;
        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        const int client_fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (client_fd < 0) continue;
        ConfigureSocket(client_fd, /*timeout_ms=*/0);

        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            if (!running_.load(std::memory_order_acquire) ||
                active_clients_ >= kMaxConcurrentClients) {
                ::close(client_fd);
                continue;
            }
            active_client_fds_.insert(client_fd);
            ++active_clients_;
        }
        try {
            std::thread([this, client_fd] { HandleClient(client_fd); }).detach();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(clients_mutex_);
                active_client_fds_.erase(client_fd);
            }
            ::close(client_fd);
            std::lock_guard<std::mutex> lock(clients_mutex_);
            --active_clients_;
            clients_cv_.notify_all();
        }
    }
}

void RpcServer::HandleClient(int client_fd) {
    uint16_t op = 0;
    std::vector<uint8_t> payload;
    while (running_.load(std::memory_order_acquire)) {
        if (!RecvFrame(client_fd, &op, &payload)) break;
        std::vector<uint8_t> response;
        try {
            response = DispatchRequest(op, payload.data(), payload.size());
        } catch (const std::exception& e) {
            response = EncodeStatus(
                Status::Error(ErrorCode::kInternal, std::string("RPC handler error: ") + e.what()));
        } catch (...) {
            response =
                EncodeStatus(Status::Error(ErrorCode::kInternal, "unknown RPC handler error"));
        }
        if (!SendFrame(client_fd, op, response)) break;
    }
    // Remove fd under lock BEFORE closing so Stop() can never shut down a reused fd.
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        active_client_fds_.erase(client_fd);
    }
    ::close(client_fd);
    // Notify while holding clients_mutex_ so Stop()/~RpcServer() cannot destroy clients_cv_
    // before notify_all() returns on this detached thread.
    std::lock_guard<std::mutex> lock(clients_mutex_);
    --active_clients_;
    clients_cv_.notify_all();
}

std::vector<uint8_t> RpcServer::DispatchRequest(uint16_t op, const uint8_t* payload, size_t len) {
    ByteReader reader(payload, len);

    switch (op) {
        case kOpStartGatherPushSession: {
            GatherPushRequest req;
            if (!reader.ReadSourcePages(&req.source) || !reader.ReadReceiveRing(&req.target_ring) ||
                !reader.ReadString(&req.rail_hint) ||
                !reader.ReadU64(&req.requested_bytes_per_sec)) {
                return EncodeStatus(Status::Error(
                    ErrorCode::kRpcError, "malformed StartGatherPushSession payload"));
            }
            auto reply = runtime_->StartGatherPushSession(req);
            if (!reply) return EncodeStatus(reply.status());
            ByteWriter writer;
            writer.WriteStatus(Status::Ok());
            writer.WriteU64(reply->session_id);
            writer.WriteRateStatus(reply->rate);
            return writer.Take();
        }
        case kOpSetSessionRate: {
            uint64_t session_id = 0;
            uint64_t bytes_per_sec = 0;
            if (!reader.ReadU64(&session_id) || !reader.ReadU64(&bytes_per_sec)) {
                return EncodeStatus(
                    Status::Error(ErrorCode::kRpcError, "malformed SetSessionRate payload"));
            }
            auto reply = runtime_->SetSessionRate(session_id, bytes_per_sec);
            if (!reply) return EncodeStatus(reply.status());
            ByteWriter writer;
            writer.WriteStatus(Status::Ok());
            writer.WriteRateStatus(*reply);
            return writer.Take();
        }
        case kOpEndSession: {
            uint64_t session_id = 0;
            if (!reader.ReadU64(&session_id)) {
                return EncodeStatus(
                    Status::Error(ErrorCode::kRpcError, "malformed EndSession payload"));
            }
            return EncodeStatus(runtime_->EndSession(session_id));
        }
        case kOpResetPeer: {
            std::string endpoint;
            if (!reader.ReadString(&endpoint)) {
                return EncodeStatus(
                    Status::Error(ErrorCode::kRpcError, "malformed ResetPeer payload"));
            }
            return EncodeStatus(runtime_->ResetPeer(endpoint));
        }
        default:
            return EncodeStatus(Status::Error(ErrorCode::kRpcError, "unknown RPC opcode"));
    }
}

RpcClient::RpcClient(std::string peer_rpc_addr, uint32_t timeout_ms)
    : peer_rpc_addr_(std::move(peer_rpc_addr)), timeout_ms_(timeout_ms) {}

RpcClient::~RpcClient() { Close(); }

void RpcClient::Close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

Status RpcClient::EnsureConnected() {
    if (fd_ >= 0) return Status::Ok();
    std::string host;
    std::string port;
    if (!SplitHostPort(peer_rpc_addr_, &host, &port)) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "invalid peer_rpc_addr: " + peer_rpc_addr_);
    }

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        return Status::Error(ErrorCode::kRpcError, "failed to resolve " + peer_rpc_addr_);
    }

    int sock = -1;
    for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
        sock = ::socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
        if (sock < 0) continue;
        ConfigureSocket(sock, timeout_ms_);
        if (::connect(sock, cur->ai_addr, cur->ai_addrlen) == 0) break;
        ::close(sock);
        sock = -1;
    }
    ::freeaddrinfo(res);
    if (sock < 0) {
        return Status::Error(ErrorCode::kRpcError, "failed to connect to " + peer_rpc_addr_);
    }
    fd_ = sock;
    return Status::Ok();
}

Expected<std::vector<uint8_t>> RpcClient::Call(uint16_t op, const std::vector<uint8_t>& request) {
    if (Status s = EnsureConnected(); !s.ok()) return s;
    auto fail = [&](const char* msg) -> Status {
        ::close(fd_);
        fd_ = -1;
        return Status::Error(ErrorCode::kRpcError, msg);
    };
    if (!SendFrame(fd_, op, request)) return fail("RPC send failed");
    uint16_t resp_op = 0;
    std::vector<uint8_t> resp;
    if (!RecvFrame(fd_, &resp_op, &resp) || resp_op != op) return fail("RPC recv failed");
    return resp;
}

namespace {

Expected<ByteReader> DecodeStatusReply(const std::vector<uint8_t>& resp, const char* op_name) {
    ByteReader reader(resp.data(), resp.size());
    Status st;
    if (!reader.ReadStatus(&st)) {
        return Status::Error(ErrorCode::kRpcError, std::string("malformed ") + op_name + " reply");
    }
    if (!st.ok()) return st;
    return reader;
}

}  // namespace

Expected<SessionReply> RpcClient::StartGatherPushSession(const GatherPushRequest& request) {
    ByteWriter writer;
    writer.WriteSourcePages(request.source);
    writer.WriteReceiveRing(request.target_ring);
    writer.WriteString(request.rail_hint);
    writer.WriteU64(request.requested_bytes_per_sec);

    std::lock_guard<std::mutex> lock(mutex_);
    auto resp = Call(kOpStartGatherPushSession, writer.Take());
    if (!resp) return resp.status();

    auto reader = DecodeStatusReply(*resp, "StartGatherPushSession");
    if (!reader) return reader.status();
    SessionReply reply;
    if (!reader->ReadU64(&reply.session_id) || !reader->ReadRateStatus(&reply.rate)) {
        return Status::Error(ErrorCode::kRpcError, "truncated StartGatherPushSession reply");
    }
    return reply;
}

Expected<RateStatus> RpcClient::SetSessionRate(uint64_t session_id, uint64_t bytes_per_sec) {
    ByteWriter writer;
    writer.WriteU64(session_id);
    writer.WriteU64(bytes_per_sec);

    std::lock_guard<std::mutex> lock(mutex_);
    auto resp = Call(kOpSetSessionRate, writer.Take());
    if (!resp) return resp.status();

    auto reader = DecodeStatusReply(*resp, "SetSessionRate");
    if (!reader) return reader.status();
    RateStatus rate;
    if (!reader->ReadRateStatus(&rate)) {
        return Status::Error(ErrorCode::kRpcError, "truncated SetSessionRate reply");
    }
    return rate;
}

Status RpcClient::EndSession(uint64_t session_id) {
    ByteWriter writer;
    writer.WriteU64(session_id);

    std::lock_guard<std::mutex> lock(mutex_);
    auto resp = Call(kOpEndSession, writer.Take());
    if (!resp) return resp.status();

    auto reader = DecodeStatusReply(*resp, "EndSession");
    return reader ? Status::Ok() : reader.status();
}

Status RpcClient::ResetPeer(const std::string& peer_endpoint) {
    ByteWriter writer;
    writer.WriteString(peer_endpoint);

    std::lock_guard<std::mutex> lock(mutex_);
    auto resp = Call(kOpResetPeer, writer.Take());
    if (!resp) return resp.status();

    auto reader = DecodeStatusReply(*resp, "ResetPeer");
    return reader ? Status::Ok() : reader.status();
}

}  // namespace rivus
