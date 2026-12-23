#pragma once

#include <ub/umdk/urma/urma_api.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "rivus/status.h"

namespace rivus::ascend_urma {

struct PeerMetadata {
    struct SegEntry {
        urma_seg_t seg{};
        urma_token_t token{};
        bool is_hbm = false;
    };

    urma_rjfr_t host_rjfr{};
    urma_token_t host_jfr_token{};
    bool has_npu_jfr = false;
    urma_rjfr_t npu_rjfr{};
    urma_token_t npu_jfr_token{};
    std::vector<SegEntry> segments;
};

// Connects to a peer's embedded TCP OOB metadata server and retrieves its JFRs and segments.
Expected<PeerMetadata> FetchPeerMetadata(const std::string& endpoint, uint32_t timeout_ms);

// RAII embedded TCP server that serves local URMA JFRs and exported segments to remote peers.
class MetadataServer {
public:
    using SnapshotFn = std::function<PeerMetadata()>;

    MetadataServer() = default;
    ~MetadataServer();

    MetadataServer(const MetadataServer&) = delete;
    MetadataServer& operator=(const MetadataServer&) = delete;

    Status Start(const std::string& bind_host, uint16_t listen_port,
        const std::string& advertise_host, uint32_t io_timeout_ms, SnapshotFn snapshot_fn);
    void Stop() noexcept;

    const std::string& endpoint() const noexcept { return endpoint_; }

private:
    void AcceptLoop();
    void ServeClient(int client_fd);

    SnapshotFn snapshot_fn_;
    uint32_t io_timeout_ms_ = 5000;
    std::string endpoint_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
};

}  // namespace rivus::ascend_urma
