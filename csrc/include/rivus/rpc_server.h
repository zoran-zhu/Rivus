#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "rivus/protocol.h"
#include "rivus/status.h"

namespace rivus {

class TransportRuntime;

// Lightweight POSIX TCP binary RPC server exposing TransportRuntime control
// operations (StartGatherPushSession, SetSessionRate, EndSession, ResetPeer).
// Intended for trusted private/RDMA cluster networks (no built-in TLS/auth).
class RpcServer {
public:
    RpcServer(std::shared_ptr<TransportRuntime> runtime, std::string bind_host = "0.0.0.0",
        uint16_t port = 0);
    ~RpcServer();

    RpcServer(const RpcServer&) = delete;
    RpcServer& operator=(const RpcServer&) = delete;

    Status Start();
    void Stop();

    const std::string& bind_host() const noexcept { return bind_host_; }
    uint16_t bound_port() const noexcept { return bound_port_; }
    std::string address() const;
    size_t active_clients() const;

private:
    void AcceptLoop();
    void HandleClient(int client_fd);
    void ReleaseClient(int client_fd);
    std::vector<uint8_t> DispatchRequest(uint16_t op, const uint8_t* payload, size_t len);

    std::shared_ptr<TransportRuntime> runtime_;
    std::string bind_host_;
    uint16_t requested_port_ = 0;
    uint16_t bound_port_ = 0;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;

    // Protected by clients_mutex_. active_client_fds_ tracks open sockets for Stop() to shut down
    // before close; active_clients_ counts live detached worker threads until HandleClient exits.
    mutable std::mutex clients_mutex_;
    std::condition_variable clients_cv_;
    std::unordered_set<int> active_client_fds_;
    size_t active_clients_ = 0;
};

// Blocking TCP binary RPC client for peer TransportRuntime control calls.
class RpcClient {
public:
    explicit RpcClient(std::string peer_rpc_addr, uint32_t timeout_ms = 30'000);
    ~RpcClient();

    RpcClient(const RpcClient&) = delete;
    RpcClient& operator=(const RpcClient&) = delete;

    Expected<SessionReply> StartGatherPushSession(const GatherPushRequest& request);
    Expected<RateStatus> SetSessionRate(uint64_t session_id, uint64_t bytes_per_sec);
    Status EndSession(uint64_t session_id);
    Status ResetPeer(const std::string& peer_endpoint);

    void Close();

private:
    Status EnsureConnected();  // requires mutex_
    Expected<std::vector<uint8_t>> Call(
        uint16_t op, const std::vector<uint8_t>& request);  // requires mutex_

    std::string peer_rpc_addr_;
    uint32_t timeout_ms_ = 30'000;
    std::mutex mutex_;
    int fd_ = -1;
};

}  // namespace rivus
