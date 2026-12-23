#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "mock_transfer_backend.h"
#include "rivus/rpc_server.h"
#include "rivus/transport_runtime.h"

namespace rivus {
namespace {

using testing::MockTransferBackend;

TEST(RpcServerTest, LoopbackControlFlow) {
    auto backend = std::make_shared<MockTransferBackend>();
    TransportRuntimeConfig cfg;
    cfg.source_epoch = Epoch{0xAAA, 0xBBB};
    cfg.gather.num_workers = 2;
    cfg.gather.chunk_bytes = 512;
    cfg.gather.pool_bytes = 8 * 512;
    cfg.gather.chunks_per_block = 2;
    auto runtime = std::make_shared<TransportRuntime>(backend, cfg);

    std::vector<uint8_t> src(4096);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    ASSERT_TRUE(
        runtime->RegisterSourceRegion(reinterpret_cast<uint64_t>(src.data()), src.size()).ok());

    RpcServer server(runtime, "127.0.0.1", /*port=*/0);
    ASSERT_TRUE(server.Start().ok());
    ASSERT_NE(server.bound_port(), 0u);

    RpcClient client(server.address(), /*timeout_ms=*/5000);

    std::vector<uint8_t> gpu_ring(4096, 0);
    std::vector<std::atomic<uint64_t>> flags(8);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);

    SourcePages source;
    source.source_rpc_addr = server.address();
    source.expected_epoch = Epoch{0xAAA, 0xBBB};
    source.layout.components = {{{reinterpret_cast<uint64_t>(src.data())}, src.size()}};
    for (uint32_t l = 0; l < 4; ++l) {
        source.layout.layer_layouts.push_back({{ComponentSlice{0, l * 1024, 1024, 1024, 1024}}});
    }

    ReceiveRing target;
    target.receiver_endpoint = "127.0.0.1:18000";
    target.ring_base_addr = reinterpret_cast<uint64_t>(gpu_ring.data());
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = 4;
    target.slot_bytes = 1024;

    auto reply =
        client.StartGatherPushSession(GatherPushRequest{source, target, "", 10'000'000'000ULL});
    ASSERT_TRUE(reply.has_value()) << reply.status().message();
    EXPECT_GT(reply->session_id, 0u);

    auto rate = client.SetSessionRate(reply->session_id, 20'000'000'000ULL);
    ASSERT_TRUE(rate.has_value()) << rate.status().message();

    for (uint32_t l = 0; l < 4; ++l) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (flags[l].load(std::memory_order_acquire) != l + 1) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        EXPECT_EQ(std::memcmp(gpu_ring.data() + l * 1024, src.data() + l * 1024, 1024), 0);
    }

    EXPECT_TRUE(client.EndSession(reply->session_id).ok());
    EXPECT_TRUE(client.ResetPeer("127.0.0.1:18000").ok());

    // Error propagation over RPC: out-of-bounds address returns kOutOfBounds.
    source.layout.components[0].addrs = {0x12345678ULL};
    auto oob = client.StartGatherPushSession(GatherPushRequest{source, target, {}, kUnlimitedRate});
    EXPECT_FALSE(oob.has_value());
    EXPECT_EQ(oob.error(), ErrorCode::kOutOfBounds);

    client.Close();
    server.Stop();
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(RpcServerTest, RejectMalformedFrame) {
    auto backend = std::make_shared<MockTransferBackend>();
    auto runtime = std::make_shared<TransportRuntime>(backend);
    RpcServer server(runtime, "127.0.0.1", /*port=*/0);
    ASSERT_TRUE(server.Start().ok());

    // 1. Send a hand-crafted StartGatherPushSession frame with num_comp = 0xFFFFFFFF.
    int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(sock, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(server.bound_port());
    ASSERT_EQ(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr), 1);
    ASSERT_EQ(::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

    // Payload: source_rpc_addr="" (u32 0), epoch.hi (u64 0), epoch.lo (u64 0), num_comp=0xFFFFFFFF.
    std::vector<uint8_t> payload(4 + 8 + 8 + 4, 0);
    const uint32_t huge = 0xFFFFFFFFU;
    std::memcpy(payload.data() + 20, &huge, sizeof(huge));

    struct RawHeader {
        uint32_t magic;
        uint16_t op;
        uint16_t reserved;
        uint32_t len;
    } hdr{0x52565331U, 1, 0, static_cast<uint32_t>(payload.size())};
    ASSERT_EQ(::send(sock, &hdr, sizeof(hdr), 0), static_cast<ssize_t>(sizeof(hdr)));
    ASSERT_EQ(
        ::send(sock, payload.data(), payload.size(), 0), static_cast<ssize_t>(payload.size()));

    RawHeader resp_hdr{};
    ASSERT_EQ(::recv(sock, &resp_hdr, sizeof(resp_hdr), MSG_WAITALL),
        static_cast<ssize_t>(sizeof(resp_hdr)));
    EXPECT_EQ(resp_hdr.magic, 0x52565331U);
    EXPECT_EQ(resp_hdr.op, 1u);
    ASSERT_GE(resp_hdr.len, sizeof(uint32_t));
    std::vector<uint8_t> resp_body(resp_hdr.len);
    ASSERT_EQ(::recv(sock, resp_body.data(), resp_body.size(), MSG_WAITALL),
        static_cast<ssize_t>(resp_body.size()));
    uint32_t err_code = 0;
    std::memcpy(&err_code, resp_body.data(), sizeof(err_code));
    EXPECT_EQ(static_cast<ErrorCode>(err_code), ErrorCode::kRpcError);
    ::close(sock);

    // 2. Connect, exercise RPC, and disconnect repeatedly: active_clients must reclaim to 0.
    for (int i = 0; i < 16; ++i) {
        RpcClient client(server.address(), /*timeout_ms=*/5000);
        EXPECT_TRUE(client.EndSession(99999).ok());
        client.Close();
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (server.active_clients() > 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(server.active_clients(), 0u);

    server.Stop();
}

}  // namespace
}  // namespace rivus
