#include <acl/acl.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "rivus/backends/ascend.h"
#include "rivus/transport_runtime.h"

namespace rivus {
namespace {

class AscendRuntimeEnv : public ::testing::Environment {
public:
    void SetUp() override {
        const aclError rc = aclInit(nullptr);
        initialized_ = (rc == ACL_SUCCESS || rc == ACL_ERROR_REPEAT_INITIALIZE);
    }

    void TearDown() override {
        if (initialized_) {
            (void)aclFinalize();
        }
    }

    static bool initialized() noexcept { return initialized_; }

private:
    static inline bool initialized_ = false;
};

::testing::Environment* const kAscendEnv =
    ::testing::AddGlobalTestEnvironment(new AscendRuntimeEnv());

class AscendBackendTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!AscendRuntimeEnv::initialized()) {
            GTEST_SKIP() << "aclInit failed; skipping Ascend hardware test";
        }
        uint32_t count = 0;
        if (aclrtGetDeviceCount(&count) != ACL_SUCCESS || count == 0) {
            GTEST_SKIP() << "no Ascend NPU devices available";
        }
        ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
    }
};

TransportRuntimeConfig MakeRuntimeConfig(Epoch epoch) {
    TransportRuntimeConfig cfg;
    cfg.source_epoch = epoch;
    cfg.max_sessions_per_rail = 2;
    cfg.max_layers = 16;
    cfg.max_chunks_per_write = 4;
    cfg.gather.num_workers = 4;
    cfg.gather.chunk_bytes = 64 * 1024;
    cfg.gather.pool_bytes = 512 * 1024;
    cfg.gather.chunks_per_block = 2;
    cfg.gather.chunks_per_worker_task = 2;
    cfg.gather.avx512_enabled = true;  // enables ARM64 NEON vector gather
    cfg.rate.rail_bandwidth_bytes_per_sec = 50'000'000'000ULL;
    cfg.rate.burst_bytes = 256 * 1024;
    return cfg;
}

TEST_F(AscendBackendTest, ConfigValidation) {
    AscendBackendConfig bad_dev;
    bad_dev.device_id = -1;
    auto r1 = CreateAscendBackend(bad_dev);
    EXPECT_FALSE(r1.has_value());
    EXPECT_EQ(r1.error(), ErrorCode::kInvalidArgument);

    AscendBackendConfig bad_pool;
    bad_pool.device_id = 0;
    bad_pool.event_pool_size = 0;
    auto r2 = CreateAscendBackend(bad_pool);
    EXPECT_FALSE(r2.has_value());
    EXPECT_EQ(r2.error(), ErrorCode::kInvalidArgument);

#ifdef RIVUS_WITH_URMA
    AscendBackendConfig bad_urma;
    bad_urma.device_id = 0;
    bad_urma.urma_enabled = true;
    bad_urma.urma_jfs_depth = 0;
    auto r3 = CreateAscendBackend(bad_urma);
    EXPECT_FALSE(r3.has_value());
    EXPECT_EQ(r3.error(), ErrorCode::kInvalidArgument);
#endif
}

TEST_F(AscendBackendTest, LocalGatherPushH2DAndDirectPushD2H) {
    AscendBackendConfig backend_cfg;
    backend_cfg.device_id = 0;
    backend_cfg.numa_node = 0;
    backend_cfg.rail_name = "npu0";
    auto backend_res = CreateAscendBackend(backend_cfg);
    ASSERT_TRUE(backend_res.has_value()) << backend_res.status().message();
    auto backend = *backend_res;

    auto cfg = MakeRuntimeConfig(Epoch{0xA500, 0x0950});
    TransportRuntime runtime(backend, cfg);

    // 6 layers, 2 ring slots (wrap-around with credits), 4 pages, 576B strided MLA rows.
    constexpr uint32_t kNumLayers = 6;
    constexpr uint32_t kRingSlots = 2;
    constexpr size_t kNumPages = 4;
    constexpr size_t kTokensPerPage = 64;
    constexpr size_t kRowBytes = 576;
    constexpr size_t kSliceBytes = kTokensPerPage * kRowBytes;
    constexpr size_t kLayerBytes = kNumPages * kSliceBytes;
    constexpr size_t kObjBytes = kNumLayers * kSliceBytes;

    std::vector<uint8_t> source_slab(kNumPages * kObjBytes);
    for (size_t i = 0; i < source_slab.size(); ++i) {
        source_slab[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    }
    ASSERT_TRUE(runtime
            .RegisterSourceRegion(reinterpret_cast<uint64_t>(source_slab.data()),
                source_slab.size(), /*register_mr=*/false)
            .ok());

    void* npu_ring = nullptr;
    ASSERT_EQ(
        aclrtMalloc(&npu_ring, kRingSlots * kLayerBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_TRUE(backend->RegisterMemory(npu_ring, kRingSlots * kLayerBytes, "npu:0", false).ok());

    aclrtStream verify_stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&verify_stream), ACL_SUCCESS);

    void* host_readback = backend->AllocHostBuffer(kLayerBytes, 0);
    ASSERT_NE(host_readback, nullptr);

    SourcePages source;
    source.expected_epoch = cfg.source_epoch.value();
    source.layout.components.resize(1);
    source.layout.components[0].object_bytes = kObjBytes;
    for (size_t p = 0; p < kNumPages; ++p) {
        source.layout.components[0].addrs.push_back(
            reinterpret_cast<uint64_t>(source_slab.data() + p * kObjBytes));
    }
    source.layout.layer_layouts.resize(kNumLayers);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        source.layout.layer_layouts[l].slices.push_back(ComponentSlice{
            /*component=*/0,
            /*source_offset_bytes=*/l * kRowBytes,
            /*slice_bytes=*/kSliceBytes,
            /*row_bytes=*/kRowBytes,
            /*source_stride_bytes=*/kNumLayers * kRowBytes,
        });
    }

    std::vector<std::atomic<uint64_t>> flags(kNumLayers + kRingSlots);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);
    uint64_t warmup_slot = 0xDEADBEEF;

    ReceiveRing target;
    target.receiver_endpoint = backend->LocalEndpoint();
    target.ring_base_addr = reinterpret_cast<uint64_t>(npu_ring);
    target.warmup_addr = reinterpret_cast<uint64_t>(&warmup_slot);
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = kRingSlots;
    target.slot_bytes = kLayerBytes;

    auto reply =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, "npu0", kUnlimitedRate});
    ASSERT_TRUE(reply.has_value()) << reply.status().message();
    EXPECT_EQ(warmup_slot, 0ULL);

    std::vector<uint8_t> expected(kLayerBytes);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (flags[l].load(std::memory_order_acquire) != l + 1) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                << "timed out waiting for layer " << l;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }

        const void* dev_slot =
            static_cast<const uint8_t*>(npu_ring) + (l % kRingSlots) * kLayerBytes;
        ASSERT_EQ(aclrtMemcpyAsync(host_readback, kLayerBytes, dev_slot, kLayerBytes,
                      ACL_MEMCPY_DEVICE_TO_HOST, verify_stream),
            ACL_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(verify_stream), ACL_SUCCESS);

        size_t pos = 0;
        for (size_t p = 0; p < kNumPages; ++p) {
            for (size_t t = 0; t < kTokensPerPage; ++t) {
                const uint8_t* src =
                    source_slab.data() + p * kObjBytes + l * kRowBytes + t * kNumLayers * kRowBytes;
                std::memcpy(expected.data() + pos, src, kRowBytes);
                pos += kRowBytes;
            }
        }
        ASSERT_EQ(std::memcmp(host_readback, expected.data(), kLayerBytes), 0)
            << "H2D data mismatch at layer " << l;

        flags[kNumLayers + (l % kRingSlots)].store(l + 1, std::memory_order_release);
    }
    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());

    // DirectPush D2H offload (local_addr is NPU HBM, remote_addr is SVM host buffer).
    std::memset(host_readback, 0, kLayerBytes);
    const uint32_t last_slot = (kNumLayers - 1) % kRingSlots;
    const uint64_t dev_last_slot = reinterpret_cast<uint64_t>(npu_ring) + last_slot * kLayerBytes;

    DirectPushRequest offload_req;
    offload_req.config.peer_endpoint = backend->LocalEndpoint();
    offload_req.config.rail_hint = "npu0";
    offload_req.config.priority = TrafficPriority::kForeground;
    offload_req.ranges = {
        TransferRange{dev_last_slot, reinterpret_cast<uint64_t>(host_readback), kLayerBytes},
    };
    EXPECT_TRUE(runtime.DirectPush(offload_req).ok());
    EXPECT_EQ(std::memcmp(host_readback, expected.data(), kLayerBytes), 0)
        << "DirectPush D2H offload mismatch";

    runtime.Close();
    backend->FreeHostBuffer(host_readback, kLayerBytes);
    EXPECT_TRUE(backend->UnregisterMemory(npu_ring).ok());
    ASSERT_EQ(aclrtDestroyStream(verify_stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtFree(npu_ring), ACL_SUCCESS);
}

#ifdef RIVUS_WITH_URMA
TEST_F(AscendBackendTest, UnifiedLocalAndRemoteOverUB) {
    // One unified AscendBackend handles BOTH local ACL H2D (to its own NPU 0 HBM) AND
    // remote UB/URMA GatherPush + DirectPush (to a peer AscendBackend endpoint).
    AscendBackendConfig sender_cfg;
    sender_cfg.device_id = 0;
    sender_cfg.numa_node = 0;
    sender_cfg.rail_name = "npu0";
    sender_cfg.urma_enabled = true;
    sender_cfg.urma_bind_host = "127.0.0.1";
    sender_cfg.urma_advertise_host = "127.0.0.1";

    AscendBackendConfig receiver_cfg = sender_cfg;
    receiver_cfg.rail_name = "npu0_peer";

    auto sender_res = CreateAscendBackend(sender_cfg);
    if (!sender_res && sender_res.error() == ErrorCode::kNotFound) {
        GTEST_SKIP() << "no active UB URMA device available";
    }
    ASSERT_TRUE(sender_res.has_value()) << sender_res.status().message();
    auto receiver_res = CreateAscendBackend(receiver_cfg);
    ASSERT_TRUE(receiver_res.has_value()) << receiver_res.status().message();

    auto sender = *sender_res;
    auto receiver = *receiver_res;
    EXPECT_NE(sender->LocalEndpoint(), receiver->LocalEndpoint());

    auto cfg = MakeRuntimeConfig(Epoch{0xB000, 0x0950});
    TransportRuntime runtime(sender, cfg);

    // 1. Remote GatherPush over UB/URMA (576B MLA strided, 6 layers, 2 ring slots).
    constexpr uint32_t kNumLayers = 6;
    constexpr uint32_t kRingSlots = 2;
    constexpr size_t kNumPages = 4;
    constexpr size_t kTokensPerPage = 64;
    constexpr size_t kRowBytes = 576;
    constexpr size_t kSliceBytes = kTokensPerPage * kRowBytes;
    constexpr size_t kLayerBytes = kNumPages * kSliceBytes;
    constexpr size_t kObjBytes = kNumLayers * kSliceBytes;

    std::vector<uint8_t> source_slab(kNumPages * kObjBytes);
    for (size_t i = 0; i < source_slab.size(); ++i) {
        source_slab[i] = static_cast<uint8_t>((i * 97 + 13) & 0xFF);
    }
    ASSERT_TRUE(runtime
            .RegisterSourceRegion(reinterpret_cast<uint64_t>(source_slab.data()),
                source_slab.size(), /*register_mr=*/false)
            .ok());

    std::vector<uint8_t> recv_ring(kRingSlots * kLayerBytes, 0);
    std::vector<std::atomic<uint64_t>> flags(kNumLayers + kRingSlots);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);
    uint64_t warmup_slot = 0xDEADBEEF;

    ASSERT_TRUE(receiver->RegisterMemory(recv_ring.data(), recv_ring.size(), "cpu", true).ok());
    ASSERT_TRUE(
        receiver->RegisterMemory(flags.data(), flags.size() * sizeof(uint64_t), "cpu", true).ok());
    ASSERT_TRUE(receiver->RegisterMemory(&warmup_slot, sizeof(warmup_slot), "cpu", true).ok());

    SourcePages source;
    source.expected_epoch = cfg.source_epoch.value();
    source.layout.components.resize(1);
    source.layout.components[0].object_bytes = kObjBytes;
    for (size_t p = 0; p < kNumPages; ++p) {
        source.layout.components[0].addrs.push_back(
            reinterpret_cast<uint64_t>(source_slab.data() + p * kObjBytes));
    }
    source.layout.layer_layouts.resize(kNumLayers);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        source.layout.layer_layouts[l].slices.push_back(
            ComponentSlice{0, l * kRowBytes, kSliceBytes, kRowBytes, kNumLayers * kRowBytes});
    }

    ReceiveRing remote_target;
    remote_target.receiver_endpoint = receiver->LocalEndpoint();
    remote_target.ring_base_addr = reinterpret_cast<uint64_t>(recv_ring.data());
    remote_target.warmup_addr = reinterpret_cast<uint64_t>(&warmup_slot);
    remote_target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    remote_target.ring_slots = kRingSlots;
    remote_target.slot_bytes = kLayerBytes;

    auto reply = runtime.StartGatherPushSession(
        GatherPushRequest{source, remote_target, "npu0", kUnlimitedRate});
    ASSERT_TRUE(reply.has_value()) << reply.status().message();
    EXPECT_EQ(warmup_slot, 0ULL);

    std::vector<uint8_t> expected(kLayerBytes);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (flags[l].load(std::memory_order_acquire) != l + 1) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        const uint8_t* slot_ptr = recv_ring.data() + (l % kRingSlots) * kLayerBytes;
        size_t pos = 0;
        for (size_t p = 0; p < kNumPages; ++p) {
            for (size_t t = 0; t < kTokensPerPage; ++t) {
                const uint8_t* src =
                    source_slab.data() + p * kObjBytes + l * kRowBytes + t * kNumLayers * kRowBytes;
                std::memcpy(expected.data() + pos, src, kRowBytes);
                pos += kRowBytes;
            }
        }
        ASSERT_EQ(std::memcmp(slot_ptr, expected.data(), kLayerBytes), 0);
        flags[kNumLayers + (l % kRingSlots)].store(l + 1, std::memory_order_release);
    }
    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());

    // 2. Local H2D DirectPush through the EXACT SAME sender backend into local NPU 0 HBM.
    void* local_host = sender->AllocHostBuffer(65536, 0);
    ASSERT_NE(local_host, nullptr);
    std::memset(local_host, 0x5C, 65536);
    void* local_npu = nullptr;
    ASSERT_EQ(aclrtMalloc(&local_npu, 65536, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_TRUE(sender->RegisterMemory(local_npu, 65536, "npu:0", false).ok());

    DirectPushRequest local_h2d;
    local_h2d.config.peer_endpoint = sender->LocalEndpoint();
    local_h2d.config.rail_hint = "npu0";
    local_h2d.config.priority = TrafficPriority::kForeground;
    local_h2d.ranges = {TransferRange{
        reinterpret_cast<uint64_t>(local_host), reinterpret_cast<uint64_t>(local_npu), 65536}};
    EXPECT_TRUE(runtime.DirectPush(local_h2d).ok());

    // Verify local H2D wrote 0x5C into NPU 0 HBM.
    void* verify_buf = sender->AllocHostBuffer(65536, 0);
    std::memset(verify_buf, 0, 65536);
    aclrtStream vs = nullptr;
    ASSERT_EQ(aclrtCreateStream(&vs), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpyAsync(verify_buf, 65536, local_npu, 65536, ACL_MEMCPY_DEVICE_TO_HOST, vs),
        ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(vs), ACL_SUCCESS);
    EXPECT_EQ(std::memcmp(verify_buf, local_host, 65536), 0);

    // 3. Remote DirectPush (lazy metadata refresh) through the SAME sender backend over UB/URMA.
    std::vector<uint8_t> remote_dst(65536, 0);
    ASSERT_TRUE(sender->RegisterMemory(local_host, 65536, "cpu", false).ok());
    ASSERT_TRUE(receiver->RegisterMemory(remote_dst.data(), remote_dst.size(), "cpu", true).ok());

    DirectPushRequest remote_push;
    remote_push.config.peer_endpoint = receiver->LocalEndpoint();
    remote_push.config.rail_hint = "npu0";
    remote_push.config.priority = TrafficPriority::kForeground;
    remote_push.ranges = {TransferRange{reinterpret_cast<uint64_t>(local_host),
        reinterpret_cast<uint64_t>(remote_dst.data()), 65536}};
    EXPECT_TRUE(runtime.DirectPush(remote_push).ok());
    EXPECT_EQ(std::memcmp(remote_dst.data(), local_host, 65536), 0);

    runtime.Close();
    EXPECT_TRUE(sender->UnregisterMemory(local_host).ok());
    EXPECT_TRUE(sender->UnregisterMemory(local_npu).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(remote_dst.data()).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(&warmup_slot).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(flags.data()).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(recv_ring.data()).ok());
    ASSERT_EQ(aclrtDestroyStream(vs), ACL_SUCCESS);
    sender->FreeHostBuffer(verify_buf, 65536);
    sender->FreeHostBuffer(local_host, 65536);
    ASSERT_EQ(aclrtFree(local_npu), ACL_SUCCESS);
}
#endif

}  // namespace
}  // namespace rivus
