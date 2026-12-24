#include <acl/acl.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "rivus/backends/ascend_urma.h"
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

class AscendUrmaBackendTest : public ::testing::Test {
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

TEST(AscendUrmaBackendConfigTest, ValidationRejectsInvalidConfigs) {
    AscendUrmaBackendConfig bad_dev;
    bad_dev.device_id = -1;
    auto r1 = CreateAscendUrmaBackend(bad_dev);
    EXPECT_FALSE(r1.has_value());
    EXPECT_EQ(r1.error(), ErrorCode::kInvalidArgument);

    AscendUrmaBackendConfig bad_jfs;
    bad_jfs.jfs_depth = 63;
    auto r2 = CreateAscendUrmaBackend(bad_jfs);
    EXPECT_FALSE(r2.has_value());
    EXPECT_EQ(r2.error(), ErrorCode::kInvalidArgument);

    AscendUrmaBackendConfig bad_jfr;
    bad_jfr.jfr_depth = 0;
    auto r3 = CreateAscendUrmaBackend(bad_jfr);
    EXPECT_FALSE(r3.has_value());
    EXPECT_EQ(r3.error(), ErrorCode::kInvalidArgument);

    AscendUrmaBackendConfig bad_jfc;
    bad_jfc.jfs_depth = 512;
    bad_jfc.jfc_depth = 128;
    auto r4 = CreateAscendUrmaBackend(bad_jfc);
    EXPECT_FALSE(r4.has_value());
    EXPECT_EQ(r4.error(), ErrorCode::kInvalidArgument);

    AscendUrmaBackendConfig bad_timeout;
    bad_timeout.connect_timeout_ms = 0;
    auto r5 = CreateAscendUrmaBackend(bad_timeout);
    EXPECT_FALSE(r5.has_value());
    EXPECT_EQ(r5.error(), ErrorCode::kInvalidArgument);
}

TEST_F(AscendUrmaBackendTest, LocalGatherPushH2DAndDirectPushD2H) {
    AscendUrmaBackendConfig backend_cfg;
    backend_cfg.device_id = 0;
    backend_cfg.numa_node = -1;
    backend_cfg.rail_name = "npu0";
    backend_cfg.bind_host = "127.0.0.1";
    backend_cfg.advertise_host = "127.0.0.1";
    auto backend_res = CreateAscendUrmaBackend(backend_cfg);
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

    void* host_readback = backend->AllocHostBuffer(kLayerBytes, -1);
    ASSERT_NE(host_readback, nullptr);
    ASSERT_TRUE(backend->RegisterMemory(host_readback, kLayerBytes, "cpu", false).ok());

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

    aclrtStream verify_stream = nullptr;
    ASSERT_EQ(aclrtCreateStream(&verify_stream), ACL_SUCCESS);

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

    // DirectPush D2H offload over pure URMA (URMA_OPC_READ from local NPU HBM into host buffer).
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
    ASSERT_TRUE(runtime.DirectPush(offload_req).ok());
    EXPECT_EQ(std::memcmp(host_readback, expected.data(), kLayerBytes), 0)
        << "DirectPush D2H offload mismatch";

    runtime.Close();
    EXPECT_TRUE(backend->UnregisterMemory(host_readback).ok());
    backend->FreeHostBuffer(host_readback, kLayerBytes);
    EXPECT_TRUE(backend->UnregisterMemory(npu_ring).ok());
    ASSERT_EQ(aclrtDestroyStream(verify_stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtFree(npu_ring), ACL_SUCCESS);
}

TEST_F(AscendUrmaBackendTest, SplitLargeWrAndValidationErrors) {
    AscendUrmaBackendConfig backend_cfg;
    backend_cfg.device_id = 0;
    backend_cfg.numa_node = -1;
    backend_cfg.rail_name = "npu0";
    backend_cfg.bind_host = "127.0.0.1";
    backend_cfg.advertise_host = "127.0.0.1";
    auto backend_res = CreateAscendUrmaBackend(backend_cfg);
    ASSERT_TRUE(backend_res.has_value()) << backend_res.status().message();
    auto backend = *backend_res;

    auto seg = backend->OpenSegment(backend->LocalEndpoint());
    ASSERT_TRUE(seg.has_value());

    // Validation error paths (empty batch, null address on local-host fast path, unknown handle).
    EXPECT_EQ(backend->SubmitTransfers({}).error(), ErrorCode::kInvalidArgument);
    TransferOp null_op{TransferOpCode::kWrite, nullptr, *seg, 0x1000, 64, -1};
    EXPECT_EQ(backend->SubmitTransfers({&null_op, 1}).error(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(backend->PollBatch(999999ULL).error(), ErrorCode::kInvalidArgument);

    // 6 MiB transfer exercises >4 MiB WR splitting (kMaxWrBytes) on both H2D and D2H.
    constexpr size_t kLargeBytes = 6ULL * 1024 * 1024;
    void* host_src = backend->AllocHostBuffer(kLargeBytes, -1);
    void* host_dst = backend->AllocHostBuffer(kLargeBytes, -1);
    ASSERT_NE(host_src, nullptr);
    ASSERT_NE(host_dst, nullptr);
    auto* src_bytes = static_cast<uint8_t*>(host_src);
    for (size_t i = 0; i < kLargeBytes; ++i) {
        src_bytes[i] = static_cast<uint8_t>((i * 73 + 5) & 0xFF);
    }
    void* npu_buf = nullptr;
    ASSERT_EQ(aclrtMalloc(&npu_buf, kLargeBytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // Unregistered local host buffer must fail fast.
    ASSERT_TRUE(backend->RegisterMemory(npu_buf, kLargeBytes, "npu:0", false).ok());
    TransferOp unreg_op{
        TransferOpCode::kWrite, host_src, *seg, reinterpret_cast<uint64_t>(npu_buf), 4096, -1};
    EXPECT_EQ(backend->SubmitTransfers({&unreg_op, 1}).error(), ErrorCode::kInvalidArgument);

    // Local HBM-to-HBM write succeeds via the backend's host-staged 2-hop path.
    TransferOp hbm2hbm{
        TransferOpCode::kWrite, npu_buf, *seg, reinterpret_cast<uint64_t>(npu_buf), 4096, -1};
    auto hbm_bh = backend->SubmitTransfers({&hbm2hbm, 1});
    ASSERT_TRUE(hbm_bh.has_value()) << hbm_bh.status().message();
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (true) {
            auto st = backend->PollBatch(*hbm_bh);
            ASSERT_TRUE(st.has_value()) << st.status().message();
            if (*st == TransferPollState::kCompleted) break;
            ASSERT_NE(*st, TransferPollState::kFailed);
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            std::this_thread::yield();
        }
        ASSERT_TRUE(backend->FreeBatch(*hbm_bh).ok());
    }

    ASSERT_TRUE(backend->RegisterMemory(host_src, kLargeBytes, "cpu", false).ok());
    ASSERT_TRUE(backend->RegisterMemory(host_dst, kLargeBytes, "cpu", false).ok());

    auto poll_done = [&](BatchHandle bh) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (true) {
            auto st = backend->PollBatch(bh);
            ASSERT_TRUE(st.has_value()) << st.status().message();
            if (*st == TransferPollState::kCompleted) break;
            ASSERT_NE(*st, TransferPollState::kFailed);
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            std::this_thread::yield();
        }
        ASSERT_TRUE(backend->FreeBatch(bh).ok());
    };

    TransferOp h2d{TransferOpCode::kWrite, host_src, *seg, reinterpret_cast<uint64_t>(npu_buf),
        kLargeBytes, -1};
    auto b1 = backend->SubmitTransfers({&h2d, 1});
    ASSERT_TRUE(b1.has_value()) << b1.status().message();
    poll_done(*b1);

    TransferOp d2h{TransferOpCode::kRead, host_dst, *seg, reinterpret_cast<uint64_t>(npu_buf),
        kLargeBytes, -1};
    auto b2 = backend->SubmitTransfers({&d2h, 1});
    ASSERT_TRUE(b2.has_value()) << b2.status().message();
    poll_done(*b2);

    EXPECT_EQ(std::memcmp(host_src, host_dst, kLargeBytes), 0);

    EXPECT_TRUE(backend->UnregisterMemory(host_src).ok());
    EXPECT_TRUE(backend->UnregisterMemory(host_dst).ok());
    EXPECT_TRUE(backend->UnregisterMemory(npu_buf).ok());
    backend->FreeHostBuffer(host_src, kLargeBytes);
    backend->FreeHostBuffer(host_dst, kLargeBytes);
    ASSERT_EQ(aclrtFree(npu_buf), ACL_SUCCESS);
}

TEST_F(AscendUrmaBackendTest, UnifiedLocalAndRemoteOverUB) {
    // Two independent pure-URMA AscendUrmaBackends (simulating peer nodes over UB):
    // verifies remote Host GatherPush, remote Host DirectPush, AND remote direct write
    // straight into peer NPU HBM over a single unified URMA pipeline (zero LD_PRELOAD).
    AscendUrmaBackendConfig sender_cfg;
    sender_cfg.device_id = 0;
    sender_cfg.numa_node = -1;
    sender_cfg.rail_name = "npu0";
    sender_cfg.bind_host = "127.0.0.1";
    sender_cfg.advertise_host = "127.0.0.1";

    uint32_t dev_count = 0;
    ASSERT_EQ(aclrtGetDeviceCount(&dev_count), ACL_SUCCESS);
    AscendUrmaBackendConfig receiver_cfg = sender_cfg;
    receiver_cfg.device_id = (dev_count > 1) ? 1 : 0;
    receiver_cfg.rail_name = "npu_peer";

    auto sender_res = CreateAscendUrmaBackend(sender_cfg);
    ASSERT_TRUE(sender_res.has_value()) << sender_res.status().message();
    auto receiver_res = CreateAscendUrmaBackend(receiver_cfg);
    ASSERT_TRUE(receiver_res.has_value()) << receiver_res.status().message();

    auto sender = *sender_res;
    auto receiver = *receiver_res;
    EXPECT_NE(sender->LocalEndpoint(), receiver->LocalEndpoint());

    auto cfg = MakeRuntimeConfig(Epoch{0xB000, 0x0950});
    TransportRuntime runtime(sender, cfg);

    // 1. Remote GatherPush into peer NPU HBM ring + remote Host doorbell/credit flags!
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

    ASSERT_EQ(aclrtSetDevice(receiver_cfg.device_id), ACL_SUCCESS);
    void* peer_npu_ring = nullptr;
    ASSERT_EQ(aclrtMalloc(&peer_npu_ring, kRingSlots * kLayerBytes, ACL_MEM_MALLOC_HUGE_FIRST),
        ACL_SUCCESS);
    ASSERT_TRUE(
        receiver->RegisterMemory(peer_npu_ring, kRingSlots * kLayerBytes, "npu", true).ok());

    std::vector<std::atomic<uint64_t>> flags(kNumLayers + kRingSlots);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);
    uint64_t warmup_slot = 0xDEADBEEF;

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
    remote_target.ring_base_addr = reinterpret_cast<uint64_t>(peer_npu_ring);
    remote_target.warmup_addr = reinterpret_cast<uint64_t>(&warmup_slot);
    remote_target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    remote_target.ring_slots = kRingSlots;
    remote_target.slot_bytes = kLayerBytes;

    auto reply = runtime.StartGatherPushSession(
        GatherPushRequest{source, remote_target, "npu0", kUnlimitedRate});
    ASSERT_TRUE(reply.has_value()) << reply.status().message();
    EXPECT_EQ(warmup_slot, 0ULL);

    void* readback = receiver->AllocHostBuffer(kLayerBytes, -1);
    ASSERT_NE(readback, nullptr);
    aclrtStream vs = nullptr;
    ASSERT_EQ(aclrtCreateStream(&vs), ACL_SUCCESS);

    std::vector<uint8_t> expected(kLayerBytes);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (flags[l].load(std::memory_order_acquire) != l + 1) {
            const uint64_t fv = flags[l].load(std::memory_order_acquire);
            ASSERT_NE(fv, kDoorbellError) << "source signaled kDoorbellError at layer " << l;
            ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                << "timed out at layer " << l << " flag=" << fv;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        const void* dev_slot =
            static_cast<const uint8_t*>(peer_npu_ring) + (l % kRingSlots) * kLayerBytes;
        ASSERT_EQ(aclrtMemcpyAsync(
                      readback, kLayerBytes, dev_slot, kLayerBytes, ACL_MEMCPY_DEVICE_TO_HOST, vs),
            ACL_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(vs), ACL_SUCCESS);

        size_t pos = 0;
        for (size_t p = 0; p < kNumPages; ++p) {
            for (size_t t = 0; t < kTokensPerPage; ++t) {
                const uint8_t* src =
                    source_slab.data() + p * kObjBytes + l * kRowBytes + t * kNumLayers * kRowBytes;
                std::memcpy(expected.data() + pos, src, kRowBytes);
                pos += kRowBytes;
            }
        }
        ASSERT_EQ(std::memcmp(readback, expected.data(), kLayerBytes), 0)
            << "Remote peer HBM mismatch at layer " << l;
        flags[kNumLayers + (l % kRingSlots)].store(l + 1, std::memory_order_release);
    }
    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());

    // 2. Remote Host DirectPush (lazy metadata refresh) through the same unified sender.
    void* local_host = sender->AllocHostBuffer(65536, -1);
    ASSERT_NE(local_host, nullptr);
    std::memset(local_host, 0x5C, 65536);
    std::vector<uint8_t> remote_host_dst(65536, 0);
    ASSERT_TRUE(sender->RegisterMemory(local_host, 65536, "cpu", false).ok());
    ASSERT_TRUE(
        receiver->RegisterMemory(remote_host_dst.data(), remote_host_dst.size(), "cpu", true).ok());

    DirectPushRequest remote_push;
    remote_push.config.peer_endpoint = receiver->LocalEndpoint();
    remote_push.config.rail_hint = "npu0";
    remote_push.config.priority = TrafficPriority::kForeground;
    remote_push.ranges = {TransferRange{reinterpret_cast<uint64_t>(local_host),
        reinterpret_cast<uint64_t>(remote_host_dst.data()), 65536}};
    ASSERT_TRUE(runtime.DirectPush(remote_push).ok());
    EXPECT_EQ(std::memcmp(remote_host_dst.data(), local_host, 65536), 0);

    runtime.Close();
    EXPECT_TRUE(sender->UnregisterMemory(local_host).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(remote_host_dst.data()).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(&warmup_slot).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(flags.data()).ok());
    EXPECT_TRUE(receiver->UnregisterMemory(peer_npu_ring).ok());
    ASSERT_EQ(aclrtDestroyStream(vs), ACL_SUCCESS);
    receiver->FreeHostBuffer(readback, kLayerBytes);
    sender->FreeHostBuffer(local_host, 65536);
    ASSERT_EQ(aclrtFree(peer_npu_ring), ACL_SUCCESS);
}

}  // namespace
}  // namespace rivus
