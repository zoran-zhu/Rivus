#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "mock_transfer_backend.h"
#include "rivus/transport_runtime.h"

namespace rivus {
namespace {

using testing::MockTransferBackend;

TransportRuntimeConfig MakeTestConfig() {
    TransportRuntimeConfig cfg;
    cfg.source_epoch = Epoch{0x1111, 0x2222};
    cfg.max_sessions_per_rail = 4;
    cfg.max_layers = 32;
    cfg.max_chunks_per_write = 2;
    cfg.gather.num_workers = 2;
    cfg.gather.chunk_bytes = 1024;
    cfg.gather.pool_bytes = 16 * 1024;
    cfg.gather.chunks_per_block = 2;
    cfg.gather.chunks_per_worker_task = 2;
    cfg.gather.idle_spin_us = 100;
    cfg.rate.rail_bandwidth_bytes_per_sec = 10'000'000'000ULL;
    cfg.rate.burst_bytes = 2 * 1024;
    return cfg;
}

TEST(TransportRuntimeTest, GatherPushCredits) {
    auto backend = std::make_shared<MockTransferBackend>("127.0.0.1:15000");
    backend->AddNic(NicDeviceInfo{"mlx5_0", 0, 0});

    constexpr uint32_t kNumLayers = 10;
    constexpr uint32_t kRingSlots = 3;  // Forces multiple ring wrap-arounds with credits.
    constexpr size_t kNumPages = 4;
    constexpr size_t kPageBytes =
        640;  // 4 pages * 2 components * 640 = 5120 bytes/layer (> 1 chunk)
    constexpr size_t kObjBytes = kNumLayers * kPageBytes;

    // Source slab holding all K and V pages contiguously (simulates Mooncake local segment).
    std::vector<uint8_t> source_slab(2 * kNumPages * kObjBytes);
    for (size_t i = 0; i < source_slab.size(); ++i) {
        source_slab[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    }

    // Do NOT pre-add to backend before constructing runtime: verifies lazy refresh on miss!
    TransportRuntime runtime(backend, MakeTestConfig());
    backend->AddLocalRegion(reinterpret_cast<uint64_t>(source_slab.data()), source_slab.size());

    SourcePages source;
    source.expected_epoch = Epoch{0x1111, 0x2222};
    source.layout.components.resize(2);
    source.layout.components[0].object_bytes = kObjBytes;
    source.layout.components[1].object_bytes = kObjBytes;
    for (size_t p = 0; p < kNumPages; ++p) {
        source.layout.components[0].addrs.push_back(
            reinterpret_cast<uint64_t>(source_slab.data() + p * kObjBytes));
        source.layout.components[1].addrs.push_back(
            reinterpret_cast<uint64_t>(source_slab.data() + (kNumPages + p) * kObjBytes));
    }
    source.layout.layer_layouts.resize(kNumLayers);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        source.layout.layer_layouts[l].slices.push_back(
            ComponentSlice{0, l * kPageBytes, kPageBytes, kPageBytes, kPageBytes});
        source.layout.layer_layouts[l].slices.push_back(
            ComponentSlice{1, l * kPageBytes, kPageBytes, kPageBytes, kPageBytes});
    }

    const size_t layer_bytes = 2 * kNumPages * kPageBytes;
    std::vector<uint8_t> gpu_ring(kRingSlots * layer_bytes, 0);
    std::vector<std::atomic<uint64_t>> flags(kNumLayers + kRingSlots);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);
    uint64_t warmup_slot = 0xDEADBEEF;

    ReceiveRing target;
    target.receiver_endpoint = "127.0.0.1:16000";
    target.ring_base_addr = reinterpret_cast<uint64_t>(gpu_ring.data());
    target.warmup_addr = reinterpret_cast<uint64_t>(&warmup_slot);
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = kRingSlots;
    target.slot_bytes = layer_bytes;

    GatherPushRequest req;
    req.source = source;
    req.target_ring = target;
    req.rail_hint = "mlx5_0";
    auto reply = runtime.StartGatherPushSession(req);
    ASSERT_TRUE(reply.has_value()) << reply.status().message();
    EXPECT_EQ(warmup_slot, 0ULL);

    // Receiver loop: wait on each layer's doorbell, verify bytes, publish credit.
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (flags[l].load(std::memory_order_acquire) != l + 1) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                << "timed out waiting layer " << l;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }

        const uint8_t* slot_ptr = gpu_ring.data() + (l % kRingSlots) * layer_bytes;
        std::vector<uint8_t> expected;
        for (size_t c = 0; c < 2; ++c) {
            for (size_t p = 0; p < kNumPages; ++p) {
                const auto* src =
                    reinterpret_cast<const uint8_t*>(source.layout.components[c].addrs[p]) +
                    l * kPageBytes;
                expected.insert(expected.end(), src, src + kPageBytes);
            }
        }
        EXPECT_EQ(std::memcmp(slot_ptr, expected.data(), layer_bytes), 0)
            << "data mismatch at layer " << l;

        // Publish credit so sender can reuse (l % kRingSlots) for layer (l + kRingSlots).
        flags[kNumLayers + (l % kRingSlots)].store(l + 1, std::memory_order_release);
    }

    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(TransportRuntimeTest, RejectInvalidSource) {
    auto backend = std::make_shared<MockTransferBackend>();
    TransportRuntime runtime(backend, MakeTestConfig());

    std::vector<uint8_t> allowed(4096, 0x42);
    std::vector<uint8_t> disallowed(4096, 0x99);
    ASSERT_TRUE(runtime
            .RegisterSourceRegion(
                reinterpret_cast<uint64_t>(allowed.data()), allowed.size(), /*register_mr=*/true)
            .ok());

    // Duplicate RegisterSourceRegion must fail WITHOUT unregistering the active first MR.
    EXPECT_EQ(runtime
                  .RegisterSourceRegion(reinterpret_cast<uint64_t>(allowed.data()), allowed.size(),
                      /*register_mr=*/true)
                  .code(),
        ErrorCode::kInvalidArgument);

    std::vector<uint8_t> gpu_ring(4096, 0);
    std::vector<uint64_t> flags(8, 0);
    ReceiveRing target;
    target.receiver_endpoint = "127.0.0.1:16000";
    target.ring_base_addr = reinterpret_cast<uint64_t>(gpu_ring.data());
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = 2;
    target.slot_bytes = 2048;

    SourcePages source;
    source.expected_epoch = Epoch{0x1111, 0x2222};
    source.layout.components = {{{reinterpret_cast<uint64_t>(disallowed.data())}, 1024}};
    source.layout.layer_layouts = {{{ComponentSlice{0, 0, 1024, 1024, 1024}}}};

    auto oob =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, {}, kUnlimitedRate});
    EXPECT_FALSE(oob.has_value());
    EXPECT_EQ(oob.error(), ErrorCode::kOutOfBounds);

    // Slice exceeding object_bytes must also be rejected.
    source.layout.components[0].addrs = {reinterpret_cast<uint64_t>(allowed.data())};
    source.layout.layer_layouts = {{{ComponentSlice{0, 512, 1024, 1024, 1024}}}};
    auto slice_oob =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, {}, kUnlimitedRate});
    EXPECT_FALSE(slice_oob.has_value());
    EXPECT_EQ(slice_oob.error(), ErrorCode::kOutOfBounds);

    // Wrong epoch must be rejected with kEpochMismatch.
    source.layout.layer_layouts = {{{ComponentSlice{0, 0, 1024, 1024, 1024}}}};
    source.expected_epoch.hi = 0x9999;
    auto bad_epoch =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, {}, kUnlimitedRate});
    EXPECT_FALSE(bad_epoch.has_value());
    EXPECT_EQ(bad_epoch.error(), ErrorCode::kEpochMismatch);

    EXPECT_TRUE(runtime.UnregisterSourceRegion(reinterpret_cast<uint64_t>(allowed.data())).ok());
}

TEST(TransportRuntimeTest, CancelMidFlight) {
    auto backend = std::make_shared<MockTransferBackend>();
    TransportRuntime runtime(backend, MakeTestConfig());

    constexpr uint32_t kNumLayers = 8;
    constexpr uint32_t kRingSlots = 2;
    constexpr size_t kLayerBytes = 2048;
    std::vector<uint8_t> src(kNumLayers * kLayerBytes, 0x5A);
    ASSERT_TRUE(
        runtime.RegisterSourceRegion(reinterpret_cast<uint64_t>(src.data()), src.size()).ok());

    SourcePages source;
    source.layout.components = {{{reinterpret_cast<uint64_t>(src.data())}, src.size()}};
    source.layout.layer_layouts.resize(kNumLayers);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        source.layout.layer_layouts[l].slices.push_back(
            ComponentSlice{0, l * kLayerBytes, kLayerBytes, kLayerBytes, kLayerBytes});
    }

    std::vector<uint8_t> gpu_ring(kRingSlots * kLayerBytes, 0);
    std::vector<std::atomic<uint64_t>> flags(kNumLayers + kRingSlots);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);

    ReceiveRing target;
    target.receiver_endpoint = "127.0.0.1:16000";
    target.ring_base_addr = reinterpret_cast<uint64_t>(gpu_ring.data());
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = kRingSlots;
    target.slot_bytes = kLayerBytes;

    auto reply =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, {}, kUnlimitedRate});
    ASSERT_TRUE(reply.has_value());

    // Wait for first 2 layers (ring fills up and stalls waiting for credit).
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (flags[1].load(std::memory_order_acquire) != 2) {
        ASSERT_LT(std::chrono::steady_clock::now(), deadline);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    // ResetPeer must reject while session is active.
    EXPECT_EQ(runtime.ResetPeer("127.0.0.1:16000").code(), ErrorCode::kInvalidArgument);

    // Cancel via EndSession: must drain cleanly and broadcast kDoorbellError across
    // all unpublished layers (layers 2..kNumLayers-1) while keeping published layers intact.
    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());
    EXPECT_EQ(flags[0].load(std::memory_order_acquire), 1u);
    EXPECT_EQ(flags[1].load(std::memory_order_acquire), 2u);
    for (uint32_t l = 2; l < kNumLayers; ++l) {
        EXPECT_EQ(flags[l].load(std::memory_order_acquire), kDoorbellError);
    }
    EXPECT_EQ(backend->active_batches(), 0u);

    // Now ResetPeer succeeds and invokes backend InvalidatePeer.
    EXPECT_TRUE(runtime.ResetPeer("127.0.0.1:16000").ok());
    EXPECT_EQ(backend->invalidated_peers().size(), 1u);
}

TEST(TransportRuntimeTest, DirectPushModes) {
    auto backend = std::make_shared<MockTransferBackend>();
    TransportRuntime runtime(backend, MakeTestConfig());

    std::vector<uint8_t> src(8192);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i & 0xFF);
    std::vector<uint8_t> dst(8192, 0);

    // 1. Multi-layer DirectPushSession (PD pattern): open once, push per layer, adjust rate, end.
    DirectPushConfig cfg;
    cfg.peer_endpoint = "127.0.0.1:17000";
    cfg.priority = TrafficPriority::kForeground;
    cfg.requested_bytes_per_sec = 4'000'000'000ULL;
    auto reply = runtime.StartDirectPushSession(cfg);
    ASSERT_TRUE(reply.has_value()) << reply.status().message();
    EXPECT_EQ(reply->rate.effective_bytes_per_sec, 4'000'000'000ULL);
    // Rail capacity is 10 GB/s -> 6 GB/s remains for background offload.
    EXPECT_EQ(runtime.RemainingBandwidth(""), 6'000'000'000ULL);

    // ResetPeer must reject while DirectPushSession is active.
    EXPECT_EQ(runtime.ResetPeer("127.0.0.1:17000").code(), ErrorCode::kInvalidArgument);

    // Push layer 0 (first half), adjust rate via unified SetSessionRate, push layer 1 (second
    // half).
    const std::vector<TransferRange> first_half = {
        {reinterpret_cast<uint64_t>(src.data()), reinterpret_cast<uint64_t>(dst.data()), 4096},
    };
    EXPECT_TRUE(runtime.PushRanges(reply->session_id, first_half, 5000).ok());
    auto updated = runtime.SetSessionRate(reply->session_id, 7'000'000'000ULL);
    ASSERT_TRUE(updated.has_value()) << updated.status().message();
    EXPECT_EQ(updated->effective_bytes_per_sec, 7'000'000'000ULL);
    EXPECT_EQ(runtime.RemainingBandwidth(""), 3'000'000'000ULL);

    const std::vector<TransferRange> second_half = {
        {reinterpret_cast<uint64_t>(src.data() + 4096),
            reinterpret_cast<uint64_t>(dst.data() + 4096), 4096},
    };
    EXPECT_TRUE(runtime.PushRanges(reply->session_id, second_half, 5000).ok());
    EXPECT_EQ(src, dst);

    // Unified EndSession releases bandwidth back to full 10 GB/s.
    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());
    EXPECT_EQ(runtime.RemainingBandwidth(""), 10'000'000'000ULL);
    // Pushing on an ended session returns kNotFound.
    EXPECT_EQ(runtime.PushRanges(reply->session_id, first_half).code(), ErrorCode::kNotFound);

    // 2. One-shot background DirectPush (Offload pattern).
    std::fill(dst.begin(), dst.end(), 0);
    DirectPushRequest req;
    req.config.peer_endpoint = "127.0.0.1:17000";
    req.config.priority = TrafficPriority::kBackground;
    req.ranges = {
        {reinterpret_cast<uint64_t>(src.data()), reinterpret_cast<uint64_t>(dst.data()),
            src.size()},
    };
    EXPECT_TRUE(runtime.DirectPush(req).ok());
    EXPECT_EQ(src, dst);
    EXPECT_EQ(backend->active_batches(), 0u);

    // 3. Many small non-contiguous ranges are batched up to chunk_bytes (1024 B) per submit.
    std::fill(dst.begin(), dst.end(), 0);
    const uint64_t submits_before = backend->submit_count();
    DirectPushRequest batched_req;
    batched_req.config.peer_endpoint = "127.0.0.1:17000";
    batched_req.config.priority = TrafficPriority::kForeground;
    batched_req.config.requested_bytes_per_sec = 4'000'000'000ULL;
    constexpr size_t kNumSmallRanges = 64;
    constexpr size_t kSmallBytes = 64;  // 64 * 64 = 4096 B == 4 * chunk_bytes (1024 B)
    for (size_t i = 0; i < kNumSmallRanges; ++i) {
        const size_t off = i * kSmallBytes;
        batched_req.ranges.push_back({reinterpret_cast<uint64_t>(src.data() + off),
            reinterpret_cast<uint64_t>(dst.data() + off), kSmallBytes});
    }
    EXPECT_TRUE(runtime.DirectPush(batched_req).ok());
    EXPECT_EQ(backend->submit_count() - submits_before, 4u);
    EXPECT_EQ(std::memcmp(src.data(), dst.data(), kNumSmallRanges * kSmallBytes), 0);
    EXPECT_EQ(backend->active_batches(), 0u);

    // 4. Op-count cap (kMaxDirectOpsPerBatch == 512) flushes even when total bytes < chunk_bytes.
    std::fill(dst.begin(), dst.end(), 0);
    const uint64_t cap_submits_before = backend->submit_count();
    DirectPushRequest cap_req;
    cap_req.config.peer_endpoint = "127.0.0.1:17000";
    cap_req.config.priority = TrafficPriority::kForeground;
    cap_req.config.requested_bytes_per_sec = 4'000'000'000ULL;
    constexpr size_t kOpCapRanges =
        600;  // 600 * 1 B < chunk_bytes (1024 B), > 512 ops -> 2 batches
    for (size_t i = 0; i < kOpCapRanges; ++i) {
        cap_req.ranges.push_back({reinterpret_cast<uint64_t>(src.data() + i),
            reinterpret_cast<uint64_t>(dst.data() + i), 1});
    }
    EXPECT_TRUE(runtime.DirectPush(cap_req).ok());
    EXPECT_EQ(backend->submit_count() - cap_submits_before, 2u);
    EXPECT_EQ(std::memcmp(src.data(), dst.data(), kOpCapRanges), 0);
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(TransportRuntimeTest, ConcurrentRateSharing) {
    auto backend = std::make_shared<MockTransferBackend>();
    TransportRuntime runtime(backend, MakeTestConfig());

    // Start a GatherPushSession that pauses on ring credits after 2 layers.
    constexpr uint32_t kNumLayers = 6;
    constexpr uint32_t kRingSlots = 2;
    constexpr size_t kLayerBytes = 2048;
    std::vector<uint8_t> gather_src(kNumLayers * kLayerBytes, 0x22);
    ASSERT_TRUE(runtime
            .RegisterSourceRegion(reinterpret_cast<uint64_t>(gather_src.data()), gather_src.size())
            .ok());

    SourcePages source;
    source.layout.components = {
        {{reinterpret_cast<uint64_t>(gather_src.data())}, gather_src.size()}};
    source.layout.layer_layouts.resize(kNumLayers);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        source.layout.layer_layouts[l].slices.push_back(
            ComponentSlice{0, l * kLayerBytes, kLayerBytes, kLayerBytes, kLayerBytes});
    }

    std::vector<uint8_t> gpu_ring(kRingSlots * kLayerBytes, 0);
    std::vector<std::atomic<uint64_t>> flags(kNumLayers + kRingSlots);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);
    ReceiveRing target;
    target.receiver_endpoint = "127.0.0.1:16000";
    target.ring_base_addr = reinterpret_cast<uint64_t>(gpu_ring.data());
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = kRingSlots;
    target.slot_bytes = kLayerBytes;

    auto g_reply =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, "", 6'000'000'000ULL});
    ASSERT_TRUE(g_reply.has_value()) << g_reply.status().message();

    // While RunRail is active with GatherPushSession, open a DirectPushSession on the same rail.
    DirectPushConfig d_cfg;
    d_cfg.peer_endpoint = "127.0.0.1:17000";
    d_cfg.priority = TrafficPriority::kForeground;
    d_cfg.requested_bytes_per_sec = 6'000'000'000ULL;
    auto d_reply = runtime.StartDirectPushSession(d_cfg);
    ASSERT_TRUE(d_reply.has_value()) << d_reply.status().message();
    EXPECT_GT(d_reply->rate.effective_bytes_per_sec, 0ULL);

    std::vector<uint8_t> d_src(4096, 0x77);
    std::vector<uint8_t> d_dst(4096, 0);
    const std::vector<TransferRange> d_ranges = {
        {reinterpret_cast<uint64_t>(d_src.data()), reinterpret_cast<uint64_t>(d_dst.data()),
            d_src.size()},
    };
    EXPECT_TRUE(runtime.PushRanges(d_reply->session_id, d_ranges, 5000).ok());
    EXPECT_EQ(d_src, d_dst);

    auto d_updated = runtime.SetSessionRate(d_reply->session_id, 4'000'000'000ULL);
    ASSERT_TRUE(d_updated.has_value());
    EXPECT_GT(d_updated->effective_bytes_per_sec, 0ULL);

    EXPECT_TRUE(runtime.EndSession(d_reply->session_id).ok());
    EXPECT_TRUE(runtime.EndSession(g_reply->session_id).ok());
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(TransportRuntimeTest, DmaFailureCleanup) {
    auto backend = std::make_shared<MockTransferBackend>();
    TransportRuntime runtime(backend, MakeTestConfig());

    std::vector<uint8_t> src(4096, 0x33);
    ASSERT_TRUE(
        runtime.RegisterSourceRegion(reinterpret_cast<uint64_t>(src.data()), src.size()).ok());

    SourcePages source;
    source.layout.components = {{{reinterpret_cast<uint64_t>(src.data())}, src.size()}};
    source.layout.layer_layouts = {
        {{ComponentSlice{0, 0, 2048, 2048, 2048}}},
        {{ComponentSlice{0, 2048, 2048, 2048, 2048}}},
    };

    std::vector<uint8_t> gpu_ring(4096, 0);
    std::vector<std::atomic<uint64_t>> flags(4);
    for (auto& f : flags) f.store(0, std::memory_order_relaxed);

    ReceiveRing target;
    target.receiver_endpoint = "127.0.0.1:16000";
    target.ring_base_addr = reinterpret_cast<uint64_t>(gpu_ring.data());
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = 2;
    target.slot_bytes = 2048;

    backend->InjectNextPollFailure();
    auto reply =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, {}, kUnlimitedRate});
    ASSERT_TRUE(reply.has_value());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (flags[1].load(std::memory_order_acquire) != kDoorbellError) {
        ASSERT_LT(std::chrono::steady_clock::now(), deadline);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    EXPECT_EQ(runtime.EndSession(reply->session_id).code(), ErrorCode::kTransferFailed);
    // Second EndSession on an already-ended session is idempotent.
    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(TransportRuntimeTest, BackgroundPushTimeout) {
    auto backend = std::make_shared<MockTransferBackend>();
    TransportRuntime runtime(backend, MakeTestConfig());

    // Saturate the rail with an unlimited foreground session -> remaining_bandwidth == 0.
    DirectPushConfig fg_cfg;
    fg_cfg.peer_endpoint = "127.0.0.1:17000";
    fg_cfg.priority = TrafficPriority::kForeground;
    fg_cfg.requested_bytes_per_sec = kUnlimitedRate;
    auto fg = runtime.StartDirectPushSession(fg_cfg);
    ASSERT_TRUE(fg.has_value());
    EXPECT_EQ(runtime.RemainingBandwidth(""), 0ULL);

    std::vector<uint8_t> src(4096, 0x11);
    std::vector<uint8_t> dst(4096, 0);
    DirectPushRequest bg_req;
    bg_req.config.peer_endpoint = "127.0.0.1:17000";
    bg_req.config.priority = TrafficPriority::kBackground;
    bg_req.ranges = {
        {reinterpret_cast<uint64_t>(src.data()), reinterpret_cast<uint64_t>(dst.data()),
            src.size()},
    };
    bg_req.timeout_ms = 50;
    EXPECT_EQ(runtime.DirectPush(bg_req).code(), ErrorCode::kTimeout);

    EXPECT_TRUE(runtime.EndSession(fg->session_id).ok());
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(TransportRuntimeTest, DirectPushLazyGather) {
    auto backend = std::make_shared<MockTransferBackend>();
    {
        TransportRuntime runtime(backend, MakeTestConfig());
        std::vector<uint8_t> src(4096, 0x5A);
        std::vector<uint8_t> dst(4096, 0);

        DirectPushRequest req;
        req.config.peer_endpoint = "127.0.0.1:17001";
        req.config.priority = TrafficPriority::kForeground;
        req.ranges = {
            {reinterpret_cast<uint64_t>(src.data()), reinterpret_cast<uint64_t>(dst.data()),
                src.size()},
        };
        EXPECT_TRUE(runtime.DirectPush(req).ok());
        EXPECT_EQ(dst, src);
        // Pure DirectPush must NOT allocate or register a gather arena MR.
        EXPECT_EQ(backend->registered_mr_count(), 0u);

        // First GatherPush on the same rail lazily allocates and registers the gather arena.
        std::vector<uint8_t> page(2048, 0x33);
        backend->AddLocalRegion(reinterpret_cast<uint64_t>(page.data()), page.size());
        SourcePages source;
        source.expected_epoch = runtime.source_epoch();
        source.layout.components = {
            ComponentPages{{reinterpret_cast<uint64_t>(page.data())}, 2048}};
        source.layout.layer_layouts = {KVLayerLayout{{ComponentSlice{0, 0, 2048, 2048, 2048}}}};

        std::vector<uint8_t> gpu_ring(2048, 0);
        std::vector<std::atomic<uint64_t>> flags(2);
        for (auto& f : flags) f.store(0);
        ReceiveRing target;
        target.receiver_endpoint = "127.0.0.1:17001";
        target.ring_base_addr = reinterpret_cast<uint64_t>(gpu_ring.data());
        target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
        target.ring_slots = 1;
        target.slot_bytes = 2048;

        auto reply =
            runtime.StartGatherPushSession(GatherPushRequest{source, target, {}, kUnlimitedRate});
        ASSERT_TRUE(reply.has_value()) << reply.status().message();
        EXPECT_EQ(backend->registered_mr_count(), 1u);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (flags[0].load(std::memory_order_acquire) != 1) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        EXPECT_EQ(gpu_ring, page);
        EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());
    }
    EXPECT_EQ(backend->registered_mr_count(), 0u);
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(TransportRuntimeTest, BackendHostBufferLifecycle) {
    auto backend = std::make_shared<MockTransferBackend>("ascend:npu0");
    backend->EnableCustomHostAlloc();
    backend->AddNic(NicDeviceInfo{"npu0", 0, 2});

    auto cfg = MakeTestConfig();
    // 18 chunks with 4 workers & 2 chunks/block aligns pool_chunks down to 16 (lcm(2, 4) = 4).
    cfg.gather.num_workers = 4;
    cfg.gather.pool_bytes = 18 * 1024;
    cfg.gather.chunks_per_block = 2;

    {
        TransportRuntime runtime(backend, cfg);
        std::vector<uint8_t> page(4096);
        for (size_t i = 0; i < page.size(); ++i) {
            page[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
        }
        ASSERT_TRUE(runtime
                .RegisterSourceRegion(reinterpret_cast<uint64_t>(page.data()), page.size(),
                    /*register_mr=*/false)
                .ok());

        SourcePages source;
        source.expected_epoch = runtime.source_epoch();
        source.layout.components = {
            ComponentPages{{reinterpret_cast<uint64_t>(page.data())}, page.size()}};
        source.layout.layer_layouts = {
            KVLayerLayout{{ComponentSlice{0, 0, 2048, 256, 256}}},
            KVLayerLayout{{ComponentSlice{0, 2048, 2048, 256, 256}}},
        };

        std::vector<uint8_t> device_ring(4096, 0);
        std::vector<std::atomic<uint64_t>> flags(4);
        for (auto& f : flags) f.store(0);
        ReceiveRing target;
        target.receiver_endpoint = "ascend:npu0";
        target.ring_base_addr = reinterpret_cast<uint64_t>(device_ring.data());
        target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
        target.ring_slots = 2;
        target.slot_bytes = 2048;

        auto reply = runtime.StartGatherPushSession(
            GatherPushRequest{source, target, "npu0", kUnlimitedRate});
        ASSERT_TRUE(reply.has_value()) << reply.status().message();
        EXPECT_EQ(backend->alloc_host_calls(), 1u);
        EXPECT_EQ(backend->live_host_buffers(), 1u);
        EXPECT_EQ(backend->last_alloc_numa(), 2);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (flags[1].load(std::memory_order_acquire) != 2) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        EXPECT_EQ(device_ring, page);
        EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());
    }

    // UnregisterMemory must precede FreeHostBuffer and all host arenas must be freed.
    EXPECT_FALSE(backend->freed_while_registered());
    EXPECT_EQ(backend->free_host_calls(), 1u);
    EXPECT_EQ(backend->live_host_buffers(), 0u);
    EXPECT_EQ(backend->registered_mr_count(), 0u);
    EXPECT_EQ(backend->active_batches(), 0u);
}

TEST(TransportRuntimeTest, DefaultMaxLayersSupportsVirtualSubLayers) {
    TransportRuntimeConfig default_cfg;
    EXPECT_EQ(default_cfg.max_layers, 4096u);

    auto backend = std::make_shared<MockTransferBackend>("127.0.0.1:15011");
    backend->AddNic(NicDeviceInfo{"mlx5_0", 0, 0});

    // Keep default max_layers (4096) while shrinking pool size for fast unit execution.
    TransportRuntimeConfig cfg = MakeTestConfig();
    cfg.max_layers = default_cfg.max_layers;

    constexpr uint32_t kVirtualLayers = 300;  // Exceeds legacy 256 cap.
    constexpr uint32_t kRingSlots = 4;
    constexpr size_t kSliceBytes = 64;
    std::vector<uint8_t> source_slab(kVirtualLayers * kSliceBytes);
    for (size_t i = 0; i < source_slab.size(); ++i) {
        source_slab[i] = static_cast<uint8_t>((i * 47 + 13) & 0xFF);
    }

    TransportRuntime runtime(backend, cfg);
    backend->AddLocalRegion(reinterpret_cast<uint64_t>(source_slab.data()), source_slab.size());

    SourcePages source;
    source.expected_epoch = Epoch{0x1111, 0x2222};
    source.layout.components = {
        ComponentPages{{reinterpret_cast<uint64_t>(source_slab.data())}, source_slab.size()}};
    source.layout.layer_layouts.resize(kVirtualLayers);
    for (uint32_t vl = 0; vl < kVirtualLayers; ++vl) {
        source.layout.layer_layouts[vl].slices = {
            ComponentSlice{0, vl * kSliceBytes, kSliceBytes, kSliceBytes, kSliceBytes}};
    }

    std::vector<uint8_t> ring(kRingSlots * kSliceBytes, 0);
    std::vector<std::atomic<uint64_t>> flags(kVirtualLayers + kRingSlots);
    for (auto& f : flags) f.store(0);

    ReceiveRing target;
    target.receiver_endpoint = "127.0.0.1:16011";
    target.ring_base_addr = reinterpret_cast<uint64_t>(ring.data());
    target.doorbell_base_addr = reinterpret_cast<uint64_t>(flags.data());
    target.ring_slots = kRingSlots;
    target.slot_bytes = kSliceBytes;

    auto reply =
        runtime.StartGatherPushSession(GatherPushRequest{source, target, "mlx5_0", kUnlimitedRate});
    ASSERT_TRUE(reply.has_value()) << reply.status().message();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (uint32_t vl = 0; vl < kVirtualLayers; ++vl) {
        while (flags[vl].load(std::memory_order_acquire) != vl + 1) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "stalled at vlayer " << vl;
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        const size_t slot = vl % kRingSlots;
        EXPECT_EQ(std::memcmp(ring.data() + slot * kSliceBytes,
                      source_slab.data() + vl * kSliceBytes, kSliceBytes),
            0)
            << "mismatch at vlayer " << vl;
        if (vl + kRingSlots < kVirtualLayers) {
            flags[kVirtualLayers + slot].store(vl + 1, std::memory_order_release);
        }
    }
    EXPECT_TRUE(runtime.EndSession(reply->session_id).ok());
}

}  // namespace
}  // namespace rivus
