#pragma once

// RPC v1 wire types and public session DTOs.
// ErrorCode numeric values (status.h) and field serialization order in
// rpc_server.cpp are wire-stable: bump the RPC protocol version on breaking changes.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace rivus {

inline constexpr uint64_t kUnlimitedRate = std::numeric_limits<uint64_t>::max();
// Terminal error sentinel written to doorbell slots on source abort/cancel.
// INT64_MAX satisfies unsigned >= target (Ascend/host) AND CUDA cuStreamWaitValue64 GEQ
// cyclic signed comparison ((int64_t)(*addr - target) >= 0) for all valid layer targets.
inline constexpr uint64_t kDoorbellError =
    static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

// 128-bit process-instance epoch used to reject stale remote virtual addresses.
struct Epoch {
    uint64_t hi = 0;
    uint64_t lo = 0;

    bool IsZero() const noexcept { return hi == 0 && lo == 0; }
    bool operator==(const Epoch&) const noexcept = default;
};

// Describes how to extract one logical layer's bytes from ONE page object of a component.
// Example: if a 4 MB page object stores all 64 layers of K followed by all 64 layers of V,
// layer L uses two ComponentSlices (one for K, one for V) pointing to the same component
// with different source_offset_bytes.
struct ComponentSlice {
    // Index into GatherLayout::components.
    uint32_t component = 0;
    // Starting byte offset of this slice within a single page object.
    uint64_t source_offset_bytes = 0;
    // Total bytes extracted for this slice from a single page object (<= object_bytes).
    uint64_t slice_bytes = 0;
    // Contiguous row width in bytes; equals source_stride_bytes for contiguous slices.
    uint64_t row_bytes = 0;
    // Byte stride between consecutive rows (for token-major / non-contiguous layouts).
    uint64_t source_stride_bytes = 0;
};

// Complete KV extraction recipe for one logical layer.
// May contain 0 slices (no KV on this layer), 1 slice (contiguous KV), or multiple slices
// (e.g. non-contiguous K/V within one component, or slices across multiple components).
struct KVLayerLayout {
    std::vector<ComponentSlice> slices;
};

// One independently addressed KV page-object pool on the source node.
// Standard transformers typically have 1 component (all layers of K+V packed per page);
// hybrid models (e.g. Full Attention + SWA) or separately keyed K/V stores use multiple
// components, each with its own hit page count and object_bytes.
struct ComponentPages {
    // Starting virtual addresses of matched page objects in source host memory.
    std::vector<uint64_t> addrs;
    // Total byte size of a single page object in this component (used for bounds checking).
    uint64_t object_bytes = 0;
};

// Factors a multi-component, multi-page, multi-layer gather into:
//   - components[c]: per-component page address list (all pages share the same internal layout)
//   - layer_layouts[L]: per-layer slice recipe into components
// When gathering layer L into a contiguous buffer, slices are concatenated in order:
//   for each slice in layer_layouts[L].slices:
//     for each page_addr in components[slice.component].addrs:
//       copy slice from (page_addr + slice.source_offset_bytes)
struct GatherLayout {
    std::vector<ComponentPages> components;
    std::vector<KVLayerLayout> layer_layouts;

    size_t num_layers() const noexcept { return layer_layouts.size(); }

    size_t ComponentPageCount(uint32_t component) const noexcept {
        return component < components.size() ? components[component].addrs.size() : 0;
    }
};

// Describes a set of scattered source page objects on one source node.
struct SourcePages {
    std::string source_rpc_addr;
    Epoch expected_epoch;
    GatherLayout layout;
};

// Describes the receiver's registered GPU ring buffer and doorbell/credit flags.
struct ReceiveRing {
    std::string receiver_endpoint;
    uint64_t ring_base_addr = 0;
    uint64_t warmup_addr = 0;
    uint64_t doorbell_base_addr = 0;
    uint32_t ring_slots = 4;
    uint64_t slot_bytes = 0;
    std::vector<uint64_t> layer_offsets;
};

enum class TrafficPriority : uint8_t {
    kForeground = 0,
    kBackground = 1,
};

struct RateStatus {
    uint64_t requested_bytes_per_sec = kUnlimitedRate;
    uint64_t effective_bytes_per_sec = 0;
};

struct SessionReply {
    uint64_t session_id = 0;
    RateStatus rate;
};

// Request for opening a GatherPushSession (scattered host pages -> GPU ring).
struct GatherPushRequest {
    SourcePages source;
    ReceiveRing target_ring;
    std::string rail_hint;
    uint64_t requested_bytes_per_sec = kUnlimitedRate;
};

// Configuration for opening a DirectPushSession (zero-gather contiguous RDMA WRITE).
struct DirectPushConfig {
    std::string peer_endpoint;
    std::string rail_hint;
    TrafficPriority priority = TrafficPriority::kForeground;
    uint64_t requested_bytes_per_sec = kUnlimitedRate;
};

// Single contiguous memory range descriptor for DirectPush / PushRanges.
struct TransferRange {
    uint64_t src_addr = 0;
    uint64_t dst_addr = 0;
    uint64_t size_bytes = 0;
};

// One-shot DirectPush request (StartDirectPushSession + PushRanges + EndSession).
struct DirectPushRequest {
    DirectPushConfig config;
    std::vector<TransferRange> ranges;
    // Timeout in milliseconds; 0 uses the runtime default (120 s).
    uint64_t timeout_ms = 0;
};

}  // namespace rivus
