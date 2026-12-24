#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "rivus/status.h"
#include "rivus/transport_runtime.h"

namespace rivus {

struct CpuCoreTopology {
    int numa_node = -1;
    int package_id = -1;
    int core_id = -1;
    std::vector<int> cpus;
};

struct NicTopology {
    std::string name;
    int numa_node = -1;
    // Physical NIC link speed in gigabits per second (e.g. 400.0 for NDR IB).
    double link_gbps = 0.0;
    std::string link_layer;
};

enum class SettingSource : uint8_t {
    kDefault = 0,
    kYaml = 1,
    kEnvironment = 2,
    kTopology = 3,
};

struct HardwareTopology {
    std::string cpu_model;
    std::string gpu_model;
    bool cpu_has_avx512 = false;
    // Total L3/LLC capacity per NUMA node (summed across unique L3 domains on that node).
    std::map<int, size_t> llc_bytes;
    std::vector<CpuCoreTopology> cores;
    // All active RDMA NICs detected on this host before profile filtering.
    std::vector<NicTopology> nics;
};

struct HardwareProfile {
    std::string path;

    // Ready-to-use runtime configuration derived from this hardware profile.
    TransportRuntimeConfig runtime;

    // Startup LLC budget cap per NUMA node across all active rails (percentage).
    size_t llc_percent = 50;

    // Upstream Mooncake TransferEngine tuning knobs injected via setenv before init.
    uint64_t qp_per_endpoint = 2;
    uint64_t rdma_workers_per_nic = 2;
    uint64_t rdma_slice_bytes = 64ULL * 1024 * 1024;

    // Provenance of each resolved setting, keyed by environment variable name
    // (e.g. "RIVUS_GATHER_WORKERS", "RIVUS_POOL_CHUNKS", "RIVUS_RUNNER_CPU_MAP").
    std::map<std::string, SettingSource> sources;
    // Active RDMA NICs matching this profile's link speed and link layer filters.
    std::vector<NicTopology> matched_nics;
};

using EnvLookup = std::function<const char*(const char*)>;

HardwareTopology DetectHardwareTopology();

Expected<HardwareProfile> LoadHardwareProfileFromString(const std::string& yaml_content,
    const std::string& source_name, const HardwareTopology& topology,
    const EnvLookup& env_lookup = nullptr);

Expected<HardwareProfile> LoadHardwareProfile(const std::string& path,
    const HardwareTopology& topology, const EnvLookup& env_lookup = nullptr);

// Derives a default profile from host topology and RIVUS_* env overrides.
// `rails_per_numa` supplies per-NUMA rail counts when `topology.nics` is empty.
Expected<HardwareProfile> AutoTuneHardwareProfile(const HardwareTopology& topology,
    const EnvLookup& env_lookup = nullptr, const std::map<int, size_t>& rails_per_numa = {});

// Exports MC_NUM_QP_PER_EP, MC_WORKERS_PER_CTX, and MC_SLICE_SIZE into the
// process environment so unmodified upstream Mooncake TransferEngine picks them up.
void ApplyMooncakeTransferEnv(const HardwareProfile& profile, bool overwrite = false);

}  // namespace rivus
