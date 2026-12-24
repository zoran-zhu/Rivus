#include <gtest/gtest.h>

#include <cstdlib>
#include <map>
#include <string>

#include "rivus/hardware_profile.h"

namespace rivus {
namespace {

HardwareTopology MakeMockTopology() {
    HardwareTopology topo;
    topo.cpu_model = "Intel(R) Xeon(R) Platinum 8558";
    topo.gpu_model = "NVIDIA H200";
    topo.llc_bytes[0] = 260ULL * 1024 * 1024;
    topo.llc_bytes[1] = 260ULL * 1024 * 1024;
    for (int node = 0; node < 2; ++node) {
        for (int c = 0; c < 48; ++c) {
            topo.cores.push_back(
                CpuCoreTopology{node, node, c, {node * 96 + c, node * 96 + 48 + c}});
        }
        for (int n = 0; n < 4; ++n) {
            topo.nics.push_back(NicTopology{
                "mlx5_" + std::to_string(node * 4 + n),
                node,
                400.0,
                "InfiniBand",
            });
        }
    }
    return topo;
}

TEST(HardwareProfileTest, LoadValidProfile) {
    const std::string yaml = R"(
version: 1
hardware:
  cpu_model: '8558'
  gpu_model: H200
  numa_nodes: 2
  llc_mib_per_numa: 260
  rails_per_numa: 4
  nic_link_gbps: 400
  nic_link_layer: InfiniBand
parameters:
  gather_workers: 8
  chunk_kib: 1024
  pool_mib: 24
  llc_percent: 50
  max_chunks_per_write: 16
  rail_bandwidth_gb_s: 50
  use_avx512: true
  pin_cores: true
  inference_cores_per_rail: 1
  qp_per_endpoint: 8
  rdma_workers_per_nic: 1
  rdma_slice_kib: 256
validation:
  status: example
  pending:
  - measure on this cluster
)";

    const auto topo = MakeMockTopology();
    std::map<std::string, std::string> env = {{"RIVUS_GATHER_WORKERS", "6"}};
    auto lookup = [&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };

    auto loaded = LoadHardwareProfileFromString(yaml, "inline.yaml", topo, lookup);
    ASSERT_TRUE(loaded.has_value()) << loaded.status().message();
    EXPECT_EQ(loaded->runtime.gather.num_workers, 6u);  // overridden by env
    EXPECT_EQ(loaded->sources.at("RIVUS_GATHER_WORKERS"), SettingSource::kEnvironment);
    EXPECT_EQ(loaded->matched_nics.size(), 8u);
    EXPECT_EQ(loaded->runtime.gather.chunk_bytes, 1024ULL * 1024);
    EXPECT_EQ(loaded->runtime.gather.pool_bytes, 24ULL * 1024 * 1024);
    EXPECT_EQ(loaded->runtime.rate.rail_bandwidth_bytes_per_sec, 50'000'000'000ULL);
    EXPECT_EQ(loaded->qp_per_endpoint, 8u);
    EXPECT_EQ(loaded->rdma_workers_per_nic, 1u);
    EXPECT_EQ(loaded->rdma_slice_bytes, 256ULL * 1024);
    EXPECT_EQ(loaded->runtime.affinity.rail_cpu_plans.size(), 8u);
    EXPECT_EQ(loaded->runtime.affinity.rail_cpu_plans[0].gather_cpus.size(), 6u);
    EXPECT_EQ(loaded->sources.at("RIVUS_RUNNER_CPU_MAP"), SettingSource::kTopology);

    ApplyMooncakeTransferEnv(*loaded, /*overwrite=*/true);
    EXPECT_STREQ(std::getenv("MC_NUM_QP_PER_EP"), "8");
    EXPECT_STREQ(std::getenv("MC_WORKERS_PER_CTX"), "1");
    EXPECT_STREQ(std::getenv("MC_SLICE_SIZE"), "262144");
}

TEST(HardwareProfileTest, RejectMismatch) {
    const auto topo = MakeMockTopology();
    auto bad_key = LoadHardwareProfileFromString(
        "version: 1\nhardware:\n  cpu_model: '8558'\nparameters:\n  bogus_field: 1\n", "bad.yaml",
        topo, [](const char*) -> const char* { return nullptr; });
    EXPECT_FALSE(bad_key.has_value());
    EXPECT_EQ(bad_key.error(), ErrorCode::kInvalidArgument);

    auto bad_hw = LoadHardwareProfileFromString(
        "version: 1\nhardware:\n  cpu_model: 'EPYC'\nparameters:\n  gather_workers: 4\n",
        "bad_hw.yaml", topo, [](const char*) -> const char* { return nullptr; });
    EXPECT_FALSE(bad_hw.has_value());
    EXPECT_EQ(bad_hw.error(), ErrorCode::kInvalidArgument);
}

TEST(HardwareProfileTest, RejectMalformedYaml) {
    const auto topo = MakeMockTopology();
    const auto no_env = [](const char*) -> const char* { return nullptr; };

    // Non-numeric nic_link_gbps must return kInvalidArgument (never throw std::invalid_argument).
    auto bad_gbps = LoadHardwareProfileFromString(
        "version: 1\nhardware:\n  nic_link_gbps: fast\nparameters:\n  gather_workers: 4\n",
        "bad_gbps.yaml", topo, no_env);
    EXPECT_FALSE(bad_gbps.has_value());
    EXPECT_EQ(bad_gbps.error(), ErrorCode::kInvalidArgument);

    // Tab indentation is rejected.
    auto bad_tab = LoadHardwareProfileFromString(
        "version: 1\nhardware:\n\tcpu_model: '8558'\nparameters:\n  gather_workers: 4\n",
        "bad_tab.yaml", topo, no_env);
    EXPECT_FALSE(bad_tab.has_value());
    EXPECT_EQ(bad_tab.error(), ErrorCode::kInvalidArgument);

    // Out-of-range numeric parameter and invalid boolean are rejected.
    auto bad_range = LoadHardwareProfileFromString(
        "version: 1\nhardware:\n  cpu_model: '8558'\nparameters:\n  gather_workers: 99999\n",
        "bad_range.yaml", topo, no_env);
    EXPECT_FALSE(bad_range.has_value());
    EXPECT_EQ(bad_range.error(), ErrorCode::kInvalidArgument);

    auto bad_bool = LoadHardwareProfileFromString(
        "version: 1\nhardware:\n  cpu_model: '8558'\nparameters:\n  use_avx512: maybe\n",
        "bad_bool.yaml", topo, no_env);
    EXPECT_FALSE(bad_bool.has_value());
    EXPECT_EQ(bad_bool.error(), ErrorCode::kInvalidArgument);
}

TEST(HardwareProfileTest, EnvOverrides) {
    const std::string yaml = R"(
version: 1
hardware:
  cpu_model: '8558'
parameters:
  gather_workers: 4
  chunk_kib: 1024
  pool_mib: 16
  use_avx512: false
  pin_cores: true
)";
    const auto topo = MakeMockTopology();
    std::map<std::string, std::string> env = {
        {"RIVUS_USE_AVX512", "true"},
        {"RIVUS_PIN_CORES", "false"},
        {"RIVUS_POOL_CHUNKS", ""},
        {"RIVUS_GATHER_WORKERS", ""},
    };
    auto lookup = [&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };

    auto loaded = LoadHardwareProfileFromString(yaml, "env.yaml", topo, lookup);
    ASSERT_TRUE(loaded.has_value()) << loaded.status().message();
    EXPECT_TRUE(loaded->runtime.gather.avx512_enabled);
    EXPECT_EQ(loaded->sources.at("RIVUS_USE_AVX512"), SettingSource::kEnvironment);
    EXPECT_FALSE(loaded->runtime.affinity.enabled);
    EXPECT_EQ(loaded->sources.at("RIVUS_PIN_CORES"), SettingSource::kEnvironment);
    // Empty env vars must not override YAML or claim kEnvironment source.
    EXPECT_EQ(loaded->runtime.gather.num_workers, 4u);
    EXPECT_EQ(loaded->sources.at("RIVUS_GATHER_WORKERS"), SettingSource::kYaml);
    EXPECT_EQ(loaded->runtime.gather.pool_bytes, 16ULL * 1024 * 1024);
    EXPECT_EQ(loaded->sources.at("RIVUS_POOL_CHUNKS"), SettingSource::kYaml);

    // Verify RIVUS_RUNNER_CPU_MAP override applies to the targeted NIC.
    std::map<std::string, std::string> cpu_env = {
        {"RIVUS_PIN_CORES", "true"},
        {"MC_WORKERS_PER_CTX", "1"},
        {"RIVUS_RUNNER_CPU_MAP", "mlx5_0=5"},
    };
    auto cpu_lookup = [&](const char* k) -> const char* {
        auto it = cpu_env.find(k);
        return it == cpu_env.end() ? nullptr : it->second.c_str();
    };
    auto pinned = LoadHardwareProfileFromString(yaml, "pin.yaml", topo, cpu_lookup);
    ASSERT_TRUE(pinned.has_value()) << pinned.status().message();
    EXPECT_EQ(pinned->sources.at("RIVUS_RUNNER_CPU_MAP"), SettingSource::kEnvironment);
    EXPECT_EQ(pinned->runtime.affinity.rail_cpu_plans[0].nic, "mlx5_0");
    EXPECT_EQ(pinned->runtime.affinity.rail_cpu_plans[0].runner_cpu, 5);

    // RIVUS_POOL_CHUNKS override must work even when YAML pool_mib is not divisible by chunk_kib,
    // and llc_percent must cap pool_bytes to the per-rail LLC budget (rounded down to blocks).
    const std::string cap_yaml = R"(
version: 1
hardware:
  cpu_model: '8558'
parameters:
  gather_workers: 4
  chunk_kib: 1536
  pool_mib: 16
  llc_percent: 20
)";
    std::map<std::string, std::string> cap_env = {{"RIVUS_POOL_CHUNKS", "20"}};
    auto cap_lookup = [&](const char* k) -> const char* {
        auto it = cap_env.find(k);
        return it == cap_env.end() ? nullptr : it->second.c_str();
    };
    auto capped = LoadHardwareProfileFromString(cap_yaml, "cap.yaml", topo, cap_lookup);
    ASSERT_TRUE(capped.has_value()) << capped.status().message();
    // 260 MiB * 20% / 4 rails = 13 MiB budget; minus scratch, whole 3 MiB blocks -> 12 MiB.
    EXPECT_LE(capped->runtime.gather.pool_bytes, 13ULL * 1024 * 1024);
    EXPECT_EQ(capped->runtime.gather.pool_bytes % (2ULL * 1536 * 1024), 0u);
}

TEST(HardwareProfileTest, AutoTuneXeonAndMultiDomainArmAndEnvOverrides) {
    const auto no_env = [](const char*) -> const char* { return nullptr; };

    // 1. Intel Xeon H200: 260 MiB monolithic L3, 4 IB rails/NUMA, 48 cores/NUMA, AVX-512,
    //    plus a 25G management NIC that must be filtered out of matched_nics.
    HardwareTopology xeon = MakeMockTopology();
    xeon.cpu_has_avx512 = true;
    xeon.nics.push_back(NicTopology{"mlx5_bond_0", 0, 25.0, "Ethernet"});
    auto tuned_xeon = AutoTuneHardwareProfile(xeon, no_env);
    ASSERT_TRUE(tuned_xeon.has_value()) << tuned_xeon.status().message();
    EXPECT_EQ(tuned_xeon->matched_nics.size(), 8u);
    EXPECT_EQ(tuned_xeon->runtime.gather.num_workers, 4u);
    EXPECT_TRUE(tuned_xeon->runtime.gather.avx512_enabled);
    EXPECT_EQ(tuned_xeon->runtime.gather.chunk_bytes, 512ULL * 1024);
    EXPECT_EQ(tuned_xeon->runtime.gather.chunks_per_block, 8u);
    EXPECT_EQ(tuned_xeon->runtime.max_chunks_per_write, 32u);
    EXPECT_EQ(tuned_xeon->runtime.rate.burst_bytes, 4ULL * 1024 * 1024);
    EXPECT_EQ(tuned_xeon->sources.at("RIVUS_BURST_CHUNKS"), SettingSource::kTopology);
    // 260 MiB * 50% / 4 = 32.5 MiB -> minus scratch, whole 4 MiB blocks -> 32 MiB.
    EXPECT_EQ(tuned_xeon->runtime.gather.pool_bytes, 32ULL * 1024 * 1024);
    EXPECT_EQ(tuned_xeon->sources.at("RIVUS_GATHER_WORKERS"), SettingSource::kTopology);
    EXPECT_EQ(tuned_xeon->sources.at("RIVUS_POOL_CHUNKS"), SettingSource::kTopology);

    // 2. ARM Kunpeng / Ascend 950DT: 6 x 22.75 MiB L3 domains per NUMA (136.5 MiB total),
    //    no IB NICs, 2 NPU rails/NUMA via balanced socket hint, 48 physical cores/NUMA, no AVX-512.
    HardwareTopology arm;
    arm.cpu_model = "arm64:0x48:0xd02";
    arm.cpu_has_avx512 = false;
    const size_t dom_bytes = 23296ULL * 1024;
    for (int node : {0, 1, 2, 3}) {
        arm.llc_bytes[node] = 6 * dom_bytes;
        for (int c = 0; c < 48; ++c) {
            arm.cores.push_back(CpuCoreTopology{node, node / 2, c, {node * 96 + c}});
        }
    }
    auto tuned_arm = AutoTuneHardwareProfile(arm, no_env, {{0, 2}, {1, 2}, {2, 2}, {3, 2}});
    ASSERT_TRUE(tuned_arm.has_value()) << tuned_arm.status().message();
    EXPECT_EQ(tuned_arm->runtime.gather.num_workers, 16u);
    EXPECT_FALSE(tuned_arm->runtime.gather.avx512_enabled);
    EXPECT_EQ(tuned_arm->runtime.gather.chunk_bytes, 512ULL * 1024);
    EXPECT_EQ(tuned_arm->runtime.gather.chunks_per_block, 8u);
    EXPECT_EQ(tuned_arm->runtime.max_chunks_per_write, 32u);
    // 136.5 MiB * 50% / 2 rails = 34.125 MiB -> minus scratch, whole 4 MiB blocks -> 32 MiB.
    EXPECT_EQ(tuned_arm->runtime.gather.pool_bytes, 32ULL * 1024 * 1024);

    // 3. Env overrides take precedence without YAML (burst_chunks uses final 512 KiB chunk).
    std::map<std::string, std::string> env = {
        {"RIVUS_GATHER_WORKERS", "12"},
        {"RIVUS_POOL_CHUNKS", "16"},
        {"RIVUS_BURST_CHUNKS", "4"},
    };
    auto env_lookup = [&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    auto tuned_env = AutoTuneHardwareProfile(arm, env_lookup, {{0, 2}, {1, 2}, {2, 2}, {3, 2}});
    ASSERT_TRUE(tuned_env.has_value()) << tuned_env.status().message();
    EXPECT_EQ(tuned_env->runtime.gather.num_workers, 12u);
    EXPECT_EQ(tuned_env->runtime.gather.pool_bytes, 8ULL * 1024 * 1024);
    EXPECT_EQ(tuned_env->runtime.rate.burst_bytes, 4ULL * 512 * 1024);
    EXPECT_EQ(tuned_env->sources.at("RIVUS_GATHER_WORKERS"), SettingSource::kEnvironment);
    EXPECT_EQ(tuned_env->sources.at("RIVUS_POOL_CHUNKS"), SettingSource::kEnvironment);
    EXPECT_EQ(tuned_env->sources.at("RIVUS_BURST_CHUNKS"), SettingSource::kEnvironment);

    // 4. Empty topology (e.g. macOS / container without sysfs) succeeds with safe defaults.
    HardwareTopology empty;
    auto tuned_empty = AutoTuneHardwareProfile(empty, no_env);
    ASSERT_TRUE(tuned_empty.has_value()) << tuned_empty.status().message();
    EXPECT_EQ(tuned_empty->runtime.gather.num_workers, 4u);
    EXPECT_EQ(tuned_empty->runtime.gather.pool_bytes, 64ULL * 1024 * 1024);
    EXPECT_EQ(tuned_empty->sources.at("RIVUS_POOL_CHUNKS"), SettingSource::kDefault);
}

}  // namespace
}  // namespace rivus
