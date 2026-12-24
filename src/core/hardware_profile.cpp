#include "rivus/hardware_profile.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "core/constants.h"

#ifdef __linux__
#include <sched.h>
#endif

namespace rivus {
namespace {

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = kKiB * kKiB;
constexpr uint64_t kMaxPoolBytes = 64 * kMiB;
constexpr double kHighSpeedNicMinGbps = 100.0;
constexpr size_t kAutoTuneChunkBytes = 512ULL * kKiB;
constexpr size_t kAutoTuneMaxChunksPerWrite = 32;
constexpr size_t kAutoTuneAvx512Workers = 4;
constexpr size_t kAutoTuneScalarWorkers = 16;
constexpr size_t kReservedCoresPerRail = 2;
constexpr size_t kAutoTuneMinBlocksPerPool = 4;
constexpr size_t kAutoTuneMinBlockChunks = 2;
constexpr size_t kAutoTuneMaxBlockChunks = 8;

struct ResolvedParameters {
    size_t num_workers = 0;
    size_t chunk_bytes = 0;
    size_t llc_percent = 0;
    size_t max_chunks_per_write = 0;
    uint64_t rail_bandwidth_bytes_per_sec = 0;
    bool avx512_enabled = false;
    bool pin_cores = false;
    uint64_t qp_per_endpoint = 0;
    uint64_t rdma_workers_per_nic = 0;
    uint64_t rdma_slice_bytes = 0;
    size_t chunks_per_block = 0;
    size_t chunks_per_worker_task = 0;
    size_t burst_chunks = 0;
    uint64_t idle_spin_us = 0;
};

struct ParameterSpec {
    const char* key;
    const char* env;
    uint64_t default_value;
    uint64_t min_value;
    uint64_t max_value;
    uint64_t yaml_scale;
    uint64_t env_scale;
    bool is_bool;
    void (*assign)(ResolvedParameters&, uint64_t);
};

const HardwareProfile& DefaultProfile() {
    static const HardwareProfile defaults{};
    return defaults;
}

const std::vector<ParameterSpec>& ParameterSpecs() {
    static const std::vector<ParameterSpec> specs = [] {
        const auto& defaults = DefaultProfile();
        const auto& gather = defaults.runtime.gather;
        const auto& rate = defaults.runtime.rate;
        return std::vector<ParameterSpec>{
            {"gather_workers", "RIVUS_GATHER_WORKERS", gather.num_workers, 1, 256, 1, 1, false,
                [](ResolvedParameters& r, uint64_t v) { r.num_workers = static_cast<size_t>(v); }},
            {"chunk_kib", "RIVUS_CHUNK_KB", gather.chunk_bytes, kKiB, kMaxChunkBytes, kKiB, kKiB,
                false,
                [](ResolvedParameters& r, uint64_t v) { r.chunk_bytes = static_cast<size_t>(v); }},
            {"llc_percent", "RIVUS_LLC_PERCENT", defaults.llc_percent, 1, 100, 1, 1, false,
                [](ResolvedParameters& r, uint64_t v) { r.llc_percent = static_cast<size_t>(v); }},
            {"max_chunks_per_write", "RIVUS_WRITE_CHUNKS", defaults.runtime.max_chunks_per_write, 1,
                65536, 1, 1, false,
                [](ResolvedParameters& r, uint64_t v) {
                    r.max_chunks_per_write = static_cast<size_t>(v);
                }},
            {"rail_bandwidth_gb_s", "RIVUS_RAIL_BPS", rate.rail_bandwidth_bytes_per_sec, 1,
                1'000'000'000'000ULL, 1'000'000'000ULL, 1, false,
                [](ResolvedParameters& r, uint64_t v) { r.rail_bandwidth_bytes_per_sec = v; }},
            {"use_avx512", "RIVUS_USE_AVX512", gather.avx512_enabled ? 1ULL : 0ULL, 0, 1, 1, 1,
                true, [](ResolvedParameters& r, uint64_t v) { r.avx512_enabled = v != 0; }},
            {"pin_cores", "RIVUS_PIN_CORES", defaults.runtime.affinity.enabled ? 1ULL : 0ULL, 0, 1,
                1, 1, true, [](ResolvedParameters& r, uint64_t v) { r.pin_cores = v != 0; }},
            {"qp_per_endpoint", "MC_NUM_QP_PER_EP", defaults.qp_per_endpoint, 1, 255, 1, 1, false,
                [](ResolvedParameters& r, uint64_t v) { r.qp_per_endpoint = v; }},
            {"rdma_workers_per_nic", "MC_WORKERS_PER_CTX", defaults.rdma_workers_per_nic, 1, 8, 1,
                1, false, [](ResolvedParameters& r, uint64_t v) { r.rdma_workers_per_nic = v; }},
            {"rdma_slice_kib", "MC_SLICE_SIZE", defaults.rdma_slice_bytes, 1, kMaxChunkBytes, kKiB,
                1, false, [](ResolvedParameters& r, uint64_t v) { r.rdma_slice_bytes = v; }},
            {"chunks_per_block", "RIVUS_BLOCK_CHUNKS", gather.chunks_per_block, 1, 65536, 1, 1,
                false,
                [](ResolvedParameters& r, uint64_t v) {
                    r.chunks_per_block = static_cast<size_t>(v);
                }},
            {"chunks_per_worker_task", "RIVUS_GATHER_BATCH_CHUNKS", gather.chunks_per_worker_task,
                1, 65536, 1, 1, false,
                [](ResolvedParameters& r, uint64_t v) {
                    r.chunks_per_worker_task = static_cast<size_t>(v);
                }},
            {"burst_chunks", "RIVUS_BURST_CHUNKS", rate.burst_bytes / gather.chunk_bytes, 1, 65536,
                1, 1, false,
                [](ResolvedParameters& r, uint64_t v) { r.burst_chunks = static_cast<size_t>(v); }},
            {"idle_spin_us", "RIVUS_GATHER_SPIN_US", gather.idle_spin_us, 0, 1'000'000, 1, 1, false,
                [](ResolvedParameters& r, uint64_t v) { r.idle_spin_us = v; }},
        };
    }();
    return specs;
}

bool HasEnv(const EnvLookup& env_lookup, const char* name) {
    const char* value = env_lookup(name);
    return value != nullptr && *value != '\0';
}

std::string Trim(std::string s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

std::string StripInlineComment(const std::string& line) {
    bool in_single = false;
    bool in_double = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '\'' && !in_double) {
            in_single = !in_single;
        } else if (c == '"' && !in_single) {
            in_double = !in_double;
        } else if (c == '#' && !in_single && !in_double) {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string Unquote(std::string val) {
    val = Trim(std::move(val));
    if (val.size() >= 2 &&
        ((val.front() == '\'' && val.back() == '\'') ||
            (val.front() == '"' && val.back() == '"'))) {
        return val.substr(1, val.size() - 2);
    }
    return val;
}

Expected<std::pair<std::string, std::string>> SplitKeyValue(
    const std::string& trimmed, size_t line_no) {
    const auto colon = trimmed.find(':');
    if (colon == std::string::npos) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "expected key: value at line " + std::to_string(line_no));
    }
    return std::make_pair(Trim(trimmed.substr(0, colon)), Unquote(trimmed.substr(colon + 1)));
}

struct ParsedYaml {
    std::map<std::string, std::string> top_scalars;
    std::map<std::string, std::map<std::string, std::string>> sections;
};

Expected<ParsedYaml> ParseProfileYaml(const std::string& text) {
    ParsedYaml out;
    std::istringstream stream(text);
    std::string raw_line;
    std::string current_section;
    bool skipping_list = false;
    size_t list_indent = 0;
    size_t line_no = 0;

    while (std::getline(stream, raw_line)) {
        ++line_no;
        const std::string cleaned = StripInlineComment(raw_line);
        const std::string trimmed = Trim(cleaned);
        if (trimmed.empty()) continue;

        const size_t indent = cleaned.find_first_not_of(' ');
        if (indent == std::string::npos) continue;
        if (cleaned.find('\t') < indent) {
            return Status::Error(ErrorCode::kInvalidArgument,
                "tabs not allowed in YAML indentation at line " + std::to_string(line_no));
        }

        if (skipping_list) {
            if (indent > list_indent || (indent == list_indent && trimmed[0] == '-')) continue;
            skipping_list = false;
        }

        if (indent == 0) {
            auto kv = SplitKeyValue(trimmed, line_no);
            if (!kv) return kv.status();
            const auto& [key, val] = *kv;
            if (out.sections.count(key) || out.top_scalars.count(key)) {
                return Status::Error(ErrorCode::kInvalidArgument, "duplicate root field: " + key);
            }
            if (val.empty()) {
                current_section = key;
                out.sections[key] = {};
            } else {
                current_section.clear();
                out.top_scalars[key] = val;
            }
            continue;
        }

        if (current_section.empty()) {
            return Status::Error(ErrorCode::kInvalidArgument,
                "unexpected indentation at line " + std::to_string(line_no));
        }
        if (trimmed[0] == '-') continue;

        auto kv = SplitKeyValue(trimmed, line_no);
        if (!kv) return kv.status();
        const auto& [key, val] = *kv;
        auto& sec = out.sections[current_section];
        if (sec.count(key)) {
            return Status::Error(
                ErrorCode::kInvalidArgument, current_section + ": duplicate field " + key);
        }
        sec[key] = val;
        if (val.empty()) {
            skipping_list = true;
            list_indent = indent;
        }
    }
    return out;
}

template <typename Map>
Status CheckKnownKeys(
    const Map& mapping, const std::set<std::string>& known, const std::string& where) {
    for (const auto& [key, _] : mapping) {
        if (!known.count(key)) {
            return Status::Error(ErrorCode::kInvalidArgument, where + ": unknown field " + key);
        }
    }
    return Status::Ok();
}

Expected<uint64_t> ParseNumber(const std::string& value, uint64_t scale, uint64_t min_val,
    uint64_t max_val, const std::string& name) {
    size_t end = 0;
    long double parsed = 0.0L;
    try {
        parsed = std::stold(value, &end) * static_cast<long double>(scale);
    } catch (const std::exception&) {
        return Status::Error(ErrorCode::kInvalidArgument, name + " must be numeric, got " + value);
    }
    if (end != value.size() || !std::isfinite(parsed) ||
        parsed < static_cast<long double>(min_val) || parsed > static_cast<long double>(max_val) ||
        std::fabs(std::round(parsed) - parsed) > 0.000001L) {
        return Status::Error(ErrorCode::kInvalidArgument, name + " has an invalid value: " + value);
    }
    return static_cast<uint64_t>(std::round(parsed));
}

Expected<bool> ParseBool(const std::string& value, const std::string& name) {
    if (value == "true" || value == "True" || value == "1") return true;
    if (value == "false" || value == "False" || value == "0") return false;
    return Status::Error(ErrorCode::kInvalidArgument, name + " must be boolean, got " + value);
}

Expected<double> ParseDouble(const std::string& value, const std::string& name) {
    size_t end = 0;
    double parsed = 0.0;
    try {
        parsed = std::stod(value, &end);
    } catch (const std::exception&) {
        return Status::Error(ErrorCode::kInvalidArgument, name + " must be numeric, got " + value);
    }
    if (end != value.size() || !std::isfinite(parsed) || parsed <= 0.0) {
        return Status::Error(ErrorCode::kInvalidArgument, name + " has an invalid value: " + value);
    }
    return parsed;
}

Status FilterMatchingNics(
    const std::map<std::string, std::string>& expected_hw, HardwareTopology& topology) {
    std::optional<double> expected_link_gbps;
    if (auto it = expected_hw.find("nic_link_gbps"); it != expected_hw.end()) {
        auto parsed_gbps = ParseDouble(it->second, "hardware.nic_link_gbps");
        if (!parsed_gbps) return parsed_gbps.status();
        expected_link_gbps = *parsed_gbps;
    }
    const auto layer_it = expected_hw.find("nic_link_layer");
    topology.nics.erase(
        std::remove_if(topology.nics.begin(), topology.nics.end(),
            [&](const NicTopology& nic) {
                if (expected_link_gbps && nic.link_gbps != *expected_link_gbps) {
                    return true;
                }
                if (layer_it != expected_hw.end() && nic.link_layer != layer_it->second) {
                    return true;
                }
                return false;
            }),
        topology.nics.end());
    return Status::Ok();
}

Status ValidateHardware(
    const std::map<std::string, std::string>& expected, const HardwareTopology& topology) {
    static const std::set<std::string> kKnownHardwareKeys{"cpu_model", "gpu_model", "numa_nodes",
        "llc_mib_per_numa", "rails_per_numa", "nic_link_gbps", "nic_link_layer", "notes"};
    if (Status s = CheckKnownKeys(expected, kKnownHardwareKeys, "hardware"); !s.ok()) return s;

    auto check_substr = [&](const std::string& key, const std::string& actual) -> Status {
        const auto it = expected.find(key);
        if (it != expected.end() && actual.find(it->second) == std::string::npos) {
            return Status::Error(
                ErrorCode::kInvalidArgument, "hardware." + key + " mismatch: found " + actual);
        }
        return Status::Ok();
    };
    if (Status s = check_substr("cpu_model", topology.cpu_model); !s.ok()) return s;
    if (Status s = check_substr("gpu_model", topology.gpu_model); !s.ok()) return s;

    std::map<int, size_t> rails_per_node;
    for (const auto& nic : topology.nics) {
        if (nic.numa_node < 0) {
            return Status::Error(
                ErrorCode::kInvalidArgument, "NIC " + nic.name + " has no NUMA node");
        }
        ++rails_per_node[nic.numa_node];
    }
    if (rails_per_node.empty()) {
        return Status::Error(ErrorCode::kInvalidArgument, "no active RDMA NIC found");
    }
    if (auto it = expected.find("numa_nodes"); it != expected.end()) {
        auto parsed = ParseNumber(it->second, 1, 1, 1024, "hardware.numa_nodes");
        if (!parsed) return parsed.status();
        if (rails_per_node.size() != *parsed) {
            return Status::Error(ErrorCode::kInvalidArgument, "hardware.numa_nodes mismatch");
        }
    }

    std::optional<uint64_t> expected_rails_per_numa;
    if (auto it = expected.find("rails_per_numa"); it != expected.end()) {
        auto parsed = ParseNumber(it->second, 1, 1, 1024, "hardware.rails_per_numa");
        if (!parsed) return parsed.status();
        expected_rails_per_numa = *parsed;
    }
    std::optional<uint64_t> expected_llc_bytes;
    if (auto it = expected.find("llc_mib_per_numa"); it != expected.end()) {
        auto parsed = ParseNumber(it->second, kMiB, kMiB, 1024 * kMiB, "hardware.llc_mib_per_numa");
        if (!parsed) return parsed.status();
        expected_llc_bytes = *parsed;
    }

    for (const auto& [node, count] : rails_per_node) {
        if (expected_rails_per_numa && count != *expected_rails_per_numa) {
            return Status::Error(ErrorCode::kInvalidArgument,
                "hardware.rails_per_numa mismatch on node " + std::to_string(node));
        }
        const auto llc = topology.llc_bytes.find(node);
        if (llc == topology.llc_bytes.end()) {
            return Status::Error(ErrorCode::kInvalidArgument, "cannot read CPU LLC size");
        }
        if (expected_llc_bytes && llc->second != *expected_llc_bytes) {
            return Status::Error(ErrorCode::kInvalidArgument, "hardware.llc_mib_per_numa mismatch");
        }
    }
    return Status::Ok();
}

Expected<uint64_t> ParseParamValue(
    const ParameterSpec& spec, const std::string& raw, uint64_t scale, const char* name) {
    if (spec.is_bool) {
        auto parsed = ParseBool(raw, name);
        if (!parsed) return parsed.status();
        return *parsed ? 1ULL : 0ULL;
    }
    return ParseNumber(raw, scale, spec.min_value, spec.max_value, name);
}

Expected<ResolvedParameters> ResolveParameters(
    const std::map<std::string, std::string>& yaml_values, const EnvLookup& env_lookup,
    HardwareProfile& profile) {
    ResolvedParameters resolved;
    for (const auto& p : ParameterSpecs()) {
        uint64_t value = p.default_value;
        const auto val_it = yaml_values.find(p.key);
        if (val_it != yaml_values.end()) {
            auto parsed = ParseParamValue(p, val_it->second, p.yaml_scale, p.key);
            if (!parsed) return parsed.status();
            value = *parsed;
        }
        const bool from_env = HasEnv(env_lookup, p.env);
        if (from_env) {
            auto parsed = ParseParamValue(p, env_lookup(p.env), p.env_scale, p.env);
            if (!parsed) return parsed.status();
            value = *parsed;
        }
        p.assign(resolved, value);
        profile.sources[p.env] = from_env   ? SettingSource::kEnvironment
            : (val_it != yaml_values.end()) ? SettingSource::kYaml
                                            : SettingSource::kDefault;
    }
    return resolved;
}

Status ConfigureGatherPool(const std::map<std::string, std::string>& yaml_values,
    const HardwareTopology& topology, const EnvLookup& env_lookup, HardwareProfile& profile) {
    auto& rt = profile.runtime;
    const auto pool_it = yaml_values.find("pool_mib");
    const bool from_env = HasEnv(env_lookup, "RIVUS_POOL_CHUNKS");
    uint64_t chunks = 0;
    if (from_env) {
        auto parsed_chunks = ParseNumber(env_lookup("RIVUS_POOL_CHUNKS"), 1, 1,
            kMaxPoolBytes / rt.gather.chunk_bytes, "RIVUS_POOL_CHUNKS");
        if (!parsed_chunks) return parsed_chunks.status();
        chunks = *parsed_chunks;
    } else {
        uint64_t pool_bytes = DefaultProfile().runtime.gather.pool_bytes;
        if (pool_it != yaml_values.end()) {
            auto parsed_pool = ParseNumber(pool_it->second, kMiB, 1, kMaxPoolBytes, pool_it->first);
            if (!parsed_pool) return parsed_pool.status();
            pool_bytes = *parsed_pool;
        }
        if (pool_bytes % rt.gather.chunk_bytes != 0) {
            return Status::Error(ErrorCode::kInvalidArgument, "pool_mib must contain whole chunks");
        }
        chunks = pool_bytes / rt.gather.chunk_bytes;
    }
    if (chunks == 0) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "gather buffer pool is smaller than one chunk");
    }

    rt.gather.pool_bytes = static_cast<size_t>(chunks) * rt.gather.chunk_bytes;
    rt.gather.chunks_per_block = std::min(rt.gather.chunks_per_block, static_cast<size_t>(chunks));
    profile.sources["RIVUS_POOL_CHUNKS"] = from_env ? SettingSource::kEnvironment
        : (pool_it != yaml_values.end())            ? SettingSource::kYaml
                                                    : SettingSource::kDefault;

    const uint64_t scratch_stride = ScratchStrideBytes(rt.max_layers);
    const uint64_t scratch_bytes = rt.max_sessions_per_rail * scratch_stride;
    const uint64_t block_bytes =
        static_cast<uint64_t>(rt.gather.chunks_per_block) * rt.gather.chunk_bytes;
    const uint64_t min_required = scratch_bytes + block_bytes;
    uint64_t max_pool_bytes = rt.gather.pool_bytes;
    for (const auto& [node, llc] : topology.llc_bytes) {
        const auto rail_count = std::count_if(topology.nics.begin(), topology.nics.end(),
            [node](const NicTopology& nic) { return nic.numa_node == node; });
        if (rail_count == 0) continue;
        const uint64_t budget = static_cast<uint64_t>(llc) * profile.llc_percent / 100 /
            static_cast<uint64_t>(rail_count);
        if (budget < min_required) {
            return Status::Error(ErrorCode::kInvalidArgument,
                "LLC budget cannot hold one gather buffer block plus control scratch");
        }
        const uint64_t pool_budget = ((budget - scratch_bytes) / block_bytes) * block_bytes;
        max_pool_bytes = std::min(max_pool_bytes, pool_budget);
    }
    rt.gather.pool_bytes = static_cast<size_t>(max_pool_bytes);
    return Status::Ok();
}

Expected<std::map<std::string, int>> ParseCpuOverrides(const char* value, const std::string& name) {
    std::map<std::string, int> result;
    if (!value || !*value) return result;
    std::istringstream input(value);
    for (std::string item; std::getline(input, item, ';');) {
        const auto eq = item.find('=');
        if (eq == std::string::npos || eq == 0) {
            return Status::Error(ErrorCode::kInvalidArgument, name + ": expected NIC=CPU;NIC=CPU");
        }
        const std::string nic = item.substr(0, eq);
        if (result.count(nic)) {
            return Status::Error(ErrorCode::kInvalidArgument, name + ": duplicate NIC " + nic);
        }
        auto parsed = ParseNumber(item.substr(eq + 1), 1, 0, 1048575, name);
        if (!parsed) return parsed.status();
        result[nic] = static_cast<int>(*parsed);
    }
    return result;
}

Status PlanRailCpus(HardwareProfile& profile, const HardwareTopology& topology,
    size_t reserved_cores, const EnvLookup& env_lookup) {
    if (profile.rdma_workers_per_nic != 1) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "pin_cores requires rdma_workers_per_nic: 1");
    }
    auto runner_ov = ParseCpuOverrides(env_lookup("RIVUS_RUNNER_CPU_MAP"), "RIVUS_RUNNER_CPU_MAP");
    if (!runner_ov) return runner_ov.status();
    auto rdma_ov =
        ParseCpuOverrides(env_lookup("MC_RDMA_WORKER_CPU_MAP"), "MC_RDMA_WORKER_CPU_MAP");
    if (!rdma_ov) return rdma_ov.status();

    std::map<int, std::vector<CpuCoreTopology>> cores;
    std::map<int, std::vector<NicTopology>> nics;
    for (const auto& core : topology.cores) cores[core.numa_node].push_back(core);
    for (const auto& nic : topology.nics) nics[nic.numa_node].push_back(nic);

    const size_t num_workers = profile.runtime.gather.num_workers;
    for (auto& [node, node_nics] : nics) {
        auto& node_cores = cores[node];
        if (node_cores.empty()) continue;
        for (size_t rail = 0; rail < node_nics.size(); ++rail) {
            const size_t begin = node_cores.size() * rail / node_nics.size();
            const size_t end = node_cores.size() * (rail + 1) / node_nics.size();
            if (end - begin < num_workers + reserved_cores + 1) {
                return Status::Error(ErrorCode::kInvalidArgument,
                    "not enough physical CPU cores on NUMA " + std::to_string(node) + " for " +
                        node_nics[rail].name);
            }

            RailCpuPlan plan;
            plan.nic = node_nics[rail].name;
            plan.numa_node = node;
            for (size_t i = begin; i < begin + num_workers; ++i) {
                plan.gather_cpus.push_back(node_cores[i].cpus.front());
            }
            const auto& runner_core = node_cores[begin + num_workers];
            plan.runner_cpu = runner_core.cpus.front();
            if (runner_core.cpus.size() > 1) {
                plan.rdma_cpu = runner_core.cpus[1];
            } else if (end - begin < num_workers + reserved_cores + 2) {
                return Status::Error(
                    ErrorCode::kInvalidArgument, "need another physical CPU for RDMA without SMT");
            } else {
                plan.rdma_cpu = node_cores[begin + num_workers + 1].cpus.front();
            }
            for (size_t i = end - reserved_cores; i < end; ++i) {
                plan.inference_cpus.insert(plan.inference_cpus.end(), node_cores[i].cpus.begin(),
                    node_cores[i].cpus.end());
            }

            auto consume_override = [&](std::map<std::string, int>& overrides, int& dst_cpu) {
                if (auto it = overrides.find(plan.nic); it != overrides.end()) {
                    dst_cpu = it->second;
                    overrides.erase(it);
                }
            };
            consume_override(*runner_ov, plan.runner_cpu);
            consume_override(*rdma_ov, plan.rdma_cpu);

            std::set<int> available;
            for (size_t i = begin + num_workers; i < end - reserved_cores; ++i) {
                available.insert(node_cores[i].cpus.begin(), node_cores[i].cpus.end());
            }
            if (!available.count(plan.runner_cpu) || !available.count(plan.rdma_cpu) ||
                plan.runner_cpu == plan.rdma_cpu) {
                return Status::Error(ErrorCode::kInvalidArgument,
                    "CPU override conflicts with rail plan for " + plan.nic);
            }
            profile.runtime.affinity.rail_cpu_plans.push_back(std::move(plan));
        }
    }

    if (profile.runtime.affinity.rail_cpu_plans.empty()) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "no allowed CPUs on active NIC NUMA nodes");
    }
    for (const auto* ov : {&*runner_ov, &*rdma_ov}) {
        for (const auto& [nic_name, _] : *ov) {
            if (std::none_of(topology.nics.begin(), topology.nics.end(),
                    [&](const auto& nic) { return nic.name == nic_name; })) {
                return Status::Error(
                    ErrorCode::kInvalidArgument, "CPU override names an unknown NIC: " + nic_name);
            }
        }
    }

    profile.sources["RIVUS_RUNNER_CPU_MAP"] = HasEnv(env_lookup, "RIVUS_RUNNER_CPU_MAP")
        ? SettingSource::kEnvironment
        : SettingSource::kTopology;
    profile.sources["MC_RDMA_WORKER_CPU_MAP"] = HasEnv(env_lookup, "MC_RDMA_WORKER_CPU_MAP")
        ? SettingSource::kEnvironment
        : SettingSource::kTopology;
    return Status::Ok();
}

#ifdef __linux__
std::string Join(const std::vector<std::string>& values, char delimiter) {
    std::string result;
    for (const auto& value : values) {
        if (!result.empty()) result += delimiter;
        result += value;
    }
    return result;
}

std::string ReadLine(const std::filesystem::path& path) {
    std::ifstream input(path);
    std::string value;
    std::getline(input, value);
    return value;
}

std::string DetectCpuModel() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string hardware;
    std::string implementer;
    std::string part;
    for (std::string line; std::getline(cpuinfo, line);) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = Trim(line.substr(0, colon));
        const std::string val = Trim(line.substr(colon + 1));
        if (key == "model name" && !val.empty()) return val;
        if (key == "Hardware" && hardware.empty() && !val.empty()) hardware = val;
        if (key == "CPU implementer" && implementer.empty() && !val.empty()) implementer = val;
        if (key == "CPU part" && part.empty() && !val.empty()) part = val;
    }
    if (!hardware.empty()) return hardware;
    if (!implementer.empty() && !part.empty()) return "arm64:" + implementer + ":" + part;
    return {};
}

bool DetectCpuHasAvx512() {
#if defined(__x86_64__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    for (std::string line; std::getline(cpuinfo, line);) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        if (Trim(line.substr(0, colon)) != "flags") continue;
        std::istringstream tokens(line.substr(colon + 1));
        for (std::string flag; tokens >> flag;) {
            if (flag == "avx512f") return true;
        }
        return false;
    }
#endif
    return false;
}

void DetectCpuTopology(HardwareTopology& topology) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;

    std::map<std::tuple<int, int, int>, CpuCoreTopology> cores;
    // Deduplicate L3 domains by (numa_node, shared_cpu_list) so multi-CCD/cluster CPUs sum all
    // slices.
    std::map<int, std::map<std::string, size_t>> llc_domains;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        const auto root =
            std::filesystem::path("/sys/devices/system/cpu") / ("cpu" + std::to_string(cpu));
        if (!std::filesystem::exists(root)) continue;

        int node = -1;
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            const auto name = entry.path().filename().string();
            if (name.rfind("node", 0) != 0) continue;
            try {
                node = std::stoi(name.substr(4));
            } catch (const std::exception&) {
            }
        }
        if (node < 0) continue;

        if (CPU_ISSET(cpu, &allowed)) {
            try {
                const int pkg = std::stoi(ReadLine(root / "topology/physical_package_id"));
                const int core_id = std::stoi(ReadLine(root / "topology/core_id"));
                auto& group = cores[{node, pkg, core_id}];
                group.numa_node = node;
                group.package_id = pkg;
                group.core_id = core_id;
                group.cpus.push_back(cpu);
            } catch (const std::exception&) {
            }
        }

        if (std::filesystem::exists(root / "cache")) {
            for (const auto& cache : std::filesystem::directory_iterator(root / "cache")) {
                if (ReadLine(cache.path() / "level") != "3") continue;
                const std::string size_str = ReadLine(cache.path() / "size");
                if (size_str.empty()) continue;
                try {
                    const uint64_t mult =
                        size_str.back() == 'K' ? kKiB : (size_str.back() == 'M' ? kMiB : 1ULL);
                    const size_t bytes = static_cast<size_t>(std::stoull(size_str) * mult);
                    if (bytes == 0) continue;
                    std::string shared = Trim(ReadLine(cache.path() / "shared_cpu_list"));
                    if (shared.empty()) shared = "node" + std::to_string(node);
                    auto& dom = llc_domains[node][shared];
                    dom = std::max(dom, bytes);
                } catch (const std::exception&) {
                }
            }
        }
    }
    for (const auto& [node, domains] : llc_domains) {
        size_t total = 0;
        for (const auto& [_, bytes] : domains) total += bytes;
        if (total > 0) topology.llc_bytes[node] = total;
    }
    for (auto& [_, core] : cores) {
        topology.cores.push_back(std::move(core));
    }
}

void DetectRdmaNics(HardwareTopology& topology) {
    const std::filesystem::path ib("/sys/class/infiniband");
    if (!std::filesystem::exists(ib)) return;
    std::vector<std::filesystem::path> devices;
    for (const auto& nic : std::filesystem::directory_iterator(ib)) {
        devices.push_back(nic.path());
    }
    std::sort(devices.begin(), devices.end());
    for (const auto& nic : devices) {
        const auto port = nic / "ports/1";
        if (ReadLine(port / "state").find("ACTIVE") == std::string::npos) continue;
        try {
            topology.nics.push_back({
                nic.filename().string(),
                std::stoi(ReadLine(nic / "device/numa_node")),
                std::stod(ReadLine(port / "rate")),
                ReadLine(port / "link_layer"),
            });
        } catch (const std::exception&) {
        }
    }
}

std::string DetectGpuModels() {
    const std::filesystem::path gpus("/proc/driver/nvidia/gpus");
    if (!std::filesystem::exists(gpus)) return {};
    std::set<std::string> models;
    for (const auto& gpu : std::filesystem::directory_iterator(gpus)) {
        std::ifstream info(gpu.path() / "information");
        for (std::string line; std::getline(info, line);) {
            if (line.rfind("Model:", 0) == 0) models.insert(Trim(line));
        }
    }
    return Join({models.begin(), models.end()}, ',');
}
#endif

void ApplyResolvedParameters(const ResolvedParameters& resolved, HardwareProfile& profile) {
    auto& rt = profile.runtime;
    rt.gather.num_workers = resolved.num_workers;
    rt.gather.chunk_bytes = resolved.chunk_bytes;
    rt.gather.chunks_per_block = resolved.chunks_per_block;
    rt.gather.chunks_per_worker_task = resolved.chunks_per_worker_task;
    rt.gather.idle_spin_us = resolved.idle_spin_us;
    rt.gather.avx512_enabled = resolved.avx512_enabled;
    rt.max_chunks_per_write = resolved.max_chunks_per_write;
    rt.rate.rail_bandwidth_bytes_per_sec = resolved.rail_bandwidth_bytes_per_sec;
    rt.rate.burst_bytes = resolved.burst_chunks * rt.gather.chunk_bytes;
    rt.affinity.enabled = resolved.pin_cores;

    profile.llc_percent = resolved.llc_percent;
    profile.qp_per_endpoint = resolved.qp_per_endpoint;
    profile.rdma_workers_per_nic = resolved.rdma_workers_per_nic;
    profile.rdma_slice_bytes = resolved.rdma_slice_bytes;
}

}  // namespace

HardwareTopology DetectHardwareTopology() {
    HardwareTopology topology;
#ifdef __linux__
    topology.cpu_model = DetectCpuModel();
    topology.cpu_has_avx512 = DetectCpuHasAvx512();
    DetectCpuTopology(topology);
    DetectRdmaNics(topology);
    topology.gpu_model = DetectGpuModels();
#endif
    return topology;
}

Expected<HardwareProfile> LoadHardwareProfileFromString(const std::string& yaml_content,
    const std::string& source_name, const HardwareTopology& detected_topology,
    const EnvLookup& env_lookup_arg) {
    const EnvLookup env_lookup =
        env_lookup_arg ? env_lookup_arg : EnvLookup([](const char* k) { return std::getenv(k); });

    auto parsed = ParseProfileYaml(yaml_content);
    if (!parsed) return parsed.status();

    static const std::set<std::string> kRootKnown{
        "version", "hardware", "parameters", "validation"};
    if (Status s = CheckKnownKeys(parsed->top_scalars, kRootKnown, "root"); !s.ok()) return s;
    if (Status s = CheckKnownKeys(parsed->sections, kRootKnown, "root"); !s.ok()) return s;

    const auto ver_it = parsed->top_scalars.find("version");
    if (ver_it == parsed->top_scalars.end() || ver_it->second != "1") {
        return Status::Error(ErrorCode::kInvalidArgument, "version must be 1");
    }
    const auto hw_it = parsed->sections.find("hardware");
    const auto param_it = parsed->sections.find("parameters");
    if (hw_it == parsed->sections.end() || param_it == parsed->sections.end()) {
        return Status::Error(
            ErrorCode::kInvalidArgument, "hardware and parameters sections are required");
    }

    HardwareTopology topology = detected_topology;
    if (Status s = FilterMatchingNics(hw_it->second, topology); !s.ok()) return s;
    if (Status s = ValidateHardware(hw_it->second, topology); !s.ok()) return s;

    const auto& values = param_it->second;
    std::set<std::string> known_params{"pool_mib", "inference_cores_per_rail"};
    for (const auto& p : ParameterSpecs()) known_params.insert(p.key);
    if (Status s = CheckKnownKeys(values, known_params, "parameters"); !s.ok()) return s;

    HardwareProfile profile;
    profile.path = source_name;
    profile.matched_nics = topology.nics;

    auto resolved = ResolveParameters(values, env_lookup, profile);
    if (!resolved) return resolved.status();
    ApplyResolvedParameters(*resolved, profile);
    auto& rt = profile.runtime;

    if (Status s = ConfigureGatherPool(values, topology, env_lookup, profile); !s.ok()) {
        return s;
    }

    size_t reserved_cores = 1;
    if (auto it = values.find("inference_cores_per_rail"); it != values.end()) {
        auto parsed_res = ParseNumber(it->second, 1, 0, 32, "inference_cores_per_rail");
        if (!parsed_res) return parsed_res.status();
        reserved_cores = static_cast<size_t>(*parsed_res);
    }
    if (rt.affinity.enabled) {
        if (Status s = PlanRailCpus(profile, topology, reserved_cores, env_lookup); !s.ok()) {
            return s;
        }
    }
    return profile;
}

Expected<HardwareProfile> LoadHardwareProfile(
    const std::string& path, const HardwareTopology& topology, const EnvLookup& env_lookup) {
    std::ifstream input(path);
    if (!input) {
        return Status::Error(ErrorCode::kNotFound, "failed to open hardware profile: " + path);
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return LoadHardwareProfileFromString(buffer.str(), path, topology, env_lookup);
}

Expected<HardwareProfile> AutoTuneHardwareProfile(const HardwareTopology& topology,
    const EnvLookup& env_lookup_arg, const std::map<int, size_t>& rails_per_numa) {
    const EnvLookup env_lookup =
        env_lookup_arg ? env_lookup_arg : EnvLookup([](const char* k) { return std::getenv(k); });

    HardwareProfile profile;
    profile.path = "<auto>";

    const std::map<std::string, std::string> empty_yaml;
    auto resolved = ResolveParameters(empty_yaml, env_lookup, profile);
    if (!resolved) return resolved.status();
    ApplyResolvedParameters(*resolved, profile);
    auto& rt = profile.runtime;

    // Prefer >=100G RDMA NICs, then rails_per_numa, else 1 rail per NUMA node.
    std::map<int, size_t> rails_per_node;
    const bool has_high_speed_nic =
        std::any_of(topology.nics.begin(), topology.nics.end(), [](const NicTopology& nic) {
            return nic.numa_node >= 0 && nic.link_gbps >= kHighSpeedNicMinGbps;
        });
    for (const auto& nic : topology.nics) {
        if (nic.numa_node < 0) continue;
        if (has_high_speed_nic && nic.link_gbps > 0.0 && nic.link_gbps < kHighSpeedNicMinGbps) {
            continue;
        }
        profile.matched_nics.push_back(nic);
        ++rails_per_node[nic.numa_node];
    }
    if (rails_per_node.empty()) {
        for (const auto& [node, count] : rails_per_numa) {
            if (node >= 0 && count > 0) rails_per_node[node] = count;
        }
    }
    if (rails_per_node.empty()) {
        for (const auto& [node, _] : topology.llc_bytes) {
            if (node >= 0) rails_per_node[node] = 1;
        }
    }

    const bool has_topology = !topology.llc_bytes.empty() || !topology.cores.empty();
    if (!HasEnv(env_lookup, "RIVUS_USE_AVX512") && topology.cpu_has_avx512) {
        rt.gather.avx512_enabled = true;
        profile.sources["RIVUS_USE_AVX512"] = SettingSource::kTopology;
    }

    // Finer chunks improve LLC pipeline depth while coalescing avoids extra WQE overhead.
    if (!HasEnv(env_lookup, "RIVUS_CHUNK_KB") && has_topology) {
        rt.gather.chunk_bytes = kAutoTuneChunkBytes;
        profile.sources["RIVUS_CHUNK_KB"] = SettingSource::kTopology;
    }
    if (!HasEnv(env_lookup, "RIVUS_WRITE_CHUNKS") && has_topology) {
        rt.max_chunks_per_write = kAutoTuneMaxChunksPerWrite;
        profile.sources["RIVUS_WRITE_CHUNKS"] = SettingSource::kTopology;
    }

    // AVX-512 saturates a rail at 4 workers; non-AVX-512/ARM benefits from up to 16.
    if (!HasEnv(env_lookup, "RIVUS_GATHER_WORKERS") && !topology.cores.empty() &&
        !rails_per_node.empty()) {
        std::map<int, size_t> cores_per_node;
        for (const auto& core : topology.cores) {
            if (core.numa_node >= 0) ++cores_per_node[core.numa_node];
        }
        size_t min_cores_per_rail = std::numeric_limits<size_t>::max();
        for (const auto& [node, rail_count] : rails_per_node) {
            auto it = cores_per_node.find(node);
            if (it == cores_per_node.end() || it->second == 0) continue;
            min_cores_per_rail = std::min(min_cores_per_rail, it->second / rail_count);
        }
        if (min_cores_per_rail != std::numeric_limits<size_t>::max()) {
            const size_t target =
                topology.cpu_has_avx512 ? kAutoTuneAvx512Workers : kAutoTuneScalarWorkers;
            const size_t usable = min_cores_per_rail > kReservedCoresPerRail
                ? (min_cores_per_rail - kReservedCoresPerRail)
                : 1u;
            rt.gather.num_workers = std::max<size_t>(1u, std::min(target, usable));
            profile.sources["RIVUS_GATHER_WORKERS"] = SettingSource::kTopology;
        }
    }

    // Bound GatherBufferPool to the per-rail LLC budget.
    if (HasEnv(env_lookup, "RIVUS_POOL_CHUNKS")) {
        auto parsed_chunks = ParseNumber(env_lookup("RIVUS_POOL_CHUNKS"), 1, 1,
            kMaxPoolBytes / rt.gather.chunk_bytes, "RIVUS_POOL_CHUNKS");
        if (!parsed_chunks) return parsed_chunks.status();
        const size_t chunks = static_cast<size_t>(*parsed_chunks);
        rt.gather.pool_bytes = chunks * rt.gather.chunk_bytes;
        rt.gather.chunks_per_block = std::min(rt.gather.chunks_per_block, chunks);
        profile.sources["RIVUS_POOL_CHUNKS"] = SettingSource::kEnvironment;
    } else if (!topology.llc_bytes.empty() && !rails_per_node.empty()) {
        const uint64_t scratch_bytes = rt.max_sessions_per_rail * ScratchStrideBytes(rt.max_layers);
        uint64_t min_usable_bytes = kMaxPoolBytes;
        bool bounded = false;
        for (const auto& [node, rail_count] : rails_per_node) {
            auto llc_it = topology.llc_bytes.find(node);
            if (llc_it == topology.llc_bytes.end() || llc_it->second == 0) continue;
            const uint64_t budget = static_cast<uint64_t>(llc_it->second) * profile.llc_percent /
                100 / static_cast<uint64_t>(rail_count);
            const uint64_t usable = budget > scratch_bytes ? (budget - scratch_bytes) : 0ULL;
            min_usable_bytes = std::min(min_usable_bytes, usable);
            bounded = true;
        }
        if (bounded) {
            const size_t raw_chunks =
                std::max<size_t>(1u, static_cast<size_t>(min_usable_bytes / rt.gather.chunk_bytes));
            if (!HasEnv(env_lookup, "RIVUS_BLOCK_CHUNKS")) {
                rt.gather.chunks_per_block = raw_chunks >= kAutoTuneMinBlocksPerPool
                    ? std::clamp(raw_chunks / kAutoTuneMinBlocksPerPool, kAutoTuneMinBlockChunks,
                          kAutoTuneMaxBlockChunks)
                    : 1u;
                profile.sources["RIVUS_BLOCK_CHUNKS"] = SettingSource::kTopology;
            }
            const size_t cpb = std::min(rt.gather.chunks_per_block, raw_chunks);
            rt.gather.chunks_per_block = cpb;
            const size_t aligned_chunks = (raw_chunks / cpb) * cpb;
            rt.gather.pool_bytes = std::min<size_t>(
                static_cast<size_t>(kMaxPoolBytes), aligned_chunks * rt.gather.chunk_bytes);
            profile.sources["RIVUS_POOL_CHUNKS"] = SettingSource::kTopology;
        } else {
            profile.sources["RIVUS_POOL_CHUNKS"] = SettingSource::kDefault;
        }
    } else {
        profile.sources["RIVUS_POOL_CHUNKS"] = SettingSource::kDefault;
    }

    // Recompute burst_bytes against final chunk_bytes and cover at least one coalesced block.
    rt.rate.burst_bytes = resolved->burst_chunks * rt.gather.chunk_bytes;
    if (!HasEnv(env_lookup, "RIVUS_BURST_CHUNKS")) {
        const size_t block_bytes = rt.gather.chunks_per_block * rt.gather.chunk_bytes;
        if (block_bytes > rt.rate.burst_bytes) {
            rt.rate.burst_bytes = block_bytes;
            profile.sources["RIVUS_BURST_CHUNKS"] = SettingSource::kTopology;
        }
    }

    if (rt.affinity.enabled && !profile.matched_nics.empty()) {
        HardwareTopology filtered_topo = topology;
        filtered_topo.nics = profile.matched_nics;
        if (Status s = PlanRailCpus(profile, filtered_topo, /*reserved_cores=*/1, env_lookup);
            !s.ok()) {
            return s;
        }
    }
    return profile;
}

void ApplyMooncakeTransferEnv(const HardwareProfile& profile, bool overwrite) {
    const int ov = overwrite ? 1 : 0;
    setenv("MC_NUM_QP_PER_EP", std::to_string(profile.qp_per_endpoint).c_str(), ov);
    setenv("MC_WORKERS_PER_CTX", std::to_string(profile.rdma_workers_per_nic).c_str(), ov);
    setenv("MC_SLICE_SIZE", std::to_string(profile.rdma_slice_bytes).c_str(), ov);
}

}  // namespace rivus
