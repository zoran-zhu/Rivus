#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "rivus/hardware_profile.h"
#include "rivus/protocol.h"
#include "rivus/rpc_server.h"
#include "rivus/status.h"
#include "rivus/transfer_backend.h"
#include "rivus/transport_runtime.h"

#ifdef RIVUS_WITH_MOONCAKE_TRANSFER
#include "rivus/backends/mooncake_transfer.h"
#endif

#ifdef RIVUS_WITH_ASCEND_URMA
#include "rivus/backends/ascend_urma.h"
#endif

namespace py = pybind11;

namespace {

struct RivusCppError : std::runtime_error {
    rivus::ErrorCode code;
    RivusCppError(rivus::ErrorCode c, const std::string& msg)
        : std::runtime_error(std::string(rivus::ErrorCodeToString(c)) + ": " + msg), code(c) {}
};

void ThrowIfError(const rivus::Status& status) {
    if (!status.ok()) {
        throw RivusCppError(status.code(), status.message());
    }
}

template <typename T>
T UnwrapOrThrow(rivus::Expected<T> expected) {
    if (!expected) ThrowIfError(expected.status());
    return std::move(expected).value();
}

std::vector<rivus::TransferRange> PackTransferRanges(const std::vector<uint64_t>& src_addrs,
    const std::vector<uint64_t>& dst_addrs, const std::vector<uint64_t>& sizes) {
    if (src_addrs.size() != dst_addrs.size() || src_addrs.size() != sizes.size()) {
        throw std::invalid_argument("src_addrs, dst_addrs, and sizes must have equal length");
    }
    std::vector<rivus::TransferRange> ranges;
    ranges.reserve(src_addrs.size());
    for (size_t i = 0; i < src_addrs.size(); ++i) {
        ranges.push_back({src_addrs[i], dst_addrs[i], sizes[i]});
    }
    return ranges;
}

}  // namespace

PYBIND11_MODULE(_C, m) {
    m.doc() = "Rivus C++ KV data-plane runtime bindings";
    m.attr("UNLIMITED_RATE") = rivus::kUnlimitedRate;

    py::enum_<rivus::ErrorCode>(m, "ErrorCode")
        .value("OK", rivus::ErrorCode::kOk)
        .value("INVALID_ARGUMENT", rivus::ErrorCode::kInvalidArgument)
        .value("NOT_FOUND", rivus::ErrorCode::kNotFound)
        .value("OUT_OF_BOUNDS", rivus::ErrorCode::kOutOfBounds)
        .value("EPOCH_MISMATCH", rivus::ErrorCode::kEpochMismatch)
        .value("RESOURCE_EXHAUSTED", rivus::ErrorCode::kResourceExhausted)
        .value("TRANSFER_FAILED", rivus::ErrorCode::kTransferFailed)
        .value("CANCELLED", rivus::ErrorCode::kCancelled)
        .value("TIMEOUT", rivus::ErrorCode::kTimeout)
        .value("RPC_ERROR", rivus::ErrorCode::kRpcError)
        .value("INTERNAL", rivus::ErrorCode::kInternal);

    static PyObject* rivus_error_type = nullptr;
    rivus_error_type = PyErr_NewException("rivus._C.RivusError", PyExc_RuntimeError, nullptr);
    if (!rivus_error_type) {
        throw py::error_already_set();
    }
    m.attr("RivusError") = py::reinterpret_steal<py::object>(rivus_error_type);
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const RivusCppError& e) {
            py::object exc_cls = py::reinterpret_borrow<py::object>(rivus_error_type);
            py::object exc = exc_cls(e.what());
            exc.attr("code") = py::cast(e.code);
            PyErr_SetObject(rivus_error_type, exc.ptr());
        }
    });

    py::enum_<rivus::TrafficPriority>(m, "TrafficPriority")
        .value("FOREGROUND", rivus::TrafficPriority::kForeground)
        .value("BACKGROUND", rivus::TrafficPriority::kBackground);

    py::enum_<rivus::SettingSource>(m, "SettingSource")
        .value("DEFAULT", rivus::SettingSource::kDefault)
        .value("YAML", rivus::SettingSource::kYaml)
        .value("ENVIRONMENT", rivus::SettingSource::kEnvironment)
        .value("TOPOLOGY", rivus::SettingSource::kTopology);

    py::class_<rivus::Epoch>(m, "Epoch")
        .def(py::init<>())
        .def(py::init([](uint64_t hi, uint64_t lo) { return rivus::Epoch{hi, lo}; }), py::arg("hi"),
            py::arg("lo"))
        .def_readwrite("hi", &rivus::Epoch::hi)
        .def_readwrite("lo", &rivus::Epoch::lo)
        .def("is_zero", &rivus::Epoch::IsZero)
        .def("__eq__", &rivus::Epoch::operator==);

    py::class_<rivus::ComponentSlice>(m, "ComponentSlice")
        .def(py::init<>())
        .def_readwrite("component", &rivus::ComponentSlice::component)
        .def_readwrite("source_offset_bytes", &rivus::ComponentSlice::source_offset_bytes)
        .def_readwrite("slice_bytes", &rivus::ComponentSlice::slice_bytes)
        .def_readwrite("row_bytes", &rivus::ComponentSlice::row_bytes)
        .def_readwrite("source_stride_bytes", &rivus::ComponentSlice::source_stride_bytes);

    py::class_<rivus::KVLayerLayout>(m, "KVLayerLayout")
        .def(py::init<>())
        .def_readwrite("slices", &rivus::KVLayerLayout::slices);

    py::class_<rivus::ComponentPages>(m, "ComponentPages")
        .def(py::init<>())
        .def_readwrite("addrs", &rivus::ComponentPages::addrs)
        .def_readwrite("object_bytes", &rivus::ComponentPages::object_bytes);

    py::class_<rivus::GatherLayout>(m, "GatherLayout")
        .def(py::init<>())
        .def_readwrite("components", &rivus::GatherLayout::components)
        .def_readwrite("layer_layouts", &rivus::GatherLayout::layer_layouts)
        .def_property_readonly("num_layers", &rivus::GatherLayout::num_layers);

    py::class_<rivus::SourcePages>(m, "SourcePages")
        .def(py::init<>())
        .def_readwrite("source_rpc_addr", &rivus::SourcePages::source_rpc_addr)
        .def_readwrite("expected_epoch", &rivus::SourcePages::expected_epoch)
        .def_readwrite("layout", &rivus::SourcePages::layout);

    py::class_<rivus::ReceiveRing>(m, "ReceiveRing")
        .def(py::init<>())
        .def_readwrite("receiver_endpoint", &rivus::ReceiveRing::receiver_endpoint)
        .def_readwrite("ring_base_addr", &rivus::ReceiveRing::ring_base_addr)
        .def_readwrite("warmup_addr", &rivus::ReceiveRing::warmup_addr)
        .def_readwrite("doorbell_base_addr", &rivus::ReceiveRing::doorbell_base_addr)
        .def_readwrite("ring_slots", &rivus::ReceiveRing::ring_slots)
        .def_readwrite("slot_bytes", &rivus::ReceiveRing::slot_bytes)
        .def_readwrite("layer_offsets", &rivus::ReceiveRing::layer_offsets);

    py::class_<rivus::RateStatus>(m, "RateStatus")
        .def_readonly("requested_bytes_per_sec", &rivus::RateStatus::requested_bytes_per_sec)
        .def_readonly("effective_bytes_per_sec", &rivus::RateStatus::effective_bytes_per_sec);

    py::class_<rivus::SessionReply>(m, "SessionReply")
        .def_readonly("session_id", &rivus::SessionReply::session_id)
        .def_readonly("rate", &rivus::SessionReply::rate);

    py::class_<rivus::GatherPushRequest>(m, "GatherPushRequest")
        .def(py::init<>())
        .def_readwrite("source", &rivus::GatherPushRequest::source)
        .def_readwrite("target_ring", &rivus::GatherPushRequest::target_ring)
        .def_readwrite("rail_hint", &rivus::GatherPushRequest::rail_hint)
        .def_readwrite(
            "requested_bytes_per_sec", &rivus::GatherPushRequest::requested_bytes_per_sec);

    py::class_<rivus::DirectPushConfig>(m, "DirectPushConfig")
        .def(py::init<>())
        .def_readwrite("peer_endpoint", &rivus::DirectPushConfig::peer_endpoint)
        .def_readwrite("rail_hint", &rivus::DirectPushConfig::rail_hint)
        .def_readwrite("priority", &rivus::DirectPushConfig::priority)
        .def_readwrite(
            "requested_bytes_per_sec", &rivus::DirectPushConfig::requested_bytes_per_sec);

    py::class_<rivus::RailCpuPlan>(m, "RailCpuPlan")
        .def(py::init<>())
        .def_readwrite("nic", &rivus::RailCpuPlan::nic)
        .def_readwrite("numa_node", &rivus::RailCpuPlan::numa_node)
        .def_readwrite("gather_cpus", &rivus::RailCpuPlan::gather_cpus)
        .def_readwrite("runner_cpu", &rivus::RailCpuPlan::runner_cpu)
        .def_readwrite("rdma_cpu", &rivus::RailCpuPlan::rdma_cpu)
        .def_readwrite("inference_cpus", &rivus::RailCpuPlan::inference_cpus);

    py::class_<rivus::GatherConfig>(m, "GatherConfig")
        .def(py::init<>())
        .def_readwrite("num_workers", &rivus::GatherConfig::num_workers)
        .def_readwrite("chunk_bytes", &rivus::GatherConfig::chunk_bytes)
        .def_readwrite("pool_bytes", &rivus::GatherConfig::pool_bytes)
        .def_readwrite("chunks_per_block", &rivus::GatherConfig::chunks_per_block)
        .def_readwrite("chunks_per_worker_task", &rivus::GatherConfig::chunks_per_worker_task)
        .def_readwrite("idle_spin_us", &rivus::GatherConfig::idle_spin_us)
        .def_readwrite("avx512_enabled", &rivus::GatherConfig::avx512_enabled);

    py::class_<rivus::RateConfig>(m, "RateConfig")
        .def(py::init<>())
        .def_readwrite("enabled", &rivus::RateConfig::enabled)
        .def_readwrite(
            "rail_bandwidth_bytes_per_sec", &rivus::RateConfig::rail_bandwidth_bytes_per_sec)
        .def_readwrite("burst_bytes", &rivus::RateConfig::burst_bytes);

    py::class_<rivus::AffinityConfig>(m, "AffinityConfig")
        .def(py::init<>())
        .def_readwrite("enabled", &rivus::AffinityConfig::enabled)
        .def_readwrite("rail_cpu_plans", &rivus::AffinityConfig::rail_cpu_plans);

    py::class_<rivus::TransportRuntimeConfig>(m, "TransportRuntimeConfig")
        .def(py::init<>())
        .def_readwrite(
            "max_sessions_per_rail", &rivus::TransportRuntimeConfig::max_sessions_per_rail)
        .def_readwrite("max_layers", &rivus::TransportRuntimeConfig::max_layers)
        .def_readwrite("max_chunks_per_write", &rivus::TransportRuntimeConfig::max_chunks_per_write)
        .def_readwrite("credit_timeout_ms", &rivus::TransportRuntimeConfig::credit_timeout_ms)
        .def_readwrite("source_epoch", &rivus::TransportRuntimeConfig::source_epoch)
        .def_readwrite("gather", &rivus::TransportRuntimeConfig::gather)
        .def_readwrite("rate", &rivus::TransportRuntimeConfig::rate)
        .def_readwrite("affinity", &rivus::TransportRuntimeConfig::affinity);

    py::class_<rivus::NicTopology>(m, "NicTopology")
        .def(py::init<>())
        .def_readwrite("name", &rivus::NicTopology::name)
        .def_readwrite("numa_node", &rivus::NicTopology::numa_node)
        .def_readwrite("link_gbps", &rivus::NicTopology::link_gbps)
        .def_readwrite("link_layer", &rivus::NicTopology::link_layer);

    py::class_<rivus::HardwareProfile>(m, "HardwareProfile")
        .def(py::init<>())
        .def_readonly("path", &rivus::HardwareProfile::path)
        .def_readwrite("runtime", &rivus::HardwareProfile::runtime)
        .def_readwrite("llc_percent", &rivus::HardwareProfile::llc_percent)
        .def_readwrite("qp_per_endpoint", &rivus::HardwareProfile::qp_per_endpoint)
        .def_readwrite("rdma_workers_per_nic", &rivus::HardwareProfile::rdma_workers_per_nic)
        .def_readwrite("rdma_slice_bytes", &rivus::HardwareProfile::rdma_slice_bytes)
        .def_readonly("sources", &rivus::HardwareProfile::sources)
        .def_readonly("matched_nics", &rivus::HardwareProfile::matched_nics);

    m.def(
        "load_hardware_profile",
        [](const std::string& path) {
            return UnwrapOrThrow(rivus::LoadHardwareProfile(path, rivus::DetectHardwareTopology()));
        },
        py::arg("path"));
    m.def(
        "auto_tune_hardware_profile",
        [](const std::map<int, size_t>& rails_per_numa) {
            return UnwrapOrThrow(rivus::AutoTuneHardwareProfile(
                rivus::DetectHardwareTopology(), nullptr, rails_per_numa));
        },
        py::arg("rails_per_numa") = std::map<int, size_t>{});
    m.def("apply_mooncake_transfer_env", &rivus::ApplyMooncakeTransferEnv, py::arg("profile"),
        py::arg("overwrite") = false);

    py::class_<rivus::NicDeviceInfo>(m, "NicDeviceInfo")
        .def(py::init<>())
        .def_readwrite("name", &rivus::NicDeviceInfo::name)
        .def_readwrite("device_index", &rivus::NicDeviceInfo::device_index)
        .def_readwrite("numa_node", &rivus::NicDeviceInfo::numa_node);

    py::class_<rivus::TransferBackend, std::shared_ptr<rivus::TransferBackend>>(
        m, "TransferBackend")
        .def_property_readonly("local_endpoint", &rivus::TransferBackend::LocalEndpoint)
        .def("list_local_nics", &rivus::TransferBackend::ListLocalNics)
        .def("list_local_memory_regions",
            [](const rivus::TransferBackend& self) {
                std::vector<std::pair<uint64_t, uint64_t>> out;
                for (const auto& r : self.ListLocalMemoryRegions()) {
                    out.emplace_back(r.base_addr, r.size_bytes);
                }
                return out;
            })
        .def(
            "register_memory",
            [](rivus::TransferBackend& self, uint64_t addr, uint64_t size_bytes,
                const std::string& location, bool remote_accessible) {
                py::gil_scoped_release release;
                ThrowIfError(self.RegisterMemory(
                    reinterpret_cast<void*>(addr), size_bytes, location, remote_accessible));
            },
            py::arg("addr"), py::arg("size_bytes"), py::arg("location") = "*",
            py::arg("remote_accessible") = true)
        .def(
            "unregister_memory",
            [](rivus::TransferBackend& self, uint64_t addr) {
                py::gil_scoped_release release;
                ThrowIfError(self.UnregisterMemory(reinterpret_cast<void*>(addr)));
            },
            py::arg("addr"));

#ifdef RIVUS_WITH_MOONCAKE_TRANSFER
    m.def(
        "create_mooncake_transfer_backend_from_ptr",
        [](uint64_t engine_ptr) {
            auto backend = rivus::CreateMooncakeTransferBackendFromPtr(engine_ptr);
            if (!backend) {
                throw std::invalid_argument("engine_ptr must be non-zero");
            }
            return backend;
        },
        py::arg("engine_ptr"));
#endif

#ifdef RIVUS_WITH_ASCEND_URMA
    py::class_<rivus::AscendUrmaBackendConfig>(m, "AscendUrmaBackendConfig")
        .def(py::init<>())
        .def_readwrite("device_id", &rivus::AscendUrmaBackendConfig::device_id)
        .def_readwrite("numa_node", &rivus::AscendUrmaBackendConfig::numa_node)
        .def_readwrite("rail_name", &rivus::AscendUrmaBackendConfig::rail_name)
        .def_readwrite("set_device_retry_ms", &rivus::AscendUrmaBackendConfig::set_device_retry_ms)
        .def_readwrite("bind_host", &rivus::AscendUrmaBackendConfig::bind_host)
        .def_readwrite("listen_port", &rivus::AscendUrmaBackendConfig::listen_port)
        .def_readwrite("advertise_host", &rivus::AscendUrmaBackendConfig::advertise_host)
        .def_readwrite("connect_timeout_ms", &rivus::AscendUrmaBackendConfig::connect_timeout_ms)
        .def_readwrite("jfs_depth", &rivus::AscendUrmaBackendConfig::jfs_depth)
        .def_readwrite("jfr_depth", &rivus::AscendUrmaBackendConfig::jfr_depth)
        .def_readwrite("jfc_depth", &rivus::AscendUrmaBackendConfig::jfc_depth);

    m.def(
        "create_ascend_urma_backend",
        [](const rivus::AscendUrmaBackendConfig& config) {
            py::gil_scoped_release release;
            return UnwrapOrThrow(rivus::CreateAscendUrmaBackend(config));
        },
        py::arg("config") = rivus::AscendUrmaBackendConfig{});
#endif

    py::class_<rivus::TransportRuntime, std::shared_ptr<rivus::TransportRuntime>>(
        m, "TransportRuntime")
        .def(py::init<std::shared_ptr<rivus::TransferBackend>,
                 const rivus::TransportRuntimeConfig&>(),
            py::arg("backend").none(false), py::arg("config") = rivus::TransportRuntimeConfig{})
        .def_property_readonly("backend", &rivus::TransportRuntime::backend)
        .def(
            "register_source_region",
            [](rivus::TransportRuntime& self, uint64_t base_addr, uint64_t size_bytes,
                bool register_mr) {
                py::gil_scoped_release release;
                ThrowIfError(self.RegisterSourceRegion(base_addr, size_bytes, register_mr));
            },
            py::arg("base_addr"), py::arg("size_bytes"), py::arg("register_mr") = true)
        .def(
            "unregister_source_region",
            [](rivus::TransportRuntime& self, uint64_t base_addr) {
                py::gil_scoped_release release;
                ThrowIfError(self.UnregisterSourceRegion(base_addr));
            },
            py::arg("base_addr"))
        .def("remaining_bandwidth", &rivus::TransportRuntime::RemainingBandwidth,
            py::arg("rail_hint") = "", py::call_guard<py::gil_scoped_release>())
        .def(
            "start_gather_push_session",
            [](rivus::TransportRuntime& self, const rivus::GatherPushRequest& request) {
                py::gil_scoped_release release;
                return UnwrapOrThrow(self.StartGatherPushSession(request));
            },
            py::arg("request"))
        .def(
            "start_direct_push_session",
            [](rivus::TransportRuntime& self, const rivus::DirectPushConfig& config) {
                py::gil_scoped_release release;
                return UnwrapOrThrow(self.StartDirectPushSession(config));
            },
            py::arg("config"))
        .def(
            "push_ranges",
            [](rivus::TransportRuntime& self, uint64_t session_id,
                const std::vector<uint64_t>& src_addrs, const std::vector<uint64_t>& dst_addrs,
                const std::vector<uint64_t>& sizes, uint64_t timeout_ms) {
                auto ranges = PackTransferRanges(src_addrs, dst_addrs, sizes);
                py::gil_scoped_release release;
                ThrowIfError(self.PushRanges(session_id, ranges, timeout_ms));
            },
            py::arg("session_id"), py::arg("src_addrs"), py::arg("dst_addrs"), py::arg("sizes"),
            py::arg("timeout_ms") = 0)
        .def(
            "direct_push",
            [](rivus::TransportRuntime& self, const rivus::DirectPushConfig& config,
                const std::vector<uint64_t>& src_addrs, const std::vector<uint64_t>& dst_addrs,
                const std::vector<uint64_t>& sizes, uint64_t timeout_ms) {
                rivus::DirectPushRequest request;
                request.config = config;
                request.ranges = PackTransferRanges(src_addrs, dst_addrs, sizes);
                request.timeout_ms = timeout_ms;
                py::gil_scoped_release release;
                ThrowIfError(self.DirectPush(request));
            },
            py::arg("config"), py::arg("src_addrs"), py::arg("dst_addrs"), py::arg("sizes"),
            py::arg("timeout_ms") = 0)
        .def(
            "set_session_rate",
            [](rivus::TransportRuntime& self, uint64_t session_id, uint64_t bytes_per_sec) {
                py::gil_scoped_release release;
                return UnwrapOrThrow(self.SetSessionRate(session_id, bytes_per_sec));
            },
            py::arg("session_id"), py::arg("bytes_per_sec"))
        .def(
            "end_session",
            [](rivus::TransportRuntime& self, uint64_t session_id) {
                py::gil_scoped_release release;
                ThrowIfError(self.EndSession(session_id));
            },
            py::arg("session_id"))
        .def(
            "reset_peer",
            [](rivus::TransportRuntime& self, const std::string& peer_endpoint) {
                py::gil_scoped_release release;
                ThrowIfError(self.ResetPeer(peer_endpoint));
            },
            py::arg("peer_endpoint"))
        .def("drain_all_sessions", &rivus::TransportRuntime::DrainAllSessions,
            py::call_guard<py::gil_scoped_release>())
        .def("close", &rivus::TransportRuntime::Close, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("source_epoch", &rivus::TransportRuntime::source_epoch);

    py::class_<rivus::RpcServer>(m, "RpcServer")
        .def(py::init<std::shared_ptr<rivus::TransportRuntime>, std::string, uint16_t>(),
            py::arg("runtime").none(false), py::arg("bind_host") = "0.0.0.0", py::arg("port") = 0)
        .def("start",
            [](rivus::RpcServer& self) {
                py::gil_scoped_release release;
                ThrowIfError(self.Start());
            })
        .def("stop", &rivus::RpcServer::Stop, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("bind_host", &rivus::RpcServer::bind_host)
        .def_property_readonly("bound_port", &rivus::RpcServer::bound_port)
        .def_property_readonly("address", &rivus::RpcServer::address);

    py::class_<rivus::RpcClient>(m, "RpcClient")
        .def(py::init<std::string, uint32_t>(), py::arg("peer_rpc_addr"),
            py::arg("timeout_ms") = 30'000)
        .def(
            "start_gather_push_session",
            [](rivus::RpcClient& self, const rivus::GatherPushRequest& request) {
                py::gil_scoped_release release;
                return UnwrapOrThrow(self.StartGatherPushSession(request));
            },
            py::arg("request"))
        .def(
            "set_session_rate",
            [](rivus::RpcClient& self, uint64_t session_id, uint64_t bytes_per_sec) {
                py::gil_scoped_release release;
                return UnwrapOrThrow(self.SetSessionRate(session_id, bytes_per_sec));
            },
            py::arg("session_id"), py::arg("bytes_per_sec"))
        .def(
            "end_session",
            [](rivus::RpcClient& self, uint64_t session_id) {
                py::gil_scoped_release release;
                ThrowIfError(self.EndSession(session_id));
            },
            py::arg("session_id"))
        .def(
            "reset_peer",
            [](rivus::RpcClient& self, const std::string& peer_endpoint) {
                py::gil_scoped_release release;
                ThrowIfError(self.ResetPeer(peer_endpoint));
            },
            py::arg("peer_endpoint"))
        .def("close", &rivus::RpcClient::Close, py::call_guard<py::gil_scoped_release>());
}
