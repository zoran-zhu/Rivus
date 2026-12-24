"""Unit tests for accelerator-agnostic device helpers and generic backend wiring."""

from __future__ import annotations

import gc
import importlib
import subprocess
import threading
import types
import weakref
from typing import Any

import pytest
import torch

from rivus import device as dev_mod
from rivus import kernels
from rivus.backends import create_ascend_urma_backend
from rivus.pd_transfer import PDLayerSignal
from rivus.prefix_load import RingConfig
from rivus.transport import (
    RivusTransport,
    _infer_local_nic,
    _infer_receiver_endpoint,
)


def _npu_device(index: int | None = None) -> Any:
    """Return a real ``torch.device('npu', ...)`` when ``torch_npu`` is loaded, else a stub."""
    try:
        return torch.device("npu") if index is None else torch.device("npu", index)
    except RuntimeError:
        return types.SimpleNamespace(type="npu", index=index)


class _FakeStream:
    def __init__(self, dev: torch.device, *, cuda_stream=None, npu_stream=None) -> None:
        self.device = dev
        self.cuda_stream = cuda_stream
        self.npu_stream = npu_stream


class _FakeBackend:
    def __init__(self, endpoint: str = "ascend:npu2") -> None:
        self.local_endpoint = endpoint
        self.registered: list[tuple[int, int, str, bool]] = []
        self.unregistered: list[int] = []

    def register_memory(
        self, addr: int, size_bytes: int, location: str = "*", remote_accessible: bool = True
    ) -> None:
        self.registered.append((addr, size_bytes, location, remote_accessible))

    def unregister_memory(self, addr: int) -> None:
        self.unregistered.append(addr)


def test_accelerator_checks_and_dist_backend():
    cuda = torch.device("cuda", 0)
    npu = _npu_device(3)
    cpu = torch.device("cpu")

    assert dev_mod.is_accelerator(cuda)
    assert dev_mod.is_accelerator(npu)
    assert not dev_mod.is_accelerator(cpu)

    assert dev_mod.require_accelerator(cuda, "Test") == cuda
    assert dev_mod.require_accelerator(npu, "Test") == npu
    with pytest.raises(ValueError, match="CUDA or NPU"):
        dev_mod.require_accelerator(cpu, "Test")

    assert dev_mod.dist_backend(cuda) == "nccl"
    assert dev_mod.dist_backend(npu) == "hccl"


def test_stream_handle_supports_cuda_default_stream_and_transfer_to_npu():
    # Under SGLang's transfer_to_npu, stream.cuda_stream is None while npu_stream is valid.
    npu_stream = _FakeStream(_npu_device(0), cuda_stream=None, npu_stream=0x123456)
    cuda_stream = _FakeStream(torch.device("cuda", 0), cuda_stream=0xABCDEF, npu_stream=None)
    cuda_default = _FakeStream(torch.device("cuda", 0), cuda_stream=0, npu_stream=None)

    assert dev_mod.stream_handle(npu_stream) == 0x123456
    assert dev_mod.stream_handle(cuda_stream) == 0xABCDEF
    assert dev_mod.stream_handle(cuda_default) == 0

    with pytest.raises(RuntimeError, match="native stream handle"):
        dev_mod.stream_handle(_FakeStream(_npu_device(0), npu_stream=None))
    with pytest.raises(RuntimeError, match="native stream handle"):
        dev_mod.stream_handle(_FakeStream(_npu_device(0), npu_stream=0))
    with pytest.raises(RuntimeError, match="native stream handle"):
        dev_mod.stream_handle(_FakeStream(torch.device("cuda", 0), cuda_stream=None))
    with pytest.raises(ValueError, match="unsupported stream device"):
        dev_mod.stream_handle(_FakeStream(torch.device("cpu"), cuda_stream=1))


def test_infer_active_device_prefers_npu_under_transfer_to_npu(monkeypatch):
    fake_npu = types.SimpleNamespace(is_available=lambda: True, current_device=lambda: 2)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    orig_device = torch.device
    monkeypatch.setattr(
        dev_mod.torch,
        "device",
        lambda typ, idx=None: _npu_device(idx) if typ == "npu" else orig_device(typ, idx),
    )

    assert dev_mod.infer_active_device() == _npu_device(2)
    assert dev_mod.infer_active_device(5) == _npu_device(5)


def test_device_module_fallback_without_get_device_module(monkeypatch):
    fake_npu = types.SimpleNamespace(name="fake_npu")
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.delattr(torch, "get_device_module", raising=False)

    assert dev_mod.device_module(_npu_device(0)) is fake_npu
    assert dev_mod.device_module(torch.device("cuda", 0)) is torch.cuda


def test_multi_processor_count_fallbacks(monkeypatch):
    def _mock_props(**kwargs):
        fake_mod = types.SimpleNamespace(
            get_device_properties=lambda _d: types.SimpleNamespace(**kwargs)
        )
        monkeypatch.setattr(dev_mod, "device_module", lambda _d: fake_mod)

    _mock_props(multi_processor_count=64, vector_core_num=48)
    assert dev_mod.multi_processor_count(_npu_device(0)) == 64

    _mock_props(multi_processor_count=0, vector_core_num=48)
    assert dev_mod.multi_processor_count(_npu_device(0)) == 48

    _mock_props(cube_core_num=32)
    assert dev_mod.multi_processor_count(_npu_device(0)) == 32

    _mock_props()
    assert dev_mod.multi_processor_count(_npu_device(0)) == 64


def test_npu_topo_parsing_visible_devices_and_transient_retry(monkeypatch):
    sample_topo = """\
\t   NPU0       NPU1       NPU4       NIC0
NPU0       X          UB         UB         HCCS2
NPU1       UB         X          UB         NA          288-383
NPU4       UB         UB         X          NA          96-191
NPU 5      UB         UB         UB         NA          0-47,96-143
NIC0       NA         NA         NA         X
"""
    # Header/HCCS2 rows lacking a whitespace-delimited CPU Affinity column must not match.
    parsed = dev_mod._parse_npu_topo_affinity(sample_topo)
    assert parsed == {1: 288, 4: 96, 5: 0}

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4, 5")
    assert dev_mod._resolve_physical_npu_id(0) == 4
    assert dev_mod._resolve_physical_npu_id(1) == 5
    assert dev_mod._resolve_physical_npu_id(2) is None

    monkeypatch.setattr(dev_mod, "_load_npu_topo_affinity", lambda: parsed)
    monkeypatch.setattr(dev_mod, "_cpu_to_numa_node", lambda cpu: 1 if cpu == 96 else 3)
    monkeypatch.setattr(dev_mod, "_detect_package_numa_nodes", lambda: {})
    assert dev_mod._probe_npu_numa_node(0) == 1  # logical 0 -> physical 4 -> cpu 96 -> numa 1

    # Transient npu-smi timeout must NOT permanently poison _NPU_TOPO_CACHE.
    monkeypatch.undo()
    monkeypatch.setattr(dev_mod, "_NPU_TOPO_CACHE", None)
    monkeypatch.setattr(dev_mod.shutil, "which", lambda _name: "/usr/bin/npu-smi")
    calls = {"n": 0}

    def _flaky_run(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise subprocess.TimeoutExpired(cmd="npu-smi", timeout=3.0)
        return subprocess.CompletedProcess(
            args=["npu-smi"], returncode=0, stdout="NPU0  X  NA  288-383\n", stderr=""
        )

    monkeypatch.setattr(dev_mod.subprocess, "run", _flaky_run)
    assert dev_mod._load_npu_topo_affinity() == {}
    assert dev_mod._NPU_TOPO_CACHE is None
    assert dev_mod._load_npu_topo_affinity() == {0: 288}
    assert dev_mod._NPU_TOPO_CACHE == {0: 288}


def test_balance_socket_numa_map_spreads_only_idle_intra_socket_nodes():
    # 2 sockets x 2 NUMA nodes each (e.g. Kunpeng 950DT / SNC-2): all devices on one node/socket.
    pkg_to_nodes = {0: [0, 1], 1: [2, 3]}
    skewed = {0: 3, 1: 3, 2: 3, 3: 3, 4: 1, 5: 1, 6: 1, 7: 1}
    assert dev_mod._balance_socket_numa_map(skewed, pkg_to_nodes) == {
        0: 2,
        1: 2,
        2: 3,
        3: 3,
        4: 0,
        5: 0,
        6: 1,
        7: 1,
    }

    # Already balanced across all intra-socket NUMA nodes: preserve exact mapping.
    already_balanced = {0: 3, 1: 2, 2: 3, 3: 2, 4: 1, 5: 0, 6: 1, 7: 0}
    assert dev_mod._balance_socket_numa_map(already_balanced, pkg_to_nodes) == already_balanced

    # Single NUMA node per socket (e.g. standard 2-socket Xeon): untouched.
    assert dev_mod._balance_socket_numa_map(
        {0: 0, 1: 0, 2: 1, 3: 1}, {0: [0], 1: [1]}
    ) == {0: 0, 1: 0, 2: 1, 3: 1}

    # Fewer devices than intra-socket nodes: keep native affinity.
    assert dev_mod._balance_socket_numa_map({4: 1}, pkg_to_nodes) == {4: 1}


def test_detect_package_numa_nodes_skips_negative_package_id(tmp_path):
    for cpu, pkg, node in ((0, 0, 0), (1, 0, 1), (2, -1, 2)):
        cdir = tmp_path / f"cpu{cpu}"
        (cdir / "topology").mkdir(parents=True)
        (cdir / "topology" / "physical_package_id").write_text(f"{pkg}\n")
        (cdir / f"node{node}").mkdir()
    assert dev_mod._detect_package_numa_nodes(tmp_path) == {0: [0, 1]}


def test_detect_rails_per_numa_does_not_cache_transient_failure(monkeypatch):
    monkeypatch.setattr(dev_mod, "_RAILS_PER_NUMA_CACHE", {})
    fake_mod = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    monkeypatch.setattr(dev_mod, "device_module", lambda _d: fake_mod)
    state = {"fail": True}

    def _probe(_dev=None, *, device_index=None, device_type=None):
        assert device_type == "npu"
        return -1 if state["fail"] else (0 if device_index == 0 else 1)

    monkeypatch.setattr(dev_mod, "probe_device_numa_node", _probe)
    assert dev_mod.detect_rails_per_numa("npu") == {}
    assert "npu" not in dev_mod._RAILS_PER_NUMA_CACHE

    state["fail"] = False
    assert dev_mod.detect_rails_per_numa("npu") == {0: 1, 1: 1}
    assert dev_mod._RAILS_PER_NUMA_CACHE["npu"] == {0: 1, 1: 1}


def test_probe_device_numa_node_best_effort_on_unavailable_device(monkeypatch):
    fake_mod = types.SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: (_ for _ in ()).throw(AssertionError("no cuda")),
    )
    monkeypatch.setattr(dev_mod, "device_module", lambda _d: fake_mod)
    assert dev_mod.probe_device_numa_node(torch.device("cuda")) == -1

    # Unindexed device should respect explicit device_index before falling back to current_device().
    seen_indices: list[int] = []
    monkeypatch.setattr(dev_mod, "_probe_npu_numa_node", lambda idx: (seen_indices.append(idx) or 2))
    assert dev_mod.probe_device_numa_node(_npu_device(), device_index=3) == 2
    assert seen_indices == [3]


def test_pd_layer_signal_validates_device_at_construction():
    with pytest.raises(ValueError, match="CUDA or NPU"):
        PDLayerSignal(4, device=torch.device("cpu"))


def test_transport_generic_backend_memory_hooks_and_endpoint():
    class _Owner:
        pass

    owner = _Owner()
    owner_ref = weakref.ref(owner)
    backend = _FakeBackend(endpoint="198.230.4.2:18200")
    dev_reg, dev_unreg, host_reg, host_unreg = RivusTransport._resolve_memory_hooks(
        backend=backend,
        pool_device=_npu_device(2),
        keepalive=owner,
        register_gpu_memory=None,
        unregister_gpu_memory=None,
        register_host_memory=None,
        unregister_host_memory=None,
    )
    del owner
    gc.collect()
    assert owner_ref() is not None  # closure pins non-owning backend owner against UAF

    assert dev_reg is not None and host_reg is not None
    assert dev_unreg is not None and host_unreg is not None

    dev_reg(0x1000, 4096)
    host_reg(0x2000, 8192)
    dev_unreg(0x1000)
    host_unreg(0x2000)

    assert backend.registered == [
        (0x1000, 4096, "npu:2", True),
        (0x2000, 8192, "cpu", True),
    ]
    assert backend.unregistered == [0x1000, 0x2000]
    assert _infer_receiver_endpoint(backend) == "198.230.4.2:18200"
    assert _infer_receiver_endpoint(None) == "local"

    with pytest.raises(ValueError, match="cannot infer receiver_endpoint"):
        _infer_receiver_endpoint(_FakeBackend(endpoint=""))

    with pytest.raises(ValueError, match="exactly one of"):
        RivusTransport._resolve_runtime(
            runtime=object(),
            backend=backend,
            transfer_engine=None,
            runtime_config=None,
            hardware_profile_path=None,
        )
    with pytest.raises(ValueError, match="exactly one of"):
        RivusTransport._resolve_runtime(
            runtime=None,
            backend=None,
            transfer_engine=None,
            runtime_config=None,
            hardware_profile_path=None,
        )


def test_transport_register_memory_is_host_conflicts_and_teardown():
    tx = RivusTransport.__new__(RivusTransport)
    tx._closed = False
    tx._user_mrs = {}
    tx._user_mrs_lock = threading.Lock()
    gpu_regs: list[tuple[int, int]] = []
    gpu_unregs: list[int] = []
    tx._register_gpu_memory = lambda a, s: gpu_regs.append((a, s))
    tx._unregister_gpu_memory = lambda a: gpu_unregs.append(a)
    tx._register_host_memory = None
    tx._unregister_host_memory = None

    tx.register_memory(0x1000, 4096)
    tx.register_memory(0x1000, 4096)  # exact-match idempotent
    # Conflict must still be caught even when host hook is None.
    with pytest.raises(ValueError, match="already registered"):
        tx.register_memory(0x1000, 4096, is_host=True)
    with pytest.raises(ValueError, match="already registered"):
        tx.register_memory(0x1000, 8192)
    tx.unregister_memory(0x1000)
    assert gpu_regs == [(0x1000, 4096)]
    assert gpu_unregs == [0x1000]


def test_kernels_dispatch_validation(monkeypatch, tmp_path):
    monkeypatch.delenv("RIVUS_NPU_KERNELS_SO", raising=False)
    monkeypatch.setattr(kernels, "_KERNELS", {})
    monkeypatch.setattr(kernels, "_aot_npu_so_path", lambda: tmp_path / "missing_kernels_npu.so")
    monkeypatch.setattr(kernels, "_find_bisheng", lambda: None)
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: (_ for _ in ()).throw(ImportError(f"missing {name}")),
    )
    with pytest.raises(ValueError, match="unsupported kernel device_type"):
        kernels.load_kernels("cpu")
    with pytest.raises(ImportError, match="_kernels_npu.so"):
        kernels.load_kernels("npu")


def test_ring_config_and_ascend_backend_helpers():
    assert RingConfig().ring_slots == 4

    single_nic_backend = types.SimpleNamespace(
        list_local_nics=lambda: [types.SimpleNamespace(name="npu2")]
    )
    multi_nic_backend = types.SimpleNamespace(
        list_local_nics=lambda: [
            types.SimpleNamespace(name="mlx5_0"),
            types.SimpleNamespace(name="mlx5_1"),
        ]
    )
    assert _infer_local_nic(single_nic_backend) == "npu2"
    # Multi-NIC backends must not silently guess nics[0].
    assert _infer_local_nic(multi_nic_backend) == ""
    assert _infer_local_nic(types.SimpleNamespace()) == ""

    # runtime= exposes backend symmetrically when runtime.backend is present.
    fake_rt = types.SimpleNamespace(backend=single_nic_backend)
    rt, be = RivusTransport._resolve_runtime(
        runtime=fake_rt,
        backend=None,
        transfer_engine=None,
        runtime_config=None,
        hardware_profile_path=None,
    )
    assert rt is fake_rt and be is single_nic_backend

    # Validation happens before checking _C Ascend support, rejecting cuda, negative, and bool.
    with pytest.raises(ValueError, match="NPU device"):
        create_ascend_urma_backend(torch.device("cuda", 0))
    with pytest.raises(ValueError, match="device"):
        create_ascend_urma_backend(-1)
    with pytest.raises(ValueError, match="device"):
        create_ascend_urma_backend(True)


def test_live_npu_device_helpers():
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU required")

    dev = torch.device("npu", 0)
    mod = dev_mod.device_module(dev)
    assert mod is npu_mod

    stream = mod.Stream(device=dev)
    assert dev_mod.stream_handle(stream) > 0
    assert dev_mod.multi_processor_count(dev) > 0
    assert dev_mod.dist_backend(dev) == "hccl"

    ev0 = mod.Event(blocking=True, enable_timing=True)
    ev1 = mod.Event(blocking=True, enable_timing=True)
    with mod.stream(stream):
        t = torch.zeros(16, dtype=torch.uint8, device=dev)
        ev0.record(stream)
        t.add_(1)
        ev1.record(stream)
    ev1.synchronize()
    assert ev0.elapsed_time(ev1) >= 0.0

    with mod.device(dev):
        pinned = torch.zeros(8, dtype=torch.int64, pin_memory=True)
    assert pinned.is_pinned()
    assert dev_mod.probe_device_numa_node(dev) >= 0
