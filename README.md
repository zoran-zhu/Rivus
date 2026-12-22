# Rivus: Fastest KV Cache Transport for LLM Serving

Rivus is a high-performance KV cache data-plane library that makes cluster-wide CPU memory (local and remote DRAM) fast enough to act like GPU memory during inference.
It provides a unified, high-throughput transfer layer for core LLM serving workflows: KV loading, offloading, and disaggregated Prefill/Decode (PD) transfer.

## Key Features

- **Full-speed transfers from any DRAM**: Streams KV from local or remote DRAM straight into GPU memory at full NIC bandwidth—avoiding small-transfer overhead via a source-side CPU gather and RDMA pipeline, with zero persistent GPU kernels.
- **Just-in-time transfer pacing**: Paces layer-by-layer transfers to match compute without stalling inference, preserving NIC headroom so concurrent KV loads and prefill–decode transfers run with minimal contention.
- **Zero metadata lock-in**: Operates purely as a KV data plane, leaving metadata, indexing, and eviction entirely up to you. Bring your own caching policies and cache managers, and plug cleanly into custom GPU KV layouts.

## Architecture & API

Rivus exposes two Python entry points—use the transport directly with your own cache manager, or start with the optional store wrapper:

| Entry Point | Module | Role |
|---|---|---|
| `RivusTransport` | [`python/rivus/transport.py`](python/rivus/transport.py) | **Core data plane.** Plugs directly into your own cache manager and metadata service (`start_load`, `pack_pages`, `open_pd_session`, `create_pd_receive_pool`; paired with `PDReceivePool` and `PDLayerSignal` from `rivus`). |
| `RivusCache` | [`python/rivus/cache.py`](python/rivus/cache.py) | **Optional wrapper.** Pairs `RivusTransport` with Mooncake Store for out-of-the-box lookup, loading, and offloading, without managing indexing or eviction. |

## Build & Install

### Requirements

- Python >= 3.10, PyTorch with CUDA, `pybind11`, CMake >= 3.20, and a C++20 compiler.
- **Optional (multi-node RDMA/TCP)**: unmodified upstream [Mooncake](https://github.com/kvcache-ai/Mooncake) (`mooncake-transfer-engine` and `mooncake-store`).

### Install with a Coding Agent

Using Claude Code, Codex, Cursor, Gemini CLI, or another coding agent? Paste this prompt to inspect your environment, build Rivus, and verify the installation automatically:

```text
Install and verify Rivus in this repository following the Build & Install section of README.md:
1. Check my environment first (Python >= 3.10, PyTorch with CUDA, pybind11, CMake >= 3.20, C++20 compiler, and whether Mooncake is installed). Stop and report if any system prerequisite is missing instead of modifying system packages.
2. Install the Python package (`pip install -e ".[dev]"`) and build the C++ extension `rivus._C` into `python/rivus/`. Automatically pass `-DRIVUS_WITH_MOONCAKE=ON` (with include/lib paths if needed) if Mooncake is detected.
3. Verify the installation by running `python3 examples/standalone/local_demo.py`, `ctest --test-dir build --output-on-failure`, and `pytest -v tests/`, then summarize the build configuration and test results.
```

### Manual Build

#### 1. Python Package & CUDA Kernels

With an editable install (`pip install -e .`), `src/kernels/cuda/kv_ops.cu` compiles lazily via PyTorch JIT on first use. For non-editable installs or pre-built kernels, build `rivus._kernels` ahead of time (AOT) with `RIVUS_BUILD_KERNELS=1`:

```bash
pip install -e .
# Include dev/test tools (pybind11, pytest, ruff):
pip install -e ".[dev]"

# Optional: pre-build rivus._kernels AOT
RIVUS_BUILD_KERNELS=1 pip install -e . --no-build-isolation
```

#### 2. C++ Core Extension (`rivus._C`)

Build the C++ transport runtime and pybind11 bindings:

```bash
PYBIND_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DRIVUS_BUILD_PYTHON=ON \
  -Dpybind11_DIR="$PYBIND_DIR"
cmake --build build -j
cp build/python/rivus/_C*.so python/rivus/
```

To enable Mooncake RDMA/TCP transfers, add `-DRIVUS_WITH_MOONCAKE=ON` to the `cmake -B build` command above (plus `-DMOONCAKE_INCLUDE_DIR=... -DMOONCAKE_LIBRARY=...` if Mooncake is installed outside default search paths).

## Quick Start & Examples

Run the standalone demo to exercise the full prefix-caching and layer-wise prefill–decode pipeline on a single CUDA GPU—no external services required:

```bash
python3 examples/standalone/local_demo.py
```

Explore the included examples:

- [Standalone Demos](examples/standalone/README.md): single-GPU quickstart (`local_demo.py`) and multi-node RDMA/TCP transfer demo (`distributed_demo.py`).
- [SGLang Integration](examples/sglang/README.md): drop-in `RivusDirectLinker` implementing SGLang's external cache linker interface.

## Testing

```bash
# C++ unit tests
ctest --test-dir build --output-on-failure

# Python & CUDA tests (requires a CUDA GPU for kernel and transport suites)
pytest -v tests/
```
