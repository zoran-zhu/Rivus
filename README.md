# Rivus: Fastest KV Cache Transport for LLM Serving

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.40458-b31b1b.svg)](https://arxiv.org/abs/2612.40458)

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
| `RivusTransport` | [`python/rivus/transport.py`](python/rivus/transport.py) | **Core data plane.** Plugs directly into your cache manager for prefix loading, page packing/offload, and layer-wise PD transfers. |
| `RivusCache` | [`python/rivus/cache.py`](python/rivus/cache.py) | **Optional wrapper.** Pairs `RivusTransport` with Mooncake Store for out-of-the-box lookup, loading, and offloading, without managing indexing or eviction. |

## Build & Install

### Requirements

- Python >= 3.10, PyTorch with CUDA (NVIDIA) or `torch_npu` + CANN/UMDK (Huawei Ascend 950DT), `pybind11`, CMake >= 3.20, and a C++20 compiler.
- **Optional (multi-node transfers & Store)**: unmodified upstream [Mooncake](https://github.com/kvcache-ai/Mooncake) (`mooncake-transfer-engine` on CUDA, or `mooncake-transfer-engine-non-cuda` on Ascend / non-CUDA hosts), and/or UMDK `liburma` on Ascend 950DT.

### Install with a Coding Agent

Using Claude Code, Codex, Cursor, Gemini CLI, or another coding agent? Paste this prompt to inspect your environment, build Rivus, and verify the installation automatically:

```text
Install and verify Rivus in this repository following the Build & Install section of README.md:
1. Check my environment first (Python >= 3.10, PyTorch with CUDA or torch_npu + CANN/UMDK, pybind11, CMake >= 3.20, C++20 compiler, and whether Mooncake is installed). Stop and report if any system prerequisite is missing instead of modifying system packages.
2. Install the Python package (`pip install -e ".[dev]"`) and build the C++ extension `rivus._C` into `python/rivus/`. Enable `-DRIVUS_WITH_MOONCAKE_TRANSFER=ON` when Mooncake is detected, and `-DRIVUS_WITH_ASCEND_URMA=ON` on Ascend 950DT.
3. Verify the installation by running `ctest --test-dir build --output-on-failure`, `pytest -v tests/`, and (on CUDA) `python3 examples/standalone/local_demo.py`, then summarize the build configuration and test results.
```

### Manual Build

#### 1. Python Package & Device Kernels

With an editable install (`pip install -e .`), CUDA or Ascend device kernels compile lazily on first use. For non-editable installs or ahead-of-time (AOT) compilation, set `RIVUS_BUILD_KERNELS=1`:

```bash
pip install -e .
# Include dev/test tools (pybind11, pytest, ruff):
pip install -e ".[dev]"

# Optional: pre-build device kernels AOT (auto-detects CUDA or Ascend)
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

Enable transfer backends by adding the corresponding CMake option(s) to `cmake -B build`:

- **NVIDIA RDMA/TCP**: `-DRIVUS_WITH_MOONCAKE_TRANSFER=ON` (plus `-DMOONCAKE_INCLUDE_DIR=... -DMOONCAKE_LIBRARY=...` if Mooncake is outside default search paths).
- **Huawei Ascend 950DT (URMA)**: `-DRIVUS_WITH_ASCEND_URMA=ON` (also add `-DRIVUS_WITH_MOONCAKE_TRANSFER=ON` when using `RivusCache` with Mooncake Store).

## Quick Start & Examples

Run the standalone demo to exercise the full prefix-caching and layer-wise prefill–decode pipeline on a single CUDA GPU—no external services required:

```bash
python3 examples/standalone/local_demo.py
```

Explore the included examples:

- [Standalone Demos](examples/standalone/README.md): single-GPU quickstart (`local_demo.py`) and multi-node RDMA/TCP transfer demo (`distributed_demo.py`).
- [SGLang Integration](examples/sglang/README.md): drop-in `RivusDirectLinker` implementing SGLang's external cache linker interface.

## Benchmarks

Run lightweight, model-free benchmarks on 1 node (local CPU DRAM -> all local GPUs/NPUs) or 2 nodes (remote CPU DRAM via `--serve <SOURCE_IP>` and `--source <SOURCE_IP>`):

```bash
# Pure CPU->device transport bandwidth across payload sizes and fragment granularities
python3 benchmarks/kvload_throughput.py

# Layer-wise forward compute + KV load overlap (Pure GPU vs Rivus)
python3 benchmarks/layerwise_forward.py
```

## Testing

```bash
# C++ unit tests
ctest --test-dir build --output-on-failure

# Python & device tests (requires a CUDA GPU or Ascend NPU for kernel and transport suites)
pytest -v tests/
```

## Citation

If you find Rivus helpful, please cite our paper:

```bibtex
@misc{zhu2026rivus,
  title={Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed},
  author={Zhuoran Zhu and Hao Lin and Yida Wang and Yiming Zhou and Quanlu Zhang and Xiuhong Li and Zhenhua Li and Kangdi Chen and Jinming Ma and Chenghao Zhou and Xu Fu and Jialing Zhang and Ke Hong and Chao Yu and Boxun Li and Guohao Dai and Yu Wang},
  year={2026},
  eprint={2612.40458},
  archivePrefix={arXiv},
  primaryClass={cs.DC},
  url={https://arxiv.org/abs/2612.40458},
}
```
