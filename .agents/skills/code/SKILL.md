---
name: code
description: "Rivus C++, device kernels, Python package, examples, benchmarks, and build files (include/, src/, python/, tests/, examples/, benchmarks/, CMakeLists.txt, setup.py, pyproject.toml, .github/): read before writing or changing code, then check the change."
paths:
  - include/**
  - src/**
  - python/**
  - tests/**
  - examples/**
  - benchmarks/**
  - .github/**
  - CMakeLists.txt
  - setup.py
  - pyproject.toml
---

# Code

Rivus's core design invariants and implementation patterns live in [patterns.md](patterns.md) and [AGENTS.md](../../../AGENTS.md). This skill defines what to check before and after changing code.

## Write

1. Check [patterns.md](patterns.md) and [AGENTS.md](../../../AGENTS.md) before adding or modifying public interfaces, data structures, or module boundaries.
2. **Align skeleton before writing bodies**: for new modules or major features, confirm the 3-level skeleton (**file layout → class responsibilities & names → public method signatures**) before implementing internals, reducing late renames and refactor regressions.
3. Keep the layering strict:
   - `include/` and `src/` are pure data-plane code with no inference-engine or Mooncake-Store coupling; PyTorch/CUDA and device-kernel dependencies are isolated strictly inside `src/kernels/` (`src/kernels/cuda/kv_ops.cu`), and `pybind11` stays in `src/bindings/`.
   - `python/rivus/` never imports `sglang`, `vllm`, or `tvm::ffi`; inference-engine integration code belongs in `examples/`.
   - Depend on unmodified upstream Mooncake (`mooncake-transfer-engine` and `mooncake-store`) without requiring upstream patches.
4. Add or update unit tests (`tests/cpp/` for C++, `tests/` with `pytest` for Python/CUDA) for every behavioral change.
5. Run the check below and relevant tests before finishing.

## Check

```bash
python3 .agents/skills/code/check.py              # files changed against base
python3 .agents/skills/code/check.py FILE ...
```

| Rule | Severity | Reports |
|---|---|---|
| `code/ruff` | major | `ruff check` or `ruff format --check` fails on changed Python files (if `ruff` is installed) |
| `code/clang-format` | minor | `clang-format --dry-run --Werror` fails on changed C++/CUDA files (if `clang-format` is installed) |
| `code/boundary` | critical | core code (`include/`, `src/`, `python/rivus/`) imports/includes `sglang`, `vllm`, `tvm/ffi`, non-kernel `include/`/`src/` includes PyTorch/CUDA, or core headers/sources include optional backends or `pybind11` |
| `code/init` | major | a directory under `python/rivus/` with `.py` files and no `__init__.py` |

Then verify manually for every changed function:

- [ ] **Ownership & lifecycle**: every allocated GPU/CPU buffer, RDMA registration, session, or handle has one clear owner and is drained/released on both success and failure paths.
- [ ] **Fail-safe teardown & async ordering**: every teardown step in `close()` is independently error-isolated so one failure never skips downstream cleanup; `try/finally` drain paths remain safe after close; async copies precede synchronization events; completed handles release heavy resource references.
- [ ] **Memory & DMA safety**: source addresses are bounds-checked against registered local segments before gather/RDMA; no buffer is freed or reused before gather workers and RDMA/CUDA DMA have drained.
- [ ] **Single-rank core & distributed defaults**: `RivusTransport` and `TransportRuntime` stay single-rank (`tp_group` is opt-in for data-plane `AllGather`); avoid hardcoded colliding ports or unroutable wildcard/loopback peer addresses by default; isolate per-rank state/keys whenever ranks do not hold identical data.
- [ ] **Layer-agnostic kernels**: `src/kernels/cuda/kv_ops.cu` exposes pure memory/address primitives (`gather_paged_to_contiguous`, `scatter_contiguous_to_paged`, `scatter_strided_to_paged`, `signal_layer_pd_transfer_ready`) with no model-specific assumptions.
- [ ] **Boundary validation**: inputs and layouts are validated once at public entry points; hot paths avoid per-chunk/per-layer dynamic allocations and redundant checks.
- [ ] **Tests**: unit tests fail without the fix and cover error/cancellation paths where relevant.
