---
name: code
description: "Rivus C++, CUDA kernels, Python package, examples, tools, and build files (cpp/, kernels/, python/, examples/, tools/, CMakeLists.txt, pyproject.toml, .github/): read before writing or changing code, then check the change."
paths:
  - cpp/**
  - kernels/**
  - python/**
  - tests/**
  - examples/**
  - tools/**
  - .github/**
  - CMakeLists.txt
  - pyproject.toml
---

# Code

Rivus's core design invariants and implementation patterns live in [patterns.md](patterns.md) and [AGENTS.md](../../../AGENTS.md). This skill defines what to check before and after changing code.

## Write

1. Check [patterns.md](patterns.md) and [AGENTS.md](../../../AGENTS.md) before adding or modifying public interfaces, data structures, or module boundaries.
2. Keep the layering strict:
   - `cpp/` and `kernels/` are pure data-plane modules with no inference-engine or Mooncake-Store coupling.
   - `python/rivus/` never imports `sglang`, `vllm`, or `tvm::ffi`; inference-engine integration code belongs in `examples/`.
   - Depend on unmodified upstream Mooncake (`mooncake-transfer-engine` and `mooncake-store`) without requiring upstream patches.
3. Add or update unit tests (`tests/cpp/` for C++, `tests/` with `pytest` for Python/CUDA) for every behavioral change.
4. Run the check below and relevant tests before finishing.

## Check

```bash
python3 .agents/skills/code/check.py              # files changed against base
python3 .agents/skills/code/check.py FILE ...
```

| Rule | Severity | Reports |
|---|---|---|
| `code/ruff` | major | `ruff check` or `ruff format --check` fails on changed Python files (if `ruff` is installed) |
| `code/clang-format` | minor | `clang-format --dry-run --Werror` fails on changed C++/CUDA files (if `clang-format` is installed) |
| `code/boundary` | critical | core code (`cpp/`, `kernels/`, `python/rivus/`) imports or includes `sglang`, `vllm`, or `tvm/ffi` |
| `code/init` | major | a directory under `python/rivus/` with `.py` files and no `__init__.py` |

Then verify manually for every changed function:

- [ ] **Ownership & lifecycle**: every allocated GPU/CPU buffer, RDMA registration, session, or handle has one clear owner and is drained/released on both success and failure paths.
- [ ] **Memory & DMA safety**: source addresses are bounds-checked against registered local segments before gather/RDMA; no buffer is freed or reused before gather workers and RDMA/CUDA DMA have drained.
- [ ] **Single-rank core**: `RivusTransport` and `TransportRuntime` stay single-rank; `tp_group` is optional and used only for data-plane `AllGather` when `tp_sharded` is enabled.
- [ ] **Layer-agnostic kernels**: `kernels/` exposes pure memory/address primitives (`gather_paged_to_contiguous`, `scatter_contiguous_to_paged`, `scatter_strided_to_paged`, `signal_layer_pd_transfer_ready`) with no model-specific assumptions.
- [ ] **Boundary validation**: inputs and layouts are validated once at public entry points; hot paths avoid per-chunk/per-layer dynamic allocations and redundant checks.
- [ ] **Tests**: unit tests fail without the fix and cover error/cancellation paths where relevant.
