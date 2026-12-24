# AGENTS.md

Rivus is a high-performance KV cache data-plane library for LLM serving, providing layer-wise GPU-direct prefix loading, GPU page packing/offload, and rate-controlled PD transfers with unmodified upstream Mooncake (`mooncake-transfer-engine` and `mooncake-store`) supported out of the box.

## Key Documents

- [.agents/skills/README.md](.agents/skills/README.md): project skills and automated check contract.
- [.agents/skills/code/patterns.md](.agents/skills/code/patterns.md): core module boundaries and implementation patterns.

## Working in This Repository

Before changing files, check which skills own them and read the matching `SKILL.md`:

```bash
python3 .agents/skills/route.py list
```

After making changes, run the area checks:

```bash
python3 .agents/skills/route.py check
```

## Non-Negotiable Boundaries

1. **Zero upstream Mooncake modifications**: depend only on unmodified official `mooncake-transfer-engine` and `mooncake-store` APIs.
2. **Zero inference-engine coupling in core**: `include/`, `src/`, and `python/rivus/` never import `sglang`, `vllm`, or `tvm::ffi`. Engine integrations live under `examples/`.
3. **Single-rank core**: `TransportRuntime` and `RivusTransport` are single-rank; `tp_group` is optional and used only for data-plane collective `AllGather` in `sharded` prefix / PD restore paths.
4. **Layer-agnostic device kernels**: `src/kernels/cuda/kv_ops.cu` (and future device kernels under `src/kernels/`) contains pure memory/address primitives (`gather_paged_to_contiguous`, `scatter_contiguous_to_paged`, `scatter_strided_to_paged`, `signal_layer_pd_transfer_ready`); non-kernel `include/` and `src/` sources stay pure C++20 without PyTorch or CUDA dependencies.

## Engineering & Review Principles

- **Skeleton before implementation**: for new modules or major features, align on file layout, class responsibilities, and public method signatures before writing internals.
- **Top-down review order**: review from coarse to fine — (1) module/file boundaries, (2) class responsibilities and naming, (3) public method contracts and consistency, (4) function internals — so structural changes land before local polish.
- **Flat, deep, single-source modules**: keep packages flat until a subdomain genuinely needs multiple cohesive modules; separate thin facades from dedicated executors; keep shared layouts and invariants in one single source of truth.
- **Public-first file layout**: order Python modules top-down (constants → short public DTOs → primary classes → public helpers → private `_` helpers/dataclasses at the bottom).
- **Explicit ownership & fail-safe teardown**: every resource has one clear owner; `close()` is lock-protected, idempotent, and isolates errors per teardown step so one failure never skips downstream cleanup; `try/finally` drain paths stay safe after close; async copies precede synchronization events; completed handles drop heavy references.
- **Distributed-safe defaults**: avoid hardcoded colliding ports or unroutable wildcard/loopback addresses by default; isolate per-rank state/keys whenever ranks do not hold identical data.
- **Review the whole affected surface**: after any structural refactor, re-verify sibling consistency, exception-safety, and lifecycle invariants rather than checking only the new lines.
- **Concise, high-signal comments**: document public contracts, invariants, ownership, and *why* — never narrate *what* or use decorative section banners.
- **Concise Conventional Commits**: use `<type>(<scope>): <description>` (imperative, lowercase, ≤50-char description / ≤72-char subject, no trailing period) as a single line by default, and always sign off with `git commit -s` (`Signed-off-by:`); only add a brief body paragraph to explain a non-obvious *why* — never a bullet-point changelog of files or edits.
