---
name: code-aesthetic-review
description: >-
  Review Rivus code, local diffs, modules, or directories for code aesthetics—
  naming clarity and domain consistency, redundant logic, module boundaries,
  abstraction depth, and maintainability—against classic engineering standards
  (A Philosophy of Software Design, Google Engineering Practices, Google
  C++/Python Style Guides, C++ Core Guidelines, PEP 8) calibrated to AGENTS.md
  and code/patterns.md. Use when the user asks for a code review, style/naming
  audit, modularity critique, or code-health check outside or alongside a PR.
---

# Code Aesthetic Review

Review code like a seasoned open-source maintainer: aim for **continuous
improvement over perfection**, optimize for **low cognitive load**, and ground
every finding in verified code evidence.

## 1. Calibrate to Rivus Ground Truth First

Always treat repository invariants as higher priority than generic style advice:

- Read [AGENTS.md](../../../AGENTS.md) and [code/patterns.md](../code/patterns.md)
  (architecture layers, zero Mooncake forks, zero inference-engine coupling in
  core, single-rank core, layer-agnostic kernels, C++ naming/unit conventions).
- Respect repo formatting configs (`.clang-format`, `pyproject.toml`,
  `.editorconfig`) and neighboring idioms in the same module before flagging
  inconsistency.

## 2. Four-Lens Audit

### Top-Down Review Sequence

Audit from coarse structure to fine implementation so architectural changes land before local polish:

1. **Modules & files**: directory flatness, clear facade vs. executor separation, single source of truth, strict layer boundaries.
2. **Classes & file structure**: cohesive ownership, domain naming consistency, public-first (top-down) file ordering.
3. **Public interfaces & contracts**: symmetric verbs, consistent units/defaults/types, and uniform lifecycle & error semantics across sibling APIs.
4. **Function internals**: dead branches, cross-file duplication, control-flow flatness, hot-path efficiency, and resource safety.

After any structural refactor (extracting a module, moving cleanup steps), re-verify exception-safety and lifecycle invariants before signing off.

### Lens A: Module Boundaries & Abstraction Depth
*(A Philosophy of Software Design; Google Engineering Practices)*

- **Deep vs. shallow modules**: flag thin wrappers whose interface is nearly as
  complex as their implementation or that expose internal mechanics.
- **Structural red flags**:
  - *Information leakage*: the same layout, invariant, or design decision
    duplicated across multiple modules or layers.
  - *Pass-through variables*: arguments threaded across multiple layers solely
    to reach one leaf function.
  - *Temporal coupling*: callers must invoke methods in an undocumented order.
  - *Conjoined methods*: two functions that cannot be understood independently.
  - *Special-case overload*: proliferating `if/else` branches where unifying
    the main path would absorb edge cases cleanly.
- **Anti-over-engineering**: flag speculative abstractions, unused hooks, or
  knobs built for hypothetical future needs.
- **Boundary hygiene**: verify public vs. internal header separation
  (`include/rivus/` vs. `src/core/` vs. `src/backends/` vs. `src/kernels/`), Python `__all__` / package
  boundaries, and absence of circular or cross-layer dependencies.

### Lens B: Naming Clarity & Domain Consistency
*(Google C++ / Python Style Guides; PEP 8; Rivus patterns.md)*

- **Scope-proportional naming**: concise identifiers are fine in tight local
  scopes (`i`, `it`), while cross-module/public symbols must convey intent
  without reading the implementation.
- **Domain vocabulary & units**: enforce one consistent term per concept
  (e.g., sender `Buffer`/`Pool` vs. receiver GPU `Ring`; bidirectional
  `local_addr`/`remote_addr` vs. unidirectional `src_addr`/`dst_addr`) and
  explicit physical units (`_bytes`, `_chunks`, `_blocks`, `_us`, `_ms`).
- **Cross-boundary symmetry**: keep C++ structs, YAML hardware profiles, RPC
  wire fields, Python bindings, and docs aligned in naming and semantics.
- **Casing & predicates**: match C++ (`PascalCase` actions/types, `snake_case`
  trivial accessors/fields, `snake_case_` private members, `kPascalCase`
  constants) and Python (PEP 8, clear boolean adjectives/`is_*` predicates).

### Lens C: Logic Conciseness, Redundancy & Resource Hygiene
*(C++ Core Guidelines; Clean Code)*

- **Eliminate redundancy**: flag duplicated logic across parallel paths
  (`RivusTransport`/`RivusCache`, Prefix/PD, `tp_sharded`/`replicated`),
  redundant cached state that can drift, dead code, unused parameters, and
  no-op branches.
- **Flatten control flow**: prefer early returns / guard clauses over deep
  nesting; keep functions focused on a single cohesive responsibility.
- **Ownership & hot-path discipline**: verify RAII / `try-finally` resource
  pairing, `const`-correctness, strong types over raw primitives, and zero
  unnecessary allocations/copies/locks on per-chunk or per-layer hot paths.
- **High-signal comments**: comments should explain *why* (invariants, thread
  ownership, lock requirements, protocol constraints), not restate *what* the
  code says.

### Lens D: Skeptical Verification

- Trace callers, sibling implementations, and tests before raising a finding.
  Drop speculative critiques or personal style preferences that contradict
  repo conventions.
- Deduplicate findings that share a single root cause.

## 3. Review Output Format

1. **High-Level Assessment**: 2–4 sentences summarizing overall design health
   and recurring structural themes.
2. **Triaged Findings** (aligned with [README.md § Findings](../README.md#findings), omitting empty buckets):
   - **critical** *(Blocking)*: broken invariants, lifecycle/DMA hazards, or
     core architecture boundary violations.
   - **major** *(Suggestion)*: structural modularity issues, duplicated/drifting
     logic, leaky abstractions, or public naming/API inconsistencies.
   - **minor** *(Nit)*: local readability, naming polish, or minor style cleanup.
3. **Per-Finding Details**:
   - Clickable file path & line range.
   - Concrete root cause and why it hurts clarity or maintainability.
   - Minimal, actionable refactor direction.
