# AGENTS.md

Rivus is a standalone KV Cache data-plane transport engine built on unmodified upstream Mooncake (`mooncake-transfer-engine` and `mooncake-store`), providing layer-wise GPU-direct prefix loading, GPU page packing/offload, and rail-scheduled PD transfers for LLM inference engines.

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
2. **Zero inference-engine coupling in core**: `cpp/`, `kernels/`, and `python/rivus/` never import `sglang`, `vllm`, or `tvm::ffi`. Engine integrations live under `examples/`.
3. **Single-rank core**: `TransportRuntime` and `RivusTransport` are single-rank; `tp_group` is optional and used only for data-plane NCCL `AllGather` in `tp_sharded` / PD restore paths.
4. **Layer-agnostic CUDA kernels**: `kernels/` contains pure memory/address primitives (`gather_paged_to_contiguous`, `scatter_contiguous_to_paged`, `scatter_strided_to_paged`, `signal_layer_pd_transfer_ready`).
