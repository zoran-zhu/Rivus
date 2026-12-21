# Standalone Demos

Engine-free runnable examples exercising `RivusCache` and `RivusTransport` directly on PyTorch CUDA tensors.

## Overview & Files

- [local_demo.py](local_demo.py): single-GPU quickstart requiring no Mooncake master or RDMA NIC. Uses module-private `_FakeMooncakeStore` and `_FakeTransportRuntime` doubles to exercise real `RivusCache`, `RivusTransport`, `PDReceivePool`, `PDLayerSignal`, `ComputeRatePolicy`, and CUDA kernels end-to-end.
- [distributed_demo.py](distributed_demo.py): multi-node (or two-process) demo with **no fake doubles**, running unmodified `MooncakeDistributedStore`, `TransferEngine`, C++ `TransportRuntime` (RDMA or TCP), `RivusCache`, and `RivusTransport` for cross-node Prefix load and layer-wise PD.

## Prerequisites

- Follow the root [Build & Install](../../README.md#build--install) steps to install `rivus` and build `rivus._C` on a CUDA GPU host (`rivus._kernels` compiles lazily via JIT or can be pre-built AOT).
- For `distributed_demo.py`: build `rivus._C` with `-DRIVUS_WITH_MOONCAKE=ON`, install official `mooncake`, and run a `mooncake_master` reachable from both nodes.

## Run

### 1. Local Single-GPU Demo

```bash
python3 examples/standalone/local_demo.py
python3 examples/standalone/local_demo.py --compute-policy
```

### 2. Multi-Node Demo (RDMA or TCP)

Start Node A (`--role prefill`) first, then Node B (`--role decode`):

```bash
# Node A (Prefill / Prefix Producer)
python3 examples/standalone/distributed_demo.py \
  --role prefill \
  --master-addr <MASTER_IP>:50051 \
  --local-host <NODE_A_IP> \
  --coord-host 0.0.0.0 --coord-port 29510 \
  --protocol rdma --nic mlx5_0

# Node B (Decode / Prefix Consumer)
python3 examples/standalone/distributed_demo.py \
  --role decode \
  --master-addr <MASTER_IP>:50051 \
  --local-host <NODE_B_IP> \
  --coord-host <NODE_A_IP> --coord-port 29510 \
  --protocol rdma --nic mlx5_0
```

For single-machine two-process testing without RDMA hardware, start a local `mooncake_master` on `127.0.0.1:50051` and pass `--protocol tcp --local-host 127.0.0.1 --coord-host 127.0.0.1` (and omit `--nic`).

## Verification

Both demos compare transferred KV tensors across all layers and buffers against the source tensors and print an `[OK]` summary line on bit-exact match.
