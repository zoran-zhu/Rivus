# Rivus

Rivus 是一个面向大语言模型推理的 **KV Cache 数据面传输引擎**，定位类似于 `mooncake-transfer-engine` 之于通用 RDMA 传输：它**零改动**构建在官方原版 `mooncake-transfer-engine` 和 `mooncake-store` 之上，向上为任意上层推理引擎（SGLang、vLLM 等）提供高性能的逐层 KV 传输与还原能力。

## 核心能力

- **发送端碎片聚合 + 直写 GPU Ring**：把分散在 CPU 内存中的 KV 页按模型层聚合到 LLC 友好的有界 gather buffer，再经 RDMA WRITE 直接写进接收端 GPU 环形缓冲，接收端无需经过 CPU 中转。同机默认也走 RDMA 路径，不和前向计算抢 CUDA stream。
- **逐层流水线流控**：通过接收端 pinned host memory 上的 doorbell/credit 与模型前向逐层重叠，GPU 只需极小固定接收显存（默认 4 个 layer slot）。
- **多流量共享轨级调度**：同一张 NIC 轨上的 Prefix 回载、PD 分离传输和后台 Offload 共用带宽配额与 gather buffer，Prefix/PD 优先、credit 阻塞时让出带宽、Offload 仅消耗剩余带宽。
- **TP 分片存储与还原**：支持 MLA/DSA 等跨 TP rank 重复 KV 按 `1/TP` 分片保存和传输，接收端经独立 NCCL 组 `AllGather` 后原地 scatter 进 GPU KV 池。
- **独立可控的速率策略**：数据面本身只提供限速执行接口；上层计算感知速率预测拆成可选的 `rate_policy.py` 模块，默认零预热开箱可用。
