# [CPU] Graph Runner: Problem Assessment and Redesign Plan

SGLang 当前的 CPU Graph 方案（`CPUGraphRunner`）并非硬件级 Capture/Replay，而是基于 `torch.compile`（TorchDynamo + Inductor）配合手写 fake op 注册与静态分桶，在 CPU 上模拟 CUDA Graph 范式。本文结合当前代码实现，对 `CPUGraphRunner` 的三大核心问题（Prefill 收益低、冷启动编译时间过长、频繁出现性能 Regression）做根因评估，并提出分阶段演进与替代方案。

---

## 1. 现状与关键代码入口

| 模块 | 路径 | 说明 |
|------|------|------|
| CPU Graph 主实现 | `python/sglang/srt/model_executor/cpu_graph_runner.py` | 2400+ 行，包含 40+ fake op 注册、`_DynamoCompatible*` 代理类、Decode/Prefill 分桶捕获与动态回退 |
| CPU 分桶生成 | `python/sglang/srt/arg_groups/cuda_graph_hook.py` | `generate_cpu_graph_batch_sizes`，默认 `torch_compile_max_bs=32` 生成 24 个静态 bucket |
| AMX Attention Metadata | `python/sglang/srt/layers/attention/intel_amx_backend.py` | `init_forward_metadata` 在每次 replay 时重新分配并清零 `attn_logits` |
| Graph 初始化入口 | `python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py` | CPU Prefill / Decode runner 构造入口 |
| 环境变量开关 | `python/sglang/srt/environ.py` | `SGLANG_CPU_GRAPH_COMPILE_BACKEND`、`SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE`、`SGLANG_TORCH_DYNAMIC_SHAPE` |

---

## 2. 现有方案核心问题评估

### 2.1 Prefill 用处不大、Decode 才有用

- **Prefill（Compute-bound）**：CPU 上 Prefill 绝大部分耗时落在 AMX GEMM、`extend_attention_cpu` 与 MoE 等重算子上（毫秒级），Python dispatch 占比极低；真正的大头是大输入 `M` 下的权重重复读取与 L2/L3 cache blocking。按 `num_tokens` 分桶不仅收益微弱，还会因 padding 浪费宝贵的 AMX 算力，并显著拉长冷启动编译时间。
  - 仅在 **超短 Prompt / 极小 Chunked Prefill + 小模型或细粒度 MoE** 等碎片算子场景下存在微弱收益，**默认应彻底关闭 CPU Prefill Graph**。
- **Decode（Dispatch-bound + Memory-bandwidth-bound）**：单步 Decode 跨越 32~80 层，触发 500~1500 次细碎算子调用，且在多核 TP 下会放大 rank 间同步抖动；消除 Python/ATen dispatch 开销是 CPU Graph 的核心价值所在（预期稳定带来约 **10%–18%** 的 TPOT 收益）。

### 2.2 首次编译时间过长（生产落地最大阻塞）

1. **`O(层数 × 桶数)` 乘法爆炸**：
   - 默认 `torch_compile_max_bs=32` 下，`generate_cpu_graph_batch_sizes` 会生成 **24 个静态 Decode bucket**（`1..16, 18, 20, ..., 32`）。
   - `patch_model` 每次通过 `_make_compile_wrapper` 动态创建独立 wrapper 类并调用 `torch.compile(..., backend="inductor", dynamic=False)`，等于将 32~80 层同构 Transformer 展开成数千节点的巨型 FX 图，完整跑 **24 遍 Dynamo tracing + AOTAutograd + Inductor C++ codegen + `g++ -O3`**（encoder-decoder 翻倍到 48 遍；开启 prefill graph 还要额外叠加两套 token bucket 与 dynamic fallback）。
2. **多 TP 进程并发竞争与冷启动无复用**：
   - 多 TP rank 同时并发编译争抢 CPU/内存，且 `capture_one_batch_size` 中每个 bucket 均带 `tp_group.barrier()` 同步等待最慢 rank。
   - 容器化扩缩容场景下若未持久化 Inductor cache，每次冷启动耗时可达数十秒至数分钟。

### 2.3 频繁出现性能 Regression（实现 Bug + 结构性错配）

#### (1) 代码层面的热路径实现 Bug

- **每步 Decode 反复执行全局 Monkey-Patch**：
  - `CPUGraphRunner.execute()` 每次调用都会进入 `cpu_graph_patch_boundary_classes()`。由于平时 `_cpu_graph_patch_depth == 0`，**每个 decode step** 都会重新 `import` 10 个模块、遍历解包 `parallel_state` / `communication_op`、替换 10+ 个模块全局变量并在退出时还原；同时套用 `_disable_cpu_graph_custom_op_aliasing_check()`。在小 batch decode 下纯 Python 开销显著。
- **Replay 期间重复分配大 Buffer 与冗余拷贝**：
  - `prepare_replay()` 每次都调用 `intel_amx_backend.init_forward_metadata()`，后者每次执行 `torch.zeros((bs, num_head, num_kv_splits, v_head_dim + 1))` 重新分配并清零 `attn_logits`，触发内存分配与 page fault 抖动；exact-match 路径上也对 6~8 个输入 tensor 做了 `.copy_()` 与大量 `copy.copy()`。
- **Dynamo Guard 检查默认开启**：
  - `SGLANG_CPU_GRAPH_SKIP_GUARD_EVAL_UNSAFE` 默认为 `False`，每次静态图 replay 都要评估整网数百上千个 Dynamo guards。

#### (2) 架构与 Inductor 机制导致的结构性问题

- **Graph Break 引发负优化且维护极度脆弱**：
  - 当前全靠手写维护 40+ 个 `register_cpu_compile_fake` 与 `_DynamoCompatible*` 代理类。只要新算子漏注册 fake op、metadata 准备混入 forward、或碰到未 patch 的 `msgspec.Struct` / Python 分支，Dynamo 就会切出大量 Graph Break，变成“碎片图 + 频繁 guard 检查 + 反复进出 eager”，反比纯 eager 更慢。
- **Bucket Padding 击穿 CPU 内存带宽**：
  - 与 GPU 小 batch 主要是 launch-bound 不同，CPU Decode 很快受限于 DRAM 带宽。若 `bs=5` 被 pad 到 `bs=8`，多算的无效 token 在 GEMM / MoE / Attention 中实打实消耗内存带宽，瞬间吞没省下的 Python dispatch 收益。
- **Inductor 与手写 Kernel / NUMA 线程池冲突**：
  - `register_inductor_fallback_ops` 已将全部核心 `sgl_kernel::*` 设为不透明 fallback，Inductor 可优化空间极小；反而容易因 `auto_functionalize` 对 inplace op 插入隐式 `clone()`，或生成的 OpenMP loop 与 `SGLANG_CPU_OMP_THREADS_BIND` / oneDNN 发生线程竞争、L2/L3 cache 颠簸或跨 NUMA 访问。

---

## 3. 演进与替代方案设计

回归 CPU 后端第一性原理：**SGLang CPU 的重计算算子（AMX GEMM、Attention、MoE、GDN）均已是手写 C++ `sgl-kernel`，我们并不需要 Inductor 重新生成主干算子。** CPU Graph 真正需要解决的只有两件事：
1. **以极低冷启动成本消除 Python/ATen 调度开销**；
2. **消除少量零散小算子（Norm/RoPE/Residual/Activation）的访存往返**。

按投入产出比与演进周期，规划三个阶段：

### 阶段 1（短期止血，1–2 周）：热路径 Bug 修复 + 单层 Regional Compile + `bs=1`/Dynamic 双图

不推翻现有 `torch.compile` 链路，但彻底修正用法：

1. **默认禁用 CPU Prefill Graph**：仅保留 Decode Graph。
2. **立即修复热路径 Bug**：
   - 将 `cpu_graph_patch_boundary_classes` 移出每步 `execute()`（初始化长生命周期持有，或从源头消除对 `msgspec.Struct` 的动态 patch）。
   - 在 `intel_amx_backend.py` 中预分配并复用 `attn_logits` buffer，消除每步 `torch.zeros`。
   - 用 `TORCH_LOGS="graph_breaks,recompiles"` 排查并扫清主流模型的 graph break 与隐式 `clone()`；对静态图评估启用 `skip_guard_eval_unsafe=True`。
3. **放弃整网多桶编译，改为「单层 Regional Compilation + 2 份 Shape」**：
   - **按层编译复用**：只对单个 `DecoderLayer` 编译 1 次，32~80 个同构层共享编译产物，编译耗时从 `O(N_layers × N_buckets)` 降至 `O(1)`（分钟级 → 秒级），同时避开外层调度逻辑引发的 graph break。
   - **`bs=1`（静态）+ `bs >= 2`（`dynamic=True`）双图**：规避 PyTorch Dynamo 对 size=1 的 0/1 特化限制，彻底消灭 24 个 bucket 和 padding 带宽浪费。
   - 开启 `cpp_wrapper` 与 `TORCHINDUCTOR_CACHE_DIR` 持久化缓存；对固定部署机型可进一步用 **AOTInductor（AOTI）** 离线导出 `.so`，实现近零冷启动。

### 阶段 2（中期最优解，约 1 个月）：去 `torch.compile` 化 — 轻量 C++ Command Tape + Fused Kernel

最契合 SGLang CPU 现状的架构方向，彻底摆脱 Dynamo/Inductor 的脆弱性与维护成本：

1. **C++ Execution Tape（轻量指令录制与回放）**：
   - 初始化阶段通过轻量 trace（`make_fx` 或 C++ dispatcher hook）捕获单层/整网的底层 `sgl-kernel` 函数指针、固定 workspace slot 索引与动态 shape 绑定关系。
   - Decode 每步 Python 仅调用**一次** C++ `replay_tape(bs, kv_meta...)`，在无 GIL 的 C++ 紧循环中绕过 ATen Dispatcher 连续调用各 `sgl-kernel` 函数。
2. **补齐剩余小算子融合**：
   - 将原本依赖 Inductor 融合的少数胶水算子（如 `Add + RMSNorm + Quant`、`RoPE + KV Cache Store` 等）直接收口到 `sgl-kernel-cpu` 的 AVX-512/AMX fused kernel 中。
3. **核心优势**：**0 秒 `g++` 编译时间**；**100% 确定性执行（零 Inductor regression、零线程池冲突）**；**原生动态 `bs` 零 padding**。

### 阶段 3（长期极致性能）：C++ Native Decode Loop + 常驻线程池 + NUMA Scratchpad

消除 Python dispatch 后，多核 Xeon 小 batch TPOT 的下一个隐性瓶颈是 **算子间 OpenMP barrier 唤醒抖动** 与 **PyTorch CPU Allocator 抖动**：

- **C++ 层常驻线程池（Persistent Thread Pool）**：保留 SGLang Python 层的 RadixAttention 与 Continuous Batching 调度，将整步 Decode（含层内计算与 TP/EP 的 `shm_allreduce`）封装在同一个 C++ 常驻线程上下文中，通过轻量自旋/原子屏障衔接算子。
- **NUMA 感知静态 Scratchpad 内存规划**：在 C++ 层按 NUMA 节点预分配 L3 cache 友好的复用内存池，消除 Allocator 抖动与跨节点访存。

---

## 4. 方案综合对比

| 维度 | 现状 (`CPUGraphRunner`) | 阶段 1：Regional + `bs=1`/Dynamic + AOTI | 阶段 2：C++ Command Tape + Fused Kernel | 阶段 3：C++ Native + 常驻线程池 |
|------|-------------------------|------------------------------------------|-----------------------------------------|---------------------------------|
| **冷启动编译时间** | 极长（数十秒至数分钟） | 短（秒级；AOTI 近零） | **零编译（1–2 秒 trace）** | **零编译** |
| **Decode 收益** | 不稳定（易被 patch/guard/padding 抵消） | 稳定 +10%–15% | 稳定 +12%–18% | 最高（再消 OpenMP barrier 抖动） |
| **Regression 风险** | 高（Graph Break / Padding / Inductor 冲突） | 中低（仍依赖 Inductor codegen） | **极低（执行路径 100% 确定）** | **极低** |
| **Padding 浪费** | 有 | **无** | **无** | **无** |
| **新模型适配与维护** | 极高（2400 行 workaround + 40+ fake ops） | 中（仍需维护 fake ops） | **低（直接收口到 `sgl-kernel`）** | 较高（需维护模型 C++ 前向胶水） |
| **工程改造成本** | — | **低（1–2 周）** | 中（约 1 个月） | 高（架构级投入） |

---

## 5. 下一步执行计划

1. **先落地阶段 1 止血并建立基准**：
   - 在 Qwen3.8-27B / gemma-4-26B-A4B / Qwen3.6-35B-A3B 上使用 `TORCH_LOGS="graph_breaks,recompiles"` 量化当前 `CPUGraphRunner` 的编译耗时、graph break 数量与 Decode TPOT 对比（Eager vs 现状 Graph）。
   - 修复 `cpu_graph_patch_boundary_classes` 每步热路径 patch 与 `intel_amx_backend` 重复分配 `attn_logits` 问题；默认关闭 CPU Prefill Graph。
   - 验证单层 Regional Compilation + `bs=1`/Dynamic 双图对冷启动时间和 TPOT 的改善幅度。
2. **评审并启动阶段 2 原型**：
   - 盘点主流模型 Decode 单层内除 `sgl-kernel` 外的剩余 `aten` 胶水算子清单，评估 C++ Command Tape 原型与融合算子补齐工作量。
