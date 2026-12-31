# [CPU] Xeon 26'Q4 INT4 KPI: Gap Analysis and Optimization Plan

在 PR [#57155](https://github.com/sgl-project/sglang/pull/57155)（CPU MoE / GEMM 算子优化）合入 SGLang `main` 后，Xeon INT4 关键模型的 TTFT 与 TPOT 均取得显著加速，但 P0 模型距离 26'Q4 Projection 目标（≥ 90%）仍有明显差距。本文梳理 26'Q4 KPI 模型清单、当前性能状态与 Profiling 拆解、各模型核心 Hotspot 算子及受 TP 切分影响的真实 shape，并制定下一步优化计划。

---

## 1. 26'Q4 KPI Model List

| 模型 (INT4) | 优先级 | 达成目标 | 架构特征 | 典型 Xeon TP | JIRA | 当前状态 |
|---|---:|---:|---|---:|---|---|
| **Qwen3.8-27B** | **P0** | **≥ 90%** | 64L Dense + Hybrid GDN（48 GDN + 16 Full Attn） | TP=2 | `SGLANGT-1948` | 第一轮 PR 已合入 `main`；预计 TTFT **~84%**、TPOT **~65%**（待标准 KPI 机复测 & 第二轮冲刺） |
| **gemma-4-26B-A4B** | **P0** | **≥ 90%** | 30L MoE (`E=128, topk=8`) + Dense MLP + 25 SWA / 5 Global Attn | TP=2 | `SGLANGT-1949` | 第一轮 PR 已合入 `main`（`#63440` 修复 MoE 回归）；预计 TPOT **~89.5%**、TTFT **~83%–85%** |
| **Qwen3.6-35B-A3B** | **P1** | **≥ 80%** | 40L MoE (`E=256, topk=8`) + Shared Expert + Hybrid GDN（30 GDN + 10 Full Attn） | TP=1 / TP=2 | `SGLANGT-1951` | **TPOT 已达标 (97.92%)**；`#62804`/`#62121`/`#62929` 合入后预计 TTFT 已越过 80%，待标准机验收 |
| **Granite** | 待定 | 待定 | Dense（Granite 4.2 系列） | 待定 | — | 刚合入上游，待补验证与 Profiling |
| **Nemotron** | 待定 | 待定 | Hybrid Mamba2 + MoE + Attn | 待定 | — | 尚未合入上游，待补状态与 Profiling |
| **Ministral** | 待定 | 待定 | Dense（Ministral-3 系列） | 待定 | — | 尚未合入上游，待补状态与 Profiling |

---

## 2. 目前状态与性能分析

### 2.1 端到端 KPI 现状

对比基线：WW52 weekly baseline (`353db6c`) → SGLang `main` (`2a22cba`，含 PR `#57155` `326c444`)：

| Model (INT4) | TTFT Before (ms) | TTFT After (ms) | TTFT Speedup | % TTFT Proj | TPOT Before (ms) | TPOT After (ms) | TPOT Speedup | % TPOT Proj | Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3.8-27B** | 5924.08 | 3369.86 | 1.76× | **70.93%** | 64.96 | 62.08 | 1.05× | **60.78%** | P0 / ≥ 90% |
| **gemma-4-26B-A4B** | 10636.07 | 3941.51 | 2.70× | **74.39%** | 78.67 | 64.46 | 1.22× | **79.69%** | P0 / ≥ 90% |
| **Qwen3.6-35B-A3B** | 4777.73 | 3874.21 | 1.23× | **76.39%** | 55.56 | 51.20 | 1.09× | **97.92%** | P1 / ≥ 80% |

### 2.2 分模型 Profiling 拆解与根因分析

#### (1) Qwen3.8-27B (`SGLANGT-1948`, TP=2, rank mean)

- **Prefill（1 × 2048 tokens）**：Profile step `1698.10 ms` vs Projection `1024.47 ms`，总 Gap **`+673.63 ms`**。
  - **Dense GEMM**：`1221.46` vs `849.54 ms`（**`+371.92 ms`**，占总 Gap **55.2%**）— 第一大瓶颈。
  - **Communication**：`108.71` vs `10.44 ms`（**`+98.26 ms`**，14.6%）。
  - **GDN**：`169.88` vs `79.87 ms`（**`+90.00 ms`**，13.4%）。
  - **Small ops + Idle + Tensor glue**：`84.39 (+54.92)` + `53.36` + `19.38 ms`。
- **Decode（batch=3, 5 post-warmup steps）**：Profile step `53.16 ms` vs Projection `37.73 ms`，总 Gap **`+15.43 ms`**。
  - **Dense GEMM**：`33.60` vs `25.03 ms`（**`+8.58 ms`**，占总 Gap **55.6%**）— 第一大瓶颈。
  - **GDN**：`4.77` vs `1.96 ms`（**`+2.81 ms`**，18.2%）。
  - **Compiled-region gaps + Step start/end**：`2.27 + 0.73 = 3.00 ms`（19.4%）。
  - **Small ops + Communication**：`1.86 (+1.82)` + `1.58 (+1.56) ms`。

#### (2) gemma-4-26B-A4B (`SGLANGT-1949`, TP=2)

- **Prefill（OP-level 拆解）**：
  - **`fused_experts_cpu`** (30 calls)：TP0 `1733.17` / TP1 `1544.78` vs Proj `835.71 ms`（Avg Gap **`+803.27 ms`**，实测慢 ~2×）— 第一大瓶颈。
  - **`int4_scaled_mm_cpu` 合计**（QKV `+218.96` + FFN2 `+115.32` + Attn Proj `+112.16` + Gate/Up `+95.64`）：总 Avg Gap **`+542.07 ms`** — 第二大瓶颈。
  - **Communication 合计**（`shm_allreduce — MoE` `+154.28` + `Dense MLP` `+101.38` + `shm_allreduce_gemma_norm_cpu` `+51.43`）：总 Avg Gap **`+307.09 ms`**。
  - **`extend_attention_cpu — Global`** (5 calls)：`185.58 / 168.82` vs `81.21 ms`（Avg Gap **`+95.99 ms`**）。
  - **`gelu_tanh_and_mul_cpu`** (30 calls)：`60.21 / 56.51` vs `2.73 ms`（Avg Gap **`+55.63 ms`**，慢 ~22×）。
- **Decode（OP-level 拆解）**：
  - **`decode_attention_cpu — SWA`** (25 calls)：`10.50 / 10.40` vs `7.35 ms`（Avg Gap **`+3.10 ms`**）— Decode 第一大瓶颈。
  - **Communication 合计**：`shm_allreduce_gemma_norm_cpu` (`+0.98`) + `MoE` (`+0.50`) + `Dense MLP` (`+0.43`) = **`+1.91 ms`**。
  - **`int4_scaled_mm_cpu`**：Attn Proj (`+0.78`) + FFN2 (`+0.64`) = **`+1.42 ms`**。
  - **`weight_packed_linear — Router GEMM`** (30 calls)：`0.83 / 0.81` vs `0.09 ms`（Avg Gap **`+0.73 ms`**，慢 ~9×）。

#### (3) Qwen3.6-35B-A3B (`SGLANGT-1951`)

- **TPOT 已达 97.92%**，远超 P1 ≥ 80% 目标；**TTFT 为 76.39%**，仅差 3.6pp。
- **Prefill（1 × 2048 tokens）**：Profile step `370.02 ms` vs Projection `301.43 ms`，总 Gap **`+68.59 ms`**。
  - **Routed MoE 反而超预期**：`129.71` vs `166.03 ms`（**`-36.32 ms`**），说明 INT4 MoE 并非在所有模型上都慢。
  - 真正拉低 TTFT 的前三项：**GDN**（`+33.75 ms`）、**Dense GEMM**（`+22.82 ms`）、**Communication**（`+22.54 ms`），以及 Router（`+6.03 ms`）、Shared gate/merge（`+4.16 ms`）、Attn core（`+4.21 ms`）。

### 2.3 关键共性洞察

1. **INT4 Dense GEMM 在 Prefill 与 Decode 走两条完全不同的内核路径**：
   - `can_use_brgemm` 阈值为 `M > 4`：Prefill（`M ≥ 256`）走 `unpack_int4_to_int8` + AMX `brgemm`；Decode（`M = 1, 3, 4`）走 `tinygemm_kernel_int4_w4a8_small_m`（AVX-512 VNNI）。
   - Qwen3.8-27B 在 Prefill（+372 ms）与 Decode（+8.58 ms）均以 Dense GEMM 为第一大 Gap，两条路径都需要针对性优化。
2. **INT4 MoE 的瓶颈高度集中在 Gemma-4 TP=2 的特定配置**：
   - `Qwen3.6-35B-A3B` MoE 已快于 Projection，而 `gemma-4-26B-A4B`（TP=2，`E=128, topk=8, N=352, K=2816, gelu`）慢 2×，需重点排查 `N=352`（非 128 对齐 / 11×32 tile 切分）、`gelu` 激活路径、group size（如 `gs=32`）以及 per-expert `m_size` 分布下的 unpack / BRGEMM 效率。
3. **Gemma-4 Prefill 的通信 Gap 包含明显的 TP 计算不均等待**：
   - `fused_experts_cpu` 上 TP0 比 TP1 慢 **188.4 ms**（`1733.2` vs `1544.8 ms`），随后的 `shm_allreduce — MoE` 上 TP1 比 TP0 多等了 **195.5 ms**（`299.7` vs `104.1 ms`）。这部分通信 Gap 本质上是 TP0/TP1 负载不均或绑核/NUMA 抖动造成的 barrier 等待，优先解决算子本身即可同步释放通信时间。

### 2.4 第一轮优化合入后端到端实测结果（`base` / `#57155` / `main`）

在第一轮核心算子 PR 全部合入上游 `main`（`7befe72e72`，包含 [`#62121`](https://github.com/sgl-project/sglang/pull/62121) INT4 Dense GEMM、[`#62759`](https://github.com/sgl-project/sglang/pull/62759) GeLU/Extend/Decode Attn、[`#62804`](https://github.com/sgl-project/sglang/pull/62804) `intel_amx` GDN/KDA、[`#62929`](https://github.com/sgl-project/sglang/pull/62929) `shm_allreduce`、[`#63118`](https://github.com/sgl-project/sglang/pull/63118) `weight_packed_linear` 以及 [`#63440`](https://github.com/sgl-project/sglang/pull/63440) 回退 `#62369` MoE 回归）后，使用 [`sgl-cpu-tests/models/`](https://github.com/mingfeima/sgl-cpu-tests) 在 **ShareGPT 真实语料**下对两个 P0 模型做统一 **2×3 端到端对比**。

- **评测配置**：Xeon 6（`AvenueCity` ES，2×120C，`TP=2` 绑核 `40-79|80-119`，`libtcmalloc` + `libiomp5`，`governor=performance`，`--attention-backend intel_amx --disable-radix-cache --disable-overlap-schedule`，`ENABLE_TORCH_COMPILE=0` Eager 模式直接隔离内核收益）；Serving `BS=3, IN=2048, OUT=2048, num_prompts=3, warmup=3` + 单请求精确 `1×2048` Prefill 探针（`iters 1..3` 均值）。
- **对比版本**：
  1. **`base` (`dec4c790ce`)**：`#57155` 合入前基线（INT4 weight-only dequant→BF16 + Triton/PyTorch GDN）
  2. **`#57155` (`326c44467e`)**：首版 INT4 W4A8 (`K-block=512`) Dense / MoE GEMM
  3. **`main` (`7befe72e72`)**：第一轮 26'Q4 INT4 KPI 优化全部合入版

#### (1) `Qwen3.8-27B` (`INCModel4/Qwen3.8-27B-W4A16-AutoRound`, TP=2)

| 指标 | `base` (`dec4c790ce`) | `#57155` (`326c44467e`) | **`main` (`7befe72e72`)** | vs `base` | vs `#57155` |
|---|---:|---:|---:|---:|---:|
| **2048 Prefill 探针 (ms)** ↓ | 4072.9 | 2602.0 | **2618.7** *(注)* | **1.56×** | 0.99× *(持平)* |
| **2048 Prefill 吞吐 (tok/s)** ↑ | 502.8 | 787.1 | **782.1** | **1.56×** | 0.99× *(持平)* |
| **Serving Mean TTFT (ms)** ↓ | 9310.3 | 5866.1 | **5784.2** | **1.61×** | **1.01×** |
| **Serving Median TTFT (ms)** ↓ | 11887.9 | 7485.3 | **7368.8** | **1.61×** | **1.02×** |
| **Serving Mean TPOT (ms)** ↓ | 108.95 | 105.75 | **100.29** | **1.09×** | **1.05×** |
| **Output Throughput (tok/s)** ↑ | 26.44 | 27.63 | **29.11** | **1.10×** | **1.05×** |
| **Total Throughput (tok/s)** ↑ | 52.88 | 55.26 | **58.21** | **1.10×** | **1.05×** |

> *注：该 `AvenueCity` 早期工程样片在 AMX 负载下常态频率落于 `~1.15 GHz`（偶发 boost 至 `~1.54–1.75 GHz` 时，同一代码曾测得 `2048 Prefill = 2012.5 ms`、`Mean TTFT = 4614.6 ms`）；上表三列均在稳态 `~1.15 GHz` 下测得（当前 `main` Prefill CPU Torch Profiler 拆解：`int4_scaled_mm_cpu` 256 次占 `1991.5 ms / 70.7%`，`chunk_gated_delta_rule_cpu` 48 次 `225.2 ms / 8.0%`，`shm_allreduce` 129 次 `156.7 ms / 5.6%`，其余算子合计 `~340 ms`）。开启 CPU Graph（`ENABLE_TORCH_COMPILE=1`）后，`main` 的 Decode Mean TPOT 可由 `100.29 ms` 进一步降至 **`75.6 ms`**。*

#### (2) `gemma-4-26B-A4B` (`INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound`, TP=2)

| 指标 | `base` (`dec4c790ce`) | `#57155` (`326c44467e`) | **`main` (`7befe72e72`)** | vs `base` | vs `#57155` |
|---|---:|---:|---:|---:|---:|
| **2048 Prefill 探针 (ms)** ↓ | 1884.0 | 734.5 | **639.5** | **2.95×** | **1.15×** |
| **2048 Prefill 吞吐 (tok/s)** ↑ | 1087.1 | 2788.1 | **3202.3** | **2.95×** | **1.15×** |
| **Serving Mean TTFT (ms)** ↓ | 4314.8 | 1664.7 | **1488.6** | **2.90×** | **1.12×** |
| **Serving Median TTFT (ms)** ↓ | 5476.5 | 2068.9 | **1863.1** | **2.94×** | **1.11×** |
| **Serving Mean TPOT (ms)** ↓ | 62.56 | 56.69 | **50.46** | **1.24×** | **1.12×** |
| **Output Throughput (tok/s)** ↑ | 46.39 | 52.17 | **58.60** | **1.26×** | **1.12×** |
| **Total Throughput (tok/s)** ↑ | 92.79 | 104.35 | **117.21** | **1.26×** | **1.12×** |

#### (3) 对照 26'Q4 Projection（≥ 90%）达成率评估

以 2.1/2.2 节标准 KPI 机器上的 `#57155` 实测 `% Proj` 为锚点，结合端到端加速比与分算子收益核验：

| 模型 | 指标 | `#57155` 起点 | 达 **90%** 所需加速 (vs `#57155`) | 当前 `main` 加速比 | **预计 `% Projection`** | 缺口诊断 |
|---|---|---:|---:|---:|---:|---|
| **`gemma-4-26B-A4B`** | **TPOT** | 79.69% (`64.46 ms`) | `1.129×` (`≤ 57.08 ms`) | **`1.124×`** | **~89.5%** | Eager 基本压线；但开启 `torch.compile` Graph 存在退化（`246.5 ms`），需先止血 |
| | **TTFT** | 74.39% (`3941.5 ms`) | `1.210×` (`≤ 3257.9 ms`) | **`1.118×–1.149×`** | **~83.2%–85.4%** | 差 ~5–7 pp：`#62369` 回退后 `fused_experts_cpu` 仍停留在 `#57155` 水平 |
| **`Qwen3.8-27B`** | **TTFT** | 70.93% (`3369.9 ms`) | `1.269×` (`≤ 2655.8 ms`) | **分算子核验 `~1.19×`** | **~84.1%** | 差 ~6 pp（约 `100–150 ms`）：`int4_scaled_mm_cpu` 占 70.7%，Stage 0 量化受 20-way L2 snoop 拖累 |
| | **TPOT** | 60.78% (`62.08 ms`) | **`1.481×` (`≤ 41.92 ms`)** | **`1.054×–1.09×`** | **~64%–66%** | 差 ~25 pp（最大缺口）：Step 外框架开销 + Graph 间隙占 `~12 ms`，叠加 KPI 机 Decode GEMM 偏慢 |

---

## 3. 主要 Hotspot 算子及按模型的 Shape（含 TP 切分）

> 约定：
> - **GEMM** 按 `(N, K)` 表示 per-rank 输出维度 × 输入维度；**MoE** 按 `(E, topk, N, K)` 表示 per-rank intermediate size `N`。
> - **M 维度**：Decode 重点看 `M ∈ {1, 3, 4, 16}`（覆盖 `bs=3` small-M 路径）；Prefill 重点看 `M ∈ {256, 512, 1024, 2048, 4096}`（覆盖 `1×2048`）。

### 3.1 Dense GEMM（`int4_scaled_mm_cpu` / `weight_packed_linear`）

| 模型 | Layer / OP | TP 切分方式 | Full `(N, K)` | Per-Rank `(N, K)` | 重点阶段 |
|---|---|---|---:|---:|---|
| **Qwen3.8-27B** (TP=2) | MLP `gate_up_proj` (64L) | ColumnParallel (`N/TP`) | `(34816, 5120)` | **`(17408, 5120)`** | Prefill + Decode |
| | MLP `down_proj` (64L) | RowParallel (`K/TP`) | `(5120, 17408)` | **`(5120, 8704)`** | Prefill + Decode |
| | GDN `in_proj_qkvz` (48L) | ColumnParallel (`N/TP`) | `(16384, 5120)` | **`(8192, 5120)`** | Prefill + Decode |
| | Attn `qkv_proj` (16L, gated Q) | ColumnParallel (`N/TP`) | `(14336, 5120)` | **`(7168, 5120)`** | Prefill + Decode |
| | GDN / Attn `o_proj` (64L) | RowParallel (`K/TP`) | `(5120, 6144)` | **`(5120, 3072)`** | Prefill + Decode |
| **gemma-4-26B-A4B** (TP=2) | SWA `qkv_proj` (25L) | ColumnParallel (`N/TP`) | `(8192, 2816)` | **`(4096, 2816)`** | Prefill + Decode |
| | Global `qkv_proj` (5L, `d=512`) | ColumnParallel (`N/TP`) | `(10240, 2816)` | **`(5120, 2816)`** | Prefill |
| | SWA `o_proj` (25L) | RowParallel (`K/TP`) | `(2816, 4096)` | **`(2816, 2048)`** | Prefill + Decode |
| | Global `o_proj` (5L) | RowParallel (`K/TP`) | `(2816, 8192)` | **`(2816, 4096)`** | Prefill |
| | Dense MLP `gate_up` (30L) | ColumnParallel (`N/TP`) | `(4224, 2816)` | **`(2112, 2816)`** | Prefill |
| | Dense MLP `down_proj` (30L) | RowParallel (`K/TP`) | `(2816, 2112)` | **`(2816, 1056)`** *(K%128≠0, K%32=0)* | Prefill + Decode |
| | Router `proj` (30L, BF16) | Replicated (不切分) | `(128, 2816)` | **`(128, 2816)`** | Decode (`+0.73 ms`) |
| **Qwen3.6-35B-A3B** (TP=1/2) | GDN `in_proj_qkvz` (30L) | ColumnParallel (`N/TP`) | `(12288, 2048)` | TP1 `(12288, 2048)` / TP2 `(6144, 2048)` | Prefill |
| | Attn `qkv_proj` (10L) | ColumnParallel (`N/TP`) | `(9216, 2048)` | TP1 `(9216, 2048)` / TP2 `(4608, 2048)` | Prefill |
| | GDN / Attn `o_proj` (40L) | RowParallel (`K/TP`) | `(2048, 4096)` | TP1 `(2048, 4096)` / TP2 `(2048, 2048)` | Prefill |
| | Shared Expert `gate_up` / `down` | Col / Row | `(1024, 2048)` / `(2048, 512)` | TP2 `(512, 2048)` / `(2048, 256)` | Prefill |

### 3.2 Fused MoE（`fused_experts_cpu`）

| 模型 | TP | Per-Rank `(E, topk, N, K)` | Activation | 重点阶段与说明 |
|---|---:|---|---|---|
| **gemma-4-26B-A4B** | **TP=2** | **`(128, 8, 352, 2816)`** *(N=11×32, N%128≠0)* | `gelu` | **Prefill 最大 Gap (`+803.3 ms`)**；同时看 Decode `M=1, 3, 4` |
| **gemma-4-26B-A4B** | TP=1 | `(128, 8, 704, 2816)` | `gelu` | TP=1 对照 |
| **Qwen3.6-35B-A3B** | **TP=1 / TP=2** | **`(256, 8, 512, 2048)`** / **`(256, 8, 256, 2048)`** | `silu` | Prefill 达标对照组 |

### 3.3 非 GEMM / MoE 重点 Hotspot

| 算子 | 对应模型 | Per-Rank Shape (TP=2) | 重点阶段 & Gap |
|---|---|---|---|
| **GDN** (`chunk_gated_delta_rule` / `recurrent_update`) | **Qwen3.8-27B** | `H=8, Hv=24, D=128`, 48L, `T=2048` / `bs=3` | Prefill `+90.0 ms`, Decode `+2.81 ms` |
| **GDN** | **Qwen3.6-35B-A3B** | TP1 `(16, 32, 128)` / TP2 `(8, 16, 128)`, 30L, `T=2048` | Prefill `+33.75 ms`（该模型第一大 Gap） |
| **`decode_attention_cpu — SWA`** | **gemma-4-26B-A4B** | `num_heads=8, num_kv_heads=4, head_dim=256, window=1024`, 25L | Decode **`+3.10 ms`**（该模型 Decode 第一大 Gap） |
| **`extend_attention_cpu — Global`** | **gemma-4-26B-A4B** | `num_heads=8, num_kv_heads=1, head_dim=512, T=2048`, 5L | Prefill `+95.99 ms` |
| **`gelu_tanh_and_mul_cpu`** | **gemma-4-26B-A4B** | `M=2048, N=1056`（Dense MLP intermediate/2）, 30L | Prefill `+55.63 ms`（慢 22×） |

---

## 4. 下一步计划

### 4.1 第一轮优化收口状态

- [x] **P0-1 INT4 Dense GEMM**：[`#62121`](https://github.com/sgl-project/sglang/pull/62121) 已合入（Prefill `parallel_2d(1,2)` + `C` tile 融合，Decode 2N VNNI 微内核）。
- [x] **P0-3 GDN / KDA & `intel_amx` Linear Attention**：[`#62804`](https://github.com/sgl-project/sglang/pull/62804) + [`#63172`](https://github.com/sgl-project/sglang/pull/63172) 已合入（GDN Prefill 最高 2.0×、融合 gating、Decode/Verify 全面加速）。
- [x] **P0-4 Gemma-4 & Skinny/Router GEMM 快赢项**：[`#62759`](https://github.com/sgl-project/sglang/pull/62759)（`gelu_tanh_and_mul` 3.7×、`extend_attention` 3.1×、`decode_attention` 1.36×–1.60×）+ [`#63118`](https://github.com/sgl-project/sglang/pull/63118)（`weight_packed_linear` 任意 OC Split-K & `linear_bf16_fp32_cpu`）已合入。
- [x] **P1 `shm_allreduce` 优化**：[`#62929`](https://github.com/sgl-project/sglang/pull/62929) 已合入（单 OMP 区 per-thread 同步 + AVX-512 BF16，20 MiB Prefill 2.27×、Decode 1.47×–1.54×）。
- [~] **P0-2 INT4 MoE Prefill**：[`#62369`](https://github.com/sgl-project/sglang/pull/62369) 因真实偏斜路由下静态 LPT 分桶与 `parallel_2d` 错配及 Stage 2 预解包 L3 污染导致 Gemma-4 E2E 退化，已由 [`#63440`](https://github.com/sgl-project/sglang/pull/63440) 回退，转入第二轮重设计。

---

### 4.2 第二轮冲刺计划（目标：双 P0 模型全面跨过 ≥ 90% Projection）

按 **ROI（收益 / 改动成本）与达标阻塞度** 重新排定优先级：

#### Step 0：已知退化快修 + 标准机基线校准（最高 ROI，先行清障）
- **低成本高确定性修复**：① `qwen3_5.py` 将 `Hv/Hk = 3` 补入 CPU `_GDN_FUSED_QKVZBA_RATIOS`，消除 Qwen3.8 48L GDN 退回 Python `split + contiguous + cat`；② `rope.cpp` 补齐 2D `mrope` AVX-512 向量化与纯文本等值行快路径（消除标量循环）；③ 默认关闭无正收益的 CPU Prefill Graph。
- **官方 KPI 机复测**：验收 `Qwen3.6` TTFT（≥ 80%），核查 `Qwen3.8` Decode GEMM（`33.6 ms` vs 单节点 `23.8 ms`）跨 NUMA 页分布与绑核差异。

#### P0-A：CPU Graph Runner 止血与 Decode 去框架开销（头号缺口：Qwen3.8 TPOT 差 ~25pp + Gemma-4 Graph 退化）
- 详见 [`09-cpu-graph-runner.md`](./09-cpu-graph-runner.md)。移除每步 `cpu_graph_patch_boundary_classes` 热路径 patch 与 `attn_logits` 重复分配，修复 Gemma-4 `--enable-torch-compile` 退化（`50.5 → 246.5 ms`）。
- 落地单层 Regional Compile（`bs=1` 静态 + `bs>=2` Dynamic 双图），压降 Qwen3.8 Decode `~12 ms` 调度与 `Compiled-region gaps`，中期演进至零编译 C++ Command Tape。

#### P0-B：MoE 动态原子 Tile-Queue 调度（冲刺 Gemma-4 TTFT ≥ 90%）
- 针对 ShareGPT 偏斜路由（35–124 活跃专家、热点达 64 blocks），以单 OMP 区 + 持久原子 `(expert_id, mb_tile, nb_chunk)` 队列替代静态分桶，同线程连续领块复用私有 L1d/L2 `B_tmp`（零全局扩容、零 L3 污染），并补回 `accum_mxfp4_w4a8_C_tile`；在 `uniform + zipf(a=2.0)` 门禁下提速 15%–20% 即可达标。

#### P0-C：W4A8 `int4_scaled_mm_cpu` 内部量化与 `Aq` L2 Snoop 消除（冲刺 Qwen3.8 TTFT ≥ 90%，兼顾 Gemma-4）
- **设计约束**：CPU INT4 W4A8 采用 `K_BLOCK=512` 分组非对称 `(Aq, As, Azp)`，与 CUDA 对称 FP8/FP4 2-tuple 边界不对齐，不再跨模型层强耦合前置量化融合（纯 BF16 融合已收口至 P1-A），全部优化收口在 C++ 内核与 `cpu::Workspace` 内部（对 Python 零侵入）。
- **技术方案**：① 大 `M` Prefill（受 `aq_bytes` 与 `N` 维共享度门控）对 `Workspace` 中的 `Aq` 做双缓冲/槽位轮转，消除 Stage 0 覆写 20 核私有 L2 `Shared` 态缓存行触发的 `S→M` snoop 风暴（同步惠及 `mxfp4`/`int8`）；② 在 `gemm_int4.cpp` 内部探索单 OMP 区 / 按 tile 就地量化，减少 Stage 0→Stage 1 barrier 与 `Aq` 写回重读开销。

#### P1-A：对齐 CUDA 路径的小算子融合与小 Batch 并行度治理（双模型 TTFT/TPOT 余量补强，不耦合 Quant）
- **通用跨模型融合（最高 ROI）**：`shm_allreduce + residual_add + (gemma_)rmsnorm` 单 OMP 区融合（纯 BF16 输出，直接挂接 `layer_boundary/fusions/allreduce.py` 的 `forward_with_allreduce_fusion`，覆盖 Qwen3.8 128 次/步 + Gemma-4 60 次/步，省 1 次 40 核 barrier 与 L3/DRAM 往返）。
- **Qwen3.8 / Qwen3.5（Hybrid GDN）**：① GDN Decode 融合 `qkvz/ba unpack + causal_conv1d_update`（对齐 CUDA `use_fused_proj_conv`，并合并 `conv.cpp` 内部两次 `parallel_for`，48 层 144→48 次启动）；② GDN Prefill 放宽 `causal_conv1d_fwd_cpu` / `fused_rmsnorm_gated_cpu` row-stride，复用 CUDA/HIP `qwen3_5_gdn_prefill_projection_views` 零拷贝视图；③ Full-Attn `fused_qk_gemma_rmsnorm_rope_gate_cpu`（对齐 `qwen3_5.py` 已有入口，`(T, H)` 2D 并行，参考 `norm.cpp` `fused_qk_norm_rope_cpu`）。
- **Gemma-4（MoE + Dense MLP）**：① Post-FFN Dense MLP + MoE 双分支合并单次 batched `shm_allreduce`（30 层少 30 次跨 rank 同步）；② FFN 入口同源 `residual` 三路 RMSNorm 合一（对齐 `rmsnorm_fanout`，1 次读+求 `rsqrt` 写 3 路，30 层省 60 次启动）；③ `gemma_qkv_rmsnorm + RoPE` 融合（消除 KV-shared 层 `zeros_like` 哑分配）；④ Decode 小 M Fused Router（`Gemma4Router.norm + proj + gemma4_fused_routing` 单 kernel）。
- **通用并行度与 NUMA 治理**：补齐 `norm` / `gemma4` / `activation` 小张量 `parallel_for(n, threshold, f)` 串行阈值与 `(token, head)` 并行，加固 `shm` / 权重缓冲 NUMA first-touch 与 2 MiB hugepage 对齐。

#### P1-B：Pending 模型跟进（Granite / Nemotron / Ministral）
- 待上游就绪后，按 ShareGPT 统一口径补齐 KPI 基线与 Hotspot 拆解。

---

## 5. 优化进展记录

### 5.1 P0-1：INT4 Dense GEMM（`int4_scaled_mm_cpu` / `gemm_int4.cpp`）

- **PR**：[`sgl-project/sglang#62121`](https://github.com/sgl-project/sglang/pull/62121)（branch `opt/int4_scaled_mm`）
- **改动文件**：`python/sglang/kernels/aot/csrc/cpu/gemm_int4.cpp`、`python/sglang/kernels/aot/csrc/cpu/vec.h`

#### (1) 优化内容

1. **Prefill 线程切分与 Epilogue 融合（AMX-INT8 BRGEMM 路径）**：
   - 将 `parallel_2d` 权重由 `(m_scale=0, n_scale=1)` 调整为 **`(m_scale=1, n_scale=2)`**，消除 `NB` 整除线程数时退化为 `1×NTH` 导致的 40× `A` 读放大问题，同时避免 `n_scale=0` 在大 `N` 下过度切分 `M` 引发重复解包。
   - 合并 `accum_int4_w4a8_C_row` 与 `finalize_int4_w4a8_C_row` 为统一的 tile 级模板 `accum_int4_w4a8_C_tile<out_t, first_kb, last_kb, has_bias>`，将 `Bcomp`/`Bs`/`bias` 加载外提到 32 行循环外，并融合最后一个 `kb` 的写回（`KB=1` 时完全跳过 `Ctmp`），`moe_int4.cpp` 同步受益。
2. **激活量化指令流精简（`vec.h`）**：
   - 优化 `quantize_row_uint8_asym_avx512`：以单条 `_mm512_cvt_roundps_epi32` 替代 `_mm512_roundscale_ps` + `_mm512_cvtps_epi32`，改用直接 256-bit load / 128-bit store 省去 `vextracti32x8` 与 `vinserti128`（`gemm_int4`/`moe_int4`/`gemm_fp4`/`moe_fp4` 共用）。
3. **Decode 双 Panel 2N 微内核与预取（`M = 1..4` AVX-512 VNNI 路径）**：
   - 新增 64 列双 panel `tinygemm_kernel_nn_2n`（将 `A` 广播减半、DRAM MLP 翻倍），配合下一 group `Bmeta` 预取与跨 panel `B` 预取；统一命名（`tinygemm_kernel_nn` / `tinygemm_kernel_nn_2n` / `int4_scaled_mm_kernel_impl`）对齐 `gemm_fp4.cpp` / `gemm_fp8.cpp`。
4. **实验排除项（记录以防重复踩坑）**：
   - `kb`-outer / `mb`-inner L1d 分块在大 `K`（如 `8704`）上每次跨 68 页，打穿 64-entry L1 DTLB 导致 BRGEMM 退化 ~2.8×；保持 `loop_2d`（`mb` 外层）最优。
   - 用 `vpsllw` + `vpternlogd` 替换 `cvt_int4_to_int8_vnni4` 的 `vpunpck/vpack` 会把 Port 5 指令全部压到 Port 0 与 `vpmulhrsw`/`vpdpbusd` 争用，导致 Decode 退化 10%–17%；保留原 Port 0/5 平衡序列最优。
   - 更大 BRGEMM tile（`64×32` / `32×64`）与大 stride `A` 打包留待后续弃用 `cpublas::brgemm`、改用 AMX intrinsics 时一并实现。

#### (2) 实测性能数据（Xeon 40 Threads, `taskset -c 0-39`, median ms）

**模型级 Dense GEMM 汇总（TP=2, L3-hot microbench，严格保持与 `M=1` bit-exact）**：

| 阶段 | 模型 (INT4) | `int8` 参考 | Baseline (`main`) | **Optimized (`#62121`)** | Speedup / 收益 |
|---|---|---:|---:|---:|---:|
| **Prefill `1×2048`** | **Qwen3.8-27B** (`g128`) | 1336.83 ms | 1488.16 ms | **1381.64 ms** | **1.077× (`-106.52 ms`)** |
| | **gemma-4-26B-A4B** (`g32`) | 164.30 ms | 166.75 ms | **163.27 ms** | **1.021× (`-3.48 ms`，快于 `int8`)** |
| | **Qwen3.6-35B-A3B** (`g128`) | 141.57 ms | 176.43 ms | **139.97 ms** | **1.260× (`-36.46 ms`，快于 `int8`)** |
| **Decode `bs=3`** | **Qwen3.8-27B** (`g128`) | 14.28 ms | 18.49 ms | **17.32 ms** | **1.068× (`-1.17 ms`)** |
| | **gemma-4-26B-A4B** (`g32`) | 3.05 ms | 2.74 ms | **2.61 ms** | **1.052× (`-0.13 ms`)** |
| | **Qwen3.6-35B-A3B** (`g128`) | 3.85 ms | 2.86 ms | **2.80 ms** | **1.020× (`-0.06 ms`)** |
| **Decode `bs=4`** | **Qwen3.8-27B** (`g128`) | 14.93 ms | 21.04 ms | **19.88 ms** | **1.058× (`-1.16 ms`)** |
| | **gemma-4-26B-A4B** (`g32`) | 3.09 ms | 2.98 ms | **2.91 ms** | **1.027× (`-0.08 ms`)** |
| | **Qwen3.6-35B-A3B** (`g128`) | 3.88 ms | 3.11 ms | **3.00 ms** | **1.038× (`-0.11 ms`)** |

**代表性单 Shape 收益**：
- Prefill：`gemma4 2112×2816 @ M=512` `0.668 → 0.365 ms`（**1.83×**）；`qwen3.6 6144×2048 @ M=2048` `3.166 → 2.104 ms`（**1.50×**）；`qwen3.8 5120×3072 @ M=2048` `2.553 → 2.056 ms`（**1.24×**）；`qwen3.8 5120×8704 @ M=2048` `5.747 → 4.870 ms`（**1.18×**）。
- Cold-DRAM Decode `bs=3`（Qwen3.8-27B TP=2，每 shape > 1.8 GB 击穿 1.3 GiB L3）：`24.40 ms` (`264.8 GB/s`) → **`23.84 ms` (`271.0 GB/s`)**，其中 `17408×5120` 达 **`295.4 GB/s`**（`int8` 313 GB/s 上限的 **94.4%**），已进入 `25.03 ms` Projection 线以内。

---

### 5.2 P0-2：INT4 / MXFP4 / FP8 MoE（`fused_experts_cpu` / `moe_int4.cpp`、`moe_fp4.cpp` & `moe_fp8.cpp`）

- **PR**：[`sgl-project/sglang#62369`](https://github.com/sgl-project/sglang/pull/62369)（branch `opt/int4_moe`）
- **改动文件**：`python/sglang/kernels/aot/csrc/cpu/{gemm.h,gemm_int4.cpp,gemm_fp4.cpp,gemm_fp8.cpp,moe.h,moe.cpp,moe_int4.cpp,moe_fp4.cpp,moe_fp8.cpp}`、`test/registered/cpu/test_moe.py`

#### (1) 根因定位与优化内容

通过逐阶段与子组件剖析，确认 `gemma-4-26B-A4B` TP=2（`E=128, topk=8, N=352, K=2816, gelu`）Prefill 慢于 `int8` ~1.94× 并非由 `gelu` 激活导致（`gelu` 与 `silu` 耗时一致），而是以下三个核心瓶颈（`MXFP4_W4A8_INT8` 与 `FP8_W8A16` 同构受影响，已一并修复）：

1. **Stage 2 活跃专家 `w2` 预解包复用 `B_tmp`（消除 store-to-AMX-load 停顿，最大收益）**：
   - Stage 2 单 tile 很小（`IC = 256..384` 对应 INT8 `8..12 KB` / BF16 `16..24 KB`），原循环内 AVX-512 覆写每线程 `B_tmp` 后紧接着执行 AMX `tileloadd`，因 AMX 无法从 Core Store Buffer 做转发，触发严重停顿（AMX 吞吐从 `~27 TOPS` 掉至 `~8.9 TOPS`，仅 Stage 2 `brgemm` 耗时 `3.66 ms`）。
   - 在 `alloc_moe_scratch` 中通过 `moe_b2_unpacked_bytes` 将 M-invariant `B_tmp` 容量扩展为 `max(num_threads * btmp_per_thread, E * align(K) * N * elem_size)`（同时受 `512 MiB` 与 `kMaxCachedWorkspaceBytes` 双上限约束；Decode 不触碰多余页，RSS 零增量）。Prefill（`M * topk >= 8 * E`）在 Stage 1 结束后复用 `B_tmp`，通过 `at::parallel_for` 一次性预解包活跃 BRGEMM 专家的 `w2`（导出 `unpack_int4_to_int8` / `unpack_mxfp4_to_int8` / `unpack_fp8_to_bf16`），Stage 2 全程只读消费（非预解包分支显式传 `nullptr` 杜绝别名）。
2. **Stage 1 专家分组与 Compute/BW 均衡调度（`moe_build_expert_ranges` + `loop_2d_experts`）**：
   - 原 `parallel_2d(MB, NB)` 按 `MB` 切分，在素数 `NB=11` 下造成线程空转与跨线程专家切裂（+19% 重复解包）。
   - 新增 `moe_build_expert_ranges` + `loop_2d_experts`：Decode 小 M 零开销直通；Prefill 保持每个专家的连续块在 L2 N-chunk 内只解包一次（含尾部 `m_size ∈ [5..8]` 复用），对超大热点专家及少专家场景（`num_raw < num_threads`，如 EP 1–4 专家）做等分，并按 token 数降序做 LPT 蛇形折叠与相邻桶重/轻交错（重叠 compute-bound 与 memory-BW-bound 核心）。`moe_fp4.cpp` 同步改为栈缓冲 `As`/`Azp` 消除每线程堆分配。
3. **BRGEMM Epilogue 融合（`accum_int4_w4a8_C_tile` / `accum_mxfp4_w4a8_C_tile`）**：
   - 外提 `Bcomp`/`Bs`/`bias` 加载到 `M` 循环外；对 `out_t == float && ldc == BLOCK_N`（加 64B 对齐检查）原地写 `C`，`KB == 1`（Stage 2）完全跳过 `Ctmp`。
4. **实验排除项**：
   - 对 `w1`（Stage 1）全局预解包反而变慢（`6.67 → 6.96 ms`）：`w1` 单 tile 90 KB（1,408 cacheline）远大于 Store Buffer，不存在明显 store-to-AMX-load 停顿，且体积是 `w2` 的 2×（254 MB），全局写+读带宽代价得不偿失。
   - 对 `parallel_2d(num_ranges, NB)` 设 `(m_scale=0, n_scale=1)` 会关闭 `use_flat_1d` 兜底并放大 `A` gather 开销（Qwen3.6 `M=2048` 从 `4.44` 退化到 `5.77 ms`），保持默认 `(0, 0)` 最优。
   - 对**原生无运行时解包**的 `BF16` / `INT8_W8A8` MoE 不应接入 `moe_build_expert_ranges`：实测在 Zipf 偏斜路由下反而退化（`bf16` `0.51×–0.79×`、`int8` `0.44×–0.86×`），因为无解包惩罚时 `parallel_2d(MB, NB)` 天然按 1-block 细粒度切分热点专家，粗化为多块 range 会降低并行度。

#### (2) 实测性能数据（Xeon 40 Threads, `taskset -c 0-39`, median ms）

**Uniform 路由（Prefill `M=256..2048`；Decode `M=1, 3, 4, 16` 全部保持 `0.98×–1.04×` 无回退，W4A8 与 `M=1` 参考 100% bit-exact）**：

| 模型 | Shape `(E/k/N/K)` | Dtype | `M=256` | `M=512` | `M=1024` | **`M=2048` (`main` → `#62369`)** | Speedup (`M=2048`) | `int8` 参考 (`M=2048`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **gemma-4-26B-A4B** TP=2 | `128/8/352/2816` (`gelu`) | `int4_g32` | `2.766 → 2.288` | `4.000 → 3.160` | `5.736 → 4.210` | **`9.332 → 6.576`** | **1.42× (`-2.76 ms`)** | `4.754` |
| | | `mxfp4` | `2.774 → 2.306` | `4.060 → 3.114` | `6.064 → 4.216` | **`9.445 → 6.709`** | **1.41× (`-2.74 ms`)** | `4.754` |
| | | `fp8` | `5.850 → 5.069` | `8.187 → 6.568` | `9.820 → 7.188` | **`13.305 → 9.798`** | **1.36× (`-3.51 ms`)** | `4.754` |
| **gemma-4-26B-A4B** TP=1 | `128/8/704/2816` (`gelu`) | `int4_g32` | `5.620 → 5.005` | `6.985 → 6.853` | `9.608 → 8.542` | **`14.891 → 13.221`** | **1.13×** | `9.848` |
| | | `mxfp4` | `5.427 → 5.047` | `6.879 → 6.652` | `9.855 → 8.576` | **`15.061 → 13.453`** | **1.12×** | `9.848` |
| | | `fp8` | `11.545 → 11.244` | `14.731 → 14.433` | `16.173 → 15.047` | **`20.617 → 19.250`** | **1.07×** | `9.848` |
| **Qwen3.6-35B-A3B** TP=2 | `256/8/256/2048` (`silu`) | `int4_g128` | `1.730 → 1.596` | `2.611 → 2.376` | `3.656 → 3.171` | **`6.636 → 4.393`** | **1.51× (`-2.24 ms`)** | `3.594` |
| | | `mxfp4` | `2.318 → 2.076` | `2.622 → 2.358` | `3.748 → 3.142` | **`6.610 → 4.344`** | **1.52× (`-2.27 ms`)** | `3.594` |
| | | `fp8` | `5.356 → 4.652` | `5.646 → 5.045` | `7.457 → 6.185` | **`10.541 → 7.467`** | **1.41× (`-3.07 ms`)** | `3.594` |
| **Qwen3.5-35B-A3B** TP=1 | `256/8/512/2048` (`silu`) | `int4_g128` | `3.389 → 3.098` | `5.055 → 4.552` | `6.764 → 6.009` | **`10.470 → 7.793`** | **1.34× (`-2.68 ms`)** | `6.388` |
| | | `mxfp4` | `4.521 → 4.081` | `5.068 → 4.592` | `6.676 → 6.012` | **`10.440 → 7.841`** | **1.33× (`-2.60 ms`)** | `6.388` |
| | | `fp8` | `10.519 → 10.376` | `11.071 → 11.179` | `13.868 → 13.301` | **`17.453 → 15.321`** | **1.14× (`-2.13 ms`)** | `6.388` |
| **gpt-oss-20b** | `32/4/2880/2880` (`swiglu`) | `mxfp4` | `5.753 → 5.529` | `8.477 → 7.591` | `12.299 → 11.665` | **`19.923 → 19.314`** | **1.03×** | — |

**偏斜 Zipf 路由实测（`M=2048`）**：
- `gemma-4-26B-A4B` TP=2 (`int4_g32`)：`zipf_random_pos` `10.426 → 6.258 ms`（**1.67×**），`zipf_clustered` `16.045 → 6.444 ms`（**2.49×**）
- `gemma-4-26B-A4B` TP=2 (`fp8`, `zipf a=1`)：`16.263 → 12.336 ms`（**1.32×**）
- `Qwen3.5-35B-A3B` TP=1 (`fp8`, `zipf a=1`)：`20.395 → 14.984 ms`（**1.36×**）
- `DeepSeek-V3` TP=8 (`fp8`, `zipf a=1`)：`43.431 → 36.333 ms`（**1.20×**）

#### (3) 端到端回归复盘与回退（PR [`#63440`](https://github.com/sgl-project/sglang/pull/63440)）

在 `gemma-4-26B-A4B` TP=2 端到端 Prefill 验证中发现 `#62369` 反而造成 **`+103 ms` 净退化**（`fused_experts_cpu` 30L 从 `246.6 ms` 升至 `349.8 ms`）。经真实路由采集与 2×2 正交消融定位：
1. **真实路由极度偏斜且活跃专家稀疏**：`M=2048, topk=8` 下每层仅激活 **35–124 / 128** 个专家（近似 `zipf(a=2.0)`），热点专家单层吃满 **2048 tokens（64 blocks）**；`moe_build_expert_ranges` 构造的静态 LPT 桶数与 `parallel_2d(num_ranges, NB=11)` 的二维切分边界错位，造成最高 **3.12×** 线程负载不均（单引 `+79 ms` Stage 1 / `+98 ms` E2E 退化）。
2. **Stage 2 `w2` 预解包冲刷共享 L3**：单层单算子微基准中 L3 驻留掩盖了容量代价；但在 30 层冷权重交替 + TP=2 双 rank 共享 504 MiB Socket L3 时，每层每 rank 写/读 ~121 MiB `dqB_tmp` 引发严重 L3 颠簸（单引 `+10.5 ms` MoE / `+5.3 ms` E2E 退化）。
3. **处置与基准升级**：已通过 [`sgl-project/sglang#63440`](https://github.com/sgl-project/sglang/pull/63440) 完整回退 `#62369`（Gemma-4 ShareGPT 2048 Prefill 恢复至 **`639.5 ms`**，较 `#57155` 净快 **1.15×**）；同时更新 `sgl-cpu-tests`（模型级默认采用 ShareGPT 真实语料，`bench_moe.py` 默认同时评测 `uniform + zipf(a=2.0)`），后续改由 **P0-B 动态原子 Tile 队列** 重做。

---

### 5.3 P0-3：GDN / KDA Prefill & Decode 内核优化及 `intel_amx` Linear Attention Backend

- **PR**：[`sgl-project/sglang#62804`](https://github.com/sgl-project/sglang/pull/62804)（branch `opt/gdn`）
- **改动文件**：
  - 内核：`python/sglang/kernels/aot/csrc/cpu/{mamba/fla.cpp,vec.h,torch_extension_cpu.cpp}`、`python/sglang/kernels/aot/python/sgl_kernel/mamba.py`、`python/sglang/srt/model_executor/cpu_graph_runner.py`
  - 集成：`python/sglang/srt/layers/attention/linear/kernels/{gdn_cpu.py,kda_cpu.py}` 及 `choices.py`、`platform_hook.py`、`utils.py`、`selection.py`、`gdn_backend.py`、`kda_backend.py`
- **Benchmark 套件**：`sgl-cpu-tests` 更新 `bench_gdn/`（补充 `qwen3.8-27b` TP1/2/4、`bs=3` decode 及 GDN `out` 复用模式），并新增 `models/Qwen3.8-27B/` 与 `models/gemma-4-26B-A4B/` 端到端 Serving / Prefill 评测脚本。

#### (1) 优化内容（Rounds 1–8）

1. **GDN Prefill（`chunk_gated_delta_rule_cpu`）**：
   - 全融合 intra+inter 执行于每线程 L1d/L2 栈缓冲（0 MB 全局临时内存），支持 `Dv` 维切分（`NV=1/2/4`）与自适应 `CHUNK_SIZE`（`NV=1` 用 `64`、`NV=2/4` 用 `32` 并通过 `union` 复用 intra 缓冲完全驻留 48 KB L1d）；大 batch 走 `cpu::Workspace`（2 MB hugepage）wave-tiled 路径。
   - 融合 chunk-local cumsum、L2-norm、因式分解 `exp(g[i]-g[j])`（`_mm512_rcp14_nr_ps`，span ≤ 152 时仅 4 次向量 exp）、FP32 前代 `solve_tril`、VNNI-2 `apply_beta_pack_vnni2_kernel`，以及 GDN/KDA 共用的 `chunk_inter_single_chunk`（融合 state decay 与 `[w; qg] @ S` 单次 BRGEMM）。
   - 支持可选 `out` 原地复用（`Tensor(b!)? out=None`），以及融合 GDN gating（`A_log`/`dt_bias`/`beta_is_raw`、2D/3D strided `a`/`b`、L1d `beta_buf`），彻底省去独立 `fused_gdn_gating_cpu` OpenMP 启动与中间张量。
2. **KDA Prefill（`chunk_kda_cpu`）**：
   - Step 3（`Aqk`/`Akk`）新增中点参考的 `BC=64`（1 次 BRGEMM）与 `BC=32`（2 次 BRGEMM）快速路径（保留 `BC=16` 极端门控兜底），配合 wave-tiled `cpu::Workspace` 与 4 行 `_mm_prefetch`。
3. **GDN / KDA Decode & MTP Verify（`fused_sigmoid_gating_delta_rule_update_cpu`）**：
   - 两遍行主序 AVX-512 状态更新（`delta_rule_state_update_slice`）、单遍 `dpbf16` L2-norm、`Dv` 切分（`BV ∈ {128, 64, 32}`）、零拷贝 strided `a`/`b`、独立单步 decode 快速路径，以及精简 KDA 门控（`_mm512_exp_u20_ps` + `_mm512_rcp14_nr_ps` + 单次加载 `q`/`k`）。
   - 线性链 MTP Verify（`steps ≥ 2`）新增 2-step 寄存器融合 WY 块（`delta_rule_chain_wy2`），将 MTP `K=3`（`steps=4`）状态读遍数减半（8 → 4）。
4. **独立 `intel_amx` Linear Attention Backend**：
   - 新增 `CpuGDNKernel`（`defers_prefill_gates=True`，直传 `A_log`/`dt_bias`/`output`）与 `CpuKDAKernel`（直传 `output`），非 ARM64 CPU 默认 `linear_attn_backend="intel_amx"`，对 `gdn_triton.py`/`kda_triton.py` 零侵入。
5. **实验排除项**：
   - GDN `CHUNK_SIZE=128` 导致每 token FLOPs 增 45% 且 intra 溢出 L1d（退化 23%–36%）；KDA 放宽 `use_fused >= 70%` 会使 `tp1/tp2` 退化 37%–52%，保持 `>= 90%` 最优。
   - MTP Verify 中 `_mm512_stream_ps` 绕过 504 MiB Socket L3 导致 TP1/2/4 退化；4-step WY 因半行步长与 4-way 缓存组冲突不如 2-step 满行 WY；KDA 门控用 3 阶 `_mm512_fexp_u20_ps` 不满足 `atol=2e-5` 精度，选用 5 阶 `_mm512_exp_u20_ps` 通过全部 26 项 `test_mamba.py` 单测。

#### (2) 实测性能数据

**1) 算子级 Microbench（Xeon 40 Cores / 1 NUMA node, BF16, `sgl-cpu-tests/bench_gdn`）**：
- **GDN Prefill（30 组基线用例 vs `main`）**：Default 几何均值 **1.293×**（最高 **1.69×**）；InPlace `out` 几何均值 **1.570×**（最高 **2.03×**，如 `qwen3.8-27b-tp2 T=2048` **1.96×**、`qwen3.5-397b-tp8 T=1024` 在 R2 基础上再提 **1.42×**）。
- **GDN Prefill 融合 Gating（30 组 Qwen3.5 `T=128..8192` vs unfused）**：几何均值 **1.058×**（全部正收益，`T=128` 最高 **1.286×**，`qwen3.5-35b-tp2 T=2048` **1.131×**）。
- **KDA Prefill（`glm5.3-flash`, 16 组用例）**：R3 较 R1 几何均值 Default **1.117×** / InPlace **1.127×**（最高 **1.28×**）。
- **GDN / KDA Decode（vs `main`）**：GDN **1.18×–1.19×**（60 用例）；KDA **1.11×–1.13×**（28 用例）。
- **KDA MTP K=3 Verify（`steps=4`）**：TP1/2/4/8 几何均值 **1.090×**（TP2 **1.135×**，TP8 **1.227×**），单步 Decode 无回退（`1.001×`）。

**2) 端到端 Serving A/B 实测（`INCModel4/Qwen3.8-27B-W4A16-AutoRound`, `TP=2`, `NUMA 1+2 (40-79|80-119)`, `--enable-torch-compile`, CPU graph `decode=[3], prefill=[2048,4096]`）**：

| 指标 | `main` (`64ec631bae`) | **`opt/gdn` (`#62804`)** | 加速比 / 变化 |
|---|---:|---:|---:|
| **单请求精确 2048-token Prefill（CPU graph）** | `3027.1 ms` (`676.5 tok/s`) | **`2143.7 ms`** (`955.4 tok/s`) | **1.412×**（**-29.2%**） |
| **4096-token Prefill Batch（CPU graph，2 seqs）** | `721.0 tok/s` | **`1196.5 tok/s`** | **1.660×**（**+66.0%**） |
| **Serving (`BS=3, IN=2048, OUT=2048`) Mean TTFT** | `7180.87 ms` | **`4427.32 ms`** | **1.622×**（**-38.3%**） |
| **Serving (`BS=3, IN=2048, OUT=2048`) Median TTFT** | `8951.21 ms` | **`5451.48 ms`** | **1.642×**（**-39.1%**） |
| **Serving Mean TPOT / ITL** | `84.34 ms` | **`83.19 ms`** | **1.014×**（`-1.15 ms/tok`） |
| **Serving Output Throughput (`BS=3, OUT=2048`)** | `34.16 tok/s` | **`35.15 tok/s`** | **1.029×**（总耗时 `179.87 → 174.77 s`） |

---

### 5.4 P0-4：Gemma-4 高性价比快赢项（`gelu_tanh_and_mul_cpu`、`extend_attention_cpu` & `decode_attention_cpu`）

- **PR**：[`sgl-project/sglang#62759`](https://github.com/sgl-project/sglang/pull/62759)（branch `opt/gemma4-p0-4`）
- **改动文件**：`python/sglang/kernels/aot/csrc/cpu/{vec.h,activation.cpp,extend.cpp,decode.cpp,flash_attn.cpp,flash_mla.cpp}`
- **Benchmark 套件**：`sgl-cpu-tests` 新增 `bench_attention/`（`extend` + `decode`）与 `bench_activation/`，并在 `bench_moe_gemm/shapes.py` 补齐 Gemma-4 / Qwen3.6 Router shapes。

#### (1) 优化内容

1. **`gelu_tanh_and_mul_cpu`（`vec.h`、`activation.cpp`）**：
   - 新增 `fast_gelu_tanh`，利用恒等式 $0.5x(1+\tanh(u)) = x \cdot \sigma(2u)$ 复用 AVX-512 `_mm512_rcp14_sigmoid_ps`，彻底替代每向量调用的 SLEEF `tanh()`。
   - 在 `act_and_mul_kernel_impl` 增加 `grain_size`（每线程至少 8192 元素），消除小 batch（`M=1..4`）OpenMP fork/join 开销。
2. **`extend_attention_cpu`（`extend.cpp`，同步对齐 `flash_attn.cpp` / `flash_mla.cpp` 分发风格）**：
   - 统一 prepack / non-prepack 路径为 `extend_attention_kernel_impl<..., USE_PREPACK>`，采用 `cpu::Workspace`（M-invariant 每线程 scratch 在前）、自适应 L1/L2 Tiling（`switch ((block_m << 12) | block_n)`）、代价模型全局 K/V VNNI-2 预打包（64-token sub-chunk 并行保证 `H_KV=1` 打满 40 核）、GQA `(head_kv_id, group_id, q_blk)` 分组、Causal Zigzag + FLOP 前缀和划分 `parallel_for_cost`、SWA 左边界整块跳过，以及 Softmax `valid_n` / `is_first` 剪枝与 16 对齐。
   - **实验排除项**：per-thread `q_buf` 连续拷贝在 `D=256` 场景引发小 tile Store-to-AMX-Load 停顿（退化 25%–37%），保持直接读取 strided Q 最优。
3. **`decode_attention_cpu`（`decode.cpp` GQA/MQA 路径，保持 Python `attn_logits` 接口零改动兼容）**：
   - 新增自适应 `choose_decode_kv_splits`（超出 `attn_logits.size(2)` 时由 `cpu::Workspace` 提供缓冲），并在 `max_eff_seq_len >= 256` 时保持 `BLOCK_H = 16` 避免 GQA 同组重复读 KV。
   - `index_gemm_kernel_nn` 新增 `M == 2, BLOCK_N = 128`（`2-8-16`）路径，将 Gemma-4 SWA (`GQA 2:1, D=256`) 的 V 扫描从 3 遍降至 2 遍；将 `indices` / `TORCH_CHECK` 移出内层热循环、预取距离提至 `k + 4`、`scale == 0` 跳过读 `C`。
   - 改为未归一化 `(v_prime, m_s, l_s)` + 单 pass AVX-512 `decode_accumulate_kv_splits`（`actual_splits == 1` 直写 `output`）、融合 AVX-512 `fexp_u20` Softmax、消除 `sinks` 哑分配，以及 `decode_set_kv_buffer` 增加 `grain_size` 省去小 KV 更新的 OpenMP barrier。
4. **遗留项**：Router GEMM（`weight_packed_linear` 通用 Split-K + 可选 FP32 输出）与 Qwen3.8 GDN `in_proj_ba` (`OC=36`) 已在下方 [5.6](#56-p0-4-续router-gemm--skinny-linear-统一优化weight_packed_linear--linear_bf16_fp32_cpu)（PR `#63118`）中完成。

#### (2) 实测性能数据（Xeon 40 Threads, `taskset -c 0-39`, BF16, median）

**1) `gelu_tanh_and_mul_cpu`（`N=1056`, 30L，BF16 + FP16 168 组单测全通过）**：

| `M` | Baseline | **Optimized (`#62759`)** | Speedup | 30L (Before → After) | Effective BW |
|---:|---:|---:|---:|---:|---:|
| `1` | `6.41 us` | **`3.03 us`** | **2.12×** | `0.192 → 0.091 ms` | `2.1 GB/s` |
| `3` | `13.48 us` | **`5.01 us`** | **2.69×** | `0.404 → 0.150 ms` | `3.8 GB/s` |
| `256` | `40.11 us` | **`17.53 us`** | **2.29×** | `1.203 → 0.526 ms` | `92.5 GB/s` |
| **`2048`** | **`230.78 us`** | **`61.68 us`** | **3.74×** | **`6.923 → 1.850 ms`** | **`210.4 GB/s`** |

**2) `extend_attention_cpu`（全部 10 用例 `--verify` 通过，`max_diff <= 0.0156`）**：

| Case | `H_Q/H_KV` | `D` | `W` | Baseline | Step 1 (Tiling+WS) | Step 2 (Prepack) | **Step 3 Final (`#62759`)** | **Speedup** | Layers (Base → Opt) | TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gemma4-global-p0-e2048`** | `8/1` | `512` | `0` | `6.451 ms` | `9.527 ms` | `3.028 ms` | **`2.057 ms`** | **3.14×** | **`5L: 32.26 → 10.28 ms`** | **16.72** |
| `gemma4-global-p1024-e1024` | `8/1` | `512` | `0` | `5.238 ms` | `5.758 ms` | `1.979 ms` | **`1.785 ms`** | **2.93×** | `5L: 26.19 →  8.93 ms` | `14.44` |
| `gemma4-global-p0-e4096` | `8/1` | `512` | `0` | `21.962 ms` | `33.431 ms` | `11.816 ms` | **`7.046 ms`** | **3.12×** | `5L: 109.81 → 35.23 ms` | **19.51** |
| **`gemma4-swa-p0-e2048`** | `8/4` | `256` | `1024` | `3.117 ms` | `3.329 ms` | `1.414 ms` | **`1.044 ms`** | **2.99×** | **`25L: 77.92 → 26.09 ms`** | `12.35` |
| **`qwen3.8-full-p0-e2048`** | `12/2` | `256` | `0` | `3.965 ms` | `4.200 ms` | `2.455 ms` | **`1.959 ms`** | **2.02×** | **`16L: 63.44 → 31.35 ms`** | `13.16` |
| **`qwen3.6-full-p0-e2048`** | `8/1` | `256` | `0` | `2.877 ms` | `3.540 ms` | `1.766 ms` | **`1.162 ms`** | **2.48×** | **`10L: 28.77 → 11.62 ms`** | **14.79** |
| `llama3-gqa-p0-e2048` | `32/8` | `128` | `0` | `8.716 ms` | `6.589 ms` | `2.664 ms` | **`2.456 ms`** | **3.55×** | `32L: 278.91 → 78.61 ms` | `13.99` |

**3) `decode_attention_cpu`（Cold-DRAM，全部用例 `--verify` 通过，`max_diff <= 0.0039`）**：

| Model / Case | `bs` | Baseline (us) | Step 1 (Microkernel) | Step 2 (Auto-Splits) | **Step 3 Final (`#62759`)** | **Speedup** | Layers (Base → Opt) | Cold-DRAM BW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gemma4-swa-w1024`** (`8/4, D=256, 25L`) | `1` | `48.89` | `37.20` | `35.09` | **`35.88`** | **1.36×** | `1.222 → 0.897 ms` | `116.9 GB/s` |
| | **`3`** | **`72.00`** | `58.51` | `51.98` | **`53.05`** | **1.36×** | **`1.800 → 1.326 ms`** | **`237.2 GB/s`** |
| | `4` | `84.10` | `70.14` | `61.57` | **`62.40`** | **1.35×** | `2.102 → 1.560 ms` | `268.9 GB/s` |
| | `8` | `114.75` | `104.73` | `96.04` | **`93.66`** | **1.23×** | `2.869 → 2.342 ms` | `358.2 GB/s` |
| **`gemma4-global-s2048`** (`8/1, D=512, 5L`) | **`3`** | **`106.55`** | `93.56` | `68.20` | **`66.63`** | **1.60×** | **`0.533 → 0.333 ms`** | **`188.8 GB/s`** |
| **`qwen3.8-full-s2048`** (`12/2, D=256, 16L`) | **`3`** | **`113.28`** | `97.30` | `78.42` | **`77.22`** | **1.47×** | **`1.812 → 1.235 ms`** | **`163.0 GB/s`** |
| **`qwen3.6-full-s2048`** (`8/1, D=256, 10L`) | **`3`** | **`75.58`** | `63.67` | `49.99` | **`50.69`** | **1.49×** | **`0.756 → 0.507 ms`** | **`124.1 GB/s`** |

---

### 5.5 P1：Communication（`shm_allreduce` / `shm.cpp` & `x86_64/shm.h`）

- **PR**：[`sgl-project/sglang#62929`](https://github.com/sgl-project/sglang/pull/62929)（branch `opt/comm`）
- **改动文件**：`python/sglang/kernels/aot/csrc/cpu/{shm.cpp,x86_64/shm.h}`（所有快速路径位于 `#if defined(__x86_64__)` 内，`aarch64/shm.h` 零改动）
- **Benchmark 套件**：`sgl-cpu-tests` 新增 `bench_comm/`（覆盖 Qwen3.8-27B / gemma-4-26B-A4B / Qwen3.6-35B-A3B 的 Decode/Prefill `shm_allreduce` 及 TP=2 同 Socket 跨 SNC、跨 Socket UPI、TP=4 三种拓扑）与 `bench_small_ops/`。

#### (1) 根因定位与优化内容

微基准复现确认：Qwen3.8-27B Prefill（`M=2048`, 20 MiB × 128 calls）在 `main` 上纯 `shm_allreduce` 耗时 **65.6 ms**（同 Socket 跨 SNC `40.9 GB/s`）/ **83.0 ms**（跨 Socket `32.3 GB/s`），Decode（`M=3`）为 `13.6–13.8 us/call`（128 calls = **1.76 ms**），是 Communication Gap 的主要内核来源。

1. **单次 OpenMP 并行区 + Per-Thread 跨 Rank 同步（零内部 OMP barrier）**：
   - 原实现每次 `distributed_naive_reduce` 触发 4 次独立 `#pragma omp parallel for` fork/join。在 `allreduce_workspace` 中新增 64B 对齐的 `ThreadStateSlot thread_states[kMaxShmThreads]`，当所有 rank 线程数一致（`ctx->uniform_num_threads`）时，每线程 `tid` 仅与对端同 `tid` 同步，将 copy → sync → reduce → gather 合并为单次 `#pragma omp parallel num_threads(uniform_nth)`，消除全部内部 `#pragma omp barrier`。
2. **64B AVX-512 向量化与原生 AVX512-BF16**：
   - 以 4×64B 展开的 temporal AVX-512 拷贝、2×64B 展开的 `num_peers == 1` 快速归约和原生 `_mm512_cvtne2ps_pbh` / `_mm512_cvtneps_pbh` 替代原 32B AVX2 读写与 9 指令软件 BF16 转换；自旋等待使用 acquire/release 原子操作并加入 `_mm_pause()`。
3. **零冗余本地 slice 访存与 64B 对齐切分**：
   - `symmetric_naive_all_reduce` 直接读取本地 `data_ptr`；`distributed_naive_reduce` Pass 1 仅向 SHM 拷贝 peer slices，Pass 2 按 64B 对齐边界单遍同时写回 `data_ptr` 与 `local_shm`，Pass 3 跳过自身 slice。
4. **TP > 2 自适应切换阈值**：
   - `group_size > 2` 时将 `symmetric → distributed` 阈值由 `1 MiB` 降为 `256 KiB`，减少跨 rank 远程读放大。
5. **后续交接项**：
   - Small Ops（`parallel_for_small_op` 二元串行/全池分发、`causal_conv1d_update_cpu` 状态更新融合与 Decode `Compiled-region gaps` 排查）已整理至 `HANDOFF_SMALL_OPS_CPU.md`。
   - CPU vs CUDA/ROCm 通信算子盘点（`all_to_all` 接入、融合 `AR+RMSNorm`、`all_gather`/`reduce_scatter` per-thread 同步、NUMA first-touch & hugepage）已整理至 `HANDOFF_SHM_CPU.md`。

#### (2) 实测性能数据（Xeon 40 Threads/Rank, BF16, median，`test_comm.py` 8/8 通过）

**1) TP=2 同 Socket 跨 SNC（`40-79|80-119`，Xeon Serving 默认绑定）**：

| Case | Shape | Bytes | `main` (us) | **`opt/comm` (`#62929`) (us)** | Speedup | Step Delta | AlgBW |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen3.8-dec-m1` | 1×5120 | 10 KiB | `13.22` | **`8.62`** | **1.53×** | `-0.59 ms` | `1.19 GB/s` |
| **`qwen3.8-dec-m3`** | 3×5120 | 30 KiB | `13.75` | **`9.36`** | **1.47×** | **`-0.56 ms`** | `3.28 GB/s` |
| `qwen3.8-pref-m1024` | 1024×5120 | 10 MiB | `276.60` | **`127.34`** | **2.17×** | `-19.11 ms` | `82.34 GB/s` |
| **`qwen3.8-pref-m2048`** | 2048×5120 | 20 MiB | **`512.71`** | **`225.51`** | **2.27×** | **`-36.76 ms`** | **`92.99 GB/s`** |
| `qwen3.8-pref-m4096` | 4096×5120 | 40 MiB | `867.44` | **`416.40`** | **2.08×** | `-57.73 ms` | **`100.73 GB/s`** |
| **`gemma4-dec-m3`** | 3×2816 | 16.5 KiB | `13.65` | **`8.85`** | **1.54×** | **`-0.43 ms`** | `1.91 GB/s` |
| **`gemma4-pref-m2048`** | 2048×2816 | 11 MiB | `302.49` | **`204.17`** | **1.48×** | **`-8.85 ms`** | `56.49 GB/s` |
| **`qwen3.6-pref-m2048`** | 2048×2048 | 8 MiB | `230.89` | **`166.21`** | **1.39×** | **`-5.17 ms`** | `50.47 GB/s` |

**2) 其他拓扑对比**：
- **TP=2 跨 Socket（`0-39|120-159`）**：全部 20 用例加速 **1.07×–1.60×**（Decode `m3` **1.50×–1.55×**；Prefill 20 MiB `648.69 → 579.24 us`，受硬件 UPI 带宽上限 ~36–38 GB/s 约束）。
- **TP=4（`0-39|40-79|80-119|120-159`）**：Decode `m1..m4` **1.24×–1.87×**，640 KiB–1.25 MiB **1.69×–1.89×**，Prefill 20 MiB `989.46 → 733.67 us`（**1.35×**, `-32.7 ms/step`）。

---

### 5.6 P0-4 续：Router GEMM & Skinny Linear 统一优化（`weight_packed_linear` & `linear_bf16_fp32_cpu`）

- **PR**：[`sgl-project/sglang#63118`](https://github.com/sgl-project/sglang/pull/63118)（branch `opt/weight_packed_linear`）
- **改动文件**：`python/sglang/kernels/aot/csrc/cpu/{common.h,gemm.h,gemm.cpp,gemm_fp32.cpp,qkv_proj.cpp,topk.cpp,torch_extension_cpu.cpp}`、`python/sglang/kernels/ops/gemm/bf16_fp32.py`、`python/sglang/srt/{layers/amx_utils.py,model_executor/cpu_graph_runner.py,models/deepseek_v2.py,models/nemotron_h.py}`、`test/registered/cpu/{test_gemm.py,test_router_logits_precision.py}`
- **Benchmark 套件**：`sgl-cpu-tests/bench_moe_gemm/{shapes.py,bench_gemm.py}` 新增 `deepseek-v3-router` (`256×7168`)、`qwen3.8-in-proj-ba-tp2/tp3` (`48×5120`, `36×5120`)、`small-oc-12` (`12×2048`)、`shared-expert-gate` (`1×5120`)。

#### (1) 优化内容

1. **`weight_packed_linear` 统一任意 `OC > 0` 与 Small-M Split-K（`gemm.cpp`, `common.h`, `amx_utils.py`）**：
   - 2D BF16/FP16 VNNI-2 预打包放开任意 `OC > 0`（`[NB, K/2, nb_size, 2]`），移除历史 `use_fma_gemm` / FP32 转置 fallback 路径；新增 `tinygemm_kernel_nn_remainder`（含 `N == 1` 专用 dot-product 快速路径），仅在 `M >= 256 && tail_n > 1` 时走 AMX tail padding。
   - 新增 `parallel_for_2stage`（单 OpenMP 并行区 + 1 次 barrier）实现 2-stage Split-K，搭配 `parallel_2d` 单任务快路径（`total <= 1` 免 fork/join）与 `ROWS <= 2` 2-way K-unroll + `PREFETCH_SIZE_K = 16`。
   - 新增可选 `out_dtype=torch.float32` 输出，接入 `deepseek_v2.py`（`MoEGate`）与 `nemotron_h.py`，避免多余的 BF16→FP32 拷贝并保证 router 精度。
2. **新增 `linear_bf16_fp32_cpu`（`gemm_fp32.cpp`, `bf16_fp32.py`, `deepseek_v2.py`）**：
   - 覆盖 `bf16/fp16 × fp32 → fp32` 权重未预打包的 MoE router（`router_fp32=True` 及调用 `linear_bf16_fp32` 的模型）：
     - **Path A（`M >= 64, amx_tiles >= 8, BF16, K % 32 == 0`）**：AVX-512 向量化打包为 BF16×2 补偿 VNNI-2 布局 `[NB, 2, K/2, 32, 2]`（`cpu::WeightCache` 缓存），执行双 AMX BRGEMM（`hi + lo`），并在 `MB * NB < num_threads && K >= 2560` 时走 AMX Split-K。
     - **Path B / C（小 M）**：AVX-512 FP32 寄存器分块 `tinygemm_kernel_nt`（`M=1` 扩至 `BLOCK_N=8`、`M<=2` 2-way K-unroll）+ `parallel_for_2stage` Split-K。
3. **清理 `topk.cpp` 重复实现**：
   - 将 Grok 专用 `fused_moe_router_cpu` 从 `topk.cpp` 迁入 `gemm_fp32.cpp` 复用 `tinygemm_nt_tile<scalar_t, false>`，净删 `topk.cpp` ~280 行重复代码。

#### (2) 实测性能数据（Xeon 40 Threads, `taskset -c 0-39`, BF16, median ms）

**1) `weight_packed_linear` vs `onednn_bf16`（`sgl-cpu-tests/bench_moe_gemm` 全量 270 点几何平均 **3.11×**，零回退）**：

| Shape | Model / Layer | `M=1` (`onednn → bf16`) | `M=3` (`onednn → bf16`) | `M=4` (`onednn → bf16`) | `M=2048` (`onednn → bf16`) |
|---|---|---:|---:|---:|---:|
| **`128×2816`** | `gemma4-26b-a4b-router` (30L) | `0.022 → 0.012` (**1.8×**) | `0.040 → 0.013` (**3.1×**) | `0.040 → 0.013` (**3.1×**) | `0.263 → 0.260` |
| **`256×7168`** | `deepseek-v3-router` | `0.025 → 0.013` (**1.9×**) | `0.056 → 0.015` (**3.7×**) | `0.055 → 0.015` (**3.7×**) | `1.487 → 0.315` (**4.7×**) |
| **`48×5120`** | `qwen3.8-in-proj-ba-tp2` (48L) | `0.023 → 0.013` (**1.8×**) | `0.039 → 0.014` (**2.8×**) | `0.038 → 0.013` (**2.9×**) | `0.433 → 0.056` (**7.7×**) |
| **`36×5120`** | `qwen3.8-in-proj-ba-tp3` | `0.023 → 0.013` (**1.8×**) | `0.041 → 0.013` (**3.2×**) | `0.039 → 0.013` (**3.0×**) | `0.410 → 0.079` (**5.2×**) |
| **`12×2048`** | `small-oc-12` | `0.014 → 0.007` (**2.0×**) | `0.025 → 0.007` (**3.6×**) | `0.025 → 0.007` (**3.6×**) | `0.074 → 0.035` (**2.1×**) |
| **`1×5120`** | `shared-expert-gate` | `0.013 → 0.003` (**4.3×**) | `0.014 → 0.003` (**4.7×**) | `0.014 → 0.003` (**4.7×**) | `0.034 → 0.021` (**1.6×**) |

**2) `linear_bf16_fp32_cpu`（FP32 权重 router，median us）**：
- `256×7168`：`M=1` **`12.84 us`**、`M=4` **`17.08 us`**、`M=64` **`41.36 us`**（AMX Split-K）、`M=2048` **`767.76 us`**。
- `128×2816`：`M=1` **`10.28 us`**、`M=4` **`12.46 us`**、`M=64` **`25.54 us`**。
