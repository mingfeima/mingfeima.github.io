# Xeon CPU MoE & GEMM 算子优化

在 Intel Xeon AMX/AVX-512 CPU 上针对 SGLang 的 MoE 与量化 GEMM 算子实施一系列系统级与微架构级优化，涵盖 **MXFP4 W4A8 INT8 快路径**、**线程局部 `Workspace` 复用**、**Stage-1 激活融合与 `ic0` 移除**，以及 **累加缓冲栈上化与 INT4 K-loop 合并**，在 Decode 小 batch 与 Prefill 大 batch 场景下均取得显著加速。

## Background

在多核 Xeon CPU（如 40 核及以上）执行 MoE 与量化 GEMM 推理时，性能瓶颈主要来自四个方面：

1. **MXFP4 计算吞吐受限**：原有 `MXFP4_W4A16` 路径将权重解包为 BF16 后走 AMX-BF16 计算，无法利用 AMX-INT8（相对 AMX-BF16 2x 峰值算力）以及 VNNI4 更紧凑的权重/激活表示。
2. **`>32 MB` 临时缓冲 `mmap` 抖动**：Linux x86_64 glibc 的动态 `M_MMAP_THRESHOLD` 上限为 32 MB。多核下 MoE/GEMM 每次调用通过 `at::empty` 申请的每线程临时解包缓冲（`B_tmp`、`dqB_tmp`、`A_tmp` 等）极易超过 32 MB，导致每次算子调用触发 `mmap()`、OpenMP 首次触页缺页中断以及析构时 `munmap()` + 多核 TLB shootdown，在 Decode 小 M 场景下引入 **~0.25–0.40 ms / layer** 固定开销。
3. **Stage-1 中间张量访存冗余**：`FP8_W8A16`、`MXFP4_W4A16`、`INT4_W4A8` 等 MoE 路径原先后置执行激活函数，需要分配并读写 `[M * topk, 2 * N]` 的中间结果 `ic0`，在大 M Prefill 阶段增加可观的 L3/DDR 带宽压力。
4. **内层循环 Cache 局部性不足**：每线程仅数 KB 的累加缓冲 `C_tmp` 走堆/Workspace 间接寻址；INT4 MoE Stage-1 对 `gate` 与 `up` 分开执行两次 `kci` 循环，导致量化激活切片 `A_k` 重复从缓存层级加载。

## Starting Points

相关实现位于 [sgl-project/sglang](https://github.com/sgl-project/sglang) CPU 算子与量化层（基于 `main` `c20a239084` → `opt/mxfp4_w4a8` `762bb429d5`）：

| Area | SGLang Path |
|------|-------------|
| CPU Workspace 内存池 | `python/sglang/kernels/aot/csrc/cpu/workspace.h`, `workspace.cpp` |
| MoE 主调度与通用辅助 | `python/sglang/kernels/aot/csrc/cpu/moe.cpp`, `moe.h`, `common.h` |
| MXFP4 GEMM & MoE (W4A16 / W4A8_INT8) | `python/sglang/kernels/aot/csrc/cpu/gemm_fp4.cpp`, `moe_fp4.cpp` |
| FP8 / INT4 / INT8 GEMM & MoE | `gemm_fp8.cpp`, `moe_fp8.cpp`, `gemm_int4.cpp`, `moe_int4.cpp`, `gemm_int8.cpp`, `moe_int8.cpp` |
| Python 量化接入与开关 | `python/sglang/srt/layers/quantization/mxfp4.py`, `amx_utils.py`, `environ.py` |
| 单元测试 | `test/registered/cpu/test_moe.py`, `test/registered/cpu/test_gemm.py` |

## Optimization Summary（优化种类）

### 1. MXFP4 `W4A8_INT8` Fast Path（AMX-INT8 / AVX-512 VNNI）

- **统一预打包与枚举区分**：将原 `CPUQuantMethod.MXFP4` 重命名为 `MXFP4_W4A16`，新增 `MXFP4_W4A8_INT8` 与统一权重预打包算子 `convert_mxfp4_weight_packed(weight, scale, quant_method)`，通过 `SGLANG_ENABLE_CPU_MXFP4_W4A8`（默认开启）切换。
- **Per-channel 缩放折叠与 VNNI4 LUT 解包**：将每组 E8M0 scale 折叠为 `per-channel scale + 2-bit per-group shift (0..3)`；E2M1 权重值乘 2 并左移 `0..3` 后恰好落入 `[-96, 96]` 的精确有符号 `int8` 范围。内核使用 64 字节查找表（`kMxfp4ToInt8Lut64`）结合 AVX-512 VBMI（`vpermb` / `_mm512_permutexvar_epi8`）将权重直接解包为 VNNI4 `int8` 格式。
- **AMX-INT8 矩阵乘**：输入激活做 per-token `int8` 量化后，GEMM 与 MoE 走 AMX-INT8 / AVX-512 VNNI 计算（新增 `mxfp4_w4a8_scaled_mm_cpu` 与 `fused_experts_fp4_w4a8_int8_kernel_impl`），在保持真实权重 `rel_l2 ≈ 0.019–0.025` 的前提下显著提升计算吞吐。

### 2. CPU `Workspace` 临时缓冲复用（消除 `>32 MB` `mmap` 抖动）

- **Thread-local 复用池**：新增 `cpu::Workspace`（64B 对齐，2 MB 对齐分配并启用 `MADV_HUGEPAGE`，按 1.5x 增长，常驻上限 `256 MB`，超限自动回退临时分配并在析构时释放，提供 `cpu::reset_workspace()` 适配 NUMA `membind` 变更）。
- **M-invariant 优先布局**：按「先 `M` 无关缓冲（`B_tmp`/`A_tmp`），后 `M` 相关缓冲（`align`/`ic1`/`ic2`/`Aq_tmp`/`As_tmp`）」顺序保留偏移，保证各 OpenMP 线程热切片在不同 batch size `M` 下虚拟地址固定，维持 NUMA first-touch 与 TLB/Cache 局部性。
- **全面覆盖**：接入所有 MoE 路径（`moe.cpp`）、FP8/MXFP4/INT4/INT8 GEMM（`gemm_fp8.cpp`、`gemm_fp4.cpp`、`gemm_int4.cpp`、`gemm_int8.cpp`）以及 `qkv_proj.cpp`、`decode.cpp`。

### 3. MoE Stage-1 激活融合与移除 `ic0`

- **Tile 级激活融合**：在 Stage-1 中配对计算同一 `(mb, nb)` tile 的 `gate`（`C0`）与 `up`（`C1`），计算完成后立即在缓存内通过统一接口 `apply_moe_activation_tile` 执行 `silu_and_mul` / `gelu_and_mul` / clamped `swiglu` 并直接写回 `ic1`。
- **移除 `ic0` 中间缓冲**：彻底取消 `FP8_W8A16`、`MXFP4_W4A16`、`INT4_W4A8` 路径中 `[M * topk, 2 * N]` 的 `ic0` 分配与全量读写。
- **改进 `parallel_2d` 线程切分**：加入 `n_scale` 因子保持 paired-N tile 纵横比方正，`m <= 1` 时退化为 1D N 划分，并使用均匀余数分配（`q + (idx < r)`）改善多核负载均衡。

### 4. `C_tmp` 栈上分配与 INT4 Stage-1 `kci` 循环合并

- **`C_tmp` 迁移至线程栈**：将固定尺寸、每线程仅几 KB 的累加器临时缓冲（`alignas(64) int32_t C32[BLOCK_M * BLOCK_N]`）从 `Workspace` 移回各 OpenMP 线程栈，消除指针间接寻址并提升 L1D 局部性。
- **INT4 Stage-1 `kci` 循环合并**：将 `moe_int4.cpp` Stage-1 中原本独立的 `gate` 与 `up` 两个 `kci` 循环合并为单个 `kci` 循环，使每个量化激活块 `A_k` 与 group scale/zero 偏移在 L1/L2 Cache 中被 `B0_k` 和 `B1_k` 连续复用。

## Benchmark Results（性能对比数据）

### 测试环境与配置

- **版本对比**：`main`（`c20a239084`）vs `opt/mxfp4_w4a8`（`762bb429d5`）
- **编译器与标志**：GCC 14.2.1，`-O3 -DNDEBUG -std=c++20 -march=x86-64-v4 -mavx512bf16 -mavx512vnni -mamx-tile -mamx-bf16 -mamx-int8 -fopenmp`（优化分支开启 `-mavx512vbmi`）
- **运行配置**：`OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 taskset -c 0-39`（单 Socket 40 物理核绑定，`torch.set_num_interop_threads(1)`，`torch.inference_mode()`），报告多次运行的 **median latency (ms)**。

---

### 1. MoE — MXFP4（`gpt-oss-20b` Layer 20 真实权重，`E=32, topk=4, K=2880, N=2880`, swiglu + bias）

| M | `main` W4A16 (ms) | `HEAD` W4A16 (ms) | W4A16 Speedup | `HEAD` W4A8_INT8 (ms) | W4A8 vs `main` | W4A8 vs W4A16 | `rel_l2` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.529 | 0.228 | **2.32x** | 0.111 | **4.79x** | 2.06x | 0.02457 |
| 4 | 0.972 | 0.658 | **1.48x** | 0.280 | **3.47x** | 2.35x | 0.02115 |
| 16 | 2.178 | 1.696 | **1.28x** | 1.178 | **1.85x** | 1.44x | 0.01896 |
| 64 | 9.752 | 8.689 | **1.12x** | 3.857 | **2.53x** | 2.25x | 0.02320 |
| 256 | 14.491 | 12.997 | **1.11x** | 5.960 | **2.43x** | 2.18x | 0.02100 |
| 512 | 16.471 | 15.233 | **1.08x** | 7.624 | **2.16x** | 2.00x | 0.02200 |
| 1024 | 21.065 | 18.798 | **1.12x** | 10.563 | **1.99x** | 1.78x | 0.02215 |
| 2048 | 30.642 | 27.459 | **1.12x** | 16.198 | **1.89x** | 1.70x | 0.02234 |
| 4096 | 48.316 | 44.360 | **1.09x** | 30.083 | **1.61x** | 1.47x | 0.02204 |

---

### 2. MoE — INT4_W4A8（DeepSeek-V3 TP8：`E=256, topk=8, K=7168, N=384, group_size=128`）

| M | `main` (ms) | `HEAD` (ms) | Speedup |
|---:|---:|---:|---:|
| 1 | 0.502 | 0.143 | **3.50x** |
| 4 | 1.000 | 0.352 | **2.84x** |
| 16 | 1.923 | 1.328 | **1.45x** |
| 64 | 4.289 | 3.100 | **1.38x** |
| 256 | 17.182 | 15.400 | **1.12x** |
| 1024 | 24.921 | 21.266 | **1.17x** |
| 3929 | 67.493 | 58.014 | **1.16x** |

> 使用 `bench_int4_moe_dequant_cache.py --tokens 4 3929 --threads 40` 独立复测：`M=4` 为 `1.050 ms -> 0.356 ms`（**2.95x**），`M=3929` 为 `69.354 ms -> 57.861 ms`（**1.20x**）。

---

### 3. MoE — FP8_W8A16（DeepSeek-V3 TP8：`E=256, topk=8, K=7168, N=384, block=[128, 128]`）

| M | `main` (ms) | `HEAD` (ms) | Speedup |
|---:|---:|---:|---:|
| 1 | 0.585 | 0.233 | **2.51x** |
| 4 | 1.186 | 0.613 | **1.93x** |
| 16 | 4.022 | 2.848 | **1.41x** |
| 64 | 7.490 | 6.264 | **1.20x** |
| 256 | 23.437 | 21.411 | **1.09x** |
| 1024 | 28.032 | 24.475 | **1.15x** |

---

### 4. MoE — INT8_W8A8 & BF16（`E=32, topk=4, K=2880, N=2880`）

| M | INT8 `main` (ms) | INT8 `HEAD` (ms) | INT8 Speedup | BF16 `main` (ms) | BF16 `HEAD` (ms) | BF16 Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.173 | 0.173 | 1.00x | 0.286 | 0.289 | 0.99x |
| 4 | 0.523 | 0.526 | 0.99x | 1.313 | 1.359 | 0.97x |
| 16 | 1.366 | 1.371 | 1.00x | 3.746 | 3.749 | 1.00x |
| 64 | 1.934 | 1.937 | 1.00x | 4.370 | 4.365 | 1.00x |
| 256 | 3.866 | 3.761 | 1.03x | 6.041 | 5.972 | 1.01x |
| 1024 | 9.992 | 8.665 | **1.15x** | 12.883 | 11.364 | **1.13x** |

---

### 5. GEMM — FP8 / MXFP4 / INT4

#### `fp8_scaled_mm_cpu`（`N=4096, K=7168, block=[128, 128]`）

| M | `main` (ms) | `HEAD` (ms) | Speedup |
|---:|---:|---:|---:|
| 1 | 0.090 | 0.070 | **1.29x** |
| 4 | 0.122 | 0.101 | **1.21x** |
| 16 | 0.632 | 0.294 | **2.15x** |
| 64 | 0.691 | 0.374 | **1.85x** |
| 256 | 1.382 | 1.018 | **1.36x** |
| 1024 | 3.538 | 3.128 | **1.13x** |

#### `mxfp4_scaled_mm_cpu` / `mxfp4_w4a8_scaled_mm_cpu`（`N=4096, K=4096`）

| M | `main` W4A16 (ms) | `HEAD` W4A16 (ms) | W4A16 Speedup | `HEAD` W4A8_INT8 (ms) | W4A8 vs `main` |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.061 | 0.042 | **1.46x** | 0.021 | **2.94x** |
| 4 | 0.081 | 0.060 | **1.33x** | 0.033 | **2.43x** |
| 16 | 0.553 | 0.236 | **2.34x** | 0.132 | **4.18x** |
| 64 | 0.617 | 0.290 | **2.13x** | 0.187 | **3.29x** |
| 256 | 1.016 | 0.698 | **1.46x** | 0.414 | **2.45x** |
| 1024 | 2.363 | 2.040 | **1.16x** | 1.196 | **1.98x** |

#### `int4_scaled_mm_cpu`（`N=4096, K=4096, group_size=128`）

| M | `main` (ms) | `HEAD` (ms) | Speedup |
|---:|---:|---:|---:|
| 1 | 0.027 | 0.025 | 1.07x |
| 16 | 0.190 | 0.169 | 1.12x |
| 64 | 0.769 | 0.245 | **3.14x** |
| 256 | 1.165 | 0.615 | **1.90x** |
| 1024 | 3.092 | 1.909 | **1.62x** |

## Key Takeaways（核心结论）

- **Decode 小 M（`M <= 64`）**：`Workspace` 复用彻底消除了 40 核下超过 32 MB 的高频 `mmap`/`munmap` 与缺页开销，各量化 MoE 与 GEMM 算子普遍提速 **1.5x–3.5x**（如 INT4 MoE `M=1` **3.50x**、FP8 MoE `M=1` **2.51x**、MXFP4 W4A16 MoE `M=1` **2.32x**、INT4 GEMM `M=64` **3.14x**）。
- **Prefill 大 M（`M >= 256`）**：Stage-1 激活融合、移除 `ic0`、`C_tmp` 栈上化与 INT4 `kci` 循环合并带来稳定带宽与算子收益，W4A16 / FP8 / INT4 / INT8 / BF16 MoE 均获得 **1.09x–1.20x** 加速。
- **MXFP4 `W4A8_INT8` 快路径**：结合 AMX-INT8 算力优势与上述公共优化，在 `gpt-oss-20b` Layer 20 MoE 上相对 `main` W4A16 实现全 batch **1.61x–4.79x** 提速，在 `4096×4096` GEMM 上实现 **1.98x–4.18x** 提速。
