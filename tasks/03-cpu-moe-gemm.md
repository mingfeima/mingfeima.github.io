# [CPU] MoE & GEMM: AMX/AVX-512 Kernel Optimization

在 Intel Xeon AMX/AVX-512 CPU 上针对 SGLang 的 MoE 与量化 GEMM 算子实施一系列系统级与微架构级优化，涵盖 **MXFP4 W4A8 INT8 快路径**、**线程局部 `Workspace` 复用**、**Stage-1 激活融合与 `ic0` 移除**、**累加缓冲栈上化与 INT4 K-loop 合并**、**L2 B-Cache Block Budget 调优与 `loop_2d` 统一**，以及 **自适应 `parallel_2d` 调度与 3D INT4 逐 Expert 打包**，在 Decode 小 batch 与 Prefill 大 batch 场景下均取得显著加速。

## Background

在多核 Xeon CPU（如 40 核及以上）执行 MoE 与量化 GEMM 推理时，性能瓶颈主要来自六个方面：

1. **MXFP4 计算吞吐受限**：原有 `MXFP4_W4A16` 路径将权重解包为 BF16 后走 AMX-BF16 计算，无法利用 AMX-INT8（相对 AMX-BF16 2x 峰值算力）以及 VNNI4 更紧凑的权重/激活表示。
2. **`>32 MB` 临时缓冲 `mmap` 抖动**：Linux x86_64 glibc 的动态 `M_MMAP_THRESHOLD` 上限为 32 MB。多核下 MoE/GEMM 每次调用通过 `at::empty` 申请的每线程临时解包缓冲（`B_tmp`、`dqB_tmp`、`A_tmp` 等）极易超过 32 MB，导致每次算子调用触发 `mmap()`、OpenMP 首次触页缺页中断以及析构时 `munmap()` + 多核 TLB shootdown，在 Decode 小 M 场景下引入 **~0.25–0.40 ms / layer** 固定开销。
3. **Stage-1 中间张量访存冗余**：`FP8_W8A16`、`MXFP4_W4A16`、`INT4_W4A8` 等 MoE 路径原先后置执行激活函数，需要分配并读写 `[M * topk, 2 * N]` 的中间结果 `ic0`，在大 M Prefill 阶段增加可观的 L3/DDR 带宽压力。
4. **内层循环 Cache 局部性不足**：每线程仅数 KB 的累加缓冲 `C_tmp` 走堆/Workspace 间接寻址；INT4 MoE Stage-1 对 `gate` 与 `up` 分开执行两次 `kci` 循环，导致量化激活切片 `A_k` 重复从缓存层级加载。
5. **L2 权重 Cache Block 上限过保守**：`MAX_CACHE_BLOCK_SIZE` 原本硬编码为 `4`，在中小 `K`（如 `K = 512..2048`）的 FP8/MXFP4 GEMM 以及主流 MoE Stage-2（`N = 512/1024`，如 Qwen3.5-35B-A3B、GLM-5.3-Flash）下将每核 L2 B-cache 利用率截断至 12.5%–50%，导致激活 A 在 N 方向反复重读。
6. **`parallel_2d` 奇数线程 team resize 与 small-M 负载不均**：`parallel_2d` 原先通过 `adjust_num_threads` 将奇数线程数降为偶数（如 `43 -> 42`、`39 -> 38`）并传入 `#pragma omp parallel num_threads(nth)`，与同算子内 `at::parallel_for` 的全线程数来回切换，在 `libiomp5` 下引入 **+40–70 us / layer** 的 team resize 开销；同时在含大质因数线程数（如 `38 = 2×19`）或 small-M MoE Decode 场景下，2D 网格分解会退化为极端纵横比或因笛卡尔余数相乘产生高达 **2x** 的负载不均，影响所有 MoE dtype（INT4 / BF16 / INT8 / FP8 / MXFP4）。

## Starting Points

相关实现位于 [sgl-project/sglang](https://github.com/sgl-project/sglang) CPU 算子与量化层（基于 `main` `c20a239084` → `opt/mxfp4_w4a8` `cef0ce299b`）：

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

### 5. L2 B-Cache Block Budget 调优与 `MXFP4_W4A8` `loop_2d` 统一（`aed22d3223`）

- **保留 50% 每核 L2 预算并放开 `MAX_CACHE_BLOCK_SIZE` 至 `32`**：实测确认每核 L2 分配 50%（`1 MiB`）给常驻 B panels（留余量给流式 A 与硬件预取）在各 `K` 下综合最优（直接按 75% 给 B 会触发 L2 抖动）。将 `common.h` 中 `MAX_CACHE_BLOCK_SIZE` 从 `4` 放宽至 `32`，并对 FP8 / MXFP4 W4A16（解包后 2B BF16）在块数 `> 4` 时向下对齐到偶数（如 `K=2880` 时 `5 → 4`），避免奇数尾块导致 L2 过满。
- **按实际 `get_cache_blocks` 精确分配 `B_tmp`**：将 `gemm_fp8.cpp`、`gemm_fp4.cpp`、`moe.cpp` 中原本按 `MAX_CACHE_BLOCK_SIZE * BLOCK_N * K` 过量申请的 `B_tmp` 改为按实际 `get_cache_blocks<T>` / `moe_btmp_elems_per_thread<T>` 计算，保证每线程 `B_tmp` 严格 `<= 1 MiB`，不因 `MAX_CACHE_BLOCK_SIZE` 提高而撑爆 `Workspace` 常驻上限。
- **统一 `MXFP4_W4A8_INT8` MoE 循环与按 1B 口径计预算**：`moe_fp4.cpp` 中 `fused_experts_fp4_w4a8_int8_kernel_impl` 取消手写 `nbb/mb/nb` 循环及 `cached_expert`/`cached_nb` 缓存数组，直接复用 `loop_2d<int8_t>` 与 `moe_btmp_elems_per_thread<int8_t>(N, K)`（按解包后 `1B` `int8` 口径计 L2 预算，是 W4A16 的 2× 块数），并以 `do_unpack = use_brgemm && (mb == mb0 || expert_id != expert_ids[mb - 1])` 零开销判定解包。

### 6. 自适应 `parallel_2d` 调度与 3D INT4 逐 Expert 打包（`cef0ce299b`）

- **消除奇数线程 OpenMP team resize**：移除 `common.h` 中的 `adjust_num_threads` 及 `#pragma omp parallel num_threads(nth)`，始终使用完整 OpenMP team，彻底消除 `T=43/39` 等奇数线程下每层 MoE 在 `43 <-> 42` 之间反复重建/缩放线程组的开销（从根源解决 `#53508` 暴露出的 small-M decode 回归，并同时惠及所有 MoE/GEMM dtype）。
- **全局最优 2D 搜索 + ≤3 矩形 1D 自适应降级**：在 `1 <= tm <= min(m, T)`, `tn = min(n, T / tm)` 中搜索使单线程最大块数 `ceil(m/tm) * ceil(n/tn)` 最小的 2D 网格（平局按 `n_scale` 优先最接近正方形的 tile）；若最优 2D 网格的最大块数仍比 1D 理想下界 `ceil(m*n/T)` 高出 >10%，自动降级为 1D 展平切分并按每线程 ≤3 个连续矩形回调 `f`，既实现 100% 负载均衡又保留连续 `nb` 段的 `A` 矩阵复用，而 Prefill 大 M 场景继续保持 2D 权重复用。
- **3D INT4 MoE 权重逐 Expert 打包**：在 `gemm_int4.cpp` 的 `convert_weight_packed_scale_zp` 中对 3D 权重按 expert 逐个解包打包，避免 256 experts 模型加载期一次性分配数 GB `int32` 临时张量（在 `TCMALLOC_RELEASE_RATE=0` 下常驻内存），并补充 `test_int4_gptq_moe_packing_matches_per_expert` 零容差单测。
- **Load-time Layer 属性缓存（`686d79240a`）**：在 `Mxfp4MoEMethod.process_weights_after_loading` 时将 `cpu_mxfp4_quant_method` 与 `w*_weight_shift` 缓存到 layer 上，移除热路径中的 `@lru_cache` 与 `getattr()` 开销。

### 7. INT4 W4A8 调优（`K_BLOCK = 512` 权重折叠、对称 64B 元数据与 MoE Small-M 扩展）（`c15647d58e` / `a072b78651`）

- **问题根因**：原有 INT4 W4A8 路径按 `block_k = min(group_size, 128)` 逐组调用 `brgemm` 与浮点 epilogue。在 Gemma4 等细粒度分组模型（`group_size = 32`）下，AMX-INT8 单 tile `K = 64` 仅填满一半（算力腰斩），且每 32 个 `K` 就要执行一次 `tilestore` + 减 compensation + `int32->fp32` + 乘 scale + 累加（per-group epilogue 占 Prefill GEMM 约 65% 时间）；同时采用整行对称激活量化，存在与 MXFP4 相同的 outlier / 非对称误差放大风险。
- **`K_BLOCK = 512` 权重定点折叠与分组非对称激活量化（`c15647d58e`）**：
  - 权重加载期按每个 `(K_BLOCK = 512, N = 32)` 块将每组浮点 scale 折叠为 `int16` 定点乘数 `m_g = round((s_g / s_block) * 128)`，并选取 `target_max = (127 / max_abs_d) * max_abs_d`（如对称 INT4 `max_abs_d = 8` 时取 `120`），使主导组精确折叠为整数、消除 `VPMULHRSW` 半整数正向偏置；预计算块级 `int32` `sum_q` compensation（`gs = 32` 下 compensation 带宽缩减 **16x**：`25% -> 1.56%`）。
  - Runtime 使用 `_mm512_unpacklo/hi_epi8(0, d)` + `_mm512_mulhrs_epi16` + `_mm512_packs_epi16` 原地还原 VNNI4 `int8`，配合 `K_BLOCK = 512` 分组非对称 `uint8` 激活量化，整条 `K` 仅需 `K / 512` 次满 tile AMX-INT8 `brgemm`，同时保证 AMX 与 small-M VNNI 严格 batch-invariant（`M=1` vs `M=64` `max_diff = 0.0`），无需引入额外的 W4A16 路径即可彻底消除 `gs = 32/64` 的 Prefill 退化。
- **对称 64B 紧凑元数据与 MoE Small-M 扩展至 `M <= 8`（`a072b78651`）**：
  - 打包期自动检测对称权重（`all(qzeros == 8)`），省略 32B `qzeros` 存储，将每组元数据从 `96B` 压缩至严格对齐单条 cache line 的 `64B`（节省 **33%** 元数据内存），并在对称快路径中跳过 `qzeros` 加载与 VBMI permute。
  - 将 `tinygemm_kernel_int4_w4a8_small_m` 扩展至单遍 `ROWS = 5..8`（`ROWS <= 4` 保持 `vf_acc` 驻留 ZMM 寄存器，`ROWS > 4` 将 `Ctmp` 放栈上），并将 MoE 的 AMX 切换阈值提高至 `M > 8`（Dense 保持 `M > 4`），避免中等 batch MoE 中大量 `m_size = 5..8` 且无 `Btmp` 复用的单 block 专家付出解包写回再读出的额外开销。
  - 实测验证了 MoE Stage 1→2 融合激活与量化方案：在 `E=128, topk=8, N=512`（`KB2=1`）下将 Stage-1 并行度限制为 `(MB, KB2)` 会导致 40 核负载不均（`M=64` 反而退化 -12%），已按实测结果舍弃。

### 8. 回归排查与修复（Workspace 大 M 回退、`parallel_2d` 解包复用与 Small-M 量化开销）（`1096c568f2`）

针对端到端验证（Qwen3.6 INT4 14K/16K token TTFT 慢 4x、Qwen3.8 INT4 `bs=3` TPOT +12–22%）与全 dtype 基准审计暴露出的三类回归逐一修复：

- **`cpu::Workspace` 常驻上限提至 1 GB + 超限回退改走进程堆**：
  - **根因**：原 `kMaxCachedWorkspaceBytes = 256 MB` 且 `allocate_fallback()` 调用 `mmap + madvise(MADV_HUGEPAGE) + munmap`。在 Qwen3.6 14336/16384 token Prefill（MoE 临时缓冲 ~560 MB）下，单次 prefill 40+ 层 MoE 每层都触发超限回退，绕过 `tcmalloc` 并在碎片化 NUMA 节点上踩中内核同步 THP 内存规整（direct compaction），将 `fused_experts_cpu` 拖慢 4x（91% 时间堵在 OpenMP barrier）。
  - **修复**：将 `kMaxCachedWorkspaceBytes` 提升至 `1024 MB`（覆盖 16K–32K token MoE 复用），同时将 `allocate_fallback()` 改为 `posix_memalign` / `std::free`（与 `at::empty` 一致，超限时无缝走 `tcmalloc`/`jemalloc` page heap，零 THP 规整与 TLB shootdown）。
- **`parallel_2d` 引入对称 `(m_scale, n_scale)` 代价模型，修复 FP8/MXFP4/INT4 中等 M（`M=256`）退化**：
  - **根因**：原 `parallel_2d` 仅最小化 `ceil(m/tm) * ceil(n/tn)`，在 `M=256 (MB=8), N=4096 (NB=128), T=40` 下选 `tm=4, tn=10`（每线程解包 `nb_t = 13` 块）而非 `tm=2, tn=20`（`nb_t = 7` 块），使 FP8 GEMM 解包量暴增 +86%，导致 `M=256` 退化 -18%~-22%。
  - **修复**：将签名统一为 `parallel_2d(m, n, f, m_scale = 0, n_scale = 0)`，最小化 `mb_t * nb_t + m_scale * mb_t + n_scale * nb_t`（并在 `n_scale > m_scale` 时禁止会破坏 B 复用的 `use_flat_1d`）。默认 `(0, 0)` 保持 BF16/INT8/MoE 零回归；需运行时解包 B 的 Dense GEMM 在 `use_brgemm` 时传 `n_scale = 2`（FP8 / MXFP4-W4A16）或 `1`（MXFP4-W4A8 / INT4）。
- **Small-M 激活量化串行阈值（`kActQuantParallelThreshold = 65536`）与 INT4 `small_m` 循环展开**：
  - **根因**：Qwen3.8 `bs=3`（3×5120 = 15360 elems）激活量化原仅对 `M == 1` 串行，`M = 2..4` 会发起多余的 40+ 核 `at::parallel_for` barrier；同时 INT4 `small_m` 内层预取距离偏短（512B）。
  - **修复**：在 `gemm.h` 定义 `kActQuantParallelThreshold = 65536`，于 `gemm_int4.cpp` / `gemm_fp4.cpp` / `moe_int4.cpp` / `moe_fp4.cpp` 通过 `at::parallel_for(0, M, div_up<int64_t>(kActQuantParallelThreshold, K), ...)` 在 `M * K <= 65536` 时强制串行；`tinygemm_kernel_int4_w4a8_small_m` 对 `ROWS <= 4` 做 2x 展开（`ROWS > 4` 保持不展开以避免寄存器溢出）并将预取距离扩大至 `2048B`，保持 `atol=0` 严格 batch-invariance。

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

---

### 6. L2 B-Cache Budget 调优增量对比（`762bb429d5` vs `aed22d3223`）

在 40 核（`OMP_NUM_THREADS=40 OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-39`）下，对比 `MAX_CACHE_BLOCK_SIZE=4`（`762bb429d5`）与 `MAX_CACHE_BLOCK_SIZE=32` + 精确 `B_tmp` 分配 + `MXFP4_W4A8` `loop_2d<int8_t>` 统一（`aed22d3223`），所有场景无性能回归：

#### 量化 GEMM（FP8 Block / MXFP4 W4A16）

| Operator & Shape (`M×N×K`) | `762bb429d5` (ms) | `aed22d3223` (ms) | Speedup |
|---|---:|---:|---:|
| `fp8_scaled_mm_cpu` `4096×4096×512` | 2.391 | 1.890 | **1.26x** |
| `fp8_scaled_mm_cpu` `4096×4096×1024` | 3.930 | 2.194 | **1.79x** |
| `fp8_scaled_mm_cpu` `4096×4096×2048` | 4.327 | 3.656 | **1.18x** |
| `fp8_scaled_mm_cpu` `4096×4096×2880` | 4.449 | 4.374 | 1.02x |
| `fp8_scaled_mm_cpu` `256×4096×1024` | 0.322 | 0.247 | **1.30x** |
| `fp8_scaled_mm_cpu` `1×4096×2048` / `16×4096×2048` | 0.029 / 0.143 | 0.029 / 0.143 | 1.00x |
| `mxfp4_scaled_mm_cpu` (W4A16) `4096×4096×1024` | 4.445 | 2.757 | **1.61x** |
| `mxfp4_scaled_mm_cpu` (W4A16) `4096×4096×2048` | 4.790 | 4.101 | **1.17x** |
| `mxfp4_scaled_mm_cpu` (W4A16) `256×4096×2048` | 0.421 | 0.375 | **1.12x** |

#### MoE（主流模型 Stage-2 中小 `N` 显著受益）

| Model & Shape | Quant Method | `762bb429d5` (ms) | `aed22d3223` (ms) | Speedup |
|---|---|---:|---:|---:|
| Qwen3.5-35B-A3B (`M=4096, E=256, topk=8, K=2048, N=512`) | `FP8_W8A16` | 28.464 | 22.277 | **1.28x** |
| Qwen3.5-35B-A3B (`M=4096, E=256, topk=8, K=2048, N=512`) | `MXFP4_W4A16` | 26.436 | 20.631 | **1.28x** |
| Qwen3.5-35B-A3B (`M=4096, E=256, topk=8, K=2048, N=512`) | `MXFP4_W4A8_INT8` | 15.609 | 12.330 | **1.27x** |
| Qwen3.5-35B-A3B (`M=1`, Decode) | `MXFP4_W4A8_INT8` | 0.098 | 0.095 | 1.03x |
| GLM-5.3-Flash (`M=4096, E=128, topk=8, K=4096, N=1024`) | `FP8_W8A16` | 71.425 | 59.644 | **1.20x** |
| GLM-5.3-Flash (`M=4096, E=128, topk=8, K=4096, N=1024`) | `MXFP4_W4A16` | 71.857 | 57.940 | **1.24x** |
| GLM-5.3-Flash (`M=4096, E=128, topk=8, K=4096, N=1024`) | `MXFP4_W4A8_INT8` | 44.436 | 36.351 | **1.22x** |
| GLM-5.3-Flash (`M=1024`) | `FP8` / `W4A16` / `W4A8` | 32.43 / 30.87 / 17.06 | 30.10 / 27.89 / 15.80 | **1.08x–1.11x** |
| gpt-oss-20b (`M=1024, E=32, topk=4, K=2880, N=2880`) | `MXFP4_W4A8_INT8` | 10.539 | 9.989 | **1.06x** |
| gpt-oss-20b (`M=4096, E=32, topk=4, K=2880, N=2880`) | `MXFP4_W4A8_INT8` | 29.233 | 28.166 | **1.04x** |

---

### 7. 自适应 `parallel_2d` 调度增量对比（`686d79240a` vs `cef0ce299b`）

在 `libiomp5` + `libtcmalloc`（`TCMALLOC_RELEASE_RATE=0`）环境下验证奇数线程（`T=43`、`T=39`）与偶数线程（`T=40`）的全 dtype 性能，确认彻底消除 `#53508` 的 small-M decode 回归，且 `MXFP4_W4A8_INT8` Decode 加速、Prefill 零退化：

#### INT4 MoE Small-M Decode（`E=256, topk=8, K=2048, N=256`，median us）

| Case | `#53508` 前 (旧 1D) | `686d79240a` (旧 `parallel_2d`) | `cef0ce299b` (自适应 `parallel_2d`) | vs `686d79240a` |
|---|---:|---:|---:|---:|
| `T=43, M=1` | 111.5 | 145.7 | **102.8** | **1.42x** |
| `T=43, M=2` | 133.8 | 182.9 | **120.4** | **1.52x** |
| `T=43, M=4` | 160.3 | 205.5 | **144.2** | **1.43x** |
| `T=43, M=8` | 218.9 | 263.6 | **192.2** | **1.37x** |
| `T=39, M=1` (单 NUMA) | 104.2 | 143.5 | **84.0** | **1.71x** |
| `T=39, M=2` (单 NUMA) | 135.5 | 185.4 | **111.2** | **1.67x** |
| `T=39, M=4` (单 NUMA) | 166.0 | 258.4 | **136.2** | **1.90x** |
| `T=39, M=8` (单 NUMA) | 249.9 | 756.5 | **212.4** | **3.56x** |

#### 其他 Dtype MoE（单 NUMA `T=39`，`E=256, topk=8, K=2048, N=256`，median us）

| Dtype | `M=1` | `M=2` | `M=4` | `M=8` |
|---|---:|---:|---:|---:|
| **BF16** | 146.4 → **89.1** (**1.64x**) | 433.1 → **124.6** (**3.48x**) | 11254 → **380.4** (**29.6x**) | 40238 → **2221.9** |
| **INT8** | 128.7 → **78.0** (**1.65x**) | 192.1 → **94.2** (**2.04x**) | 476.1 → **118.1** (**4.03x**) | 19975 → **400.8** (**49.8x**) |
| **FP8** | 158.4 → **105.7** (**1.50x**) | 232.3 → **141.2** (**1.65x**) | 414.6 → **201.6** (**2.06x**) | 605.8 → **575.8** |

#### `MXFP4_W4A8_INT8` MoE（GLM-5-Next `E=288, topk=8, K=2048, N=256`，确认零退化）

| Batch `M` | `T=40` `686d79240a` | `T=40` `cef0ce299b` | `T=43` `686d79240a` | `T=43` `cef0ce299b` |
|---:|---:|---:|---:|---:|
| `M=1` (med) | 100.4 us | **90.3 us** (+11%) | 150.6 us | **104.5 us** (+44%) |
| `M=2` (med) | 119.0 us | 121.6 us | 158.5 us | **118.8 us** (+33%) |
| `M=4` (med) | 137.8 us | **136.1 us** | 183.7 us | **148.0 us** (+24%) |
| `M=8` (med) | 190.3 us | **181.1 us** (+5%) | 227.2 us | **188.7 us** (+20%) |
| `M=16` (med) | 332.2 us | **299.4 us** (+11%) | 352.7 us | **302.3 us** (+17%) |
| `M=128` (p10) | 778–804 us | 804–827 us | 753–785 us | **715–718 us** (+6~9%) |
| `M=512` (p10) | 1825–1840 us | **1803–1835 us** | 1821–1857 us | **1805–1850 us** |

---

### 8. MXFP4 `W4A8_INT8` 精度修复（`K_BLOCK = 512` 非对称量化）与 Prefill 性能权衡（`0118257cac`）

#### 为什么为了精度牺牲了一部分 Prefill 性能

1. **问题现象与根因**：
   - 在 Xeon CI `test/registered/radix_cache/test_swa_radix_cache_kl.py`（`openai/gpt-oss-20b`，阈值 `avg_kl_div < 0.02`）上，原 **per-row 对称 INT8** 激活量化虽然算子本身严格 batch-invariant（`M=1` vs `M=4096` `max_diff = 0.0`），但 `prefill_cache_hit` 稳定失败（`avg_kl_div = 0.02189` vs `W4A16` 基线 `0.01283`）。
   - 即使改为 **per-row 非对称 `uint8`**，KL 仍为 `0.02182`（FAIL）。原因在于 MoE Stage 2 的 SwiGLU 输出（`silu(x) * y`）在正负两侧均重尾且存在 outlier 通道，整行 `K=2880` 共用单一 scale 时，上游 BF16 linear / SWA attention 引入的 `~1e-6` 微小扰动在单层被放大 **3.9x–5.8x**，经 24 层与离散 top-4 路由级联后推高 KL。
2. **`K_BLOCK` 消融实测（SPR 120 核 KL / 40 核性能）**：

| 方案 | `prefill_cache_hit` `avg_kl_div`（`< 0.02`） | 最大单条 KL | GEMM `M=512 (2880×2880)` | GEMM `M=512 (4096×4096)` | MoE `M=512` | MoE `M=1024` | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| `W4A16` 基线 | `0.01283` | `0.0744` | `0.573 ms` | `1.135 ms` | `10.73 ms` | `16.68 ms` | 基线 |
| `per-row` 对称 | `0.02189` | `0.1555` | — | — | — | — | FAIL |
| `per-row` 非对称 | `0.02182` | `0.1211` | `0.432 ms` | `0.706 ms` | `6.67 ms` | `9.16 ms` | FAIL |
| 非对称 `K_BLOCK=1024` | `0.02235` | `0.1052` | `0.521 ms` | `0.828 ms` | `7.84 ms` | `11.62 ms` | FAIL |
| 非对称 `K_BLOCK=768` | `0.01868` | `0.1164` | `0.587 ms` | `0.995 ms` | `7.85 ms` | `11.98 ms` | 擦边 PASS，GEMM 慢于 `512` |
| **非对称 `K_BLOCK=512`（采用）** | **`0.01391`** | **`0.0630`** | **`0.489 ms` (`1.17x`)** | **`0.815 ms` (`1.39x`)** | **`8.07 ms` (`1.33x`)** | **`12.46 ms` (`1.34x`)** | **最优（KL 对齐 W4A16 + 2 的幂无尾块）** |
| 非对称 `K_BLOCK=256` | `0.01757` | `0.1060` | `0.709 ms` | `1.106 ms` | `9.32 ms` | `14.71 ms` | Prefill 损失过大 |

3. **性能损失的原因定位**：
   - **Decode（`M <= 4`, `small_m` 路径）无损失**：`vf_acc` 浮点累加器常驻 ZMM 寄存器（无额外访存），且顺手去除了 `mxfp4_w4a8_scaled_mm_cpu` 在 `use_brgemm == false` 时的无效 `Btmp` 预留，Decode 反而持平或略快（GEMM `M=1/4` **2.49x–3.22x**，MoE `M=1/4` **2.18x–2.38x**）。
   - **Prefill（`M >= 512`, `brgemm` 路径）相对 per-row 变慢约 `+13%–36%`**（但仍快于 `W4A16` **1.17x–1.39x**）：每个 `(mb, nb)` tile 从 1 次 `at::native::cpublas::brgemm` 变为 `KB` 次调用（`K=2880` 6 次、`K=4096` 8 次），引入 `KB` 次 `cpublas` 内核查表分派、`Ctmp` `tilestore` 与 AVX-512 `Cacc[32, 32]` 读写累加；当 `K % 512 != 0`（如 `2880 = 5×512 + 320`）时，尾块还会触发 `kb_size` 切换（约额外 +3%）。

#### 后续把 Prefill 性能拿回来的可能方案

按改动代价与预期收益由低到高梳理：

1. **Stage-1 / Stage-2 差异化分块（仅 Stage 2 分块，Stage 1 保持 per-row）**
   - Stage 1（`gate + up`）占 MoE 约 **2/3 FLOPs**，且输入经过 RMSNorm 分布相对温和；强非对称重尾主要出现在 Stage 2 的 SwiGLU 输出 `ic1`。
   - 若仅对 Stage 2 做 `K_BLOCK = 512`、Stage 1 回归 per-row（1 次 `brgemm`），理论上可直接拿回 **~2/3 的 MoE Prefill 折损**（需在 `test_swa_radix_cache_kl.py` 上验证 KL 仍稳定 `< 0.02`）。
2. **自定义 AMX `tdpbusd` 微内核（或外提 `kb` 循环）消除 `cpublas::brgemm` 多次分派与 `Ctmp` 往返**
   - 当前逐 `kb` 调用 `at::native::cpublas::brgemm` 每次都经过分派查表并把 32×32 `int32` `tilestore` 到 `Ctmp` 再用 AVX-512 读回累加到 `Cacc`。
   - 在自定义 AMX 微内核中，每执行 8 个 AMX K-tile（`512`）直接在单次调用内完成 `tilestore` → 寄存器内 `As * (vc32 - Azp * Bcomp)` → FP32 累加，彻底消除 `KB` 次 `brgemm` 分派开销与跨调用 tile 重配置。
3. **非 2 的幂 `K` 的均匀切分（消除尾块 `kb_size` 切换）**
   - 对 `K = 2880` 等非 512 整除的维度，若允许按最接近 `512` 且整除 `K` 的 64 倍数切分（如 `2880 = 5 × 576`），所有 K-block 尺寸完全一致，可避免每 tile 在 `512` 与 `320` 之间切换 `brgemm` kernel / `ldtilecfg`。
4. **Outlier 通道分离（Mixed-Precision Outlier Split）或离线 SmoothQuant / 块级旋转**
   - 每行仅将极少数（如 top 1–4 个）outlier 通道单独走 FP32/BF16 乘加，其余 `K - 4` 通道回归单次 per-row `brgemm`（额外 FLOPs < 1%），可同时拿回全部 Prefill 性能并维持低 KL；或在权重加载期做平滑缩放 / Hadamard 旋转压缩激活动态范围。
5. **正交的带宽与解包优化（整体对冲 Prefill 开销）**
   - **消除 MoE Stage 1→2 的 `ic1` BF16 往返**：在 `apply_moe_activation_tile` 中直接融合统计行级 min/max 或输出 `uint8`，省去一整遍 `[M * topk, N]` 的 BF16 写回、重读与二次舍入。
   - **Prefill 跨线程共享解包后的 INT8 `Btmp`**：`parallel_2d` 按 M 切分时，多线程共享同一 `(expert, nb)` 的解包缓冲，避免重复执行 `unpack_mxfp4_to_int8`。
   - **`group_shifts` 2-bit 紧凑打包**：4 组压 1 字节（相对当前 1 字节/组缩减 4×），进一步减少 Decode 权重访存带宽约 6.25%。

---

### 9. INT4 W4A8 调优（`c15647d58e` / `a072b78651`）

- **测试配置**：单 NUMA 节点 40 物理核独占（`taskset -c 40-79`，`OMP_NUM_THREADS=40`，`libiomp5 + libtcmalloc`，`TCMALLOC_RELEASE_RATE=0`），BF16 输入输出，对称 GPTQ INT4，同机背靠背三方对比 **`main`（`c03fd0a80e`）** vs **PR 原始（`ee23f68bbc`，本轮 INT4 调优前）** vs **本轮改动（`a072b78651`）**，报告 median latency (ms)。
- **正确性验证**：`test_gemm.py` & `test_moe.py`（`group_size ∈ {32, 64, 128}`，`OMP_NUM_THREADS=40 / 43`）全部通过（23 passed, 46 subtests passed），`rel_l2 < 0.01`（实测 `~0.001–0.002`），且 `M=1` vs `M=32/129` 严格 batch-invariant（`max_diff = 0.0`）。

#### Dense INT4 GEMM（`N=4096, K=4096`, BF16, symmetric）

| `group_size` | M | `main` (`c03fd0a80e`) | PR 原始 (`ee23f68bbc`) | **本轮改动 (`a072b78651`)** | **vs PR 原始** | **vs `main`** |
|---:|---:|---:|---:|---:|---:|---:|
| `32` | 1 | 0.046 | 0.044 | **0.045** | 0.98x | 1.02x |
| `32` | 4 | 0.068 | 0.068 | **0.062** | **1.10x** | **1.10x** |
| `32` | 8 | 0.207 | 0.184 | **0.074** | **2.49x** | **2.80x** |
| `32` | 16 | 0.217 | 0.200 | **0.091** | **2.20x** | **2.38x** |
| `32` | 32 | 0.314 | 0.249 | **0.143** | **1.74x** | **2.20x** |
| `32` | 128 | 1.151 | 0.563 | **0.343** | **1.64x** | **3.36x** |
| `32` | 512 | 4.624 | 2.260 | **0.843** | **2.68x** | **5.49x** |
| `32` | 1024 | 9.375 | 4.326 | **1.467** | **2.95x** | **6.39x** |
| `64` | 16 | 0.137 | 0.126 | **0.075** | **1.68x** | **1.83x** |
| `64` | 512 | 2.950 | 1.257 | **0.848** | **1.48x** | **3.48x** |
| `64` | 1024 | 5.034 | 2.395 | **1.485** | **1.61x** | **3.39x** |
| `128` | 16 | 0.116 | 0.103 | **0.078** | **1.32x** | **1.49x** |
| `128` | 512 | 2.011 | 1.397 | **0.846** | **1.65x** | **2.38x** |
| `128` | 1024 | 3.465 | 2.505 | **1.510** | **1.66x** | **2.29x** |

> Prefill 阶段 `gs=32 / 64 / 128` 延迟完全拉齐（`M=1024`: `1.467 / 1.485 / 1.510 ms`），彻底消除 `gs=32/64` 细粒度分组惩罚。

#### Dense INT4 GEMM（大权重 `N=12288, K=4096, group_size=32`, BF16, symmetric）

| M | `main` (`c03fd0a80e`) | PR 原始 (`ee23f68bbc`) | **本轮改动 (`a072b78651`)** | **vs PR 原始** | **vs `main`** |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.092 | 0.071 | **0.063** | **1.13x** | **1.46x** |
| 4 | 0.104 | 0.102 | **0.089** | **1.15x** | **1.17x** |
| 8 | 0.381 | 0.358 | **0.112** | **3.20x** | **3.40x** |
| 16 | 0.428 | 0.406 | **0.137** | **2.96x** | **3.12x** |
| 32 | 0.908 | 0.570 | **0.261** | **2.18x** | **3.48x** |
| 512 | 13.632 | 6.387 | **2.674** | **2.39x** | **5.10x** |

> 同机同配置下 `M >= 8` 延迟已全面追平并略快于 `MXFP4_W4A8_INT8`（`M=8/16/512`: `0.112 / 0.137 / 2.674 ms` vs MXFP4 `0.117 / 0.145 / 2.715 ms`）。

#### MoE INT4（`E=128, topk=8, K=2048, N=512`, BF16, symmetric）

| `group_size` | M | `main` (`c03fd0a80e`) | PR 原始 (`ee23f68bbc`) | **本轮改动 (`a072b78651`)** | **vs PR 原始** | **vs `main`** |
|---:|---:|---:|---:|---:|---:|---:|
| `32` | 1 | 0.125 | 0.106 | **0.106** | 1.00x | **1.18x** |
| `32` | 4 | 0.297 | 0.222 | **0.196** | **1.13x** | **1.52x** |
| `32` | 16 | 0.691 | 0.593 | **0.529** | **1.12x** | **1.31x** |
| `32` | 64 | 1.699 | 1.645 | **0.782** | **2.10x** | **2.17x** |
| `32` | 256 | 2.684 | 2.780 | **1.842** | **1.51x** | **1.46x** |
| `32` | 1024 | 10.094 | 7.811 | **4.020** | **1.94x** | **2.51x** |
| `64` | 64 | 1.078 | 1.000 | **0.774** | **1.29x** | **1.39x** |
| `64` | 1024 | 5.816 | 4.985 | **4.269** | **1.17x** | **1.36x** |
| `128` | 64 | 0.943 | 0.918 | **0.707** | **1.30x** | **1.33x** |
| `128` | 1024 | 5.776 | 5.884 | **4.321** | **1.36x** | **1.34x** |

---

### 10. 回归修复增量对比（`76115e58bc` vs `78d22bae44` vs `1096c568f2`）

- **测试工具与配置**：`sgl-cpu-tests/bench_moe_gemm`（40 物理核 `taskset -c 0-39`，`OMP_NUM_THREADS=40`，BF16，median ms），对比 `main` 基线（`76115e58bc`） vs 修复前 PR（`78d22bae44`） vs 修复后（`1096c568f2`）。

#### Qwen3.8 Dense INT4 GEMM（`int4_g128`, `bs = 3`）

| Shape (`M × N × K`) | Calls/step | `main` (`76115e58bc`) | 修复前 PR (`78d22bae44`) | 修复后 (`1096c568f2`) | 修复后 vs `main` |
|---|---:|---:|---:|---:|---:|
| `3 × 17408 × 5120` | 64 | 0.114 | 0.128 (0.89x) | **0.121** | 0.94x |
| `3 × 5120 × 8704` | 64 | 0.067 | 0.074 (0.90x) | **0.072** | 0.93x |
| `3 × 8192 × 5120` | 48 | 0.068 | 0.074 (0.92x) | **0.068** | **1.00x** |
| `3 × 5120 × 3072` | 64 | 0.039 | 0.041 (0.95x) | **0.033** | **1.16x** |
| `3 × 7168 × 5120` | 16 | 0.062 | 0.067 (0.93x) | **0.061** | **1.01x** |
| **加权 256 calls 合计** | **256** | **18.34 ms** | **20.18 ms (+10.0%)** | **18.70 ms (+2.0%)** | **0.98x** |

#### 全 Dtype GEMM `M = 256`（`parallel_2d` 解包复用修复，110 cases 总体 `1.34x`）

| Case | `main` (`76115e58bc`) | 修复前 PR (`78d22bae44`) | 修复后 (`1096c568f2`) | 修复后 vs `main` |
|---|---:|---:|---:|---:|
| `gpt-oss-20b fp8 256×2880×2880` | 0.505 | 0.595 (0.85x) | **0.382** | **1.32x** |
| `deepseek-v3-tp8 fp8 256×4096×7168` | 0.985 | 1.180 (0.84x) | **0.874** | **1.13x** |
| `qwen3.5-35b-a3b fp8 256×4096×2048` | 0.472 | 0.576 (0.82x) | **0.400** | **1.18x** |
| `deepseek-v3-tp8 mxfp4 256×4096×7168` | 0.968 | 0.988 (0.98x) | **0.743** | **1.30x** |
| `deepseek-v3-tp8 int4_g128 256×4096×7168` | 1.250 | 0.982 (1.27x) | **0.740** | **1.69x** |

- **大 Token MoE Prefill Workspace 验证**：`M = 14336, E = 128, topk = 8, N = 512, K = 2048`（~600 MB 临时缓冲）连续 4 次调用耗时 `55.18 -> 45.03 -> 45.03 -> 44.73 ms`，稳定命中 1 GB 常驻池；INT4 MoE 25 cases 相对修复前再提升 `1.03x`（`deepseek-v3 M=16` **+25%~29%**），奇数线程 `T=39` 与 `test_shared_experts.py` 均无退化。

## Reproduce BKM（跨机性能复测指南）

以下流程可用于在另一台 Xeon 机器（如 EMR / GNR / 7th Gen Xeon）上复现 `762bb429d5` vs `cef0ce299b`（或 `main` vs `cef0ce299b`）的正确性与性能数据；验证 `parallel_2d` 奇数线程调度时，建议额外将 `NTH` 设为奇数（如 `NTH=43` / `39`）重复运行正确性与 small-M Decode 测试。

### 1. 环境检查与绑核准备

1. **确认 CPU 拓扑与 L2 大小**：
   ```bash
   lscpu | grep -E "Model name|Socket|Core|Thread|NUMA|L1|L2|L3"
   lscpu -C
   numactl --hardware 2>/dev/null || true
   ```
   - 选定**同一 Socket / 同一 NUMA 节点**的连续物理核（避免跨 Socket/NUMA 与 SMT 超线程干扰）。例如 40 核机器绑定 `0-39` 或 `80-119`（配合 `numactl --cpunodebind=<node> --membind=<node>`）。
   - 确认 CPU 频率策略为 `performance`（`/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`）。
2. **确认运行库**：
   - 如目标机已安装 Intel OpenMP（`libiomp5.so`）与 `libjemalloc.so`，在两轮 A/B 测试中保持相同的 `LD_PRELOAD` 与 `KMP_AFFINITY=granularity=fine,compact,1,0`；若使用 PyTorch 自带 `libgomp`，固定设置 `OMP_PROC_BIND=close OMP_PLACES=cores`。
   - **A/B 对比时务必固定**：同一批物理核、同一 NUMA 节点、同一线程数、同一运行库与编译器选项。

### 2. 编译 CPU Extension（`common_ops`）

```bash
export REPO_DIR=/path/to/sglang
export BUILD_DIR=/tmp/build-sgl-cpu
export PYTHON_BIN=/path/to/venv/bin/python

cmake -S "$REPO_DIR/python/sglang/kernels/aot/csrc/cpu" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PYTHON_BIN"
ninja -C "$BUILD_DIR" -j "$(nproc)"
```

> 切换 commit 做 A/B 对比（如 `git checkout 762bb429d5` vs `git checkout aed22d3223`）后只需重新执行 `ninja -C "$BUILD_DIR" -j "$(nproc)"` 增量编译。

### 3. 正确性校验（必跑）

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  PYTHONPATH="$REPO_DIR/python:$REPO_DIR/python/sglang/kernels/aot/python:$BUILD_DIR" \
  "$PYTHON_BIN" -m pytest -q \
    "$REPO_DIR/test/registered/cpu/test_moe.py" \
    "$REPO_DIR/test/registered/cpu/test_gemm.py"
```

### 4. 一键性能复测脚本（FP8 / MXFP4 GEMM & MoE）

```bash
# 按目标机 NUMA 物理核修改 NTH 与 CORES（若可用 numactl，在 taskset 前加 numactl --membind=<node>）
export NTH=40
export CORES=0-39

OMP_NUM_THREADS=$NTH MKL_NUM_THREADS=$NTH \
OMP_PROC_BIND=close OMP_PLACES=cores \
taskset -c $CORES \
  env PYTHONPATH="$REPO_DIR/python:$REPO_DIR/python/sglang/kernels/aot/python:$BUILD_DIR" \
  "$PYTHON_BIN" - <<'EOF'
import math, time, statistics, torch, common_ops
from sglang.srt.layers.amx_utils import CPUQuantMethod

torch.set_num_threads(int(torch.get_num_threads()))
torch.set_num_interop_threads(1)
ops = torch.ops.sgl_kernel

def bench(fn, warmup=4, iters=11):
    with torch.inference_mode():
        for _ in range(warmup):
            out = fn()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn()
            ts.append((time.perf_counter() - t0) * 1e3)
    return out, statistics.median(ts), min(ts), max(ts)

print(f"Threads={torch.get_num_threads()} | PyTorch={torch.__version__}")
print(f"{'Case':<38s} | {'med (ms)':>9s} | {'min-max (ms)':>15s}")
print("-" * 70)

# 1) FP8 Block GEMM
for M, N, K in [
    (1, 4096, 2048), (16, 4096, 2048), (256, 4096, 1024),
    (4096, 4096, 512), (4096, 4096, 1024), (4096, 4096, 2048),
    (4096, 4096, 2880), (4096, 4096, 4096),
]:
    torch.manual_seed(42)
    a = torch.randn(M, K, dtype=torch.bfloat16) * 0.1
    w = torch.randn(N, K).clamp(-4, 4).to(torch.float8_e4m3fn)
    wp = ops.convert_weight_packed(w)
    s = torch.rand(math.ceil(N / 128), math.ceil(K / 128), dtype=torch.float32) * 0.01
    _, med, lo, hi = bench(
        lambda: ops.fp8_scaled_mm_cpu(a, wp, s, [128, 128], None, torch.bfloat16, True),
        warmup=4, iters=9 if M >= 1024 else 21,
    )
    print(f"{f'fp8_gemm {M}x{N}x{K}':<38s} | {med:9.3f} | {lo:6.3f}-{hi:6.3f}")

# 2) MXFP4 W4A16 & W4A8_INT8 GEMM
for M, N, K in [
    (1, 4096, 2048), (16, 4096, 2048), (256, 4096, 2048),
    (4096, 4096, 1024), (4096, 4096, 2048), (4096, 5760, 2880), (4096, 4096, 4096),
]:
    torch.manual_seed(42)
    a = torch.randn(M, K, dtype=torch.bfloat16) * 0.1
    w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
    s = torch.randint(120, 130, (N, K // 32), dtype=torch.uint8)
    iters = 9 if M >= 1024 else 21
    wp16, sp16, _ = ops.convert_mxfp4_weight_packed(w, s, int(CPUQuantMethod.MXFP4_W4A16))
    _, med, lo, hi = bench(lambda: ops.mxfp4_scaled_mm_cpu(a, wp16, sp16, None, True), warmup=4, iters=iters)
    print(f"{f'fp4_w4a16_gemm {M}x{N}x{K}':<38s} | {med:9.3f} | {lo:6.3f}-{hi:6.3f}")
    wp8, sp8, sh8 = ops.convert_mxfp4_weight_packed(w, s, int(CPUQuantMethod.MXFP4_W4A8_INT8))
    _, med, lo, hi = bench(lambda: ops.mxfp4_w4a8_scaled_mm_cpu(a, wp8, sp8, sh8, None), warmup=4, iters=iters)
    print(f"{f'fp4_w4a8_gemm {M}x{N}x{K}':<38s} | {med:9.3f} | {lo:6.3f}-{hi:6.3f}")

# 3) MoE: Qwen3.5-35B-A3B / GLM-5.3-Flash / gpt-oss-20b
for name, M, E, topk, K, N in [
    ("qwen35_M1",     1, 256, 8, 2048,  512),
    ("qwen35_M16",   16, 256, 8, 2048,  512),
    ("qwen35_M1024",1024,256, 8, 2048,  512),
    ("qwen35_M4096",4096,256, 8, 2048,  512),
    ("glm53_M16",    16, 128, 8, 4096, 1024),
    ("glm53_M1024", 1024,128, 8, 4096, 1024),
    ("glm53_M4096", 4096,128, 8, 4096, 1024),
    ("gptoss_M1",     1,  32, 4, 2880, 2880),
    ("gptoss_M16",   16,  32, 4, 2880, 2880),
    ("gptoss_M1024",1024, 32, 4, 2880, 2880),
    ("gptoss_M4096",4096, 32, 4, 2880, 2880),
]:
    torch.manual_seed(42)
    a = torch.randn(M, K, dtype=torch.bfloat16) * 0.1
    tw, tid = torch.topk(torch.softmax(torch.randn(M, E), dim=-1), topk)
    tid = tid.to(torch.int32)
    iters = 5 if M >= 4096 else (9 if M >= 1024 else 25)

    w1 = torch.randn(E, 2 * N, K).clamp(-4, 4).to(torch.float8_e4m3fn)
    w2 = torch.randn(E, K, N).clamp(-4, 4).to(torch.float8_e4m3fn)
    w1p, w2p = ops.convert_weight_packed(w1), ops.convert_weight_packed(w2)
    w1s = torch.rand(E, math.ceil(2 * N / 128), math.ceil(K / 128), dtype=torch.float32) * 0.01
    w2s = torch.rand(E, math.ceil(K / 128), math.ceil(N / 128), dtype=torch.float32) * 0.01
    _, med, lo, hi = bench(lambda: ops.fused_experts_cpu(
        a, w1p, w2p, tw, tid, False, int(CPUQuantMethod.FP8_W8A16),
        w1s, w2s, None, None, [128, 128], None, None, None, None, True, None
    ), warmup=3, iters=iters)
    print(f"{f'fp8_moe {name}':<38s} | {med:9.3f} | {lo:6.3f}-{hi:6.3f}")

    w1_4 = torch.randint(0, 256, (E, 2 * N, K // 2), dtype=torch.uint8)
    w2_4 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8)
    s1_4 = torch.randint(120, 130, (E, 2 * N, K // 32), dtype=torch.uint8)
    s2_4 = torch.randint(120, 130, (E, K, N // 32), dtype=torch.uint8)
    for qname, qm in [("fp4_w4a16", CPUQuantMethod.MXFP4_W4A16), ("fp4_w4a8", CPUQuantMethod.MXFP4_W4A8_INT8)]:
        w1p4, w1s4, w1sh4 = ops.convert_mxfp4_weight_packed(w1_4, s1_4, int(qm))
        w2p4, w2s4, w2sh4 = ops.convert_mxfp4_weight_packed(w2_4, s2_4, int(qm))
        _, med, lo, hi = bench(lambda: ops.fused_experts_cpu(
            a, w1p4, w2p4, tw, tid, False, int(qm),
            w1s4, w2s4, w1sh4, w2sh4, [32], None, None, None, None, True, None
        ), warmup=3, iters=iters)
        print(f"{f'{qname}_moe {name}':<38s} | {med:9.3f} | {lo:6.3f}-{hi:6.3f}")
EOF
```

### 5. 跨机复测核对项

- **单核 L2 容量差异**：`get_cache_blocks` 默认按每核 `2 MiB L2 × 50% = 1 MiB` 计算（适配 SPR / EMR / GNR / 7th Gen Xeon 2 MiB/核私有或有效 L2）。若目标机为其他每核 L2 容量，请先核对 `lscpu -C` 的每核有效 L2。
- **避免虚假抖动**：关注 `min-max` 区间；若某条 case 波动超过 5%，提高 `warmup` / `iters` 并检查是否有后台进程或睿频降频。
- **对比 `762bb429d5` vs `aed22d3223`**：预期中小 `K` FP8/MXFP4 GEMM 提速 **1.15x–1.80x**，Qwen3.5 / GLM-5.3 Prefill MoE 提速 **1.20x–1.28x**，Decode 小 M 与大 `K`（`K >= 2880`）持平或略优，无回归。

## Key Takeaways（核心结论）

- **Decode 小 M（`M <= 64`）**：`Workspace` 复用彻底消除了 40 核下超过 32 MB 的高频 `mmap`/`munmap` 与缺页开销，各量化 MoE 与 GEMM 算子普遍提速 **1.5x–3.5x**（如 INT4 MoE `M=1` **3.50x**、FP8 MoE `M=1` **2.51x**、MXFP4 W4A16 MoE `M=1` **2.32x**、INT4 GEMM `M=64` **3.14x**）。
- **Prefill 大 M（`M >= 256`）**：Stage-1 激活融合、移除 `ic0`、`C_tmp` 栈上化与 INT4 `kci` 循环合并带来稳定带宽与算子收益，W4A16 / FP8 / INT4 / INT8 / BF16 MoE 均获得 **1.09x–1.20x** 加速。
- **L2 B-Cache Block Budget 调优**：将 `MAX_CACHE_BLOCK_SIZE` 放宽至 `32`（配合 FP8/W4A16 偶数对齐、按实际 `get_cache_blocks` 分配 `B_tmp`、`MXFP4_W4A8` 统一走 `loop_2d<int8_t>`），在不增加每线程 L2/Workspace 占用上限的前提下，使中小 `K` FP8/MXFP4 GEMM 进一步提速 **1.12x–1.79x**，主流 MoE（Qwen3.5 / GLM-5.3）Prefill 进一步提速 **1.20x–1.28x**。
- **MXFP4 `W4A8_INT8` 快路径与精度权衡**：结合 AMX-INT8 算力优势与上述公共优化，采用 `K_BLOCK = 512` 分组非对称 `uint8` 激活量化后，在 `openai/gpt-oss-20b` 上将 `test_swa_radix_cache_kl.py` 的 `prefill_cache_hit` KL 从 `0.02189`（FAIL）降至 **`0.01391`**（对齐 `W4A16` 的 `0.01283`）；40 核下 Decode 保持 **2.18x–3.22x** 加速，Prefill 因 `KB` 次 `brgemm` 调用相对 per-row 有 `+13%–36%` 折损，但仍快于 `W4A16` **1.17x–1.39x**，后续可通过 Stage 2 单侧分块、自定义 AMX 微内核或 outlier 分离拿回这部分 Prefill 性能。
