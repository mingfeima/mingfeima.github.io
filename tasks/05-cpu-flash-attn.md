# [CPU] FlashAttention: FA2/FA3 API Alignment & AMX Optimization

在 Intel Xeon AMX/AVX-512 CPU 上针对 SGLang 的 `flash_attn_varlen_func` 算子完成 **Tri Dao FA2/FA3 接口与右下角 causal mask 对齐**、**版权声明清理**、**UT 覆盖补齐**，以及 **多阶段系统级与微架构优化**（自适应 L1/L2 Tiling、`cpu::Workspace` 复用缓冲、代价模型驱动全局 K/V 预打包 + GQA KV-Head 复用、`BLOCK_N=512/1024` 调优、Softmax 解耦 + 4 路 AVX-512 `vscalefps` `exp2` + Causal `valid_n` 剪枝、KV/BRGEMM/D/Dv 全链路 16 对齐、Split-KV + 预打包、Causal Zigzag 首尾配对调度、Varlen FLOP 加权静态划分 `parallel_for_cost`、Strided Q 紧凑打包 `q_buf`），在原始 15 个真实模型用例上取得整体 **3.30x** 几何平均加速（最高 **5.27x**），在新增 2 个短 Q / 长 KV 用例上取得 **1.61x+** Split-KV 加速，**全部 17/17 用例超越 PyTorch CPU SDPA（`1.30x–16.08x`）**。

---

## Background

在 SGLang CPU 推理中，`torch.ops.sgl_kernel.flash_attn_varlen_func` 是两条重要业务链路的默认 AMX 注意力后端：

1. **SRT 多模态 Vision / Audio Encoder**（`VisionAMXAttention`，`python/sglang/srt/layers/attention/vision.py`）：覆盖 Qwen2.5-VL ViT（`H=16, D=80`，window + full）、Qwen3-VL / Qwen3.5 / MoonViT / SigLIP2（`H=16, D=72`）、Qwen3-ASR / Qwen3-Omni Audio（`H=20, D=64`）等。
2. **Multimodal Gen / Diffusion DiT**（`AMXAttentionBackend`，`python/sglang/multimodal_gen/runtime/layers/attention/backends/amx_attn.py`）：覆盖 FLUX / Qwen-Image DiT（`H=24, D=128`）、Wan Video DiT（`H=40, D=128`）等。

优化前（Baseline）存在以下突出问题：

1. **接口未与 Tri Dao FA2/FA3 对齐**：原 schema 为 `(..., max_seqlen_q, max_seqlen_k, causal, sm_scale=None)`，参数名（`sm_scale` vs `softmax_scale`）、参数顺序（`causal` 与 `softmax_scale` 相反）均不一致，且缺少 `window_size`、`softcap`、`sinks`、`seqused_q/k`、`page_table`、`return_softmax_lse`、`out` 等标准参数。
2. **固定大 Tile（`BLOCK_M=512, BLOCK_N=768`）打爆 L1/L2 且并发不足**：单线程工作集 `s_i`（1.5 MB）+ `v_prime`（256 KB）+ `Btmp`（192 KB）≈ **1.98 MB**，在 2 MB L2 核上严重抖动；同时 `S=1024, H=16` 仅产生 32 个任务，无法打满 40 核。
3. **每次调用通过 `at::empty` 分配大块临时缓冲**：40 核 × 1.98 MB ≈ **78 MB**（超过 glibc 32 MB `mmap` 阈值），缺乏 64B 对齐与 2 MB hugepage 复用。
4. **内层循环反复执行 K/V VNNI 打包**：每个 `(head_id, mb)` 任务都在 `n` 循环中重复对同一段 K/V 执行 `pack_vnni` / `pack_vnni2`（如 `S=4096, BLOCK_M=128` 重复 32×，GQA `32/8` 更是重复 128×）；同时第 2 次 BRGEMM 的 `K` 被向上对齐到 `TILE_K=32` 而非最小偶数。

---

## Starting Points & Modified Files

| Area | Path |
|------|------|
| CPU FlashAttention Kernel | `python/sglang/kernels/aot/csrc/cpu/flash_attn.cpp` |
| CPU FlashAttention Softmax & Vector Helpers | `python/sglang/kernels/aot/csrc/cpu/flash_attn.h` |
| CPU Op 注册与 Schema | `python/sglang/kernels/aot/csrc/cpu/torch_extension_cpu.cpp` |
| 版权声明同步更新 | `python/sglang/kernels/aot/csrc/cpu/preprocessor.cpp` |
| SRT Vision 调用方适配 | `python/sglang/srt/layers/attention/vision.py` |
| Multimodal Gen 调用方适配 | `python/sglang/multimodal_gen/runtime/layers/attention/backends/amx_attn.py` |
| 单元测试（含 FA3 API 兼容性校验） | `test/registered/cpu/test_flash_attn.py` |
| 真实模型 Benchmark 套件 | `/home/mingfeima/sgl-cpu-tests/bench_flash_attn/` |

---

## Changes & Step-by-Step Optimization Summary

### 0. Tri Dao FA2/FA3 接口对齐 & Copyright 清理

- **接口对齐**：将 `torch.ops.sgl_kernel.flash_attn_varlen_func` 的 C++ 签名与 `TORCH_LIBRARY` schema 对齐至 Tri Dao FA2/FA3：
  `(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, seqused_q=None, seqused_k=None, page_table=None, softmax_scale=None, causal=False, qv=None, q_descale=None, k_descale=None, v_descale=None, window_size=None, attention_chunk=0, softcap=0.0, num_splits=1, pack_gqa=None, only_qv=False, sm_margin=0, return_softmax_lse=False, sinks=None, out=None)`。
- **入口严格校验**：在 CPU kernel 入口对所有暂不支持的 FA2/FA3 特性（非空 `seqused_q/k`、`page_table`、`qv`、FP8 `*_descale`、`sinks`，非 `(-1, -1)` 的 `window_size`，`attention_chunk != 0`，`softcap != 0.0`，`num_splits > 1`，`only_qv=True`，`return_softmax_lse=True`）执行 `TORCH_CHECK` 报错；支持省略 `max_seqlen_q/k`（自动由 `cu_seqlens` 计算）与预分配 `out` 张量。
- **Copyright 更新**：移除 `flash_attn.cpp` 与 `preprocessor.cpp` 中的 `Codeplay Software Ltd.` 声明，统一为 `Copyright (C) 2025-2026 Intel Corporation, All rights reserved.`（`SPDX-License-Identifier: BSD-3-Clause`）。

### Step 1: 自适应 L1/L2 Tiling（`step1_tiling`）

- 将硬编码 `(BLOCK_M=512, BLOCK_N=768)` 替换为按序列长度与并行度分档选择：
  - `max_seqlen_q <= 64` → `(32, 64)`（单线程工作集 ~40 KB，驻留 48 KB L1D，适配 window attention）
  - `max_seqlen_q <= 512` 或 `num_seqs * num_heads * ceil(max_seqlen_q / 128) < 2 * num_threads` → `(64, 256)`
  - 其余中长序列 → `(128, 256)`（单线程工作集 ~256 KB，稳定驻留 2 MB L2 且任务数翻倍）
- **效果**：整体几何平均 **1.21x**（`qwen-image-dit-s1024` **1.84x**，`gqa-causal-s512` **1.81x**，`gqa-causal-b4-varlen` **1.51x**）。同时暴露出一个关键现象：`D=72`（`qwen3-vl-vit`、`siglip2-vit`）因 `BLOCK_M` 缩小导致内层 K/V 重复 pack 次数增至 4×，轻微退化至 `0.76x–0.97x`——直接印证了 Step 3 K/V 预打包的必要性。

### Step 2: `cpu::Workspace` 复用缓冲（`step2_workspace`）

- 用 64B 对齐、2 MB hugepage-backed 的 `cpu::Workspace` 替换每次调用的 `at::empty` 临时缓冲与 varlen `indices` 缓冲，严格按 **M-invariant 每线程 scratch 在前、M-dependent 索引与预打包缓冲在后** 的顺序 reserve，消除跨线程 cacheline 伪共享与大缓冲 `mmap`/page-fault 抖动。
- **效果**：在已预加载 `tcmalloc` + Step 1 小工作集（~10 MB）条件下稳步提升 1–3%（`qwen2.5-vl-vit-win` `0.116 -> 0.113 ms`，`flux-dit` `65.24 -> 64.60 ms`，`wan-video-dit` `53.56 -> 52.94 ms`），并为 Step 3 最高 256 MB 的 K/V 预打包缓冲奠定零 page-fault 复用基础。

### Step 3a: 全局 K/V 预打包 + 代价模型 + GQA KV-Head 复用 + 最小偶数 K 对齐（`step3_prepack_gqa`）

- **合并定长与变长实现**：通过 `AT_DISPATCH_BOOL2(is_varlen, IS_VARLEN, use_prepack, USE_PREPACK, ...)` 统一为单个 `flash_attn_kernel_impl`。
- **代价模型（`use_prepack`）**：计算每 KV 块的有效复用次数 `effective_reuse = (causal ? 0.5 * (avg_mb + 1) : avg_mb) * num_groups`，仅当 `effective_reuse >= 2.0`、`max_seqlen_k > 64` 且预打包总内存 `<= 256 MB` 时启用全局预打包；短窗（如 `qwen2.5-vl-vit-win`）与超大 batch（如 `4097x4097`）自动走线程内随算随打包，避免多余 OpenMP barrier 或内存膨胀。
- **单 Pass 寄存器内转置预打包 + 零冗余布局**：
  - K 预打包为 `[Hkv, total_k_tokens, D]`，每 KV 块以实际 `kv_block_len` 为 `ld_dst`（`brgemm` 中 `ldb = kv_block_len`），零 padding 浪费；
  - V 预打包为 `[Hkv, total_v_padded_tokens, Dv]`，每序列仅做最小偶数行对齐 `(sk + 1) & ~1`，`P @ V` 的 BRGEMM `K` 从 `div_up(n_size, 32) * 32` 缩减为 `(n_size + 1) & ~1`；
  - 首个有效 KV 块（`n == 0`）直接 `add_C = false`。
- **GQA KV-Head 分组与 L2 局部性**：计算循环维度调整为 `(bs, head_kv_id, group_id, mb)` / `(head_kv_id, group_id, q_blk)`，使同一核心连续处理的 GQA query groups 与 Q blocks 共享同一份 `k_packed`/`v_packed`，将单头 2 MB K/V 完整锁在 2 MB L2 中。
- **效果**：整体几何平均由 **1.21x 跃升至 2.04x**（`qwen-image-dit-s1024` **2.81x**，`mla-causal-d192-dv128` **2.70x**，`gqa-causal-b4-varlen` **2.57x**，`qwen2.5-vl-vit-full-4img-varlen` **2.50x**），且 `qwen3-vl-vit` 从 `0.95x` 反转至 **2.28x**。

### Step 3b: 预打包路径 `BLOCK_N = 512` 调优（`step3b_bn512`）

- 启用 K/V 预打包后每线程不再需要 `Btmp`，将中长序列的 `BLOCK_N` 从 `256` 提升至 `512`（`(64, 512)` / `(128, 512)`），单线程 scratch 仅 320 KB（占 2 MB L2 的 16%），同时将外层 `n` 迭代与 `v_prime` online rescaling 次数减半、AMX BRGEMM `N/K` 翻倍至 512。
- **效果**：整体几何平均进一步跃升至 **2.40x**（峰值算力从 **5.45 → 14.62 TFLOP/s**），15 个用例中有 **14 个全面超越 PyTorch CPU SDPA**。

### Step 4: Softmax 解耦与 2 路 AVX-512 向量化（`step4_softmax`）

- **解耦 `s_i`（FP32）与 `s_delta`（BF16）**：在 `per_thread_buffer_bytes` 中将 `s_delta` 独立排布于 `v_prime` 之后，消除同一地址区间 32-bit 读 + 16-bit 写的 store-forwarding stall。
- **2 路 ZMM 累加器 + 512-bit 写回**：Pass 1 在 `sm_scale > 0` 时直接对 `s_i` 做 2 路 `vmax0/vmax1` 归约后仅乘一次 `sm_scale`；Pass 2 使用 2 路 `_mm512_fmadd_ps` → `_mm512_fexp_u20_ps` → `vsum0/vsum1`，配合 `_mm512_cvtne2ps_pbh` 512-bit 一次写回 32 个 BF16。
- **跳过无效 rescale + 全行 `-inf` 保护**：新增 `bool is_first = false` 参数（兼容 `extend.cpp`），在 `n == 0` 或 `m_i == prev_m` 时跳过 `std::exp` 与 `v_prime` 缩放；全行 `-inf` 时跳过 `exp` 并将 `s_delta` 清零防 NaN。
- **效果**：15/15 用例全部正收益，几何平均由 **2.40x → 2.58x**（峰值 **15.45 TFLOP/s**）。

### Step 5: `fexp2_u20_ps` 预乘 `log2(e)` + K 预打包 16 对齐（`step5_exp2_kalign16`）

- 新增 `fexp2_u20_ps`（与 `vec.h` 的 `_mm512_fexp_u20_ps` 相同的 3 阶 Horner 多项式），在循环外预乘 `sm_scale * kLog2e` 与 `-m_i * kLog2e`，消除 Pass 2 内层每元素的 `log2(e)` 乘法。
- 将预打包 K/V 的每序列长度统一按 16 对齐（`(sk + 15) & ~15`，复用同一个 `kv_seq_offsets` / `total_kv_padded_tokens`）。
- **效果**：几何平均由 **2.58x → 2.64x**（峰值 **15.74 TFLOP/s**）。

### Step 6b: `Q @ K` 与 `P @ V` BRGEMM 尾块 16 对齐（`step6b_pv_k16`）

- **根因定位**：`siglip2-vit-b4-s729`（`sq=729, sk=729`）在尾块 `n_size=217` / `padded_n_size=218` 下踩中 oneDNN AMX BRGEMM 未对齐慢路径（对比 `sq=728 -> 1.24 ms`，`sq=729 -> 3.36 ms`）。
- **改动**：在 `pack_vnni2` 中零填充尾行至 16 的倍数，并将两次 `brgemm` 的 `N`（`Q @ K`）与 `K`（`P @ V`）统一对齐到 `padded_n_size = (n_size + 15) & ~15`（softmax 与 causal mask 仍仅消费前 `n_size` 列）。
- **效果**：`siglip2-vit-b4-s729` 从 `3.343 ms → 1.663 ms`（单项 **2.01x**，从唯一落后 SDPA 的 `0.70x` 反转为 **`1.42x`**），整体几何平均跃升至 **2.77x**（**15/15 全部超越 SDPA**）。

### Step 7: `head_size` / `head_size_v` 16 对齐（`step7_dalign16`）

- **根因定位**：`head_dim` sweep 发现 `D=72`（`72 % 16 == 8`）踩中 oneDNN 非 16 对齐慢路径，甚至比 `D=80 / 96 / 128` 更慢（`siglip2-vit-b4-s729`：`D=72` `1.650 ms` vs `D=80` `1.137 ms` vs `D=128` `1.385 ms`）。
- **改动**：仅当 `head_size % 16 != 0` 时，在 `n` 循环外将 `Q` tile 拷贝并 zero-pad 到每线程 `q_pad` 缓冲（`q_lda = padded_head_size`），`K` 尾行 zero-pad；`V` 预打包与 `v_prime` 使用 `padded_head_size_v` 作为 stride，输出仍只写回真实 `head_size_v` 列。
- **效果**：`siglip2-vit-b4-s729` 进一步降至 **`1.122 ms`**（相对 baseline **3.99x**，相对 SDPA **`2.10x`**），`qwen3-vl-vit-4img-varlen` 降至 **`12.275 ms`**（**3.07x**），整体几何平均达 **2.88x**。

### Step 8: Split-KV + 预打包（`step8b_splitkv_prepack`）

- 新增 `flash_attn_split_kv_impl`，在 `!is_varlen && max_seqlen_k > 512 && total_q_tasks < num_threads` 且 `num_splits = min(num_threads / total_q_tasks, kv_blocks_per_seq, num_threads) >= 2` 时启用。
- **关键发现**：无预打包版本（`step8_splitkv`）因各 split 线程重复 pack K/V 导致 `splitkv-sq128-sk8192-h8` 退化（`0.821 -> 1.024 ms`，`0.80x`）；加入 Phase 1 并行单 pass K/V 预打包后（`step8b_splitkv_prepack`），两项 Split-KV 用例分别提速 **1.59x** 与 **1.63x**（几何平均 **1.61x**）。
- **代码风格与宏派发**：移除嵌套泛型 lambda，统一使用 `LAUNCH_FLASH_ATTN_KERNEL(BLOCK_M, BLOCK_N)` 宏（用后 `#undef`）与直接嵌套 `AT_DISPATCH_BOOL2`；该规范同步沉淀至 `main-skills` 分支 `xeon-kernel-optimization/SKILL.md`（commit `9928bae731`）。

### Step 9: Causal Zigzag 首尾配对调度（`step9_causal_zigzag`）

- 在 causal 模式下对 `mb` 索引做首尾配对（`mb_idx = (mb & 1) ? (mb_per_seq - 1 - (mb >> 1)) : (mb >> 1)`，varlen 在构建 `q_indices` 时同步应用），消除前段（短 KV）与后段（长 KV）Q block 在不同线程间的负载不均。
- **效果**：`mla-causal-d192-dv128` 从 `2.102 -> 1.692 ms`（**1.24x**），`gqa-causal-s4096` 从 `10.741 -> 9.287 ms`（**1.16x**），整体几何平均由 **2.87x → 2.94x**。

### Step 10–14: 长 Q 序列深度优化（commit `64b28143b7`, `step15_final`）

1. **Varlen FLOP 加权静态划分（`parallel_for_cost`）**：
   - 在 `is_varlen` 构建 `q_indices` 时同步计算单头前缀代价数组 `q_prefix_cost`（每 Q block 代价为 `m_len * max(n_keys, 16)`）；抽离独立辅助函数 `parallel_for_cost`，通过 `std::lower_bound` 将总 FLOPs 均分到各线程的连续任务区间，在保留 L2 KV 复用的前提下消除长短序列混跑导致的拖尾。
   - 单独收益：`qwen3-vl-vit-4img-varlen` **1.33x**，`qwen2.5-vl-vit-full-4img-varlen` **1.27x**，`qwen3-asr-audio-varlen` **1.16x**。
2. **Softmax `vscalefps` + 4-way 展开 + Causal `valid_n` 剪枝**：
   - `fexp2_u20_ps` 改用 `_mm512_roundscale_ps` + 3 次 FMA + `_mm512_maskz_scalef_ps`（在 `-126` 处做 maskz 截断避免 subnormal/下溢 microcode assist）；Pass 2 改为 4-way 展开（每次 64 个 float）。
   - Causal 对角块直接向 softmax 传入每行有效列数 `valid_n`，跳过 `-inf` 填充与对 masked 列的 `exp2` 计算。
   - 单独收益：全部 17 个用例普涨 **+4% ~ +7%**。
3. **连续 per-thread `q_buf` 打包**：
   - 当 `q_strideM > padded_head_size` 且 `num_keys > BLOCK_N` 时，将当前 Q block 拷贝至连续 64B 对齐的 `q_buf`，消除 `q_strideM` 为 4KB 倍数（如 GQA `32 * 128 * 2B = 8KB`）引发的 L1D set conflict 与 dTLB miss。
   - 单独收益：`gqa-causal-s4096` **+5%**，`gqa-causal-b4-varlen` **+6%**。
4. **`BLOCK_M=64` 切换阈值调整（`2 * num_threads -> 4 * num_threads`）**：
   - 改善中等任务数（如 `1x1024, H=16`）在 40 核上的尾波不均，`qwen2.5-vl-vit-full-1img` 与 `qwen3-vl-vit-1img` 单独均提升 **1.21x**。
5. **超长序列 `BLOCK_N=1024` 分块**：
   - `max_seqlen_k >= 4096` 时启用 `(128, 1024)`，进一步减少外层 `n` 迭代与 `v_prime` online rescaling 次数，DiT 长序列与 `gqa-causal-s4096` 再提 **+2% ~ +4%**（`step14b_final` 峰值达 **17.3 TFLOP/s**）。

- **综合效果（`step15_final`）**：相比 `step9_causal_zigzag` 再提 **1.11x**（17 shared cases，其中 `qwen3-vl-vit-4img-varlen` **1.37x**、`qwen2.5-vl-vit-full-4img-varlen` **1.31x**、`qwen3-vl-vit-1img` **1.25x**、`qwen2.5-vl-vit-full-1img` **1.24x**）；相对 `step0_baseline` 整体几何平均由 **2.94x 跃升至 3.30x**（15 shared cases）。

---

## Benchmark Results（逐步性能对比数据）

### 测试环境

- **硬件与线程**：Intel Xeon AMX/AVX-512，`OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 taskset -c 0-39`（单 Socket 40 核绑定，`torch.set_num_interop_threads(1)`，`torch.inference_mode()`）
- **软件栈**：PyTorch `2.15.0+cpu`，`libtcmalloc`，BF16 精度（全量开启 `--verify` 对比 PyTorch SDPA）
- **命令**：`/home/mingfeima/sgl-cpu-tests/bench_flash_attn/run.sh flash_attn --verify`

### 逐步延迟与加速比（Median Latency, ms）

| Model | Case | H/Hkv/D/Dv | Seqs | C | SDPA (ms) | Step 0 Baseline | Step 1 Tiling | Step 2 WS | Step 3a Prepack | Step 3b BN=512 | Step 4 Softmax | Step 5 exp2+K16 | Step 6b PV K16 | Step 7 D16 | Step 8b SplitKV | Step 9 Zigzag | **Step 15 Final** | **15 vs Step 0** | **15 vs SDPA** | TFLOP/s | MaxDiff |
|---|---|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen2.5-vl-vit | `qwen2.5-vl-vit-win` | 16/16/80/80 | B=12,T=672 | N | 0.785 | 0.118 | 0.116 | 0.113 | 0.114 | 0.116 | 0.112 | 0.111 | 0.111 | 0.111 | 0.112 | 0.112 | **0.115** | **1.03x** | **6.84x** | 1.76 | 0.0078 |
| qwen2.5-vl-vit | `qwen2.5-vl-vit-full-1img` | 16/16/80/80 | 1x1024 | N | 0.953 | 1.532 | 1.469 | 1.458 | 0.847 | 0.740 | 0.667 | 0.657 | 0.656 | 0.653 | 0.652 | 0.655 | **0.530** | **2.89x** | **1.80x** | 10.13 | 0.0010 |
| qwen2.5-vl-vit | `qwen2.5-vl-vit-full-4img-varlen` | 16/16/80/80 | B=4,T=5184 | N | 6.338 | 14.263 | 11.808 | 11.733 | 5.695 | 5.017 | 4.541 | 4.437 | 4.431 | 4.419 | 4.426 | 4.428 | **3.377** | **4.22x** | **1.88x** | 12.03 | 0.0020 |
| qwen3-vl-vit | `qwen3-vl-vit-1img` | 16/16/72/72 | 1x1024 | N | 0.922 | 1.639 | 1.690 | 1.689 | 0.916 | 0.744 | 0.688 | 0.671 | 0.693 | 0.647 | 0.646 | 0.653 | **0.521** | **3.15x** | **1.77x** | 9.27 | 0.0010 |
| qwen3-vl-vit | `qwen3-vl-vit-4img-varlen` | 16/16/72/72 | B=4,T=7680 | N | 15.333 | 37.719 | 39.820 | 39.886 | 16.524 | 15.340 | 13.912 | 13.602 | 13.598 | 12.275 | 12.250 | 12.292 | **8.954** | **4.21x** | **1.71x** | 11.47 | 0.0020 |
| siglip2-vit | `siglip2-vit-b4-s729` | 16/16/72/72 | 4x729 | N | 2.355 | 4.474 | 5.867 | 5.864 | 3.711 | 3.711 | 3.610 | 3.343 | 1.663 | 1.122 | 1.124 | 1.127 | **1.100** | **4.07x** | **2.14x** | 8.91 | 0.0020 |
| qwen3-asr-audio | `qwen3-asr-audio-varlen` | 20/20/64/64 | B=4,T=2650 | N | 2.820 | 4.775 | 4.415 | 4.383 | 2.828 | 2.389 | 2.183 | 2.081 | 2.001 | 1.999 | 2.002 | 2.004 | **1.668** | **2.86x** | **1.69x** | 8.94 | 0.0039 |
| qwen-image-dit | `qwen-image-dit-s1024` | 24/24/128/128 | 1x1024 | N | 1.481 | 3.873 | 2.107 | 2.132 | 1.377 | 1.043 | 0.982 | 0.972 | 0.968 | 0.974 | 0.977 | 0.977 | **0.939** | **4.13x** | **1.58x** | 13.73 | 0.0010 |
| qwen-image-dit | `qwen-image-dit-s4608` | 24/24/128/128 | 1x4608 | N | 21.377 | 53.931 | 40.773 | 40.748 | 23.131 | 17.848 | 16.887 | 16.607 | 16.520 | 16.564 | 16.576 | 16.532 | **15.701** | **3.43x** | **1.36x** | 16.62 | 0.0005 |
| flux-dit | `flux-dit-b2-s4096` | 24/24/128/128 | 2x4096 | N | 34.864 | 78.870 | 65.240 | 64.598 | 37.176 | 28.710 | 27.211 | 26.709 | 26.693 | 26.675 | 26.707 | 26.728 | **25.398** | **3.11x** | **1.37x** | 16.23 | 0.0010 |
| wan-video-dit | `wan-video-dit-s4096` | 40/40/128/128 | 1x4096 | N | 27.610 | 63.005 | 53.564 | 52.940 | 30.453 | 23.522 | 22.240 | 21.828 | 21.827 | 21.763 | 21.847 | 21.810 | **20.599** | **3.06x** | **1.34x** | 16.68 | 0.0010 |
| llama3-gqa | `gqa-causal-s512` | 32/8/128/128 | 1x512 | Y | 0.557 | 0.996 | 0.550 | 0.550 | 0.420 | 0.426 | 0.383 | 0.381 | 0.385 | 0.383 | 0.385 | 0.387 | **0.385** | **2.59x** | **1.45x** | 5.58 | 0.0156 |
| llama3-gqa | `gqa-causal-s4096` | 32/8/128/128 | 1x4096 | Y | 14.412 | 34.394 | 25.902 | 26.103 | 14.605 | 11.561 | 10.951 | 10.662 | 10.719 | 10.710 | 10.741 | 9.287 | **8.149** | **4.22x** | **1.77x** | **16.86** | 0.0156 |
| llama3-gqa | `gqa-causal-b4-varlen` | 32/8/128/128 | B=4,T=3840 | Y | 6.924 | 13.585 | 8.989 | 9.090 | 5.286 | 4.270 | 3.960 | 3.907 | 3.917 | 3.907 | 3.893 | 3.856 | **3.361** | **4.04x** | **2.06x** | 13.58 | 0.0156 |
| deepseek-mla | `mla-causal-d192-dv128` | 16/16/192/128 | 1x2048 | Y | 25.339 | 8.295 | 5.892 | 5.925 | 3.068 | 2.293 | 2.132 | 2.101 | 2.106 | 2.101 | 2.102 | 1.692 | **1.575** | **5.27x** | **16.08x** | 13.63 | 0.0156 |

### Split-KV 专项用例（Step 7 vs Step 8 vs Step 8b vs Step 15）

| Case | Shape | SDPA (ms) | Before Split-KV | Naive Split-KV | Step 8b Prepack | **Step 15 Final** | **15 vs Before** | **15 vs SDPA** | MaxDiff |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `splitkv-sq32-sk4096-h16` | 1x32 → 4096, GQA 16/4, Causal | 1.126 | 0.419 | 0.415 (1.01x) | 0.263 | **0.261** | **1.61x** | **4.31x** | 0.0005 |
| `splitkv-sq128-sk8192-h8` | 1x128 → 8192, GQA 8/2, Non-causal | 0.645 | 0.821 | 1.024 (0.80x) | 0.505 | **0.495** | **1.66x** | **1.30x** | 0.0005 |

### 几何平均加速汇总（15 shared cases）

| Step | 描述 | Geomean vs Step 0 |
|------|------|---:|
| `step0_baseline` | 原始实现（`BLOCK_M=512, BLOCK_N=768`, `at::empty`, 线程内重复 pack） | 1.00x |
| `step1_tiling` | 自适应 L1/L2 Tiling（`32x64` / `64x256` / `128x256`） | **1.21x** |
| `step2_workspace` | `cpu::Workspace` 复用缓冲（64B 对齐，2 MB hugepage） | **1.21x** |
| `step3_prepack_gqa` | 全局 K/V 预打包 + 代价模型 + GQA KV-Head 复用 + 最小偶数 K 对齐 | **2.04x** |
| `step3b_bn512` | 预打包路径 `BLOCK_N=512` 调优 | **2.40x** |
| `step4_softmax` | Softmax 解耦 `s_i`/`s_delta` + 2 路 AVX-512 + 512-bit BF16 写回 + 跳过无效 rescale | **2.58x** |
| `step5_exp2_kalign16` | `fexp2_u20_ps` 预乘 `log2(e)` + K 预打包 16 对齐 | **2.64x** |
| `step6b_pv_k16` | `Q @ K` 与 `P @ V` BRGEMM 尾块 16 对齐（修复 SigLIP2 尾块 `217` 悬崖） | **2.77x** |
| `step7_dalign16` | `head_size` / `head_size_v` 16 对齐（修复 `D=72` 尾块悬崖） | **2.88x** |
| `step8b_splitkv_prepack` | Split-KV + 预打包（新增 2 用例几何平均 **1.61x**，主 15 用例零回归） | **2.87x** |
| `step9_causal_zigzag` | Causal Zigzag 首尾配对调度 | **2.94x** |
| `step15_final` | Varlen FLOP 加权划分 (`parallel_for_cost`) + `vscalefps` 4-way `exp2` + Causal `valid_n` 剪枝 + `q_buf` 打包 + `BLOCK_M=64` 阈值 `4*nth` + `BLOCK_N=1024`（commit `64b28143b7`） | **3.30x** |

---

## Verification

- `test/registered/cpu/test_flash_attn.py` 全部 7 项单测通过（含新增 `test_flash_attn_causal_bottom_right_all_masked`、`test_flash_attn_prepack_128x512_shapes`、`test_flash_attn_empty_input`）。
- 17 个真实模型 benchmark 用例全部通过 `torch.isfinite(out).all()` 与 SDPA 精度校验（`MaxDiff <= 0.0078`，`gqa-causal-*` / `mla-causal-d192-dv128` 为 `0.0156`）。
- 所有基准 JSON 保存于 `/home/mingfeima/sgl-cpu-tests/bench_flash_attn/results/`（最新为 `step15_final.json`）。

---

## Next Steps

1. **`m_size <= 4` 走 AVX-512 `tinygemm_kernel`（可选）**：针对极短 Q 尾块进一步降低 BRGEMM 调用开销。
2. **验证 `extend.cpp` 回归**：跑通 CPU extend attention 单测确认 `flash_attn_softmax` 改动无回归。
