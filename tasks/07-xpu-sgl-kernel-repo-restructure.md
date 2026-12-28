# [XPU] sgl-kernel-xpu: Repository Directory & Multi-Arch Structure Refactor

针对 [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu)（并与内部 Xe3P 仓库 `frameworks.ai.pytorch.sgl-kernel-xpu` 对齐）开展目录结构与 `xe20` / `xe35` 多架构组织方式的重构（公开 RFC：[sgl-project/sgl-kernel-xpu#686](https://github.com/sgl-project/sgl-kernel-xpu/issues/686)），核心目标如下：

1. **按域为主、架构下沉（Domain-First, Arch-Inside）**：结束 `src/sycl/` 下 120+ 文件平铺与 4 套 Xe2 / Xe3P 写法混用的混乱状态。
2. **适配公开仓 + 内部 Xe3P 仓双仓演进**：让同一算子能够在“单架构实现（公开仓）”与“双架构实现（内部仓 / 后续公开仓）”之间平滑切换，避免 `torch_extension_sycl.cc` 与 CMake 的无谓冲突。
3. **小步快跑、低风险落地**：拆分为多个独立小 PR，严格遵循“纯 `git mv` + 路径更新、不混杂逻辑改动”的原则，每次只迁少量域，最后补齐 `src/sycl/README.md` 固化规范。

---

## 现状与问题

### 1. `src/` 顶层被大量 `.cmake` 文件淹没
- **25 个 `.cmake` 文件**（`FMHADecodeXe20.cmake`、`GroupGemmXe35.cmake`、`MlaSparsePrefillXe20.cmake`、`*Lora*.cmake` 等）直接铺在 `src/` 根目录，与 `CMakeLists.txt`、`torch_extension_sycl.cc`、`jit/`、`sycl/` 混在一起。
- 根目录工具脚本 `rename_wheels.sh` 散落在 `scripts/` 之外。

### 2. `src/sycl/` 平铺膨胀 + 4 套 Xe2 / Xe3P 组织方式并存
`src/sycl/` 下平铺了 120+ 个源码、头文件和 `.cpp.in` 模板，且公开仓与内部仓同时长出了 4 种互相打架的多架构写法：
1. **根目录下用文件名后缀区分（`*Xe20.cpp` / `*Xe35.cpp`）**：如 `flash_attentionXe20.cpp` + `flash_attentionXe35.cpp`、`Fp4MqaLogitsXe20.cpp` + `Fp4MqaLogitsXe35.cpp`、`Qwen4HCCombineDownXe35.cpp`。
2. **顶层只建了单侧 `src/sycl/xe35/`（无对称 `xe20/`）**：11–16 个 Xe3P 的 GEMM / MoE 文件放进 `src/sycl/xe35/`，而对应的 Xe2 版却叫 `src/sycl/GroupGemmXe20.cpp`。
3. **通用 `.cpp` + 根目录架构专属头**：如 `FusedQKNormRope.cpp` + `FusedQKNormRopeXe35.h`，内部用 `#if SYCL_INTEL_TARGET == 35` 切快路径。
4. **同一算子域分散在 4–5 个目录**：
   - **GDN**：横跨 `gdn_attention.cpp`、`gdn_attn_workspace.cpp`、`gdn_attn/`、`kernels/gdn_attn/`、`src/jit/gdn_jit.cpp`。
   - **MoE / GEMM**：横跨 `src/sycl/GroupGemm*.cpp`、`src/sycl/xe35/`、`src/sycl/kernels/moe/{xe20,xe35}/`、`src/sycl/kernels/gemm/xe20/`、`src/GroupGemm*.cmake`。
   - **命名风格混杂**：`PascalCase`（`RMSNorm.cpp`、`TopKSigMoid.cpp`）、`snake_case`（`mla_decode.cpp`）与混写（`MoE_fused_gate.cpp`）并存。

### 3. `include/sgl_kernel/` 职责边界不清
- `include/sgl_kernel/` 里混放了两类性质完全不同的头文件：
  - **会打进 wheel 供运行时 JIT / 外部引用的公开头**：`jit_kernel/`、`stage/`、`aligned_vec.h`（顶层 `CMakeLists.txt` 显式 `install`）。
  - **私有单算子实现头**：`hisparse/`（只被 `src/sycl/HiSparse.cpp` 引用，从未打进 wheel）。

### 4. `torch_extension_sycl.cc` 中多架构注册语义不统一
- 绝大多数架构独占 / Feature Toggle 算子采用条件注册（`#if SYCL_INTEL_TARGET == 20/35`、`#ifdef USE_*`），全仓 15+ 个单测与 `python/sgl_kernel/nsa.py` 都依赖 `hasattr(torch.ops.sgl_kernel, ...)` 做能力探测。
- 内部仓部分新增 Xe3P 算子改成了无条件注册 + `TORCH_CHECK(false, "requires Xe3")` 假 stub，破坏了 `hasattr` 探测语义。
- 公开仓与内部仓的架构覆盖并不对称（例如 QSA 在公开仓目前仅 Xe2，而在内部仓同时有 Xe2 + Xe3P），在 `torch_extension_sycl.cc` 里硬编码 `#if SYCL_INTEL_TARGET == 20` 会在双仓同步时不断制造无意义 diff。

---

## 核心设计决策

1. **保留 `src/sycl/` 这一级目录**（不拍平到 `src/`）：
   - **编译器分界线**：`src/*.{cc,cpp}` + `src/jit/` 走 host `g++` 编译；`src/sycl/**` 走 `icpx -fsycl` 编译，并自动进入 `common / xe20 / xe35` 分桶。
   - **`USE_SYCL_JIT` 打包根**：`src/CMakeLists.txt` 直接将 `src/sycl` 整树安装为 `sgl_kernel/include/sgl_src` 供运行时 JIT 编译使用。
   - **避免无谓改动**：全仓 268 个文件里有 530+ 处 `"sycl/..."` 引用，保留 `sycl/` 可大幅减少改动面与双仓冲突。
2. **域为主目录，架构下沉为子目录（Domain-First, Arch-Inside）**：
   - `src/sycl/` 一级目录统一按算子域划分。
   - 架构差异实现下沉到各自域目录下的 `xe20/` 和 `xe35/`，直接复用 `src/CMakeLists.txt` 已有的 `file MATCHES "/xe20/"` / `"/xe35/"` 分桶规则，逐步废除 `*Xe20.cpp` / `*Xe35.cpp` 文件名后缀。
3. **Attention 按类型平铺为 4 个一级域**：
   - `flash_attn/`（MHA / GQA，对应 `USE_FMHA`）、`mla/`（对应 `USE_MLA`）、`qsa/`（对应 `USE_QSA`）、`dsa/`，层级浅、定位直观。
4. **`gdn/` 去掉多余的 `kernels/` 中间层**：
   - 通用 GDN / Conv1d 放 `src/sycl/gdn/` 根下，现有 Xe2 内核放 `src/sycl/gdn/xe20/`，后续加 Xe3P 直接新增 `xe35/`。
5. **`models/` 改名为 `monokernels/`**：
   - `monokernels/` 只放整层融合 monokernel（如 `qwen35/`），与 `python/sgl_kernel/monokernel/` 对齐。
   - 语义属于通用域的模型前缀算子归入对应功能域（如 `Qwen4HyperConnection` / `Qwen4HCCombineDown` → `hc/`，`MinimaxDecodeTopK` → `sampling/`）。
   - 暂时拿不准归属的文件（如 `Inkling*`、`FlashCompress*`/`CompressPlan`、`NgramEmbedding`/`Qwen4NgramHash`）先保持待定，不强行硬塞。
6. **`include/sgl_kernel/` 只保留打进 wheel 的公开/JIT 头文件**：
   - 保留 `jit_kernel/`、`stage/`、`aligned_vec.h`；私有 `hisparse/` 移回 `src/sycl/kvcache/hisparse/`。
7. **保留单文件 `src/torch_extension_sycl.cc` 与 `include/sgl_kernel_ops.h`**：
   - 不强拆成几十个小注册文件，只做内部按域分段排序与注册规则收敛。

---

## Xe20 / Xe35 多架构注册策略（兼顾公开仓与内部仓）

1. **目录决定编译，不靠文件名猜**：
   - `src/sycl/<domain>/*.cpp` → 编进 `_xe20` 和 `_xe35` 两个 backend（`device_cpp_common`）。
   - `src/sycl/<domain>/xe20/*.cpp` → 仅编进 `_xe20`（`SYCL_INTEL_TARGET == 20`）。
   - `src/sycl/<domain>/xe35/*.cpp` → 仅编进 `_xe35`（`SYCL_INTEL_TARGET == 35`）。
2. **不编译就不注册（禁止假 stub）**：
   - 移除 `TORCH_CHECK(false)` 假 stub，保持 `hasattr(torch.ops.sgl_kernel, "<op>")` 探测语义准确；面向用户的友好报错放在 Python wrapper 层处理。
3. **CMake 自动生成能力宏（`SGL_HAS_*`）驱动注册**：
   - 通用算子（域根单文件）无条件注册。
   - 架构分叉算子（实现在 `xe20/` 和/或 `xe35/`）由 CMake 检查当前目标架构下是否存在对应实现目录/源文件，自动定义 `SGL_HAS_<DOMAIN_OR_OP>`，`torch_extension_sycl.cc` 统一用 `#ifdef SGL_HAS_*` 保护并绑定同名 C++ 符号：
     - **公开仓**（如仅存在 `qsa/xe20/`）：编 `_xe20` 时定义 `SGL_HAS_QSA` 并注册，编 `_xe35` 时不定义、不注册（不会链接失败，也不破坏 `hasattr`）。
     - **内部仓**（同时存在 `qsa/xe20/` 与 `qsa/xe35/`）：两套 backend 都自动定义 `SGL_HAS_QSA` 并各自链接到对应架构实现——**`torch_extension_sycl.cc` 零 diff**。

---

## 理想目标目录结构

```text
sgl-kernel-xpu/
├── CMakeLists.txt
├── cmake/                          # 通用构建模块（BuildFlags / DeviceDetection / SYCL）
├── include/
│   ├── sgl_kernel_ops.h            # 保持单文件，内部按域分段
│   ├── sgl_flash_kernel_ops.h
│   ├── sgl_kernel_export.h
│   ├── sgl_kernel_torch_shim.h
│   └── sgl_kernel/                 # 仅保留打进 wheel 的公开 / JIT 头文件
│       ├── aligned_vec.h
│       ├── jit_kernel/
│       └── stage/
├── scripts/                        # 构建 / 发版脚本（收拢根目录 rename_wheels.sh）
├── src/
│   ├── CMakeLists.txt              # Feature toggles + /xe20/ /xe35/ 分桶 + SGL_HAS_* 自动探测
│   ├── torch_extension_sycl.cc     # 保持单文件，内部按域分段 + SGL_HAS_* 统一守卫
│   ├── weak_ref_tensor.cpp
│   ├── cmake/                      # 原 src/ 顶层 24 个算子实例化 .cmake 统一收进这里
│   │   ├── BuildOnLinux.cmake
│   │   ├── FMHADecodeXe20.cmake / FMHADecodeXe35.cmake
│   │   ├── GroupGemmXe20.cmake  / GroupGemmXe35.cmake
│   │   ├── Mla*Xe20.cmake       / Mla*Xe35.cmake
│   │   └── *Lora*.cmake
│   ├── jit/                        # C++ 运行时模板 JIT（保持现状）
│   └── sycl/                       # 所有 icpx -fsycl 设备源码的唯一根目录
│       ├── README.md               # 记录目录结构（含 sycl/ 存在意义）+ Xe20/Xe35 注册逻辑
│       ├── common/                 # Device.{cpp,h}, Utils.h, SYCLHelpers.h, SubGroupReduce.h,
│       │                           # VecUtils.h, QuantUtils.h, Fp4Utils.h, Norm.h, SGLKernelPerf.h
│       ├── flash_attn/             # MHA / GQA：merge_states.cpp + xe20/ + xe35/
│       ├── mla/                    # MLA prefill/decode/sparse + FlashMLAKVCache + xe20/ + xe35/
│       ├── qsa/                    # QSAPrepare.cpp + xe20/（内部仓含 xe35/）
│       ├── dsa/                    # dsa_topk/ + Fp4/Fp8 MQA logits（xe20/, xe35/）
│       ├── gdn/                    # gdn_attention, gdn_attn_workspace, Conv1d.{cpp,h}, xe20/（后续加 xe35/）
│       ├── moe/                    # MoE routing/sum + GroupGemm / blockwise MoE（xe20/, xe35/）
│       ├── gemm/                   # Dense GEMM：xe20/ + xe35/（fp8/mxfp4/dsv3/bf16）
│       ├── lora/                   # SGMV / SGEMM LoRA launchers、*.cpp.in 与内核
│       ├── norm_rope/              # RMSNorm, Rope, Activation, FusedQKNormRope（含 xe35/ 特化头）
│       ├── quant/                  # Quant, AWQ, ConvRotInt8, Hadamard, gguf/
│       ├── sampling/               # Sampling, BiasedTopK, TopKTransform, HashTopK, MinimaxDecodeTopK
│       ├── hc/                     # Hyper-Connection（HCHead, HCPost, HCPre*, HCSplitSinkhorn, MHC*, Qwen4 HC）
│       ├── kvcache/                # KVCache, KVCacheIO, KvCanary, hisparse/
│       ├── speculative/            # SpecBuildTree, SpecReconstructTree, SpecVerifyTree
│       ├── monokernels/            # 整层融合 monokernel（qwen35/）
│       └── (待定)                  # Inkling*, FlashCompress*/CompressPlan, NgramEmbedding/Qwen4NgramHash
├── python/sgl_kernel/              # 保持现状保 import 兼容；约定新增算子按域归档，不再单算子单文件
└── tests/                          # 保持现状；后续按需把共享 helper 收进 tests/helpers/
```

---

## 小步快跑实施计划

每一步作为一个独立小 PR，**严格只做 `git mv` + 必要的 `#include`/CMake 路径修改，不混入实现逻辑改动或文件删除**，确保易 review、易回滚、低冲突。

### Step 1：收拢 `src/cmake/` 与根目录脚本
- 将 `src/` 顶层 24 个算子实例化 `.cmake` 与 `BuildOnLinux.cmake` 移入 `src/cmake/`，更新 `src/CMakeLists.txt` 中的 `include(...)` 路径。
- 将根目录 `rename_wheels.sh` 移入 `scripts/`（同步更新 CI workflow 引用）。

### Step 2：迁移 Attention 四个一级域（`flash_attn/`、`mla/`、`qsa/`、`dsa/`）
- 迁移 FlashAttention（`xe20/`、`xe35/`、`merge_states.cpp`、`*.cpp.in`、`kernels/flash_attention_v2/`）。
- 迁移 MLA（`mla_*.cpp`、`*.cpp.in`、`FlashMLAKVCache.h`、`FusedStoreCacheFlashMLA.cpp`、`kernels/mla/`、`kernels/mla_sparse/`）。
- 迁移 QSA（`QSAPrepare.cpp`、`xe20/QSASparseAttention.cpp`、`xe20/QSAMqa.cpp`）与 DSA（`dsa_topk/`、`Fp4/Fp8MqaLogits` 进 `xe20/` & `xe35/`）。
- 废除上述域内的 `*Xe20.cpp` / `*Xe35.cpp` 文件名后缀。

### Step 3：迁移 `moe/`、`gemm/`、`lora/`
- 将 MoE routing/sum、`GroupGemm`、`blockwise_moe_*` 收拢进 `moe/{,xe20,xe35}/`。
- 将稠密 GEMM 从 `src/sycl/xe35/` 和 `kernels/gemm/` 拆出，归入 `gemm/{xe20,xe35}/`。
- 将所有 LoRA launcher、`.cpp.in` 与 `kernels/lora/` 收拢进 `lora/`。

### Step 4：迁移 `gdn/`、`norm_rope/`、`quant/`、`sampling/`
- 将 `gdn_attn/`、`kernels/gdn_attn/`、`Conv1d.{cpp,h}` 拍平收拢进 `gdn/{,xe20}/`。
- 迁移 `norm_rope/`、`quant/`（含 `gguf/`）、`sampling/`（含 `MinimaxDecodeTopK`）。
- 清理已清空的历史遗留目录 `src/sycl/xe35/` 与 `src/sycl/kernels/`。

### Step 5：迁移其余独立域与 `common/`，简化 `src/CMakeLists.txt`
- 迁移 `hc/`（含 `Qwen4HyperConnection`）、`kvcache/`（同时将 `include/sgl_kernel/hisparse/` 移入 `src/sycl/kvcache/hisparse/`）、`speculative/`，并将 `models/` 改名为 `monokernels/`。
- 将公共头文件（`Device.{cpp,h}`、`Utils.h`、`SYCLHelpers.h`、`SubGroupReduce.h`、`VecUtils.h`、`QuantUtils.h`、`Fp4Utils.h`、`Norm.h`、`SGLKernelPerf.h`）统一迁入 `src/sycl/common/`。
- 将 `src/CMakeLists.txt` 中脆弱的文件名正则过滤（`USE_MOE`/`USE_FMHA`/`USE_GDN`/`USE_MLA`/`USE_QSA`/`USE_MONO_DECODE`）改为基于域目录路径的过滤（如 `EXCLUDE REGEX "/sycl/moe/"`）。
- 敲定待定文件（`Inkling*`、`FlashCompress*`/`CompressPlan`、`NgramEmbedding`/`Qwen4NgramHash`）的最终归属。

### Step 6：规范 `torch_extension_sycl.cc` & `include/sgl_kernel_ops.h`
- 在 `src/CMakeLists.txt` 引入按目录/目标架构自动生成的 `SGL_HAS_*` 能力宏，驱动 `torch_extension_sycl.cc` 注册。
- 清理假 `TORCH_CHECK(false)` stub，统一落实“不编就不注册”。
- 将 `torch_extension_sycl.cc` 与 `include/sgl_kernel_ops.h` 内部按 `src/sycl/<domain>/` 顺序分段排齐。

### Step 7：新增 `src/sycl/README.md`（收尾）
在目录和注册规则全部稳定后补齐 `src/sycl/README.md`，记录：
- **目录结构说明**：各一级域职责，以及**为什么保留 `src/sycl/` 这一级目录**（host `g++` vs device `icpx -fsycl` 边界、`USE_SYCL_JIT` 头文件打包根、架构分桶根）。
- **`Xe20` / `Xe35` 不同架构 kernel 的放置与注册逻辑**：一套通用 vs `xe20/` & `xe35/` 两套实现、CMake 分桶与 `SGL_HAS_*` 自动能力宏机制、禁止假 stub 保护 `hasattr` 探测、公开仓与内部仓同步约定。
- 新增算子时的简短自查清单。

---

## 每步 PR 验证清单

- 同时验证 AOT（`xe20`，可用环境下加验 `xe35`）与 `USE_SYCL_JIT=ON` 编译，确保头文件与 `.cpp.in` 模板路径无误。
- 验证 Feature Toggle 关闭组合（`USE_MOE=OFF`、`USE_FMHA=OFF`、`USE_GDN=OFF`、`USE_MLA=OFF`、`USE_QSA=OFF`）。
- 运行 `pre-commit run --all-files` 以及对应迁移域的 pytest 单测。
- 与内部仓 `frameworks.ai.pytorch.sgl-kernel-xpu` 同步验证可平滑 merge/rebase。

---

## RFC & PR Tracker

| # | 阶段 | Issue / PR | 内容 | 状态 |
|---:|---|---|---|---|
| 0 | RFC | [sgl-kernel-xpu#686](https://github.com/sgl-project/sgl-kernel-xpu/issues/686) | `[RFC] Restructure src/sycl/ Directory Layout and Standardize Xe20 / Xe35 Multi-Arch Organization` | Open |
