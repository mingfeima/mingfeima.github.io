# sgl-kernel-xpu SYCL Kernel Refactoring, AOT Size Reduction & Performance Optimization

Systematic SYCL kernel refactoring and optimization across [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) (Intel XPU Xe2 / Xe3P), targeting three core goals:

1. **Code Simplification & Standardization**: Eliminate duplicated or inconsistent kernel scaffolding, hand-rolled dispatch macros, uncached device queries, scattered profiling blocks, and op-coding-rule violations (`OP-1`–`OP-7`, `SO-1`–`SO-6`).
2. **AOT `.so` / Wheel Size & Build Time Reduction**: Prune redundant Cartesian-product template instantiations (dead FP64/`double` paths, `VEC=2`, grid-uniform bool axes, single-kernel fragmented `.so` targets) to shrink single-arch wheels and keep future multi-arch (`_xe20 + _xe35`) fat wheels manageable.
3. **Bug Fixes & Kernel Performance**: Remove unnecessary SLM and work-group barriers on small/medium dimensions, standardize on 16B `aligned_vec` loads/stores (replacing `sycl::vec::load/store`), fix latent correctness bugs (e.g., hardcoded `topk=2` in `MoESum.cpp`), and eliminate `OP-1` host-device syncs that break XPU Graph Capture.

---

## Background & Baseline

### 1. Published Release Wheel Size (`sgl-project/whl`)

| Release Tag | Date | Wheel Filename | Wheel (zip) | Uncompressed | Stripped `.so` Payload | Architectures |
|---|---|---|---:|---:|---:|---|
| `sglang-kernel-xpu-v0.8.0` | 2026-12-10 | `sglang_kernel_xpu-0.8.0-cp310-abi3-manylinux_2_38_x86_64.whl` | **67.27 MiB** | 196.89 MiB | **168.83 MiB** (63.25 MiB zipped, 94.3%) | `_xe20` (BMG) |
| `sglang-kernel-xpu-v0.7.0` | 2026-11-30 | `sglang_kernel_xpu-0.7.0-cp310-abi3-manylinux_2_38_x86_64.whl` | **67.12 MiB** | — | — | `_xe20` (BMG) |

- Local full AOT builds emit ~`250 MiB` of unstripped `.so` files. `auditwheel repair --strip` removes ~`80 MiB` of symbols (`~169 MiB` stripped), and ZIP DEFLATE (~2.7x ratio) compresses the wheel to **67.27 MiB**.
- Published releases currently contain only `_xe20` (BMG). Shipping a dual-arch `_xe20 + _xe35` (CRI) fat wheel at the current baseline would roughly double the wheel to **~135 MiB** (~365+ MiB uncompressed).

---

### 2. Pre-Refactor Clean Full AOT Build Baseline (`791c267`, prior to `#652`)

Measured in a clean detached git worktree:
- **Build configuration**: `DPCPP_SYCL_TARGET=bmg` (Xe2), `CMAKE_BUILD_TYPE=Release`, all feature toggles enabled (`USE_MOE=ON`, `USE_FMHA=ON`, `USE_GDN=ON`, `USE_MLA=ON`, `USE_QSA=ON`, `USE_SYCL_JIT=OFF`), 20-core host / 61 GiB RAM.
- **Wall-clock time**: **85.9 min (5,153 s)**
  - CMake configure: `3 s`
  - Pass 1 (`ninja -j 16`): `596 s` (hit `SGL_BUILD_MEMORY_MONITOR` OOM guard at `[188/1046]` when 16 concurrent `xe_fmha_fwd_decode_page` TUs saturated 61 GiB RAM)
  - Pass 2 (`ninja -j 10`): `4,557 s` (completed remaining 875 targets smoothly, ~29 GiB peak RAM)
- **Cumulative CPU compile + link time** (`.ninja_log`): **106,352 s (~29.5 core-hours)**
- **Total artifacts**: **116 `.so` files**, **249.87 MiB** unstripped / **171.12 MiB** stripped, **14,940 `.tgtsym` device kernels**.

#### Breakdown by Module (Sorted by Stripped Size)

| Module | `.so` Count | Unstripped (MiB) | Stripped (MiB) | Total Share | Non-FMHA Share | `.tgtsym` Kernels | CPU Compile Time (s) | Time Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FMHA (FlashAttention)** | 6 | 195.44 | **131.56** | **76.9%** | — | 9,203 | 85,103.1 | **80.0%** |
| **Norm & RoPE** | 14 | 19.24 | **13.02** | **7.6%** | **32.9%** | 2,188 | 868.5 | 0.8% |
| **GEMM / MoE Grouped GEMM** | 14 | 6.56 | **5.15** | 3.0% | 13.0% | 1,206 | 10,700.7 | **10.1%** |
| **GDN & CausalConv1d** | 5 | 6.12 | **5.00** | 2.9% | 12.6% | 413 | 609.2 | 0.6% |
| **MLA** | 8 | 6.46 | **4.87** | 2.8% | 12.3% | 724 | 5,877.8 | **5.5%** |
| **MoE Routing / TopK / Sum** | 12 | 2.68 | **2.04** | 1.2% | 5.2% | 201 | 480.7 | 0.5% |
| **Inkling (Sconv & AttnPrologue)** | 2 | 2.77 | **1.88** | 1.1% | 4.8% | 279 | 127.1 | 0.1% |
| **Quantization** | 5 | 2.70 | **1.83** | 1.1% | 4.6% | 301 | 211.4 | 0.2% |
| **LoRA (SGMV / Embedding)** | 15 | 1.89 | **1.32** | 0.8% | 3.3% | 123 | 1,032.7 | 1.0% |
| **HyperConnection (HC / MHC)** | 8 | 1.13 | **0.86** | 0.5% | 2.2% | 58 | 328.7 | 0.3% |
| **QSA / Sparse / MQA / Indexer** | 7 | 0.98 | **0.76** | 0.4% | 1.9% | 59 | 311.9 | 0.3% |
| **Other** (`TripleOps`, `SigmoidMul`, `SwigluAlphaLimit`, etc.) | 7 | 1.01 | **0.75** | 0.4% | 1.9% | 56 | 280.6 | 0.3% |
| **Extension / Probe / Runtime** | 3 | 1.03 | **0.69** | 0.4% | 1.7% | 0 | 41.1 | 0.0% |
| **Speculative Decoding** | 3 | 0.57 | **0.42** | 0.2% | 1.1% | 36 | 122.1 | 0.1% |
| **Sampling & Renorm** | 3 | 0.50 | **0.39** | 0.2% | 1.0% | 23 | 123.2 | 0.1% |
| **Hadamard** | 1 | 0.38 | **0.25** | 0.1% | 0.6% | 39 | 41.9 | 0.0% |
| **KV Cache / Transfer** | 2 | 0.29 | **0.22** | 0.1% | 0.6% | 19 | 48.8 | 0.0% |
| **Activation** | 1 | 0.15 | **0.10** | 0.1% | 0.3% | 12 | 42.4 | 0.0% |
| **Total** | **116** | **249.87** | **171.12** | **100%** | — | **14,940** | **106,351.8** | **100%** |

#### Top 15 `.so` Files (Stripped)

| # | `.so` | Stripped (MiB) | Share | Kernels | CPU Time (s) |
|---:|---|---:|---:|---:|---:|
| 1 | `libsgl-ops-sycl-xe_fmha_fwd_split_decode_page.so` | **59.46** | 34.75% | 4,340 | 32,371 |
| 2 | `libsgl-ops-sycl-xe_fmha_fwd_decode_page.so` | **42.37** | 24.76% | 3,010 | 33,735 |
| 3 | `libsgl-ops-sycl-xe_fmha_fwd_decode_nopage.so` | **14.64** | 8.56% | 1,120 | 11,758 |
| 4 | `libsgl-ops-sycl-xe_fmha_fwd_prefill_page.so` | **9.31** | 5.44% | 419 | 4,204 |
| 5 | `libsgl-ops-sycl-RMSNorm.so` | **6.00** | 3.50% | 1,127 | 182 |
| 6 | `libsgl-ops-sycl-xe_fmha_fwd_prefill_nopage.so` | **5.47** | 3.20% | 298 | 2,979 |
| 7 | `libsgl-ops-sycl-FusedQKNormRope.so` | **4.44** | 2.59% | 758 | 169 |
| 8 | `libsgl-ops-sycl-gdn_attention.so` | **3.82** | 2.23% | 312 | 142 |
| 9 | `libsgl-ops-sycl-GroupGemmXe20_inst.so` | **2.24** | 1.31% | 756 | 6,432 |
| 10 | `libsgl-ops-sycl-mla_decode_kernel.so` | **1.64** | 0.96% | 208 | 1,892 |
| 11 | `libsgl-ops-sycl-GroupGemmW4A16Xe20_inst.so` | **1.54** | 0.90% | 266 | 2,613 |
| 12 | `libsgl-ops-sycl-InklingSconv.so` | **1.52** | 0.89% | 263 | 68 |
| 13 | `libsgl-ops-sycl-mla_sparse_decode_2stage_kernel.so` | **1.21** | 0.70% | 240 | 1,466 |
| 14 | `libsgl-ops-sycl-mla_prefill_kernel.so` | **1.16** | 0.68% | 96 | 1,238 |
| 15 | `libsgl-ops-sycl-per_token_group_quant_8bit.so` | **0.74** | 0.43% | 128 | 56 |

#### Key Baseline Takeaways

1. **FMHA dominates the package**: 6 FMHA `.so` libraries account for **76.9% of total stripped size (131.56 MiB)**, **61.6% of device kernels (9,203)**, and **80.0% of CPU compile time (23.6 core-hours)**, and are the sole trigger of host OOM during parallel builds.
2. **Non-FMHA size is heavily concentrated (39.56 MiB, 23.1%)**: The top 7 non-FMHA families (Norm & RoPE 13.02 + GEMM 5.15 + GDN 5.00 + MLA 4.87 + MoE Routing 2.04 + Inkling 1.88 + Quantization 1.83) make up **85.4%** of all non-FMHA binary size.

---

## Completed & In-Flight PRs

### Phase 0: Shared Kernel Infrastructure (All Merged)

| Status | PR | Summary |
|---|---|---|
| Merged | [#609](https://github.com/sgl-project/sgl-kernel-xpu/pull/609) | `[Feat] simplify dtype/bool/vec_size_dispatch` — Streamline dtype/bool/vec_size dispatch macros |
| Merged | [#615](https://github.com/sgl-project/sgl-kernel-xpu/pull/615) | `[Refactor] Simplify kernel validation, utilities and profiling` — Unify input validation, helpers, and profiling |
| Merged | [#634](https://github.com/sgl-project/sgl-kernel-xpu/pull/634) | `[Refactor] Unify aligned vector types, vector-size selection, and cached XPU device queries` — Unify `aligned_vec`, `VecUtils.h`, and cached `Device.h` queries |
| Merged | [#652](https://github.com/sgl-project/sgl-kernel-xpu/pull/652) | `[Refactor] Unify vector-size dispatch with DISPATCH_ALIGNED_VEC_SIZE to shrink AOT .so size` — Unify `DISPATCH_ALIGNED_VEC_SIZE` (dropping `VEC=2`) to shrink AOT `.so` size |

### Phase 1: General SYCL Operator-Family Consolidation, Shrinking & Optimization

| Series | Module | Status | PR / Commit | Key Results |
|---|---|---|---|---|
| `[2/N]` | **Activation** | Merged | [#656](https://github.com/sgl-project/sgl-kernel-xpu/pull/656) | Unified activation kernels into `Activation.cpp`; **-40.6% `.so` size**, up to **7.7x speedup** |
| `[3/N]` | **RMSNorm** | Merged | [#657](https://github.com/sgl-project/sgl-kernel-xpu/pull/657) | Unified RMSNorm kernels into `NormOp`; **-89.8% `.so` size** (`6.00 → ~0.6 MiB`), faster rmsnorm / gemma / mixed-dtype |
| `[4/N]` | **Norm & RoPE** | Open | [#658](https://github.com/sgl-project/sgl-kernel-xpu/pull/658) | Consolidated `FusedQKNormRope` / `FusedQKRope` / `Rope`, pruned AOT `.so` size, removed SLM bottlenecks; **-45.7% stripped `.so`** (`6.77 → 3.68 MiB`), **-50.7% `.tgtsym`** (`1,104 → 544`, post-merge `c2c49993..6df97883`), up to **6.18x speedup** |
| `[5/N]` | **Hadamard** | Merged | [#660](https://github.com/sgl-project/sgl-kernel-xpu/pull/660) | `SG=32` register FWHT + swizzled SLM + 2-pass decomposition; **-12.8% kernels**, up to **6.95x speedup** |
| `[6/N]` | **Quantization** | Merged | [#662](https://github.com/sgl-project/sgl-kernel-xpu/pull/662) | Consolidated 5 quant TUs into `Quant.cpp`, replaced `sycl::vec::load/store`, optimized with 0 SLM & 0 barrier |
| `[7/N]` | **MoE Routing / TopK / Sum** | Open | [#667](https://github.com/sgl-project/sgl-kernel-xpu/pull/667) | Merged 5 TUs into 3 (`MoESum.cpp`, `MoETopKGate.cpp`, `MoE_fused_gate.cpp`) + `SubGroupReduce.h`; fixed `topk=3,4` / FP32 acc / `hidden_size > 1024` / 32-bit stride bugs; 32-lane `SG=32` `moe_fused_gate` + constant XOR butterflies; **-41.3% unstripped / -42.6% stripped `.so` size**, **-50.5% kernels** (`109 → 54`), up to **3.27x speedup** (`moe_fused_gate`), **416.4 GB/s** (`moe_sum_reduce`) |
| `[8/N]` | **Inkling (`Sconv` & `AttnPrologue`)** | Open | [#670](https://github.com/sgl-project/sgl-kernel-xpu/pull/670) | Dropped dead FP64 instantiations (`AT_DISPATCH_FLOATING_TYPES_V2`), pruned redundant template axes (`279 → 85` kernels, **-69.5%**), extended `aligned_vec<T, N>` + `divmod_idx`/`is_ptr_aligned` + interior-token fast path; **-59.5% unstripped / -55.3% stripped `.so` size**, `causal_conv1d` **1.26x–1.31x**, `windows` up to **1.65x speedup** |
| `[9/N]` | **Misc Norm (`rmsnorm_indexed_scale_shift` & `ScaleResidualNormScaleShift`)** | Open | [#674](https://github.com/sgl-project/sgl-kernel-xpu/pull/674) | Kept `rmsnorm_indexed_scale_shift.cpp` separate from `IndexedModulation.cpp`; decoupled Pass 1 (`kVector=4` bit-exact) from Pass 2 (16B `Vec::load`/`store`), `Device.h`, `AT_DISPATCH_INDEX_TYPES`, `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2`, SYCL 2020 `group_barrier`, `select_from_group` (`groups==1`), and `XPUGraph` test; capped mixed-dtype `MAX_VEC` in `ScaleResidualNormScaleShift.cpp` (`19 → 12` kernels); **-5.5% unstripped / -6.3% stripped `.so`**, **-13.0% kernels** (`23 → 20`), **1.09x–1.29x speedup** (`rmsnorm_indexed_scale_shift`) |
| `[10/N]` | **Sampling & Renorm** | Open | [#677](https://github.com/sgl-project/sgl-kernel-xpu/pull/677) | Consolidated 4 TUs (`TopKTopP`, `MinP`, `TopPRenorm`, `TopKRenorm`) into `Sampling.cpp` (`WG=1024`), migrated to `aligned_vec` / `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2` / `sycl::group_barrier` / `scalar_t`, eliminated `device_sampling_from_prob` SLM atomics, added XOR-swizzled SLM (`32 KiB` exact) + round-0 ballot/plain `+=`; **-47.4% unstripped (`521.1 → 274.2 KiB`) / -46.4% stripped (`402.4 → 215.5 KiB`) `.so` size**, **-22.2% kernels** (`18 → 14`), `top_k_renorm` geomean **1.245x** (up to **1.68x**), `top_p_renorm` geomean **1.059x** (up to **1.13x**) |

---

## Key Technical Principle: Why `aligned_vec` Beats `sycl::vec::load/store` on Intel XPU

A recurring pattern across this refactoring series (`#634`, `#656`–`#662`, `[8/N]`, `[9/N]`) is replacing `sycl::vec<T, N>::load/store` with `aligned_vec<T, N>` (`include/sgl_kernel/aligned_vec.h`), a `struct alignas(sizeof(T) * N) { T val[N]; }` accessed via typed `load_aligned` / `store_aligned` pointer dereference.

### Root Cause (Frontend Lowering & IGC Vectorization)

1. **`sycl::vec::load/store` lowers to element-wise scalar IR with weak alignment**:
   - The SYCL standard allows `sycl::vec::load(offset, multi_ptr)` / `.store(...)` to work on pointers aligned only to `alignof(T)`, not `sizeof(T) * N`.
   - Consequently, the DPC++/SYCL frontend lowers `value.load/store` into a per-element loop of `align sizeof(T)` scalar loads and stores (e.g., 4 separate 4B `i32` `align 4` ops) rather than a single wide aligned memory transaction.
   - Downstream in IGC (Intel Graphics Compiler), the backend must *rediscover* contiguity and alignment to coalesce those scalar ops back into a wide UGM message (`d32x4`). In practice, loads are only opportunistically merged, while **stores frequently fail to coalesce and stay scalarized**, emitting 4× as many UGM messages and burning 4× the 64-bit address register pairs.
2. **`aligned_vec<T, N>` preserves full width + alignment end-to-end**:
   - Because `aligned_vec<T, N>` is declared `alignas(sizeof(T) * N)` (up to `kArchMaxVecBytes = 16` on Xe2/Xe3P) and dereferenced as a single aggregate, Clang emits a single `align 16`, 16-byte `@llvm.memcpy` / wide vector load-store directly into IGC.
   - IGC lowers this unconditionally to a single 16B UGM vector load (`load.ugm.d32x4.a64`) and a single 16B UGM vector store (`store.ugm.d32x4.a64`) with a single base address register pair — cutting store message count by **4×**, reducing register pressure, and improving L1/L2 memory throughput.

### Verified IR & Xe2 Gen ISA Comparison (`SaveWindowsPackedKernel`, `[8/N] InklingSconv`)

#### A. `sycl::vec<uint32_t, 4>::load/store`

- **LLVM IR entering IGC (`beforeUnification.ll`)** — already broken into 4B `i32` (`align 4`) scalar loads/stores:

```llvm
%151 = load i32, ptr addrspace(4) %150, align 4
store i32 %151, ptr %152, align 4
%163 = load i32, ptr %162, align 4
store i32 %163, ptr addrspace(4) %164, align 4
```

- **Final Xe2 Gen ISA (`simd32_entry_0052.asm`)** — load barely coalesced, **store completely scalarized** into 4 separate 4B stores + 4 sets of 64-bit address registers (`r22`, `r26`, `r30`, `r34`):

```asm
load.ugm.d32x4.a64  (32|M0)  r10:8    [r5:4]   ; load opportunistically merged into 1x d32x4
store.ugm.d32.a64   (32|M0)  [r22:4]  r10:2    ; store scalarized into 4 independent 4B stores!
store.ugm.d32.a64   (32|M0)  [r26:4]  r12:2
store.ugm.d32.a64   (32|M0)  [r30:4]  r14:2
store.ugm.d32.a64   (32|M0)  [r34:4]  r16:2
```

#### B. `aligned_vec<uint32_t, 4>` (`load_aligned` / `store_aligned`)

- **LLVM IR entering IGC (`beforeUnification.ll`)** — preserves full `align 16` + 16-byte semantics:

```llvm
call void @llvm.memcpy.p0.p4.i64(ptr align 16 %145, ptr addrspace(4) align 16 %141, i64 16, i1 false)
call void @llvm.memcpy.p4.p0.i64(ptr addrspace(4) align 16 %146, ptr align 16 %5, i64 16, i1 false)
```

- **Final Xe2 Gen ISA (`simd32_entry_0052.asm`)** — cleanly lowered to 1 wide 16B load + 1 wide 16B store:

```asm
load.ugm.d32x4.a64   (32|M0)  r6:8     [r1:4]   ; single 16B vector load
store.ugm.d32x4.a64  (32|M0)  [r14:4]  r6:8     ; single 16B vector store
```

This single change directly explains the **up to 1.65x speedup** measured on `SaveWindowsPackedKernel` in `[8/N]` (`InklingSconv`), and motivates sweeping all remaining `sycl::vec::load/store` sites across Quantization, Sampling, and HyperConnection.

---

## Re-Planned Roadmap

Based on the full AOT baseline measurements, remaining work is re-prioritized by **ROI (size reduction + compile speedup + correctness/perf impact)** into three stages:

### Stage 1: Finish Non-FMHA General Operator Families (High Certainty, Low Risk; Target: Cut Non-FMHA Size in Half, `-17` to `-20 MiB`)

1. **Finish merging open PRs**: `#658`, `#667`, `#670`, `#674`, and `#677` (`[10/N]` Sampling & Renorm; `#660` and `#662` merged).
2. **`[10/N]` GDN & CausalConv1d** (promoted in priority — largest remaining non-FMHA/non-Norm family: **5.00 MiB stripped / 413 kernels**)
   - Prune unused cross-half-precision state combinations in `gated_delta_rule.hpp` (`DISPATCH_STATE_DTYPE` × `VERIFY_DISPATCH_STATE_DTYPE`).
   - Deduplicate the 3 `causal_conv1d` header skeletons (`causal_conv1d.hpp`, `chunk_causal_conv1d.hpp`, `chunk_causal_conv1d_tiled.hpp`) and convert perf-neutral axes (`reorder_input`, `width`) to runtime parameters.
   - Align `DeviceGuard`, `SGL_PERF_SCOPE`, and `int64_t` stride safety.
   - **Expected impact**: `5.00 → ~1.5–2.0 MiB` (**-60% to -70%**, saving ~3 MiB).
3. **`[7/N]` MoE Routing / TopK / Sum** (**PR [#667](https://github.com/sgl-project/sgl-kernel-xpu/pull/667) Open**, covers 5 core TUs `1,301.9 KiB` unstripped / `990.9 KiB` stripped / `109` kernels; family baseline `2.04 MiB` stripped / `201` kernels including `MoEPrepareInputs` & `MoEAlign`)
   - Merged `MoESum.cpp` + `MoE_sum_reduce.cpp` into a single 2D-grid 16B `aligned_vec` `MoESum.cpp` (`DISPATCH_ALIGNED_VEC_SIZE`, FP32 acc, `int64_t` strides), fixing the hardcoded `k < 2` (`topk=3,4`), `hidden_size > 1024`, and 32-bit stride overflow bugs and dropping `double` (`178.9 → 139.5 KiB` unstripped / `125.4 → 99.2 KiB` stripped, `13 → 11` kernels; **416.4 GB/s**, **1.08x–1.09x** vs. `main`).
   - Consolidated `TopKSigMoid.cpp` + `TopKSoftMax.cpp` into `MoETopKGate.cpp` (`652.6 → 341.3 KiB` unstripped / `468.0 → 245.2 KiB` stripped, `66 → 28` kernels, **-57.6%** kernels) with `FIXED_TPR=32` (`E=256/512` parity/faster vs. `main`), constant-index clear, 16B bias loads, `native::exp2`, and compile-time constant XOR butterflies (`SubGroupReduce.h`).
   - Optimized `MoE_fused_gate.cpp` with a full 32-lane `SG=32` register kernel for `E ∈ {128, 256, 512}` (`G <= 32`, eliminating 75% idle lanes on DeepSeek-V3 `256/8`), dropped `double` (`470.3 → 282.9 KiB` unstripped / `397.5 → 223.9 KiB` stripped, `30 → 15` kernels), hardened entry checks (`CHECK_SAME_DEVICE`), and fixed `num_expert_group` in the dynamic fallback (**2.80x–3.27x speedup** on Arc Pro B60, `M=1024: 64.03 → 20.93 us`).
   - **Verified impact (5 → 3 `.so`)**: `1,301.9 → 763.7 KiB` unstripped (**-41.3%**), `990.9 → 568.3 KiB` stripped (**-42.6%**), `109 → 54` kernels (**-50.5%**), `-302` net LOC; `MoEPrepareInputs.cpp` (`Device.h` / profiling cleanup) left as an optional follow-up.
4. **`[9/N]` Misc Norm (`rmsnorm_indexed_scale_shift` & `ScaleResidualNormScaleShift`), Sampling & HyperConnection**
   - **`[9a]` Misc Norm & Modulation** (**PR [#674](https://github.com/sgl-project/sgl-kernel-xpu/pull/674) Open**): `rmsnorm_indexed_scale_shift.cpp` OP-1 `.item<int64_t>()` was already guarded under `SGL_KERNEL_DEBUG_CHECKS` on `main`; added `XPUGraph` capture/replay test, kept it separate from `IndexedModulation.cpp`, decoupled Pass 1 (`kVector=4` bit-exact) from Pass 2 (16B `Vec::load`/`store`), switched to `Device.h`, `AT_DISPATCH_INDEX_TYPES`, `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2`, and `select_from_group` (`groups==1`) (**1.09x–1.29x speedup** on Arc Pro B60, up to **6.54x** vs eager). `ScaleResidualNormScaleShift.cpp` migrated to `aligned_vec::load`/`store`, `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2`, `c10::DeviceGuard`, and mixed-dtype `MAX_VEC` capping (`19 → 12` kernels, `328.0 → 246.1 KiB` unstripped). Combined: `439.7 → 415.7 KiB` unstripped (**-5.5%**), `327.3 → 306.8 KiB` stripped (**-6.3%**), `23 → 20` kernels (**-13.0%**).
   - **`[9b]` Sampling & Renorm** (**PR [#677](https://github.com/sgl-project/sgl-kernel-xpu/pull/677) Open**, numbered `[10/N]`): Consolidated 4 TUs (`TopKTopP`, `MinP`, `TopPRenorm`, `TopKRenorm`) into `Sampling.cpp` (`521.1 → 274.2 KiB` unstripped **-47.4%**, `402.4 → 215.5 KiB` stripped **-46.4%**, `18 → 14` kernels **-22.2%**), migrated to `aligned_vec` / `DISPATCH_ALIGNED_VEC_SIZE_NO_VEC2` / `sycl::group_barrier` / `scalar_t`, eliminated `device_sampling_from_prob` SLM atomics, added XOR-swizzled SLM (`32 KiB` exact) + round-0 ballot/plain `+=` (`top_k_renorm` **1.245x** geomean / up to **1.68x**, `top_p_renorm` **1.059x** geomean / up to **1.13x**).
   - **`[9c]` HyperConnection (HC / MHC)** (local branch `refactor/unify-hyperconnection`): Consolidated 5 pure-SYCL TUs (`HCPost`, `HCSplitSinkhorn`, `HCHead`, `HCPreFuse`, `MHCFusedPostPre`) into `HyperConnection.cpp` (`476.7 → 297.3 KiB` unstripped, **-37.6%**), migrated 12 `sycl::vec::load/store` sites to `aligned_vec`, reduced `FusedHCHead` SLM `5,136 → 176 B` (**-96.6%**), `hc_post` **1.43x–1.46x speedup**.
   - **Repo-wide cleanup tail**: Remove remaining `OP-1` `.item()` in `EmbeddingLoraAFwd.cpp`, uncached `getDeviceProperties` calls, and manual `CUTLASS_SYCL_PROFILING_ENABLED` blocks.

---

### Stage 2: GEMM / MLA / LoRA Deduplication & Bundling (Medium Effort; `-4` to `-6 MiB` + Faster Builds)

1. **MoE Grouped GEMM Deduplication** (**5.15 MiB stripped / 1,206 kernels / 10.1% of compile time**)
   - **Low-risk win**: In `src/GroupGemmXe20.cmake`, `fuse_act=false` is currently instantiated 4 times across `foreach(act_type 0 1 2 3)` even though activation is disabled. Deduplicating this alone cuts **~30%–40%** of `GroupGemmXe20_inst` instances and compile time (from 6,432 s).
   - Evaluate making `with_bias` a runtime branch and auditing whether `fp16` paths in `GroupGemmW4A16Xe20` are required AOT.
2. **MLA Instantiation Audit** (**4.87 MiB stripped / 724 kernels / 5.5% of compile time**)
   - Audit `MlaDecodeXe20.cmake` (`half/bf16 × page_size(16,32,64,128) × Q_TILE(1,8)`) and `MlaSparseDecodeXe20.cmake` (making `HAS_ATTN_SINK` runtime cuts sparse decode instances in half).
   - Evaluate offloading cold `page_size` / `half` variants to the existing `mla_jit.cpp` path.
3. **LoRA Fragmented `.so` Bundling** (**1.32 MiB / 15 `.so` files**)
   - Add `chunked_sgmv_lora_expand/shrink`, `gate_up_lora_b`, and `qkv_lora_b` prefixes to `SGL_XE20_BUNDLE_PREFIXES` in `src/BuildOnLinux.cmake` so linker COMDAT folding deduplicates host scaffolding with zero kernel code changes.

---

### Stage 3: FMHA Overhaul (Decisive Lever; Target: `-70` to `-110 MiB` + 60%+ Faster Builds)

FMHA accounts for **76.9% of stripped `.so` size (131.56 MiB)** and **80.0% of compile time**. Reducing the single-arch wheel from `67 MiB` to `20–30 MiB` (and keeping dual-arch fat wheels compact) requires tackling FMHA directly:

1. **Runtime-ize inner template axes**: Evaluate converting low-frequency / grid-uniform template flags (`LocalMask`, `return_softmax_lse`, `Softcap`, `Sink`, `RelBias`) into runtime branches or a smaller fast/general split (**50%–75% kernel reduction**).
2. **Evaluate unifying `decode_page` (42.37 MiB) and `split_decode_page` (59.46 MiB)**: Together these two libraries consume **59.5%** of the entire wheel; benchmark whether a unified path (with `num_splits == 1` fast path) can replace maintaining two full Cartesian products.
3. **Hybrid AOT + Runtime-JIT**: Leverage the existing `src/jit/fmha_jit.cpp` infrastructure — compile only hot production shapes AOT (e.g., `bf16`, `head_dim ∈ {64, 128, 256}`, `page_size = 64`, `QG ∈ {1, 4, 8}`) and fall back to cached Runtime-JIT for cold combinations (`fp16`, `head_dim ∈ {72, 80, 96, 192, 512}`, `e5m2`, `nopage`, `alibi/rel_bias`, `LSE`).

---

## Projected Impact Summary

| Milestone | Scope | Projected Stripped `.so` | Projected Single-Arch `.whl` (zip) |
|---|---|---:|---:|
| **Baseline (`791c267`)** | All 116 `.so` targets | `171.12 MiB` | `~67 MiB` |
| **After Stage 1** | `[2/N]`–`[10/N]` all merged | `~151–154 MiB` (non-FMHA halved) | `~59–60 MiB` |
| **After Stage 2** | + GEMM dedup / MLA pruning / LoRA bundling | `~146–150 MiB` (faster builds) | `~56–58 MiB` |
| **After Stage 3** | + FMHA template pruning / Hybrid AOT+JIT | **`~40–75 MiB`** (-60%+ build time) | **`~18–30 MiB`** |

---

## Verification & Quality Bar (Per PR)

- Record before/after `.so` size (unstripped & stripped) and `readelf -p .tgtsym` kernel count.
- Pass all targeted `tests/test_*.py` suites, plus boundary, rejected-dtype, and `torch.xpu.XPUGraph` capture/replay tests.
- Run before/after A/B benchmarks (`benchmark/bench_*.py`) on Intel XPU (no regressions; report speedups).
- Pass `scan_op_rules.py --diff main`, `scan_stride_overflow.py --diff main`, and `pre-commit run --all-files`.
