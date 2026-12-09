---
layout: post
title: Learning to Subtract in the Era of Vibe Coding
permalink: /posts/sgl-xpu-kernel-refactor.html
description: "SGL XPU Kernel Refactor: simplifying dtype/vec dispatch, unifying Activation and RMSNorm kernels, shrinking AOT .so size by 16.6x, and eliminating GPU integer division on Intel Xe2"
eyebrow: Systems · XPU Kernels · Engineering Craft
category: XPU Kernels
tags:
  - sycl
  - xpu
  - xe2
  - sglang
  - rmsnorm
  - refactor
date: 2026-12-09
meta: sgl-kernel-xpu · SYCL · Intel Xe2 (Arc Pro B60)
tagline: >-
  SGL XPU Kernel Refactor — in an era where AI-assisted coding makes writing new code
  nearly free, long-term library quality is decided by subtraction: collapsing orthogonal
  template axes, pruning unreachable instantiations, and taking hardware-unfriendly
  integer division off the GPU.
---

> **Web Slides (PPT version):** [Open the interactive Web Slides (SGL XPU Kernel Refactor)](./sgl-xpu-kernel-refactor-slides.html)

## Introduction: "Code Inflation" in the Era of Vibe Coding

In the era of AI-assisted coding (Vibe Coding), porting a kernel from CUDA/Triton or adding a new fused op is fast. Without disciplined architectural convergence, however, a GPU kernel library quickly suffers from **code inflation**:

1. **Cartesian product of templates**: every op writes its own dtype / bool / vector-size dispatch, instantiating combinations that never occur in real models (e.g., `fp16` input with `bf16` or `fp64` weights, or `fp32` with `vec_size = 16`).
2. **Fragmented infrastructure**: `aligned_vec` structs get duplicated across AOT and JIT headers; vector-width selection (pointer alignment + outer strides + inner dim) is hand-rolled per `.cpp` file, causing subtle bugs on strided tensors; uncached `dpcpp*` runtime device queries sit on host-bound decode paths.
3. **Copy-paste ops and `.so` bloat**: closely related ops (such as 4 activation kernels or 4 RMSNorm variants) live in separate files or class hierarchies. Every redundant template axis multiplies AOT `.so` binary size, peak compile RSS, and CI build time.
4. **Local patches masking root causes**: to work around a generic-path bottleneck (such as 4 integer divisions per work-item to decode 4D row offsets on GPU), a single op gets a bespoke `FastRowTag` 2D contiguous fast path while the other variants and 3D/4D paths keep paying the penalty.

Recently, I carried out a subtraction-focused refactor across [`sgl-project/sgl-kernel-xpu`](https://github.com/sgl-project/sgl-kernel-xpu), using the commit right before [`#609`](https://github.com/sgl-project/sgl-kernel-xpu/pull/609) (`51c2527`) as the baseline:

| Stage | PR / Branch | Core Subtraction | Status |
|---|---|---|---|
| **Baseline** | `51c2527` (before `#609`) | Per-op dispatch macros, uncached device queries, legacy `Norm.h`/`RMSNorm.cpp` | Baseline |
| **Step 1** | [`#609`](https://github.com/sgl-project/sgl-kernel-xpu/pull/609) | Unified dtype / bool / vec_size dispatch; constrained RMSNorm weight types; eliminated implicit-return macros | Merged |
| **Step 2** | [`#615`](https://github.com/sgl-project/sgl-kernel-xpu/pull/615) | Unified tensor validation (`CHECK_INPUT` / `CHECK_ALIGNMENT`), profiling helpers, and cached env flags | Merged |
| **Step 3** | [`#634`](https://github.com/sgl-project/sgl-kernel-xpu/pull/634) | Shared AOT/JIT `aligned_vec.h`, unified `VecUtils.h` (`get_vec_size`), per-`.so` cached `Device.h` | Merged |
| **Step 4** | [`#652`](https://github.com/sgl-project/sgl-kernel-xpu/pull/652) | `DISPATCH_ALIGNED_VEC_SIZE(MAX_VEC, VEC, ...)` with compile-time `if constexpr` width pruning | Open |
| **Step 5a** | `refactor/unify-activation-kernels` | Merged 4 standalone Activation `.cpp` / `.so` targets into `src/sycl/Activation.cpp` | Branch |
| **Step 5b** | `refactor/unify-norm` | 4-in-1 `RMSNormKernel`, runtime `weight_offset`, `ITERS` bucketing, `nd_range<3>` eliminating integer div | Branch |

This post walks through four themes — **a) dtype dispatch simplification**, **b) vector-size dispatch simplification**, **c) Activation & Norm unification**, and **d) multi-dimensional tensor support with zero GPU integer division** — followed by per-stage `.so` binary measurements, **Intel Arc Pro B60 (Xe2)** benchmarks, and collateral bugs caught along the way.

---

## 1. Simplifying Dtype Dispatch (`#609`)

### Before: Nested Macros, Implicit Control Flow, and Cartesian Products

Before `#609`, `src/sycl/Utils.h` and individual kernel files had three recurring problems:

1. **Custom `SYCL_DISPATCH_*` with implicit control flow**: `SYCL_DISPATCH_FLOATING_TYPES` executed `return __VA_ARGS__()` directly inside a `switch`, silently returning from the enclosing function and skipping any code placed after the macro (such as profiling timers).
2. **Duplicated ATen-to-SYCL type mapping**: nearly every kernel repeated its own `ToSyclElementType` or `std::conditional<std::is_same<scalar_t, at::Half>::value, sycl::half, sycl::ext::oneapi::bfloat16>::type`.
3. **Unreachable dtype combinations**: in `RMSNorm.cpp`, input and weight independently dispatched over `{Double, Float, Half, BFloat16}`, producing **`4 × 4 = 16` template instantiations** even though real models never pair `fp16` inputs with `bf16` or `fp64` weights.

```cpp
// Before (pre-#609): src/sycl/RMSNorm.cpp
SYCL_DISPATCH_FLOATING_TYPES(
    at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(), "RMSNormKernelImpl", [&]() {
      SYCL_DISPATCH_WEIGHT_TYPES(
          at::ScalarType::Half, at::ScalarType::BFloat16, weight_.scalar_type(), "RMSNormKernelImpl", [&]() {
            RMSNormKernelImplInternal<scalar_t, weight_t>(...);
          });
    });

// Before (pre-#609): src/sycl/per_token_quant_fp8.cpp
AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "sgl_per_token_quant_fp8", [&] {
  using sycl_scalar_t = typename std::
      conditional<std::is_same<scalar_t, at::Half>::value, sycl::half, sycl::ext::oneapi::bfloat16>::type;
  LAUNCH_FOR_VEC(sycl_scalar_t, cutlass::float_e4m3_t);
});
```

### After: Orthogonal Helpers + Constrained Weight Set

`#609` separated ATen dispatch from SYCL type mapping in `src/sycl/Utils.h` and wrapped every macro in an IIFE lambda so callback returns stay strictly local:

- **`sycl_type_t<T>`**: single template specialization mapping `at::Half -> sycl::half` and `at::BFloat16 -> sycl::ext::oneapi::bfloat16`.
- **`AT_DISPATCH_FLOATING_TYPES_V2`** (FP32/FP16/BF16) and **`SYCL_DISPATCH_FLOATING_TYPES_V1 / V2 / V3`** (FP16+BF16, FP32+FP16+BF16, and FP64+FP32+FP16+BF16 respectively), so each kernel only instantiates the exact dtype set it supports.
- **`AT_DISPATCH_WEIGHT_TYPES(INPUT_T, TYPE, NAME, ...)`**: constrains `weight_t` to either `INPUT_T` or `float`, rejecting everything else with `TORCH_CHECK`. This alone cut RMSNorm's input×weight pairs from **16 down to 7** (and later to **5** in `refactor/unify-norm` once `fp64` was dropped via `V2`).
- **`SGL_DISPATCH_BOOL / BOOL2 / BOOL3`**: replaced scattered per-file `AT_DISPATCH_BOOL*` macros.

```cpp
// After (#609): src/sycl/Utils.h
template <typename T> struct sycl_type { using type = T; };
template <> struct sycl_type<at::Half> { using type = sycl::half; };
template <> struct sycl_type<at::BFloat16> { using type = sycl::ext::oneapi::bfloat16; };
template <typename T> using sycl_type_t = typename sycl_type<T>::type;

#define AT_DISPATCH_FLOATING_TYPES_V2(TYPE, NAME, ...) \
  AT_DISPATCH_V2(TYPE, NAME, AT_WRAP(__VA_ARGS__), at::kFloat, at::kHalf, at::kBFloat16)

#define AT_DISPATCH_WEIGHT_TYPES(INPUT_T, TYPE, NAME, ...)                                                            \
  [&]() -> decltype(auto) {                                                                                           \
    const auto _weight_type = TYPE;                                                                                   \
    if (_weight_type == c10::CppTypeToScalarType<INPUT_T>::value) {                                                   \
      using weight_t = INPUT_T;                                                                                       \
      return (__VA_ARGS__)();                                                                                         \
    }                                                                                                                 \
    TORCH_CHECK(                                                                                                      \
        _weight_type == at::kFloat, NAME, ": weight dtype must match input dtype or be float32, got ", _weight_type); \
    using weight_t = float;                                                                                           \
    return (__VA_ARGS__)();                                                                                           \
  }()
```

Call sites become direct and self-documenting:

```cpp
// After: RMSNorm entry constrains weight_t to {input_t, float}
AT_DISPATCH_FLOATING_TYPES_V2(x.scalar_type(), kOpName, [&]() {
  using input_t = scalar_t;
  AT_DISPATCH_WEIGHT_TYPES(input_t, weight.scalar_type(), kOpName, [&]() {
    ...
  });
});

// After: SYCL kernels reuse SYCL_DISPATCH_FLOATING_TYPES_V1 directly
SYCL_DISPATCH_FLOATING_TYPES_V1(input.scalar_type(), "sgl_per_token_quant_fp8", [&] {
  ...
});
```

`#609` alone touched 55 files (`+805 / -1365`) and dropped `libsgl-ops-sycl-RMSNorm.so` from **22.36 MB to 9.87 MB (-55.9%)**.

---

## 2. Simplifying Vector-Size Dispatch (`#609` → `#634` → `#652`)

Vectorized memory access is essential for bandwidth-bound SYCL kernels, yet two distinct concerns — **selecting** the vector width and **instantiating** it — had grown needlessly tangled.

### 1. Unifying `aligned_vec`, Width Selection, and Cached Device Queries (`#634`)

Before `#634`:
- AOT (`Utils.h`), JIT (`memory.hpp`), and individual kernels each defined their own aligned vector structs;
- Width selection lived in `MemoryAccess.h` and ad-hoc per-op helpers (such as `pickVecSizeForRow` in `FusedQKNormRope.cpp`), inconsistently checking outer strides on higher-rank tensors;
- Hot paths like `NormConfig` called uncached legacy IPEX-style `dpcpp*` runtime queries on every launch, forcing `Norm.h` to hand-roll `static thread_local` caches.

`#634` consolidated all three:
1. **`include/sgl_kernel/aligned_vec.h`**: a single `aligned_vec<T, N>` (with layout `static_assert`) shared by both AOT and JIT kernels and installed into the wheel.
2. **`src/sycl/VecUtils.h`**: defines compile-time `kArchMaxVecBytes = 16` (128-bit LSC load/store width), `max_vec_size<T>()`, and a single `get_vec_size(max_vec, {t1, t2, ...}, has_tail)` that checks innermost contiguity, base-pointer alignment, outer-stride alignment, and inner-dim divisibility in one place.
3. **`src/sycl/Device.h`**: replaces all uncached `dpcpp*` helpers with `device_*` / `get_current_queue` / `current_device_id` backed by a thread-safe per-`.so` `static const std::vector<DeviceInfo>` initialized once on first use — shrinking `Utils.h` from 434 lines down to 240 lines.

### 2. Compile-Time Pruning of Unreachable `VEC_SIZE` Instantiations (`#652`)

Even after `#609` replaced hand-written `switch (vec_size)` blocks with `SGL_DISPATCH_VEC_SIZE` / `SGL_DISPATCH_VEC_SIZE_SET`, a hidden binary-size tax remained: **hardcoding width lists like `(1, 2, 4, 8, 16)` or `(1, 2, 4, 8)` forces the compiler to instantiate dead kernel templates for wider element types**.

Under the 16-byte `kArchMaxVecBytes` limit:
- `fp16` / `bf16` (2B): `max_vec_size = 8`, so `VEC_SIZE = 16` is unreachable;
- `fp32` (4B): `max_vec_size = 4`, so `VEC_SIZE = 8, 16` are unreachable;
- `fp64` (8B): `max_vec_size = 2`, so `VEC_SIZE = 4, 8, 16` are unreachable.

`#652` replaced `SGL_DISPATCH_VEC_SIZE`, `SGL_DISPATCH_VEC_SIZE_SET`, and manual switches (e.g., in `IndexedModulation.cpp`) with a single `if constexpr` macro `DISPATCH_ALIGNED_VEC_SIZE(MAX_VEC, VEC, ...)`:

```cpp
// Before (#609): fixed width set still instantiates VEC=8 for fp32 and VEC=4,8 for fp64
SGL_DISPATCH_VEC_SIZE_SET(vec_size, (1, 2, 4, 8), [&] {
  dispatch_rmsnorm_no_rstd_iters<scalar_t, weight_t, VEC_SIZE>(iters, norm, config);
});

// Before (IndexedModulation.cpp): duplicated manual switch boilerplate
#define VEC_LAUNCH(N) case N: { IndexedScaleShiftBf16Kernel<index_t, N> ...; break; }
switch (vec_size) { VEC_LAUNCH(1); VEC_LAUNCH(2); VEC_LAUNCH(4); VEC_LAUNCH(8); ... }
```

```cpp
// After (#652): src/sycl/Utils.h — prunes widths > MAX_VEC at compile time
#define _SGL_DISPATCH_VEC_CASE(W, ...)   \
  if constexpr (_max_vec >= (W)) {       \
    if (_vec == (W)) {                   \
      constexpr uint32_t VEC_SIZE = (W); \
      return (__VA_ARGS__)();            \
    }                                    \
  }

#define DISPATCH_ALIGNED_VEC_SIZE(MAX_VEC, VEC, ...)                                      \
  [&] {                                                                                   \
    constexpr uint32_t _max_vec = (MAX_VEC);                                              \
    const auto _vec = (VEC);                                                              \
    _SGL_DISPATCH_VEC_CASE(16, __VA_ARGS__)                                               \
    _SGL_DISPATCH_VEC_CASE(8, __VA_ARGS__)                                                \
    _SGL_DISPATCH_VEC_CASE(4, __VA_ARGS__)                                                \
    _SGL_DISPATCH_VEC_CASE(2, __VA_ARGS__)                                                \
    _SGL_DISPATCH_VEC_CASE(1, __VA_ARGS__)                                                \
    TORCH_CHECK(false, "Unsupported vector size: ", _vec, " (max_vec = ", _max_vec, ")"); \
  }()

// Call site: bound directly to compile-time max_vec_size<scalar_t>()
DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<scalar_t>(), vec_size, [&] {
  dispatch_rmsnorm_no_rstd_iters<scalar_t, weight_t, VEC_SIZE>(iters, norm, config);
});
```

With zero runtime overhead, `RMSNorm.so` dropped another **-17.6%** from `9.87 MB` (`#634`) to **`8.13 MB`**.

### 3. Bonus Catch: Fixing an FP32 `vec_size = 8` Performance Trap (`ScaleResidualNormScaleShift.cpp`)

Aligning every call site to `kArchMaxVecBytes = 16` in `#652` also exposed a real performance bug:

`src/sycl/ScaleResidualNormScaleShift.cpp` (the fused Diffusion DiT op `fused_scale_residual_norm_scale_shift`) previously **hardcoded `8`** as the `get_vec_size` cap instead of deriving it from `x.element_size()`:

```cpp
// Before (pre-#652): src/sycl/ScaleResidualNormScaleShift.cpp
// Hardcoded cap = 8 dispatched aligned FP32 (4B) inputs to vec_size = 8 (32B/work-item)
const int32_t vec_size =
    get_vec_size(8, {out, residual_output, residual, x, gate, weight_flat, bias_flat, scale_flat, shift_flat});
...
SGL_DISPATCH_VEC_SIZE_SET(a.vec_size, (1, 2, 4, 8), [&] { ... });
```

```cpp
// After (#652): honor the 16B architectural limit (FP32 -> max_vec = 4) and prune VEC=8
const int32_t vec_size = get_vec_size(
    max_vec_size_for_bytes(x.element_size()),
    {out, residual_output, residual, x, gate, weight_flat, bias_flat, scale_flat, shift_flat});
...
DISPATCH_ALIGNED_VEC_SIZE(max_vec_size<T>(), a.vec_size, [&] { ... });
```

**Why is `vec_size = 4` much faster than `vec_size = 8` for FP32?**
- On Intel Xe2 (Arc Pro B60), the optimal per-work-item LSC wide load/store width is **128-bit (16 bytes, `kArchMaxVecBytes = 16`)** — i.e., `4 × float32`.
- Requesting `aligned_vec<float, 8>` (32 bytes / 256-bit) exceeds single-instruction width, splitting memory transactions and inflating per-thread register pressure. Effective bandwidth stalled at **~265–282 GB/s**.
- Capping FP32 at `vec_size = 4` lifted effective bandwidth to **~393–434 GB/s** on Intel Arc Pro B60 (`python benchmark/bench_scale_residual_norm_scale_shift.py --dtypes float32 --hidden-sizes 1536 3072 5120 8192`), delivering **1.35×–1.67×** speedup across all Diffusion DiT shapes while also eliminating the FP32 `VEC = 8` AOT instantiation:

| Diffusion DiT Shape (`seq_len`, `hidden`, `fp32`) | Before `vec=8`<br>Time (ms) / BW (GB/s) | After `vec=4`<br>Time (ms) / BW (GB/s) | Speedup |
|---|---:|---:|---:|
| `(1024, 1536)` (Wan2.1-1.3B) | 0.0970 / 259.4 | **0.0580 / 433.7** | **1.67×** |
| `(1024, 3072)` (FLUX) | 0.1786 / 281.8 | **0.1220 / 412.5** | **1.46×** |
| `(1024, 5120)` (Wan2.2-A14B) | 0.3030 / 276.9 | **0.2078 / 403.8** | **1.46×** |
| `(1024, 8192)` | 0.4941 / 271.7 | **0.3647 / 368.0** | **1.35×** |
| `(8192, 3072)` | 1.5118 / 266.3 | **1.0169 / 396.0** | **1.49×** |
| `(8192, 5120)` | 2.5277 / 265.5 | **1.7024 / 394.2** | **1.48×** |
| `(32760, 1536)` (Wan 720p) | 3.0369 / 265.1 | **2.0182 / 398.9** | **1.50×** |
| `(32760, 5120)` | 10.1456 / 264.5 | **6.8190 / 393.6** | **1.49×** |
| `(32760, 8192)` | 16.2116 / 264.9 | **10.9231 / 393.1** | **1.48×** |

Replacing scattered magic numbers (like `8`) with a single architectural contract (`kArchMaxVecBytes = 16`) simultaneously shrinks `.so` size and catches silent performance regressions.

---

## 3. Unifying Kernel Families: Activation & RMSNorm

With shared dispatch infrastructure in place, the next two refactors tackled duplication inside kernel families.

### 1. Activation Refactor (`refactor/unify-activation-kernels`)

On `main`, elementwise activations were split across 4 separate `.cpp` files and 4 separate `.so` targets:
- `TripleOps.cpp` (`silu_and_mul`, `gelu_tanh_and_mul`, `gelu_and_mul` — 303 lines)
- `SiluAndMulClamp.cpp` (164 lines)
- `SigmoidMul.cpp` (135 lines)
- `SwigluAlphaLimit.cpp` (217 lines)

The first two shared the exact same vectorized `*_and_mul` loop skeleton, differing only in the per-element math. `refactor/unify-activation-kernels` consolidated all 4 files (**819 lines**, 4 `.so` binaries totaling **803,640 B**) into a single **`src/sycl/Activation.cpp` (454 lines)**:
- `enum class ActivationKind` + `template <ActivationKind Kind> struct ActivationOp` encapsulates the math and profiling FLOPs;
- `ActivationAndMulKernel<scalar_t, Kind, N>` + `launch_activation_and_mul<Kind>` serves all four `*_and_mul*` ops;
- Binary footprint drops from 4 `.so` files (`803,640 B`) to 1 `libsgl-ops-sycl-Activation.so` (**`553,744 B`, -31.1%**).

### 2. Norm Refactor (`refactor/unify-norm`)

`src/sycl/RMSNorm.cpp` saw the largest single-file reduction in the series: source shrunk from **1,196 lines to 516 lines (-56.9%)** via four cuts:

1. **Four kernels collapsed into one `RMSNormKernel`**:
   Previously, `RMSNormNoRstdForward`, `GemmaRMSNormNoRstdForward`, `AddNoRstdForward` (template mixin inheritance), `GemmaAddRMSNormNoRstdForward`, `RMSNormNoRstdKernelFunctor`, and the bespoke `FastRowTag` launcher formed a deep hierarchy. Now all four ops share:
   ```cpp
   template <typename scalar_t, typename weight_t, int vec_size, int ITERS, bool AddResidual, bool CacheInputs>
   struct RMSNormKernel { ... };
   ```
   dispatched through `NormOp<Kind>` traits in `launch_norm<Kind>(x, aux, weight, eps)`.
2. **`weight_offset` moved from a compile-time class hierarchy to a runtime scalar**:
   Gemma RMSNorm differs from standard RMSNorm only by multiplying `(gamma + 1.0)` instead of `(gamma + 0.0)`. Making `weight_offset` a runtime scalar (`0.0` vs `1.0`) cuts AOT kernel instantiations in **half** at negligible register-ALU cost.
3. **`ITERS` register-cache buckets reduced from 9 to 4**:
   During the reduction pass, inputs are cached in `vec_t reg[ITERS]` to avoid re-reading global memory. Previously, `ITERS = 1, 2, 3, 4, 5, 6, 7, 8` plus `uncached` were all instantiated separately (9 variants). We first narrowed to `{1, 2, 4, 8} + uncached`, then dropped the rarely-hit `ITERS = 2` bucket (`d935c3b`) to keep `{1, 4, 8} + uncached` — deleting those two lines alone shaved another **17.6%** off `.so` size (`1.64 MB -> 1.35 MB`).
4. **Removed the `fused_add_rmsnorm`-only `FastRowTag` bypass**:
   Instead of maintaining a special 2D-only fast path for one of the four ops, eliminating the underlying GPU integer-division bottleneck makes the single unified path fast for all four ops — and automatically gives `fused_add_rmsnorm` and `gemma_fused_add_rmsnorm` native 2D/3D/4D non-contiguous tensor support.

---

## 4. Multi-Dimensional Tensor Support & Eliminating GPU Integer Division

In LLM serving, RMSNorm frequently runs on **3D / 4D non-contiguous views** (for example, per-head Q/K slices of a packed QKV buffer `[batch, seq, heads, head_dim]`).

### Before: `RowStrides` + 4 Integer Div/Mod Instructions per Work-Item

In the baseline kernel, a 1D `sycl::nd_range<1>` assigned each workgroup a flattened row index `row`, then reconstructed `(outer, inner0, inner1)` on the GPU via `compute_row_offset`:

```cpp
// Before (baseline): src/sycl/RMSNorm.cpp
template <typename index_t>
static inline index_t compute_row_offset(
    index_t row,
    index_t batch_stride,
    index_t inner0_size, index_t inner0_stride,
    index_t inner1_size, index_t inner1_stride) {
  index_t combined_inner = inner0_size * inner1_size;
  index_t outer_idx = row / combined_inner;
  index_t rem       = row % combined_inner;
  index_t inner0_idx = rem / inner1_size;
  index_t inner1_idx = rem % inner1_size;
  return outer_idx * batch_stride + inner0_idx * inner0_stride + inner1_idx * inner1_stride;
}
```

The hardware problem: **Intel Xe GPUs have no hardware integer divider.** Every `/` and `%` compiles into a multi-instruction software emulation sequence — and `rmsnorm`, `gemma_rmsnorm`, and `gemma_fused_add_rmsnorm` executed all four on every call, even for plain 2D or contiguous 3D inputs.

### After: `RowLayout` + Native `sycl::nd_range<3>`, Zero Integer Division

`refactor/unify-norm` delegates dimension decomposition directly to the **SYCL 3D grid scheduler** via `RowLayout` + `RowParams`:

- **Flattenable leading dims** (2D, or contiguous leading dims in 3D/4D): folded on the host into `(rows, 1, 1)` with `stride1 = stride2 = 0`.
- **Non-contiguous 3D/4D views** (e.g., QKV slices): mapped directly to a 3D grid `(d0, d1, d2)` with `(stride0, stride1, stride2)`.
- **Zero integer division on device**: each workgroup reads `item.get_group(0/1/2)` and computes row offsets with pure `int64_t` multiply-adds:

```cpp
// After (refactor/unify-norm): src/sycl/RMSNorm.cpp
struct RowParams {
  int64_t plane;
  int64_t in_stride0, in_stride1, in_stride2;
  int64_t aux_stride0, aux_stride1, aux_stride2;
};

// Host: fold 2D / flattenable 3D & 4D to (rows, 1, 1); otherwise map (d0, d1, d2)
if (is_flat(input) && is_flat(aux)) {
  return {rows, 1, 1, {plane, input.stride(ndim - 2), 0, 0, aux.stride(ndim - 2), 0, 0}};
}
return {d0, d1, d2, {plane, input.stride(0), input.stride(1), in_s2, aux.stride(0), aux.stride(1), aux_s2}};

// Device (sycl::nd_item<3>): zero integer division, pure int64 multiply-add
const int64_t d0 = static_cast<int64_t>(item.get_group(0));
const int64_t d1 = static_cast<int64_t>(item.get_group(1));
const int64_t d2 = static_cast<int64_t>(item.get_group(2));
const int64_t x_off   = d0 * params.in_stride0  + d1 * params.in_stride1  + d2 * params.in_stride2;
const int64_t aux_off = d0 * params.aux_stride0 + d1 * params.aux_stride1 + d2 * params.aux_stride2;
```

The code is shorter, cleaner, and gives all four RMSNorm ops native 2D/3D/4D strided support for free.

---

## 5. `.so` Binary Size Evolution (Case Study: RMSNorm)

Rebuilding `libsgl-ops-sycl-RMSNorm.so` at each milestone with the exact same toolchain (oneAPI 2026.0 `icpx`, Release, `DPCPP_SYCL_TARGET=bmg`, `USE_SYCL_JIT=OFF`):

| Milestone | Commit / Branch | `RMSNorm.cpp` LOC | `.so` Size (Bytes) | `.so` Size (MiB) | `.text` Section | Step Delta | Cumulative |
|---|---|---:|---:|---:|---:|---:|---:|
| **0. Base (before `#609`)** | `51c2527` | 1,196 | 22,361,096 | 21.33 MiB | 13,149,594 | — | — |
| **1. `#609` (dtype/bool/vec dispatch)** | `05241ce` | 1,172 | 9,870,128 | 9.41 MiB | 5,845,890 | **-55.9%** | -55.9% |
| **2. `#615` (checks/utils/profiling)** | `b51cbc8` | 1,169 | 9,866,400 | 9.41 MiB | 5,843,559 | -0.04% | -55.9% |
| **3. `#634` (`aligned_vec`/`VecUtils`/`Device.h`)** | `8e6995b` | 1,142 | 9,867,608 | 9.41 MiB | 5,848,830 | +0.01% | -55.9% |
| **4. `#652` (`DISPATCH_ALIGNED_VEC_SIZE`)** | `c3ac38e` | 1,142 | 8,126,448 | 7.75 MiB | 4,785,575 | **-17.6%** | -63.7% |
| **5. `unify-norm` v1 (`ITERS {1,2,4,8}`)** | `93d2739` | 518 | 1,638,680 | 1.56 MiB | 1,014,381 | **-83.4%** (vs `#634`) | -92.7% |
| **6. `unify-norm` v2 (`ITERS {1,4,8}`)** | `d935c3b` | 516 | 1,350,224 | **1.29 MiB** | 839,377 | **-17.6%** (vs `93d2739`) | **-94.0% (16.6×)** |

Each major drop maps to a clear structural cut:
1. **`#609` (-55.9%)**: `AT_DISPATCH_WEIGHT_TYPES` collapsed input×weight pairs from 16 to 7;
2. **`#652` (-17.6%)**: `DISPATCH_ALIGNED_VEC_SIZE` pruned dead `VEC=8` (`fp32`) and `VEC=4,8` (`fp64`) instantiations via `if constexpr`;
3. **`unify-norm` (`93d2739`, -83.4%)**: 4-in-1 kernel + runtime `weight_offset` halving Gemma binaries + `V2` dropping `fp64` + `ITERS` reduced from 9 to 5 + removing `FastRowTag` duplicates;
4. **`unify-norm` (`d935c3b`, -17.6%)**: dropping the rarely-hit `ITERS = 2` bucket brings the binary from **22.36 MB down to 1.35 MB — a 16.6× reduction**.

> Likewise, `refactor/unify-activation-kernels` shrank the 4 Activation `.so` targets (`TripleOps` 404 KB + `SiluAndMulClamp` 153 KB + `SigmoidMul` 130 KB + `SwigluAlphaLimit` 117 KB = `803,640 B`) into a single `libsgl-ops-sycl-Activation.so` of `553,744 B` (**-31.1%**).

---

## 6. Performance Comparison & Root-Cause Analysis (Intel Arc Pro B60)

Measured on **Intel Arc Pro B60 Graphics (Xe2)** by swapping only `libsgl-ops-sycl-RMSNorm.so` in an isolated package view (verified via `/proc/self/maps`, with all 1,603 tests in `tests/test_norm.py` passing). Both **wall time** (median via `triton.testing.do_bench`, capturing host launch + device) and **device time** (XPU kernel self-time via `torch.profiler`) are reported in `bfloat16`:

### 1. `rmsnorm` (2D and Contiguous / Non-Contiguous 3D & 4D)

| Shape (`bf16`) | Base `51c2527`<br>Wall / Dev (us) | `#634` `8e6995b`<br>Wall / Dev (us) | `#652` `c3ac38e`<br>Wall / Dev (us) | `unify-norm` `d935c3b`<br>Wall / Dev (us) | Speedup (vs Base)<br>Wall / Dev |
|---|---:|---:|---:|---:|---:|
| `2D 1×2048` (decode) | 7.03 / 2.25 | 5.49 / 2.24 | 6.25 / 1.67 | **4.43 / 1.75** | **1.59× / 1.29×** |
| `2D 16×2048` | 5.52 / 1.63 | 5.62 / 1.66 | 5.47 / 1.66 | **5.21 / 1.34** | **1.06× / 1.22×** |
| `2D 128×2048` | 7.60 / 3.14 | 7.66 / 3.21 | 7.60 / 3.14 | **6.98 / 2.57** | **1.09× / 1.22×** |
| `2D 1024×2048` | 20.89 / 12.68 | 20.94 / 10.03 | 20.94 / 12.33 | **20.00 / 8.55** | **1.04× / 1.48×** |
| `2D 2048×2048` | 34.27 / 18.10 | 33.70 / 25.74 | 34.04 / 16.98 | **32.16 / 15.30** | **1.07× / 1.18×** |
| `3D 64×16×128` (strided) | 7.11 / 3.00 | 7.34 / 2.93 | 7.19 / 3.70 | **6.51 / 2.28** | **1.09× / 1.32×** |
| `3D 256×32×128` (strided) | 18.85 / 13.48 | 18.70 / 16.91 | 18.85 / 12.70 | **15.31 / 9.70** | **1.23× / 1.39×** |
| `3D 512×32×128` (strided) | 32.19 / 33.37 | 32.45 / 23.64 | 32.24 / 29.09 | **25.62 / 21.27** | **1.26× / 1.57×** |
| `4D 8×64×16×128` (contig) | 18.44 / 13.01 | 18.49 / 15.95 | 18.49 / 12.62 | **14.92 / 9.28** | **1.24× / 1.40×** |
| `4D 8×64×16×128` (strided) | 18.96 / 13.64 | 18.96 / 12.71 | 18.80 / 12.97 | **15.42 / 11.88** | **1.23× / 1.15×** |
| `4D 16×128×16×128` (strided) | 59.48 / 53.85 | 59.53 / 59.42 | 59.48 / 48.87 | **46.88 / 33.65** | **1.27× / 1.60×** |
| `3D 1024×16×64` (strided) | 32.14 / 27.15 | 32.24 / 24.84 | 32.19 / 30.73 | **25.21 / 18.24** | **1.27× / 1.49×** |
| `4D 32×32×16×64` (strided) | 32.08 / 24.31 | 32.08 / 24.31 | 32.34 / 24.30 | **24.90 / 21.85** | **1.29× / 1.11×** |

`gemma_rmsnorm` shows the same gains: `1×2048` improves from `7.08 -> 4.48 us` (**1.58×**), `3D 512×32×128 (strided)` from `32.40 -> 25.63 us` (**1.26×**), and `4D 16×128×16×128 (strided)` from `59.84 -> 46.82 us` (**1.28×**).

### 2. `fused_add_rmsnorm` (2D Decode & Prefill) and `ITERS = 2` Control

| Shape (`bf16`) | Base `51c2527`<br>Wall / Dev (us) | `#652` `c3ac38e`<br>Wall / Dev (us) | `unify-norm` (`{1,2,4,8}`)<br>Wall / Dev (us) | `unify-norm` (`{1,4,8}`)<br>Wall / Dev (us) |
|---|---:|---:|---:|---:|
| `1×2048` | 5.00 / 1.35 | 5.05 / 1.26 | 5.16 / 1.34 | 5.18 / 1.33 |
| `20×2048` | 5.26 / 1.36 | 5.26 / 1.72 | 5.31 / 1.77 | 5.37 / 1.43 |
| `128×2048` | 7.81 / 3.06 | 7.86 / 2.48 | 8.07 / 3.48 | 8.15 / 2.86 |
| `1024×2048` | 27.03 / 9.37 | 27.01 / 9.40 | 27.81 / 10.55 | 27.76 / 10.44 |
| `1×8192` | 5.89 / 1.79 | 5.99 / 1.82 | 6.04 / 1.97 | 6.09 / 2.02 |
| `1024×8192` | 133.70 / 158.33 | 133.54 / 158.64 | 134.43 / 158.59 | 134.69 / 160.78 |

### 3. Why the Numbers Move

1. **Why do 3D/4D (and 2D) `rmsnorm` / `gemma_rmsnorm` speed up by 1.23×–1.60×?**
   - **Device side — 4 emulated integer div/mod instructions eliminated**: Xe GPUs lack hardware integer division. Replacing `compute_row_offset` with `nd_range<3>` + `RowParams` reduces offset math to 3 `int64` multiply-adds. On narrow rows (`head_dim = 64 / 128`) where per-row compute is small, eliminating those divisions cuts device time by up to **37%** (`1.60×`).
   - **Host side — thinner launch path**: decode `1×2048` is host-bound; the unified `launch_norm` drops redundant `NormConfig` construction and `std::gcd`, cutting wall time from `7.03 us` to `4.43 us` (**1.59×**).
2. **Why do `#652` and dropping `ITERS = 2` show zero regression?**
   - `#652` only prunes compile-time dead branches (`VEC > max_vec_size<T>()`).
   - Comparing `{1, 2, 4, 8}` vs `{1, 4, 8}` shows wall times within `~0.1 us` (measurement noise) while saving another **17.6%** in `.so` size.
3. **What about the ~1–3% (~0.1–0.7 us) delta on 2D `fused_add_rmsnorm`?**
   - In the baseline, `fused_add_rmsnorm` was the *only* variant with a hand-written `FastRowTag` 1D `uint32_t` fast path. Unifying onto `nd_range<3>` + `int64` offsets + runtime `weight_offset` stays within **96%–99%** on 2D while delivering a **16.6× smaller `.so`** and native **3D/4D strided support** across all four variants.

---

## 7. Collateral Fixes Caught Along the Way (Misc)

Putting dozens of scattered kernels onto shared infrastructure inevitably exposes subtle bugs and hygiene issues that were easy to miss in isolation:

1. **`fused_sigmoid_mul` stopped truncating `sigmoid(gate)` to `bf16/fp16` by default (`refactor/unify-activation-kernels`)**:
   - Previously, the kernel rounded `sigmoid(gate)` down to `scalar_t` before multiplying with `x` (originally to match eager `x * torch.sigmoid(gate)` bit-for-bit), introducing unnecessary precision loss.
   - Now it defaults to full FP32 `x * sigmoid(gate)` with a single cast on store (matching CUDA Triton), and exposes an explicit `round_sigmoid: bool = False` flag for models (e.g., Qwen3-Next) that specifically want bit-exact eager rounding.
2. **Eliminated implicit-return footguns in dispatch macros (`#609`)**:
   - Legacy `SYCL_DISPATCH_*` macros executed `return __VA_ARGS__()` directly inside a `switch`, silently bypassing any post-dispatch logic (such as profiling timers). All new dispatch macros wrap their body in an IIFE lambda so returns stay local.
3. **Fail-fast on invalid vector widths & strided/`[H, 1]` edge cases (`#609` / `#634`)**:
   - Removed silent `default: VEC_SIZE = 1` fallbacks in favor of `TORCH_CHECK(false, ...)`.
   - `get_vec_size` now guards 0D tensors, non-unit innermost strides, and outer-stride alignment; logically 1D parameters reshaped to `[H, 1]` are flattened before width selection so they are no longer silently downgraded to scalar loads.
4. **Cached hot-path `std::getenv` and fixed a cross-DSO `std::call_once` segfault (`#615` / `#634`)**:
   - `xe_fmha_fwd_prefill_runner.hpp` previously called `std::getenv("FMHA_SCORE_WS_VERBOSE")` on every launch; it now caches once via `static const bool`.
   - In a multi-`.so` layout, an `inline` header function using `std::call_once` segfaulted across DSO boundaries; switching `Device.h` to C++11 thread-safe `static const std::vector<DeviceInfo>` fixed it cleanly and added out-of-range `device_id` checks (`tests/test_device.py`).
5. **Pruned dead `VEC = 1, 2, 16` instantiations in `per_token_quant_fp8` (`#652`)**:
   - Entry already enforces `hidden_dim % 4 == 0` on `fp16/bf16`, meaning runtime `vec_size` is guaranteed to be `4` or `8`. Guarding with `if constexpr (VEC_SIZE >= 4)` cut `libsgl-ops-sycl-per_token_quant_fp8.so` from `293 KB` to `188 KB` (**-36.1%**).
6. **Fixed bandwidth math and `.clone()` timing pollution in `bench_jit_rmsnorm.py` (`refactor/unify-norm`)**:
   - The benchmark previously counted 1D `weight` traffic as `batch_size * hidden_size` (~50% bandwidth overestimate) and ran `input_tensor.clone()` *inside* the timed `do_bench` lambda. Both were fixed by using `(2 * batch_size * hidden_size + hidden_size) * bytes_per_element` and pre-allocating `out=output`.
7. **Consolidated validation and profiling boilerplate (`#615`, 69 files, `+1242 / -1996`)**:
   - Overloaded `CHECK_INPUT([dim], [dtype], x)` / `CHECK_ALIGNMENT` / `CHECK_DTYPES` and `SGL_KERNEL_PERF_BEGIN / END / SCOPE` replaced hundreds of lines of copy-pasted checks and manual `GPU_Clock` blocks; `RMSNorm` also gained `at::assert_no_overlap` / `assert_no_partial_overlap` guards.

---

## 8. Closing: Four Rules of Subtraction in the Vibe Coding Era

Looking back across `#609` through `unify-norm`, four practical principles stand out:

1. **Cut orthogonal axes before micro-optimizing**: the real enemy of an AOT GPU library is the Cartesian product `dtype × weight_dtype × vec_size × iters × variant`. If a runtime scalar (`weight_offset`) can express a variation cleanly, do not double your binaries with a class hierarchy.
2. **Prune dead branches with `if constexpr` and centralize contracts**: `DISPATCH_ALIGNED_VEC_SIZE`, `VecUtils.h`, and `Device.h` enforce hardware limits in one place — shrinking binaries and catching silent bugs like FP32 `vec_size = 8` along the way.
3. **Design with the hardware, not around it with local patches**: Intel Xe has no hardware integer divider. Letting SYCL's `nd_range<3>` decompose dimensions is both shorter and faster than hand-rolling a `FastRowTag` patch on a single op.
4. **Verify every subtraction with measurements**: track LOC, `.so` footprint (`22.36 MB -> 1.35 MB`), and both wall and device time on real hardware.

In the era of Vibe Coding, generating working code is cheap. **Knowing what to delete, what to unify, and how to keep complexity inside a small number of clean abstractions is what makes a systems library last.**
