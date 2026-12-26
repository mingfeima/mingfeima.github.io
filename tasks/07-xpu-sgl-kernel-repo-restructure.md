# [XPU] sgl-kernel-xpu: Repository Directory & Multi-Arch Structure Refactor

Systematic directory restructuring and Xe2 / Xe3P organization cleanup for [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) (aligned with the internal Xe3P repo `frameworks.ai.pytorch.sgl-kernel-xpu`).

Core goals:
1. **Domain-First, Arch-Inside Layout**: Eliminate the flat 120+ file dump in `src/sycl/` and unify the 4 conflicting Xe2 / Xe3P organization styles into a single convention.
2. **Smooth Dual-Repo (Public + Internal Xe3P) Evolution**: Ensure an op can move seamlessly between single-arch (public) and dual-arch (internal / future public) without merge conflicts in `torch_extension_sycl.cc` or CMake.
3. **Incremental, Low-Risk Rollout**: Land small, mechanical, pure-`git mv` PRs that avoid conflicts with in-flight refactor PRs (`#658`, `#667`, `#670`, `#674`, `#677`, `#678`).

---

## Current Status & Problems

### 1. `src/` Top-Level Clutter
- **25 `.cmake` files** (`FMHADecodeXe20.cmake`, `GroupGemmXe35.cmake`, `MlaSparsePrefillXe20.cmake`, `*Lora*.cmake`, etc.) are dumped directly under `src/`, mixed with `CMakeLists.txt`, `torch_extension_sycl.cc`, `jit/`, and `sycl/`.
- Root-level utility script `rename_wheels.sh` sits outside `scripts/`.

### 2. `src/sycl/` Flat Explosion & 4 Conflicting Multi-Arch Conventions
Over 120 source/header/template files are flat under `src/sycl/`, with four incompatible ways of handling Xe2 (`xe20` / BMG) vs Xe3P (`xe35` / CRI) across the public and internal repos:
1. **Filename suffix (`*Xe20.cpp` / `*Xe35.cpp`) at root**: e.g. `flash_attentionXe20.cpp` + `flash_attentionXe35.cpp`, `Fp4MqaLogitsXe20.cpp` + `Fp4MqaLogitsXe35.cpp`, `Qwen4HCCombineDownXe35.cpp`.
2. **Asymmetric top-level `src/sycl/xe35/` directory** (no symmetric `xe20/`): holds 11–16 Xe3P GEMM/MoE files while Xe2 counterparts sit at `src/sycl/GroupGemmXe20.cpp`.
3. **Common `.cpp` + arch-specific header at root**: e.g. `FusedQKNormRope.cpp` + `FusedQKNormRopeXe35.h` with `#if SYCL_INTEL_TARGET == 35`.
4. **Fragmentation of a single domain across 4–5 paths**:
   - **GDN**: `gdn_attention.cpp`, `gdn_attn_workspace.cpp`, `gdn_attn/`, `kernels/gdn_attn/`, `src/jit/gdn_jit.cpp`.
   - **MoE / GEMM**: `src/sycl/GroupGemm*.cpp`, `src/sycl/xe35/`, `src/sycl/kernels/moe/{xe20,xe35}/`, `src/sycl/kernels/gemm/xe20/`, `src/GroupGemm*.cmake`.
   - **Naming inconsistency**: `PascalCase` (`RMSNorm.cpp`, `TopKSigMoid.cpp`), `snake_case` (`mla_decode.cpp`), and mixed (`MoE_fused_gate.cpp`).

### 3. `include/sgl_kernel/` Boundary Ambiguity
- `include/sgl_kernel/` mixes **installed public/JIT headers** (`jit_kernel/`, `stage/`, `aligned_vec.h`, explicitly installed into the wheel by top-level `CMakeLists.txt`) with **private single-op implementation headers** (`hisparse/`, only included by `src/sycl/HiSparse.cpp` and never installed).

### 4. Inconsistent Arch-Specific Registration in `torch_extension_sycl.cc`
- Most arch-specific / feature-gated ops are conditionally registered (`#if SYCL_INTEL_TARGET == 20/35`, `#ifdef USE_*`), which 15+ tests and `python/sgl_kernel/nsa.py` rely on via `hasattr(torch.ops.sgl_kernel, ...)`.
- Some newer internal Xe3P ops instead register unconditionally with a `TORCH_CHECK(false, "requires Xe3")` stub, breaking `hasattr` feature probing.
- Because public and internal repos have asymmetric arch coverage (e.g. QSA is Xe2-only in public today, but Xe2 + Xe3P in internal), hardcoding `#if SYCL_INTEL_TARGET == 20` vs unconditional registration causes unnecessary diffs during dual-repo syncs.

### 5. In-Flight PR Constraint (Must Not Break Rebase)
Six active `[Refactor][Perf]` PRs in `sgl-project/sgl-kernel-xpu` delete/consolidate 17+ files under `src/sycl/`:
- `#658` (Norm / RoPE), `#667` (MoE routing / sum), `#670` (Inkling), `#674` (Norm indexed scale-shift), `#677` (Sampling / Renorm), `#678` (Conv1d / GDN).
- Moving files deleted by these PRs before they merge would cause `rename/delete` conflicts. Directory migration must be sequenced around them.

---

## Design Decisions

1. **Keep `src/sycl/` as a dedicated directory** (do not flatten into `src/`):
   - **Compiler boundary**: `src/*.{cc,cpp}` + `src/jit/` compile with host `g++`; `src/sycl/**` compiles with `icpx -fsycl` and feeds the `common / xe20 / xe35` buckets.
   - **`USE_SYCL_JIT` packaging root**: `src/CMakeLists.txt` installs `src/sycl` as `sgl_kernel/include/sgl_src` for on-demand runtime JIT compilation.
   - **Include churn**: 530+ `"sycl/..."` references across 268 files; keeping `src/sycl/` avoids massive unnecessary diffs.
2. **Domain-First, Arch-Inside**:
   - Top-level under `src/sycl/` is always organized by operator domain.
   - Arch-specific implementations live in `xe20/` and `xe35/` subdirectories **inside** the domain, reusing CMake's existing `file MATCHES "/xe20/"` / `"/xe35/"` classification and retiring `*Xe20.cpp` / `*Xe35.cpp` filename suffixes.
3. **Flatten Attention by Type**:
   - `flash_attn/` (MHA/GQA, `USE_FMHA`), `mla/` (`USE_MLA`), `qsa/` (`USE_QSA`), and `dsa/` sit directly under `src/sycl/`.
4. **Slim `gdn/`**:
   - Drop the redundant `kernels/` sublayer; place shared GDN/Conv1d files at `src/sycl/gdn/` root and Xe2 kernels under `src/sycl/gdn/xe20/` (ready to add `xe35/` later).
5. **Rename `models/` -> `monokernels/`**:
   - Reserve `monokernels/` strictly for full-layer fused monokernels (e.g., `qwen35/`), matching `python/sgl_kernel/monokernel/`.
   - Move model-prefixed general ops into their functional domains (e.g., `Qwen4HyperConnection` / `Qwen4HCCombineDown` -> `hc/`, `MinimaxDecodeTopK` -> `sampling/`).
   - Leave ambiguous/unclassified files (`Inkling*`, `FlashCompress*`/`CompressPlan`, `NgramEmbedding`/`Qwen4NgramHash`) undecided until their domain ownership is clear—do not force-fit.
6. **Keep `include/sgl_kernel/` for Wheel-Installed Headers Only**:
   - Keep `jit_kernel/`, `stage/`, `aligned_vec.h` in `include/sgl_kernel/`; move private `hisparse/` to `src/sycl/kvcache/hisparse/`.
7. **Keep Single `torch_extension_sycl.cc` & `include/sgl_kernel_ops.h`**:
   - No need to split into dozens of `register.cc` files (low merge-conflict rate in practice); instead organize sections by domain and standardize the registration rule.

---

## Multi-Arch (`Xe20` / `Xe35`) Registration Strategy

Designed to work cleanly across **both** the public repo and the internal Xe3P repo without manual `#if SYCL_INTEL_TARGET` churn:

1. **Path Determines Compilation**:
   - `src/sycl/<domain>/*.cpp` -> compiled into both `_xe20` and `_xe35` backends (`device_cpp_common`).
   - `src/sycl/<domain>/xe20/*.cpp` -> compiled into `_xe20` only (`SYCL_INTEL_TARGET == 20`).
   - `src/sycl/<domain>/xe35/*.cpp` -> compiled into `_xe35` only (`SYCL_INTEL_TARGET == 35`).
2. **Never Register Uncompiled Ops (No Fake `TORCH_CHECK(false)` Stubs)**:
   - Preserves `hasattr(torch.ops.sgl_kernel, "<op>")` feature detection used by Python wrappers and tests.
   - Friendly error messages (e.g. `"requires Xe3P"`) belong in Python wrappers when `not hasattr(...)`.
3. **CMake-Driven Availability Macros (`SGL_HAS_*`) for Arch-Split Ops**:
   - Common ops (single file at domain root) are registered unconditionally.
   - For ops whose implementation lives in `xe20/` and/or `xe35/`, CMake checks whether the current target arch actually has an implementation directory/source in this repo and defines `SGL_HAS_<OP_OR_DOMAIN>` accordingly.
   - `torch_extension_sycl.cc` guards registration with `#ifdef SGL_HAS_<OP_OR_DOMAIN>` and binds to the single shared C++ symbol name:
     - **Public repo** (e.g. only `qsa/xe20/` exists): `_xe20` defines `SGL_HAS_QSA` and registers; `_xe35` does not define it (no link error, `hasattr` is `False`).
     - **Internal repo** (both `qsa/xe20/` and `qsa/xe35/` exist): both `_xe20` and `_xe35` define `SGL_HAS_QSA` and link to their respective arch implementation—**zero diff in `torch_extension_sycl.cc`**.

---

## Target Directory Structure

```text
sgl-kernel-xpu/
├── CMakeLists.txt
├── cmake/                          # Generic build modules (BuildFlags / DeviceDetection / SYCL)
├── include/
│   ├── sgl_kernel_ops.h            # Single file, sectioned by domain
│   ├── sgl_flash_kernel_ops.h
│   ├── sgl_kernel_export.h
│   ├── sgl_kernel_torch_shim.h
│   └── sgl_kernel/                 # Wheel-installed public/JIT headers ONLY
│       ├── aligned_vec.h
│       ├── jit_kernel/
│       └── stage/
├── scripts/                        # Build/release scripts (including rename_wheels.sh)
├── src/
│   ├── CMakeLists.txt              # Feature toggles + /xe20/ /xe35/ bucketing + SGL_HAS_* detection
│   ├── torch_extension_sycl.cc     # Single file, sectioned by domain, SGL_HAS_* guarded
│   ├── weak_ref_tensor.cpp
│   ├── cmake/                      # All operator instantiation .cmake files (formerly under src/)
│   │   ├── BuildOnLinux.cmake
│   │   ├── FMHADecodeXe20.cmake / FMHADecodeXe35.cmake
│   │   ├── GroupGemmXe20.cmake  / GroupGemmXe35.cmake
│   │   ├── Mla*Xe20.cmake       / Mla*Xe35.cmake
│   │   └── *Lora*.cmake
│   ├── jit/                        # C++ runtime template JIT (unchanged)
│   └── sycl/                       # Single root for all icpx -fsycl device code
│       ├── README.md               # Directory layout (why sycl/ exists) + Xe20/Xe35 registration rules
│       ├── common/                 # Device.{cpp,h}, Utils.h, SYCLHelpers.h, SubGroupReduce.h,
│       │                           # VecUtils.h, QuantUtils.h, Fp4Utils.h, Norm.h, SGLKernelPerf.h
│       ├── flash_attn/             # MHA / GQA: merge_states.cpp + xe20/ + xe35/
│       ├── mla/                    # MLA prefill/decode/sparse + FlashMLAKVCache + xe20/ + xe35/
│       ├── qsa/                    # QSAPrepare.cpp + xe20/ (+ xe35/ in internal repo)
│       ├── dsa/                    # dsa_topk/ + Fp4/Fp8 MQA logits (xe20/, xe35/)
│       ├── gdn/                    # gdn_attention, gdn_attn_workspace, Conv1d.{cpp,h}, xe20/ (future xe35/)
│       ├── moe/                    # MoE routing/sum + GroupGemm & blockwise MoE (xe20/, xe35/)
│       ├── gemm/                   # Dense GEMM: xe20/ + xe35/ (fp8/mxfp4/dsv3/bf16)
│       ├── lora/                   # SGMV / SGEMM LoRA launchers, *.cpp.in, kernels
│       ├── norm_rope/              # RMSNorm, Rope, Activation, FusedQKNormRope (+ xe35/ headers)
│       ├── quant/                  # Quant, AWQ, ConvRotInt8, Hadamard, gguf/
│       ├── sampling/               # Sampling, BiasedTopK, TopKTransform, HashTopK, MinimaxDecodeTopK
│       ├── hc/                     # Hyper-Connection (HCHead, HCPost, HCPre*, HCSplitSinkhorn, MHC*, Qwen4 HC)
│       ├── kvcache/                # KVCache, KVCacheIO, KvCanary, hisparse/
│       ├── speculative/            # SpecBuildTree, SpecReconstructTree, SpecVerifyTree
│       ├── monokernels/            # Full-layer fused monokernels (qwen35/)
│       └── (TBD / undecided)       # Inkling*, FlashCompress*/CompressPlan, NgramEmbedding/Qwen4NgramHash
├── python/sgl_kernel/              # Keep existing layout for import compatibility; group new ops by domain
└── tests/                          # Keep existing layout; optionally move shared helpers to tests/helpers/ later
```

---

## Incremental Execution Plan (Small, Low-Risk PRs)

Rule for every migration PR: **pure `git mv` + `#include`/CMake path updates only—no logic edits or file deletions mixed in**, so Git rename detection works cleanly for any concurrent PRs.

### Phase 1 — Zero-Conflict PRs (Can Land Immediately, Before `#658`–`#678` Merge)

- **Step 1.1: Tidy `src/` CMake & root scripts**
  - Move the 24 operator `.cmake` files (plus `BuildOnLinux.cmake`) from `src/` into `src/cmake/` and update `include(...)` paths in `src/CMakeLists.txt`.
  - Move `rename_wheels.sh` into `scripts/` (update any CI workflow references).
- **Step 1.2: Migrate Attention Domains (`flash_attn/`, `mla/`, `qsa/`, `dsa/`)**
  - Move FlashAttention (`xe20/`, `xe35/`, `merge_states.cpp`, `*.cpp.in`, `kernels/flash_attention_v2/`).
  - Move MLA (`mla_*.cpp`, `*.cpp.in`, `FlashMLAKVCache.h`, `FusedStoreCacheFlashMLA.cpp`, `kernels/mla/`, `kernels/mla_sparse/`).
  - Move QSA (`QSAPrepare.cpp`, `xe20/QSASparseAttention.cpp`, `xe20/QSAMqa.cpp`) and DSA (`dsa_topk/`, `Fp4/Fp8MqaLogits` into `xe20/` & `xe35/`).
  - Retire `*Xe20.cpp` / `*Xe35.cpp` suffixes in these domains.
- **Step 1.3: Migrate Independent Domains (`lora/`, `gemm/`, `kvcache/`, `hc/`, `speculative/`, `monokernels/`)**
  - Move `lora/` launchers + `.cpp.in` + `kernels/lora/`.
  - Move dense GEMMs into `gemm/{xe20,xe35}/` (splitting them out of `src/sycl/xe35/` and `kernels/gemm/`).
  - Move `kvcache/` + relocate `include/sgl_kernel/hisparse/` -> `src/sycl/kvcache/hisparse/`.
  - Move `hc/` (including `Qwen4HyperConnection.cpp`), `speculative/`, and rename `models/` -> `monokernels/`.

### Phase 2 — Post-Merge PRs (After `#658`, `#667`, `#670`, `#674`, `#677`, `#678` Merge)

- **Step 2.1: Migrate `moe/`, `gdn/`, `quant/`, `sampling/`, `norm_rope/`**
  - Move remaining MoE routing + `GroupGemm` + `blockwise_moe_*` into `moe/{,xe20,xe35}/`.
  - Flatten `gdn_attn/` + `kernels/gdn_attn/` + `Conv1d.{cpp,h}` into `gdn/{,xe20}/`.
  - Move `quant/` (with `gguf/`), `sampling/`, and `norm_rope/`.
  - Remove now-empty legacy `src/sycl/xe35/` and `src/sycl/kernels/`.
- **Step 2.2: Consolidate `src/sycl/common/` & Simplify `src/CMakeLists.txt`**
  - Move shared headers (`Device.{cpp,h}`, `Utils.h`, `SYCLHelpers.h`, `SubGroupReduce.h`, `VecUtils.h`, `QuantUtils.h`, `Fp4Utils.h`, `Norm.h`, `SGLKernelPerf.h`) into `src/sycl/common/`.
  - Replace fragile filename regexes in `src/CMakeLists.txt` feature toggles (`USE_MOE`, `USE_FMHA`, `USE_GDN`, `USE_MLA`, `USE_QSA`, `USE_MONO_DECODE`) with clean directory-path filters (e.g. `EXCLUDE REGEX "/sycl/moe/"`).
  - Decide final home for remaining TBD files (`Inkling*`, `FlashCompress*`/`CompressPlan`, `NgramEmbedding`/`Qwen4NgramHash`).

### Phase 3 — Registration Cleanup & Documentation

- **Step 3.1: Standardize `torch_extension_sycl.cc` & `include/sgl_kernel_ops.h`**
  - Introduce CMake-driven `SGL_HAS_*` availability macros for arch-split domains/ops so public and internal repos stay in sync without `#if SYCL_INTEL_TARGET` churn.
  - Remove any `TORCH_CHECK(false)` fake stubs; enforce "not compiled == not registered".
  - Re-order sections in `torch_extension_sycl.cc` and `include/sgl_kernel_ops.h` to mirror `src/sycl/<domain>/` order.
- **Step 3.2: Add `src/sycl/README.md`** (land last once paths and rules are finalized)
  - Document the directory layout and **why `src/sycl/` exists** (host `g++` vs device `icpx -fsycl` split, `USE_SYCL_JIT` header packaging root, arch bucketing).
  - Document the **`Xe20` / `Xe35` kernel placement & registration rules** (common vs `xe20/` vs `xe35/`, `SGL_HAS_*` macros, no fake stubs, dual-repo sync workflow).
  - Add a short checklist for contributors adding a new op.

---

## Validation Checklist (Per PR)

- Build both AOT (`DPCPP_SYCL_TARGET=bmg`, and `cri` where available) and `USE_SYCL_JIT=ON` to verify header/template paths.
- Verify feature-toggle builds (`USE_MOE=OFF`, `USE_FMHA=OFF`, `USE_GDN=OFF`, `USE_MLA=OFF`, `USE_QSA=OFF`).
- Run `pre-commit run --all-files` and targeted pytest suites for moved domains.
- Sync and verify clean merge/rebase with `frameworks.ai.pytorch.sgl-kernel-xpu`.
