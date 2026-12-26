# [XPU] sgl-kernel-xpu: CI Speedup & Test Suite Optimization

Systematic CI acceleration for [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) targeting two goals:

1. **PR CI (`pr-test-xpu.yml`)**: Cut end-to-end wall time from **~116 min** down to **20–30 min** (and **<15 min** for Python/test-only PRs) without sacrificing regression coverage.
2. **Nightly JIT CI (`sgl-kernel-nightly.yml`)**: Cut cold-cache JIT test runtime from **6.5 h** down to **<1 h**.

---

## Current Status & Breakdown

### 1. End-to-End CI Baseline (Measured on `sglang-bmg`)

| Workflow | Total Wall Time | Build | Unit Tests (`per-commit`) | Benchmarks (`per-commit`) |
|---|---:|---:|---:|---:|
| **PR CI (AOT)** (`#670` / `#680`) | **115.7 min** | **37.8 min** (32.7%) | **60.5 min** (52.3%) | **17.2 min** (14.9%) |
| **Nightly (AOT)** | **79.3 min** | 0 min (prebuilt) | **60.4 min** | **17.4 min** |
| **Nightly (JIT, `USE_SYCL_JIT=ON`)** | **~431 min (7.2 h)** | 0 min (prebuilt) | **386.8 min (6.45 h)** | **43.9 min** |

### 2. Unit Test Breakdown (113 Files, 111,974 Pytest Items: 76,998 Passed + 34,976 Skipped)

Heavily Pareto-skewed: **Top 3 files = 49.8% (30.2 min)**, **Top 9 files (8%) = 75.4% (45.7 min)**.

| # | Test File | AOT (s) | Share (Cum.) | JIT (s) | Pytest Items |
|---:|---|---:|---:|---:|---|
| 1 | `test_moe_gemm.py` | 727 | 20.0% (20.0%) | 3,800 (63.3m) | 14,588 passed, 3,137 skipped |
| 2 | `test_flash_mla_decode.py` | 563 | 15.5% (35.5%) | 1,353 (22.6m) | 6,229 passed |
| 3 | `test_flash_attention.py` | 521 | 14.3% (49.8%) | **14,665 (244.4m)** | 11,197 passed, **18,204 skipped** |
| 4 | `test_flash_mla_with_kvcache.py` | 231 | 6.4% (56.2%) | 756 (12.6m) | 1,154 passed |
| 5 | `test_moe_align.py` | 179 | 4.9% (61.1%) | 180 (3.0m) | 11,720 passed |
| 6 | `test_topk_transform.py` | 155 | 4.3% (65.4%) | 156 (2.6m) | 1,094 passed |
| 7 | `test_flash_mla_prefill.py` | 133 | 3.7% (69.0%) | 747 (12.4m) | 704 passed |
| 8 | `test_jit_kernels.py` | 127 | 3.5% (72.5%) | 127 (2.1m) | 386 passed, 8 skipped |
| 9 | `test_sampling.py` | 104 | 2.9% (75.4%) | 103 (1.7m) | 252 passed, 12 skipped |
| — | Remaining 20 files (`10–59s`) | 519 | 14.3% (89.7%) | — | — |
| — | Remaining 84 files (`<10s`) | 375 | 10.3% (100%) | — | ~235s total subprocess startup overhead |

### 3. Benchmark Breakdown (60 Scripts, 17.5 min)

- Only **2 scripts** (`bench_flash_attn.py`: 99s, `bench_fused_moe.py`: 85s; total **3.1 min**) are parsed by `update_baseline_from_log.py` against `baseline.json`.
- The other **58 scripts** take **14.4 min** on every PR (led by `bench_qsa_sparse_attention.py`: 181s, `bench_fused_experts_wna16.py`: 45s, `bench_qwen4_hyperconnection.py`: 38s).

---

## Root Causes

1. **Unconditional Clean Rebuild (`37.8 min`)**: `pr-test-xpu.yml` runs `rm -rf build` on every PR—even for Python/test-only changes—and `CMakeLists.txt` has no `ccache`/`sccache` integration.
2. **Cartesian-Product Parametrization & No PR/Nightly Tiering**:
   - Single functions explode to 10k+ cases (`test_moe_gemm`: 17,280; `test_moe_align`: 11,648; `test_flash_mla_decode`: 6,229).
   - `tests/run_suite.py` has a placeholder `nightly-xpu` suite, leaving full matrices inside `per-commit`.
   - `test_flash_attention.py` (18,204 skipped) and `test_moe_prepare_input.py` (11,071 skipped) skip invalid cases at runtime rather than collection time.
3. **Excessive Per-Item Sync & Cache Flush**:
   - `tests/conftest.py::clear_xpu_cache` (`autouse=True`, function-scoped) runs `torch.xpu.synchronize(); torch.xpu.empty_cache()` **before and after every item** (~150k–200k full syncs + L0 pool flushes, originally added in `#227` solely to prevent OOM cascades between tests).
   - `test_flash_mla_decode.py` stacks another `autouse=True` fixture calling `gc.collect() + empty_cache() + synchronize()` on every case (6,229 full GCs).
4. **Inefficient Test Implementations in Top Slow Files**:
   - `test_flash_mla_decode.py`: runs fp32 `ref_mla` on **CPU** then copies to XPU.
   - `test_moe_align.py`: Triton reference marks `num_experts`/`numel`/`tokens_per_thread`/`block_size` as `tl.constexpr`, triggering thousands of Triton JIT recompilations.
   - `test_topk_transform.py`: converts `(4096, 2048)` tensors via `.cpu().tolist()` into Python `set()` diffs; slices `row_starts` in a Python `for` loop.
   - `test_sampling.py`: loops `num_trails = 1000` with `assert torch.all(...)` inside each iteration (~750k device-to-host syncs).
5. **Serial Per-File Subprocess Execution & Cold JIT Cache**:
   - `tests/test_utils.py::run_unittest_files` spawns 113 separate `pytest` subprocesses serially (~2.08s startup/file = **235s**).
   - `auto_partition` exists in `tests/run_suite.py` but is unused in PR CI, and `estimated_time` is left at default `60` for almost all files.
   - Nightly JIT starts from an empty container cache; `test_flash_attention.py` alone spends **4.07 h** compiling templates via `icpx`.

---

## Action Plan

| Phase | Scope | Expected PR CI Time | Risk |
|---|---|---:|---|
| **Step 1** | Eliminate pure test waste (zero coverage loss) | 115.7m → **~83–87m** | Very Low |
| **Step 2** | Build acceleration (skip C++ on Py-only PRs + incremental/`ccache`) | ~85m → **~50–59m** (Py-only: **~45m**) | Low |
| **Step 3** | PR vs Nightly tiering (tests + benchmarks) | ~55m → **~20–30m** (Py-only: **<15m**) | Low-Med |
| **Step 4** | Parallel sharding + persistent JIT cache | ~25m → **~13–23m** (Nightly JIT: **<1h**) | Medium |

### Step 1: Eliminate Pure Test Overhead (Zero Coverage Loss)
- **Fix `conftest.py::clear_xpu_cache`**: drop pre-test sync/flush; post-test flush only on test failure/exception, when `torch.xpu.memory_reserved()` exceeds a threshold (e.g., 50–60% VRAM), or at module teardown. Remove duplicate per-case `gc.collect()` fixture in `test_flash_mla_decode.py`.
- **Optimize Top 4 slow test files**:
  - `test_flash_mla_decode.py`: move `ref_mla` to `utils.get_reference_device()` (XPU on Xe2).
  - `test_moe_align.py`: replace Triton reference with vectorized PyTorch (`bincount`/`cumsum`/`argsort`).
  - `test_topk_transform.py`: vectorize `assert_equal` and `row_starts` slicing on XPU; reuse default stream.
  - `test_sampling.py`: accumulate boolean checks on XPU and sync once per test; scale `num_trails` by tensor size.
- **Filter invalid cases at collection time**: remove ~29k runtime `pytest.skip()` items in `test_flash_attention.py` and `test_moe_prepare_input.py`.
- **Batch short test files**: group `<10s` files (15–20 per `pytest` process) in `run_unittest_files`, falling back to per-file isolation only on crash/timeout.

### Step 2: Cut 37.8 min Rebuild Time
- **Skip C++ rebuild for Python/test/doc-only PRs**: inspect `git diff` in `pr-test-xpu.yml`; if no `src/`, `include/`, `cmake/`, `CMakeLists.txt`, or `pyproject.toml` files changed, reuse prebuilt `.so` from the nightly image and reinstall only `python/sgl_kernel`.
- **Incremental build / compiler cache**: replace `rm -rf build` with either host-mounted `ccache`/`sccache` (chained with `SGL_BUILD_MEM_LAUNCHER`) or preserved `build/` + explicit Ninja dependency rebuild for modified files.

### Step 3: PR vs Nightly Tiering (Unit Tests & Benchmarks)
- **Unit test tiering**: introduce `SGL_KERNEL_FULL_TEST=1` (enabled in Nightly, off in PR). In PR `per-commit`, replace full Cartesian products in the Top 5 files (`test_moe_gemm`, `test_flash_mla_decode`, `test_flash_attention`, `test_moe_align`, `test_flash_mla_with_kvcache`) with boundary cases + production shapes + pairwise combinations covering every kernel dispatch path.
- **Benchmark tiering**: on regular PRs, run only baseline-locked scripts (`bench_flash_attn.py`, `bench_fused_moe.py`, ~3 min) plus benchmarks mapped to modified ops; run the full 60-script suite on `perf`-labeled PRs and Nightly.

### Step 4: Parallel Sharding & Persistent JIT Cache
- **Calibrate `estimated_time` & shard PR tests**: update `tests/run_suite.py` with measured durations and enable 2–4x parallel execution via `--auto-partition-id / --auto-partition-size` across multiple `sglang-bmg` runners or `ZE_AFFINITY_MASK`-isolated GPUs.
- **Persist JIT caches**: mount host-side persistent cache volumes for SYCL/Triton/`sgl_kernel.jit` binaries (keyed by compiler version and source hash) in `sgl-kernel-nightly.yml` and `pr-test-xpu.yml`, cutting Nightly JIT FMHA compilation from 4h to minutes and `test_jit_kernels.py` from 127s to <15s.

---

## PR Tracker

| # | Phase | PR | Branch | Scope & Verified Impact | Status |
|---:|---|---|---|---|---|
| 1 | Step 1 | [sgl-kernel-xpu#683](https://github.com/sgl-project/sgl-kernel-xpu/pull/683) | `ci/optimize-slow-tests` | `conftest.py` conditional cache flush + optimize `test_flash_mla_decode`, `test_moe_align`, `test_topk_transform`, `test_sampling`. Local B60: `test_sampling` `97.39s -> 15.77s` (6.2x), `test_moe_align` `19.14s` (zero Triton JIT, vs 179s CI), `test_activation` `46.23s -> 36.20s` (-22%). | Open (CI running) |
