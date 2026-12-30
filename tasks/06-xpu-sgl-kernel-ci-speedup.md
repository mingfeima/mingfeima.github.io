# [XPU] sgl-kernel-xpu: CI Speedup & Test Suite Optimization

针对 [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) 进行系统性 CI 加速与测试套件优化（Tracking RFC：[sgl-kernel-xpu#685](https://github.com/sgl-project/sgl-kernel-xpu/issues/685)），聚焦两个核心目标：

1. **PR CI（`pr-test-xpu.yml`）**：在不牺牲回归覆盖率的前提下，将端到端耗时从 **~116 min** 压降至 **20–30 min**（纯 Python / 测试改动 PR **<15 min**）。
2. **Nightly JIT CI（`sgl-kernel-nightly.yml`）**：将冷缓存 JIT 测试耗时从 **6.5 h** 压降至 **<1 h**。

---

## 现状与耗时拆解

### 1. 端到端 CI 基线（`sglang-bmg` 实测）

| Workflow | 总耗时 | 编译构建 | 单元测试（`per-commit`） | Benchmark（`per-commit`） |
|---|---:|---:|---:|---:|
| **PR CI (AOT)**（`#670` / `#680`） | **115.7 min** | **37.8 min** (32.7%) | **60.5 min** (52.3%) | **17.2 min** (14.9%) |
| **Nightly (AOT)** | **79.3 min** | 0 min（预构建镜像） | **60.4 min** | **17.4 min** |
| **Nightly (JIT, `USE_SYCL_JIT=ON`)** | **~431 min (7.2 h)** | 0 min（预构建镜像） | **386.8 min (6.45 h)** | **43.9 min** |

### 2. 单元测试拆解（113 个文件，111,974 条 Pytest 用例：76,998 Passed + 34,976 Skipped）

耗时高度长尾倾斜：**Top 3 文件占 49.8%（30.2 min）**，**Top 9 文件（8%）占 75.4%（45.7 min）**。

| # | 测试文件 | AOT (s) | 占比（累计） | JIT (s) | Pytest 用例数 |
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
| — | 其余 20 个文件（`10–59s`） | 519 | 14.3% (89.7%) | — | — |
| — | 其余 84 个文件（`<10s`） | 375 | 10.3% (100%) | — | 子进程启动开销合计 ~235s |

### 3. Benchmark 拆解（60 个脚本，17.5 min）

- 实际只有 **2 个脚本**（`bench_flash_attn.py`：99s，`bench_fused_moe.py`：85s，合计 **3.1 min**）会被 `update_baseline_from_log.py` 解析并与 `baseline.json` 对比。
- 其余 **58 个脚本**在每个 PR 上白跑 **14.4 min**（大头包括 `bench_qsa_sparse_attention.py`：181s、`bench_fused_experts_wna16.py`：45s、`bench_qwen4_hyperconnection.py`：38s）。

---

## 根因分析

1. **无条件全量清理重编（`37.8 min`）**：`pr-test-xpu.yml` 每次 PR 都执行 `rm -rf build`——哪怕只改了 Python 或测试文件；同时 `CMakeLists.txt` 未接入 `ccache` / `sccache`。
2. **笛卡尔积参数爆炸 + 缺少 PR / Nightly 分级**：
   - 单个测试函数展开到上万条用例（`test_moe_gemm`：17,280；`test_moe_align`：11,648；`test_flash_mla_decode`：6,229）。
   - `tests/run_suite.py` 的 `nightly-xpu` 还是占位符，导致完整矩阵全部压在 `per-commit` 里跑。
   - `test_flash_attention.py`（18,204 条 skipped）与 `test_moe_prepare_input.py`（11,071 条 skipped）在运行期才跳过非法组合，而不是在收集期过滤。
3. **过度频繁的逐用例同步与清缓存**：
   - `tests/conftest.py::clear_xpu_cache`（`autouse=True`，function 级别）在**每条用例前后**都执行 `torch.xpu.synchronize(); torch.xpu.empty_cache()`（累计 ~150k–200k 次全同步与 L0 显存池冲刷；最初在 `#227` 中引入仅为了避免用例间 OOM 级联）。
   - `test_flash_mla_decode.py` 额外叠加了一个 `autouse=True` fixture，每条用例都调用 `gc.collect() + empty_cache() + synchronize()`（6,229 次全量 GC）。
4. **Top 慢测文件的测试实现低效**：
   - `test_flash_mla_decode.py`：在 **CPU** 上跑 fp32 `ref_mla` 再拷回 XPU。
   - `test_moe_align.py`：Triton 参考实现把 `num_experts`/`numel`/`tokens_per_thread`/`block_size` 全标成 `tl.constexpr`，触发数千次 Triton JIT 重编译。
   - `test_topk_transform.py`：把 `(4096, 2048)` 张量 `.cpu().tolist()` 后用 Python `set()` 对比，并用 Python `for` 循环逐行切 `row_starts`。
   - `test_sampling.py`：循环 `num_trails = 1000` 次且每次迭代内都做 `assert torch.all(...)`（~750k 次 device-to-host 同步）。
5. **逐文件串行拉起子进程 + 冷 JIT 缓存**：
   - `tests/test_utils.py::run_unittest_files` 串行拉起 113 个独立 `pytest` 进程（单进程启动 ~2.08s，合计 **235s**）。
   - `tests/run_suite.py` 已有 `auto_partition` 但 PR CI 未启用，且几乎所有文件的 `estimated_time` 停留在默认值 `60`。
   - Nightly JIT 每次从空容器缓存起步，仅 `test_flash_attention.py` 编译模板就要花 **4.07 h**。

---

## 优化计划

| 阶段 | 范围 | 预期 PR CI 耗时 | 风险 |
|---|---|---:|---|
| **Step 1** | 消除纯测试开销（零覆盖率损失） | 115.7m → **~83–87m** | 极低 |
| **Step 2** | 构建加速（纯 Py PR 跳过 C++ 重编 + 增量/`ccache`） | ~85m → **~50–59m**（纯 Py：**~45m**） | 低 |
| **Step 3** | PR vs Nightly 分级（单测 + Benchmark） | ~55m → **~20–30m**（纯 Py：**\<15m**） | 低–中 |
| **Step 4** | 并行分片 + 持久化 JIT 缓存 | ~25m → **~13–23m**（Nightly JIT：**\<1h**） | 中 |

### Step 1：消除纯测试开销（零覆盖率损失）
- **优化 `conftest.py::clear_xpu_cache`**：去掉用例前同步/清缓存；用例后仅在失败/异常、`torch.xpu.memory_reserved()` 超过阈值（如 50–60% 显存）或 module teardown 时清理；移除 `test_flash_mla_decode.py` 重复的逐用例 `gc.collect()` fixture。
- **优化 Top 4 慢测文件**：
  - `test_flash_mla_decode.py`：将 `ref_mla` 迁到 `utils.get_reference_device()`（Xe2 上走 XPU）。
  - `test_moe_align.py`：用向量化 PyTorch（`bincount`/`cumsum`/`argsort`）替代 Triton 参考实现。
  - `test_topk_transform.py`：在 XPU 上向量化 `assert_equal` 和 `row_starts` 切片，复用默认 stream。
  - `test_sampling.py`：在 XPU 上累积布尔校验结果、每测一次仅同步一次，并按张量大小缩放 `num_trails`。
- **收集期过滤非法用例**：消除 `test_flash_attention.py` 和 `test_moe_prepare_input.py` 中约 29k 条运行期 `pytest.skip()`。
- **合并短测试文件**：在 `run_unittest_files` 中将 `<10s` 文件按 15–20 个一组放进同一个 `pytest` 进程执行，仅在 crash/timeout 时退回逐文件隔离。

### Step 2：压缩 37.8 min 编译时间
- **纯 Python / 测试 / 文档 PR 跳过 C++ 重编**：在 `pr-test-xpu.yml` 中检查 `git diff`，若未触及 `src/`、`include/`、`cmake/`、`CMakeLists.txt`、`pyproject.toml`，直接复用 nightly 镜像里的预编译 `.so`，只重装 `python/sgl_kernel`。
- **增量编译 / 编译器缓存**：将 `rm -rf build` 替换为宿主机挂载的 `ccache`/`sccache`（与 `SGL_BUILD_MEM_LAUNCHER` 串联），或保留 `build/` 目录仅由 Ninja 增量重建改动文件。

### Step 3：PR vs Nightly 分级（单测 & Benchmark）
- **单测分级**：引入 `SGL_KERNEL_FULL_TEST=1`（Nightly 开启，PR 关闭）。在 PR `per-commit` 中，把 Top 5 文件（`test_moe_gemm`、`test_flash_mla_decode`、`test_flash_attention`、`test_moe_align`、`test_flash_mla_with_kvcache`）的全量笛卡尔积替换为边界用例 + 真实生产 shape + 覆盖所有 kernel dispatch 路径的 pairwise 组合。
- **Benchmark 分级**：普通 PR 仅跑基线锁定脚本（`bench_flash_attn.py`、`bench_fused_moe.py`，~3 min）以及与改动算子对应的 benchmark；带 `perf` 标签的 PR 与 Nightly 跑全量 60 个脚本。

### Step 4：并行分片与持久化 JIT 缓存
- **校准 `estimated_time` 并开启 PR 单测分片**：用实测耗时更新 `tests/run_suite.py`，通过 `--auto-partition-id / --auto-partition-size` 在多台 `sglang-bmg` runner 或 `ZE_AFFINITY_MASK` 隔离的多卡上实现 2–4x 并行。
- **持久化 JIT 缓存**：在 `sgl-kernel-nightly.yml` 和 `pr-test-xpu.yml` 中挂载宿主机缓存卷保存 SYCL / Triton / `sgl_kernel.jit` 编译产物（按编译器版本和源码 hash 作为 key），将 Nightly JIT 的 FMHA 编译从 4h 压到分钟级、`test_jit_kernels.py` 从 127s 压到 <15s。

---

## PR Tracker

| # | 阶段 | PR | Branch | 改动内容与实测收益 | 状态 |
|---:|---|---|---|---|---|
| 1 | Step 1 | [sgl-kernel-xpu#683](https://github.com/sgl-project/sgl-kernel-xpu/pull/683) | `ci/optimize-slow-tests` | `conftest.py` 条件清缓存 + 优化 `test_flash_mla_decode`、`test_moe_align`、`test_topk_transform`、`test_sampling`。**CI 实测（`run 51923910462`）**：单测 **`60.6m → 38.4m`（-22.1m / -36.6%，1.58×）**，113/113 全绿零 OOM（`test_flash_mla_decode` `563s→25s` 22.5×、`test_moe_gemm` `727s→478s` 1.52×、`test_flash_attention` `521s→284s` 1.83×、`test_moe_align` `179s→31s` 5.77×、`test_topk_transform` `155s→55s` 2.82×、`test_sampling` `104s→23s` 4.52×）。 | Merged |
| 2 | Step 2 | [sgl-kernel-xpu#684](https://github.com/sgl-project/sgl-kernel-xpu/pull/684) | `ci/pr-build-ccache` | PR CI 宿主机挂载持久化 `ccache` 缓存 SYCL 目标文件编译。 | Merged |
| 3 | Step 2 | [sgl-kernel-xpu#688](https://github.com/sgl-project/sgl-kernel-xpu/pull/688) | `ci/speedup-pr-build` | 纯 Python / 测试 / 文档 PR 跳过 C++ 重编 + 增量 Ninja 构建。**CI 实测（`run 52483108640` / `52462460462` / `52530593958`）**：编译 **`37.8m → 2–3m`**，PR CI 端到端总耗时降至 **`~61–66m`**（单测 ~39–40m、Benchmark ~20m）。 | Merged |
| 4 | Step 1b | [sgl-kernel-xpu#691](https://github.com/sgl-project/sgl-kernel-xpu/pull/691) | `ci/optimize-unit-tests` | `test_flash_mla_prefill` 参考实现迁至 XPU 并去重 GC fixture；校准 `run_suite.py` `estimated_time` 并在 `test_utils.py` 中对 `<10s` 非 isolated 文件批量合跑（16 文件/批，失败自动回退单文件隔离）；`test_moe_prepare_input`（~11k）与 `test_flash_attention`（~18.2k）收集期过滤非法用例。本地 B60 实测：`ref_mla_prefill_varlen` 热身后 **16.4×**、`test_moe_prepare_input` `30.05s→22.87s`、7 短文件合跑 `25.56s→9.08s`（**2.82×**）；预计 PR CI 单测再省 **~5–6m**（`~39–40m → ~33–35m`）。（注：持久化 JIT 缓存因传递头文件未入 cache key、驱动/ABI 风险及无淘汰策略，暂不实施。） | Open (CI Pending) |
