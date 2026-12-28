# [CPU/XPU] GLM-5-Next: Model Bring-up & Kernel Optimization

Bring up and optimize GLM-5-Next (GLM-5.3-Flash) on SGLang's Intel Xeon (AMX
CPU) and Intel XPU backends, closing functional gaps and key kernel/fusion
bottlenecks across KDA linear attention, mHC hyper-connections, NoPE MLA + DSA
(with KPool), and clamped-SwiGLU MoE.

## Background

GLM-5-Next (`Glm5NextForConditionalGeneration` / `Glm5NextTextConfig`) combines
several architectural features that diverge from standard Llama/Qwen/DeepSeek-V3
paths and expose missing kernels or fallback paths on Xeon CPU and Intel XPU:

- **3:1 Hybrid Attention (KDA + NoPE MLA/DSA)**:
  - 3/4 of layers use **Kimi Delta Attention (KDA)** linear attention
    (`head_dim=128`, `num_heads=64`, `short_conv_kernel_size=4`,
    `gate_lower_bound`, and `o_norm = FusedRMSNormGated(activation="sigmoid")`).
  - 1/4 of layers use **NoPE MLA + DeepSeek Sparse Attention (DSA)** with
    **KPool** (`q_lora_rank=1536`, `kv_lora_rank=512`, `qk_nope_head_dim=256`,
    `v_head_dim=256`, `qk_rope_head_dim=0`, `skip_rope=True`). Unlike
    DeepSeek-V3 (`128 + 64`), there is no RoPE component in MLA and `d_v = 256`.
- **Manifold-Constrained Hyper-Connections (mHC)**:
  - Every decoder layer applies `hc_pre` (RMSNorm + FP32 projection + 20-step
    Sinkhorn-Knopp + 4-stream weighted combine + optional fused output RMSNorm)
    and `hc_post` around both attention and FFN (`hc_mult=4`, 45 layers = 90
    `hc_pre` + 90 `hc_post` calls per forward pass).
- **MoE with `E=288` and Clamped SwiGLU (`swiglu_limit=10.0`)**:
  - 42 sparse MoE layers with `n_routed_experts=288` (neither `<= 256` nor a
    power of two), `num_experts_per_tok=8`, `n_group=1`, `topk_group=1`,
    `scoring_func="sigmoid"`, FP32 router `correction_bias`
    (`routes_with_fp32_correction_bias`), and 1 shared expert.
  - Clamped SwiGLU (`swiglu_limit=10.0`) is used across dense MLPs, MoE shared
    experts, MoE routed experts, and the vision encoder MLPs.

Currently, CUDA (and partially ROCm/AITER) has dedicated kernels and fusions for
most of these paths, while Xeon CPU and Intel XPU either hit hard runtime
errors/assertions, fall back to unfused PyTorch eager ops, or lack native
kernels.

## Starting Points

| Area | SGLang Path |
|------|-------------|
| Model definition | [`python/sglang/srt/models/glm5_next.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/glm5_next.py) |
| Model config | [`python/sglang/srt/configs/glm5_next.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/configs/glm5_next.py) |
| KDA backend & dispatcher | [`python/sglang/srt/layers/attention/linear/kda_backend.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/linear/kda_backend.py) |
| KDA Triton/CPU kernel wrapper | [`python/sglang/srt/layers/attention/linear/kernels/kda_triton.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py) |
| XPU FLA kernels | [`python/sglang/srt/hardware_backend/xpu/kernels/fla/`](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/hardware_backend/xpu/kernels/fla) |
| Gated RMSNorm (`o_norm`) | [`python/sglang/kernels/ops/attention/fla/fused_norm_gate.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/fla/fused_norm_gate.py) |
| mHC pre/post kernels | [`python/sglang/kernels/ops/layernorm/mhc.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/layernorm/mhc.py) |
| Cross-layer mHC post+pre fusion | [`python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py) |
| DSA backend | [`python/sglang/srt/layers/attention/dsa_backend.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/dsa_backend.py) |
| DSA indexer & KPool indexer | [`python/sglang/srt/layers/attention/dsa/dsa_indexer.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/dsa/dsa_indexer.py), [`dsa_indexer_kpool.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py) |
| Clamped SwiGLU | [`python/sglang/kernels/ops/activation/silu_and_mul_clamp.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/activation/silu_and_mul_clamp.py) |
| MoE router (`biased_grouped_topk`) | [`python/sglang/srt/layers/moe/topk.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/topk.py) |
| FP8 / BF16 MoE dispatch | [`python/sglang/srt/layers/quantization/fp8.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/fp8.py), [`unquant.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/unquant.py) |

## Project Goal

1. **Functional bring-up (P0)**: Eliminate all runtime crashes, unsupported
   assertions, and severe pure-PyTorch fallbacks on both Xeon CPU and Intel XPU
   so GLM-5-Next runs accurately end-to-end (prefill, decode, and MTP verify).
2. **Core kernel performance (P1)**: Replace gather-copy/unfused paths with
   native AMX/AVX-512 (Xeon) and SYCL/tuned-Triton (XPU) kernels for KDA, mHC,
   DSA/KPool, and MoE.
3. **Decode latency fusions (P2)**: Land high-impact cross-op and cross-layer
   fusions (`kda_fused_decode`, cross-layer `hc_ffn_post_pre`, shared-expert
   fusion) to reduce memory traffic and launch overhead.

## Kernel & Fusion Gap Matrix

| Component / Kernel | CUDA | Intel XPU (Current) | Xeon CPU (Current) |
| :--- | :--- | :--- | :--- |
| **KDA `o_norm` (`FusedRMSNormGated`, `sigmoid`)** | Triton | Shared Triton kernel (no dedicated SYCL kernel) | **Done**: supported in `fused_rmsnorm_gated_cpu` ([PR #54917](https://github.com/sgl-project/sglang/pull/54917)) |
| **KDA prefill `causal_conv1d_fn`** | Triton/CUDA | `causal_conv1d_fn_xpu` exists in GDN, not wired to KDA | **Done**: wired `causal_conv1d_fn_cpu` into `kda_backend.py` + FP32 weight support ([PR #60096](https://github.com/sgl-project/sglang/pull/60096)) |
| **KDA prefill `chunk_kda`** | Triton / FlashInfer | Generic Triton `chunk_kda` (not wired to XPU-tuned FLA) | **Done**: `chunk_kda_cpu` (AMX/AVX-512, fused & wave-tiled + `Dv`-split) & unified GDN/KDA prefill opt ([PR #60096](https://github.com/sgl-project/sglang/pull/60096)) |
| **KDA decode / verify (`is_kda` + `lower_bound`)** | Triton / CuTe DSL / FlashInfer | XPU-tuned file has `is_kda` & `lower_bound`, but `kda_triton.py` does not dispatch to it | **Done**: supported in `fused_sigmoid_gating_delta_rule_update_cpu` ([PR #54628](https://github.com/sgl-project/sglang/pull/54628)) |
| **KDA decode 3-in-1 (`kda_fused_decode`: conv + recurrence + `o_norm`)** | SM90 / SM100 | Missing | Missing |
| **mHC single-layer `hc_pre` (incl. Sinkhorn-20 + fused `out_norm`) & `hc_post`** | TileLang | **Missing** (falls back to eager PyTorch `_mhc_pre_torch` / `_mhc_post_torch`) | **Done**: `mhc_pre_cpu` / `mhc_post_cpu` + DSV4.1 split ops ([PR #60044](https://github.com/sgl-project/sglang/pull/60044)) |
| **mHC cross-layer `hc_ffn_post_pre` fusion** | TileLang | Missing | **Done**: `mhc_fused_post_pre_cpu` with AMX-BF16x2 + `cpu::Workspace` ([PR #60044](https://github.com/sgl-project/sglang/pull/60044)) |
| **Clamped SwiGLU (`silu_and_mul_clamp`, `limit=10.0`)** | CUDA JIT | `sgl_kernel.silu_and_mul_clamp` exists | **Done**: `silu_and_mul_clamp_cpu` ([PR #54950](https://github.com/sgl-project/sglang/pull/54950)) |
| **FP8 MoE with `swiglu_limit=10.0`** | Cutlass / Triton / DeepGEMM | `fused_experts` passes `swiglu_limit` (needs verification) | **Wired (needs verification)**: `fp8.py` passes `swiglu_limit` to `fused_experts_cpu` (clamp supported in `moe_fp8.cpp`) |
| **MoE Router (`E=288`, `topk=8`, sigmoid, fp32 bias)** | JIT / FlashInfer | **Fallback to PyTorch**: `topk_sigmoid` caps `E<=256`; `moe_fused_gate` requires `is_power_of_two(E)` | **Done**: arbitrary `num_experts` (`E=288`, FP32 bias, fused shared expert) + AVX-512 small top-k & `num_groups==1` fast path in `biased_grouped_topk_cpu` / `topk_sigmoid_cpu` ([PR #60438](https://github.com/sgl-project/sglang/pull/60438)) |
| **Shared expert fused into routed MoE (`288 -> 289`)** | SM80+ | Blocked by `shared_experts_fusion_disable_reason` (non-CUDA only allows HIP gfx950) | Blocked by `shared_experts_fusion_disable_reason` |
| **NoPE MLA (`qk_rope_head_dim=0, d_nope=256, d_v=256`)** | FlashMLA / FA3 / TRT-LLM | Needs validation/adaptation in `flash_mla_prefill` / `flash_mla_decode` / `flash_mla_sparse_fwd` | Needs validation/adaptation in `intel_amx_backend` |
| **DSA Indexer (base: `mqa_logits`, `paged_mqa_logits`, `store_index_k_cache`, `head_gate`, `fast_topk`)** | DeepGEMM / CUDA JIT / Triton | Has `sgl_fp8_mqa_logits` & `sgl_fp8_paged_mqa_logits`; lacks `fused_store_index_k_cache` and needs `fast_topk_transform_fused` check | **Missing**: entire `DSAIndexer` has no CPU backend |
| **DSA KPool (compress write, tail scatter, metadata fusion, fused top-k)** | Triton / CUDA | `DSAIndexerKPool` does not wire XPU MQA logits; KPool Triton/SYCL ops & decode gather (`TOPK % 16 == 0` assert) need fixes | **Missing**: no CPU KPool indexer or compress-write kernels |
| **DSA Sparse Attention** | `flash_mla_sparse` / FA3 / TRT-LLM | Dense `flash_mla_prefill` + gather-copy `flash_mla_decode` (sparse `flash_mla_sparse_fwd` only wired for HiSparse) | **PR Open**: `flash_mla_sparse_fwd_cpu` (AMX/AVX-512, BF16 + online FP8 dequant, NoPE MLA & DSV3.2/V4.1) ([PR #62400](https://github.com/sgl-project/sglang/pull/62400)) |
| **FP8 KV dequant (`dequantize_k_cache_paged_dsa`)** | Triton | Missing | **PR Open**: `dequantize_k_cache_paged_dsa_cpu` (bit-exact AVX-512, 2D/3D/4D + `paged_layout`, wired in `dequant_k_cache.py`) ([PR #62400](https://github.com/sgl-project/sglang/pull/62400)) |

## Work Items

### P0: Functional Bring-Up & Eliminating Eager PyTorch Fallbacks

#### 1. KDA Linear Attention Plumbing & Base Kernels
- **Xeon CPU** (**Done**):
  - [x] Extend `fused_rmsnorm_gated_cpu` in `sgl-kernel` and remove the `assert self.activation == "silu"` restriction in `fused_norm_gate.py` to support `activation="sigmoid"` ([PR #54917](https://github.com/sgl-project/sglang/pull/54917)).
  - [x] Wire existing `causal_conv1d_fn_cpu` into `kda_backend.py` for prefill (matching `gdn_backend.py`) ([PR #60096](https://github.com/sgl-project/sglang/pull/60096)).
  - [x] Implement `chunk_kda_cpu` (extending `chunk_gated_delta_rule_cpu`) with per-dim decay gate `g`, `A_log`/`dt_bias`, and `lower_bound` ([PR #60096](https://github.com/sgl-project/sglang/pull/60096)).
  - [x] Extend `fused_sigmoid_gating_delta_rule_update_cpu` to support `is_kda=True` and `lower_bound` for decode and MTP target verify ([PR #54628](https://github.com/sgl-project/sglang/pull/54628)).
- **Intel XPU**:
  - Wire existing `causal_conv1d_fn_xpu` and `causal_conv1d_update_xpu_dispatch` into `kda_backend.py`.
  - Wire `hardware_backend/xpu/kernels/fla/fused_sigmoid_gating_recurrent.py` into `kda_triton.py` so XPU decode/verify uses the XPU-tuned KDA kernel instead of generic Triton.
  - Validate Triton `chunk_kda` on XPU with `lower_bound` (and plan XPU-tuned FLA/SYCL prefill path).

#### 2. Clamped SwiGLU (`swiglu_limit=10.0`) & MoE Router (`E=288`)
- **Xeon CPU** (**Done**, FP8 clamp E2E verification pending):
  - [x] Implement `silu_and_mul_clamp_cpu` and dispatch to it in `silu_and_mul_clamp.py` (used by dense MLPs, shared experts, and vision MLPs) ([PR #54950](https://github.com/sgl-project/sglang/pull/54950)).
  - [x] `fp8.py` passes `moe_runner_config.swiglu_limit` to `fused_experts_cpu` and `moe_fp8.cpp` supports clamp (needs end-to-end numerical verification).
  - [x] Support & verify `biased_grouped_topk_cpu` with `E=288`, `n_group=1`, `topk_group=1`, `topk=8`, and FP32 `correction_bias` ([PR #60438](https://github.com/sgl-project/sglang/pull/60438)).
- **Intel XPU**:
  - Extend XPU `topk_sigmoid` kernel and its dispatch gate in `topk.py` to support `num_experts=288` (currently capped at `<= 256`, causing fallback to PyTorch `biased_grouped_topk_impl`).
  - Verify `sgl_kernel.silu_and_mul_clamp` and XPU `fused_experts(..., swiglu_limit=10.0)` accuracy across BF16, FP8, and MXFP4 MoE paths.

#### 3. Single-Layer mHC Kernels (`hc_pre` & `hc_post`)
- **Xeon CPU** (**Done**):
  - [x] Implement `mhc_pre_cpu` (AVX-512/AMX): fuse RMSNorm, `[S, 4H] x [4H, 24]` FP32 projection, 20-iteration Sinkhorn-Knopp, 4-stream weighted sum, and optional fused output RMSNorm (`out_norm_weight`, `out_norm_eps`) ([PR #60044](https://github.com/sgl-project/sglang/pull/60044)).
  - [x] Implement `mhc_post_cpu`: fuse `post_mix * x + sum(comb_mix * residual)` in a single pass over `[S, 4, H]` ([PR #60044](https://github.com/sgl-project/sglang/pull/60044)).
  - [x] Wire both into `_mhc_pre_dispatch` / `_mhc_post_dispatch` in `mhc.py` ([PR #60044](https://github.com/sgl-project/sglang/pull/60044)).
- **Intel XPU**:
  - Implement SYCL (or tuned Triton) `mhc_pre_xpu` (with fused `out_norm`) and `mhc_post_xpu`, and wire them into `mhc.py`.

#### 4. NoPE MLA + DSA + KPool End-to-End Path
- **Xeon CPU**:
  - Add CPU backend support for `DSAAttnBackend`, `DSAIndexer`, and `DSAIndexerKPool`:
    - Indexer Q/K prep (`k_norm`, head gate, FP8 quantization, paged index K cache write via `fused_store_index_k_cache_cpu`).
    - `fp8_mqa_logits_cpu` / `fp8_paged_mqa_logits_cpu` (AMX compute over FP8 indexer Q/K + per-block scales).
    - `fast_topk_v2_cpu` / `fast_topk_transform_fused_cpu` / `fast_topk_transform_ragged_fused_cpu`.
    - KPool compress write, tail updates, and top-k expansion (`index_kpool > 1`).
    - Verify/adapt `intel_amx_backend` MLA kernels for `qk_rope_head_dim=0`, `qk_nope_head_dim=256`, `v_head_dim=256`.
- **Intel XPU**:
  - Wire `sgl_fp8_mqa_logits` and `sgl_fp8_paged_mqa_logits` into `DSAIndexerKPool` (`dsa_indexer_kpool.py` currently hardcodes `deep_gemm` / `aiter` / `tilelang`).
  - Validate/adapt `flash_mla_prefill`, `flash_mla_decode`, and `flash_mla_sparse_fwd` for NoPE MLA (`qk_rope_head_dim=0`, `d_v=256`).
  - Remove the `TOPK % 16 == 0` blocker in `_forward_intel_xpu_sparse_decode` (KPool appends `index_kpool - 1` tail tokens, making width non-divisible by 16).

---

### P1: Core Performance Kernels

1. **Native Sparse MLA Attention (Prefill + Decode)**:
   - **Xeon CPU**: Implement AMX `flash_mla_sparse_fwd_cpu` indexing directly into paged KV cache via `topk_indices` (`page_table_1`), supporting `qk_rope_head_dim=0` and `d_v=256` (**PR Open**: [PR #62400](https://github.com/sgl-project/sglang/pull/62400)).
   - **Intel XPU**: Replace `_forward_intel_xpu_sparse_decode`'s PyTorch gather-copy + `flash_mla_decode` and `_forward_intel_xpu_dense_prefill` with native `flash_mla_sparse_fwd` for both prefill and decode (with KPool tail support).
2. **DSA Indexer & KPool Kernel Fusion**:
   - **Intel XPU**: Implement SYCL `fused_store_index_k_cache`, verify/implement `fast_topk_v2` / `fast_topk_transform(_ragged)_fused`, and optimize KPool Triton/SYCL kernels (`kpool_softmax_rotate_write_cache`, `kpool_assemble_softmax_rotate_write_cache`, `kpool_write_tail_and_maybe_compress`, KPool metadata fusion).
   - **Xeon CPU**: Fuse `k_norm + quant + store` and `topk + page_table transform` in C++/AVX-512; implement native CPU KPool compress write and fused top-k mapping.
3. **FP8 KV Cache Dequantization (if FP8 KV is enabled)**:
   - Implement `dequantize_k_cache_paged_dsa` (or fuse online dequantization directly inside sparse MLA kernels) on both XPU and Xeon CPU (Xeon: **PR Open** in [PR #62400](https://github.com/sgl-project/sglang/pull/62400)).
4. **Shared Expert Fusion into Routed MoE (`E=288 -> 289, topk=8 -> 9`)**:
   - Enable `num_fused_shared_experts=1` in `biased_grouped_topk_cpu` (Xeon: **Done** in [PR #60438](https://github.com/sgl-project/sglang/pull/60438)) and `topk_sigmoid` (XPU), verify `swiglu_limit=10.0` compatibility, and relax `Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason` for Xeon/XPU.

---

### P2: Decode Latency & Cross-Layer Fusions

1. **KDA Fused Decode (`kda_fused_decode`: conv1d + KDA recurrence + `o_norm(sigmoid)`)**:
   - **Xeon CPU**: Implement `kda_fused_decode_cpu` to keep intermediate Q/K/V and state updates in cache instead of round-tripping through L3/DDR.
   - **Intel XPU**: Implement SYCL `kda_fused_decode` (or fused Triton packed decode) for low-latency small-batch decode.
2. **Cross-Layer mHC Fusion (`hc_ffn_post_pre`)**:
   - Fuse the previous layer's `hc_post` with the next layer's `hc_pre` pre-norm GEMM to eliminate one full `[S, 4, H]` residual read/write per layer during small-batch decode, and enable it in `deepseek_v4_fused_mhc.py` for Xeon (**Done**: `mhc_fused_post_pre_cpu` in [PR #60044](https://github.com/sgl-project/sglang/pull/60044)) and XPU.
3. **Small-Batch KDA Projection Check**:
   - Profile `ColumnParallelBatchedLinear` (`fused_fg_b_proj`, `torch.bmm` with `batch=2`) on Xeon AMX and XPU oneDNN for small decode batch sizes; replace with two GEMMs or a specialized small-M batched GEMM if `bmm` underperforms.

## Verification & Profiling Plan

- **Unit & Numerical Parity**:
  - Compare each new Xeon/XPU kernel against the PyTorch reference (and CUDA kernel outputs where available) across decode (`T=1..32`), prefill (`T=128..8192`), and MTP target-verify shapes.
  - Specifically verify `swiglu_limit=10.0`, `activation="sigmoid"` in `o_norm`, FP32 router `correction_bias` tie-breaking at `E=288`, Sinkhorn-20 convergence in `hc_pre`, and KPool tail token indices.
- **End-to-End Accuracy**:
  - Run `sgl-eval` (e.g. GSM8K) on GLM-5-Next for both Xeon CPU and Intel XPU after P0 bring-up and after each P1/P2 fusion lands.
- **Performance Profiling**:
  - Profile layer-by-layer breakdown (KDA vs DSA/KPool vs mHC vs MoE) on both prefill and decode using `perf`/`vtune` (Xeon) and `unitrace`/PyTorch profiler (XPU) to validate that each fusion removes a measured bottleneck.

## Progress & PR Tracker (Xeon CPU)

| # | PR | Scope | Status | Highlights |
| :--- | :--- | :--- | :--- | :--- |
| `[1/N]` | [sglang#54628](https://github.com/sgl-project/sglang/pull/54628) | KDA decode & MTP target verify on CPU | Merged | `is_kda` + `lower_bound` support in `fused_sigmoid_gating_delta_rule_update_cpu` |
| `[2/N]` | [sglang#54917](https://github.com/sgl-project/sglang/pull/54917) | KDA `o_norm` sigmoid activation | Merged | `activation="sigmoid"` in `fused_rmsnorm_gated_cpu` |
| `[3/N]` | [sglang#54950](https://github.com/sgl-project/sglang/pull/54950) | Clamped SwiGLU (`silu_and_mul_clamp`) | Merged | Native CPU `silu_and_mul_clamp_cpu` |
| `[4/N]` | [sglang#60044](https://github.com/sgl-project/sglang/pull/60044) | mHC CPU kernels (`pre`, `post`, `fused_post_pre`, DSV4.1 split ops) | Merged | `N=4` specialized, `cpu::Workspace`, `PackedWeightCache` (first BF16 call prepack), AMX-BF16x2 BRGEMM (`S>=128`), AVX-512 4-token tiling, Split-K/Split-H decode, `torch.compile(fullgraph=True)`. Xeon 40T (`H=4096`): `mhc_pre_cpu` 14.0x–165.8x vs eager (`30.4 us` @ `S=1`, `386.9 us` @ `S=1K`, `1404.4 us` @ `S=4K`); `mhc_post_cpu` 10.5x–303.2x (`5.9 us` @ `S=1`, `105.9 us` @ `S=1K`); `mhc_fused_post_pre_cpu` 1.06x–1.59x vs unfused & 15.1x–173.4x vs eager (`33.9 us` @ `S=1`, `61.5 us` @ `S=20`, `2807.3 us` @ `S=4K`) |
| `[5/N]` | [sglang#60096](https://github.com/sgl-project/sglang/pull/60096) | KDA prefill (`chunk_kda_cpu`), FP32 `causal_conv1d`, and GDN/KDA prefill optimization | Merged | Native AMX/AVX-512 `chunk_kda_cpu` (`BC=16` sub-chunked BRGEMM, `kMaxDiagSpan=76`, `B_f32` recurrence, `d_sub` reuse, FP32 `solve_tril`, fused & wave-tiled + `Dv`-split, optional in-place `out`), unified 4-BRGEMM GDN/KDA inter-chunk (`[w; qg] @ S`), fused GDN intra (`[q; k] @ k^T`, `apply_beta_pack_vnni2`, L1d buffers, thread-aligned `wave_chunks`), FP32 `causal_conv1d` weights + `KDAAttnBackend` prefill wiring. Xeon 40T (`libtcmalloc`, BF16): `chunk_kda_cpu` up to **3.09 TFLOP/s** (`3.56 ms` @ `T=1K`, `30.36 ms` @ `T=8K` on GLM-5.3-Flash TP1); `chunk_gated_delta_rule_cpu` **1.48x geomean** vs `main` across 28 Qwen3.5 TP1–TP8 shapes (up to **4.12 TFLOP/s** / **2.25x** on TP4/TP8) |
| `[6/N]` | [sglang#60438](https://github.com/sgl-project/sglang/pull/60438) | Arbitrary `num_experts` (`E=288`) & CPU MoE top-k kernel optimization | Merged | Removed `switch(num_experts)` template dispatch across `topk_sigmoid_cpu`, `topk_softmax_cpu`, `grouped_topk_cpu`, and `biased_grouped_topk_cpu` (arbitrary `E` incl. `E=288` with FP32 `correction_bias` & fused shared expert, strided rows, `M=0`), `DISPATCH_STACK_SIZE` (`256/512/1024` + `std::vector` fallback), `num_groups==1` fast path, AVX-512 threshold-filtered `SmallTopK` & single-pass `sigmoid_with_bias` / `group_top2_sum` / `group_max`, `parallel_for` `threshold` to skip OpenMP fork/join on small `M`, and register-tiled AVX-512 `tinygemm_kernel_nt` in `fused_moe_router_cpu`. Xeon 40T: `biased_grouped_topk_cpu` (GLM-5-Next `E=288, G=1, k=8`) **2.01x** @ `M=8` (`9.61 us`) & **1.53x** @ `M=4K` (`70.96 us`); `topk_sigmoid_cpu` up to **2.43x** @ `M=8`; `fused_moe_router_cpu` **2.27x–3.04x** @ `M=1K` |
| `[7/N]` | [sglang#62400](https://github.com/sgl-project/sglang/pull/62400) | CPU sparse MLA (`flash_mla_sparse_fwd_cpu`) & paged FP8 DSA KV dequant (`dequantize_k_cache_paged_dsa_cpu`) | Open | AMX/AVX-512 `flash_mla_sparse_fwd_cpu` (unified prefill/decode, load-once pack-twice VNNI-2, adaptive `BLOCK_N` in `{512, 256, 64}`, 1-stage vs 2-stage Split-KV via `cpu::Workspace`, NoPE MLA `d_v=256` & DSV3.2/V4.1 `attn_sink`/`topk_length`, BF16 + fused online FP8 dequant) and AVX-512 `dequantize_k_cache_paged_dsa_cpu` (reusing `vec_pack.h` `mm512_load_vec` bit-exact FP8→BF16, 2D/3D/4D + non-packed `paged_layout` via offset lambda, `parallel_for(n, threshold, f)` overload, wired in `dequant_k_cache.py`). Xeon 40T (`libtcmalloc`, random gather): `dequantize_k_cache_paged_dsa_cpu` **23.2x–55.7x** vs PyTorch native (`8.72 us` @ `T=128` 256+0, `121.6 us` / **419.3 GB/s** @ `T=32K` 512+0, `136.6 us` / **434.6 GB/s** @ `T=32K` 512+64) |

### Next Steps (Xeon CPU — Kernel-First Execution Order)

`[1/N]`–`[6/N]` are merged and `[7/N]` (`flash_mla_sparse_fwd_cpu` + `dequantize_k_cache_paged_dsa_cpu`) is open in [sglang#62400](https://github.com/sgl-project/sglang/pull/62400). Remaining Xeon CPU work will continue in a **kernel-first, then end-to-end adaptation** order:

1. **Phase 1 — Key CPU Kernels (`[8/N]`+)**:
   - **Native Sparse MLA** (**PR Open**: [sglang#62400](https://github.com/sgl-project/sglang/pull/62400)):
     - [x] `flash_mla_sparse_fwd_cpu` — AMX sparse MLA forward (prefill & decode) gathering directly from paged KV cache via top-k `indices`, supporting NoPE MLA (`qk_rope_head_dim=0`, `qk_nope_head_dim=256`, `v_head_dim=256`).
     - [x] `dequantize_k_cache_paged_dsa_cpu` — Paged FP8 DSA KV cache dequantization (plus fused online dequant inside `flash_mla_sparse_fwd_cpu` when FP8 KV is enabled).
   - **DSA Indexer & KPool**:
     - `fp8_mqa_logits_cpu` — Prefill/extend indexer MQA logits over FP8 `q` and contiguous FP8 `k` (+ scales) with per-head weights.
     - `fp8_paged_mqa_logits_cpu` — Decode indexer MQA logits over FP8 `q` and paged FP8 index K cache via `block_table`.
     - `fast_topk_v2_cpu` — Per-row top-k selection over indexer logits with variable `lengths` and optional `row_starts`.
     - `fast_topk_transform_fused_cpu` / `fast_topk_transform_ragged_fused_cpu` — Fused top-k selection + `page_table` / ragged offset index translation.
     - `fused_store_index_k_cache_cpu` — Fused FP8 quantization and scatter-write of indexer keys into the paged index K cache.
     - `kpool_softmax_rotate_write_cache_cpu` / `kpool_assemble_softmax_rotate_write_cache_cpu` / `kpool_write_tail_and_maybe_compress_cpu` / `scatter_kpool_tail_updates_cpu` — KPool compression (softmax-weighted pool reduction + Hadamard rotation + FP8 quantize/write) and tail buffer updates (`index_kpool > 1`).
   - **KDA 3-in-1 Fused Decode**:
     - `kda_fused_decode_cpu` — Fused `causal_conv1d_update` + KDA recurrent state update + `o_norm(sigmoid)` in a single pass to avoid L3/DDR round-trips during decode.
2. **Phase 2 — End-to-End Model Adaptation & Verification**:
   - Wire CPU backend into `DSAAttnBackend`, `DSAIndexer`, `DSAIndexerKPool`, and adapt `intel_amx_backend` MLA paths for NoPE MLA (`qk_rope_head_dim=0`, `d_v=256`).
   - Relax `Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason` for Xeon CPU (`E=288 -> 289`, `topk=8 -> 9`, backed by `#60438`) and verify FP8 MoE `swiglu_limit=10.0` end-to-end.
   - Profile small-batch KDA projection (`ColumnParallelBatchedLinear` / `fused_fg_b_proj`).
   - Run end-to-end `sgl-eval` accuracy checks (e.g. GSM8K) and layer-by-layer `perf`/`vtune` profiling on GLM-5.3-Flash.

## Deliverables

- P0 functional bring-up PRs on SGLang / `sgl-kernel` / `sgl-kernel-xpu` so GLM-5-Next runs end-to-end on Xeon CPU and Intel XPU without eager PyTorch fallbacks.
- P1 native kernels for KDA, mHC, DSA/KPool, sparse MLA, and fused shared-expert MoE.
- P2 fused decode kernels (`kda_fused_decode`, cross-layer `hc_ffn_post_pre`) with before/after latency and memory bandwidth measurements.
- Follow-up technical write-ups under `posts/` documenting the key CPU/XPU kernel optimization algorithms once validated.
