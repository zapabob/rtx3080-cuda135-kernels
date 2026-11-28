# Implementation Log: RTX 3080 (`sm_86`) × CUDA 13.5 Kernel Optimization & Blackwell NVFP4 / Tensor Core Compat Suite

- **Date**: 2026-11-28
- **Author**: Antigravity (Gemini)
- **Workspace**: `C:\Users\downl\Desktop\rtx3080-cuda135-kernels`
- **Toolchain**: CUDA Toolkit 13.5 (`V13.5.37`), MSVC 19.44.35230.0 (VS2022), CMake 4.4.0, Ninja 1.13.2
- **Targets**: `86-real;86-virtual;120a-real` (RTX 3080 Ampere `sm_86` + RTX 5060 Ti Blackwell `sm_120a`)

## 1. Overview
Extended the RTX 3080 (`sm_86`) × CUDA 13.5 kernel suite with four high-impact LLM/AI kernels and an Ampere ↔ Blackwell Tensor Core / NVFP4 compatibility layer:
1. **FP16→FP32 3-Stage `cp.async` Tensor Core GEMM** (`src/gemm_ampere_wmma_async.cu`)
2. **Fused Online Softmax + RMSNorm** with 64 KB Shared Memory opt-in & L2 Persisting (`src/memory_bound_ampere.cu`)
3. **CUDA 13.5 `__sincos2pif` + Warp-Aggregated Atomics** (`src/warp_compute_cuda135.cu`)
4. **W4A16 Group-wise Symmetric INT4 GEMM** (`src/w4a16_gemm_ampere.cu`) — 4x weight bandwidth reduction
5. **FlashAttention-2 Causal Tiled Kernel** (`src/flash_attention2_ampere.cu`) — O(N) memory, sub-warp 8-thread register-resident Q/O
6. **Blackwell NVFP4 Bidirectional Conversion Bridge** (`src/nvfp4_bridge_blackwell.cu`) — FP16 ↔ NVFP4 (`E2M1` + 16-element FP8 `E4M3` block scale)
7. **Cross-Architecture NVFP4 Tensor Core GEMM** (`src/tensorcore_compat_nvfp4.cu`) — single NVFP4 checkpoint runs directly on Ampere 3rd-Gen Tensor Core (`sm_86`) and Blackwell 5th-Gen Tensor Core (`sm_120a`)

## 2. Key Engineering Fixes During Verification
- Fixed warp divergence deadlock in `flash_attention2_ampere.cu`: moved `subwarp8_reduce_sum` (`__shfl_xor_sync(0xffffffffU, ...)`) outside the `if (causal && kv_col > q_row)` branch so all 32 warp lanes participate unconditionally before causal masking.
- Enabled `120a-real` in `CMakeLists.txt` so CUDA 13.5 `<cuda_fp4.h>` intrinsics lower to native Blackwell `cvt.rn.satfinite.e2m1x2.f32` / `cvt.rn.f16x2.e2m1x2` hardware instructions while remaining bit-compatible with `sm_86`.

## 3. Verification Evidence (`build-and-verify.ps1`, Exit Code 0)

### A. PTX Instruction & Register Audit (Zero Spills on `sm_86` and `sm_120a`)
- `gemm_ampere_wmma_async.sm_86.ptx`: `cp.async=28`, `mma.sync=20` (`67 regs`, `0 spills`)
- `memory_bound_ampere.sm_86.ptx`: `ld.global(.nc).v4.f32=10` (`53 regs`, `0 spills`)
- `warp_compute_cuda135.sm_86.ptx`: `shfl.sync=10` (`20 regs`, `0 spills`, `6 blocks/SM` = 100% occupancy)
- `w4a16_gemm_ampere.sm_86.ptx`: `mma.sync=4` (`62 regs`, `0 spills`)
- `flash_attention2_ampere.sm_86.ptx`: `shfl.sync.bfly=192`
- `nvfp4_bridge_blackwell.sm_120a.ptx`: **`native e2m1x2 cvt=16`** (`sm_86`: `20 regs`, `0 spills`)
- `tensorcore_compat_nvfp4.sm_86.ptx`: `mma.sync=4` (Ampere 3rd-Gen TC, `52 regs`, `0 spills`)
- `tensorcore_compat_nvfp4.sm_120a.ptx`: **`native e2m1x2 cvt=24`, `mma.sync=12`** (Blackwell 5th-Gen TC, `68 regs`, `0 spills`)

### B. Runtime Benchmark & Accuracy Verification (Host RTX 5060 Ti `sm_120`, CUDA 13.5 `13050`)
| Benchmark | Time (ms) | Throughput | Max Abs Err | Status |
|---|---:|---:|---:|:---:|
| `gemm_ampere_wmma_async` | 0.4710 | 36.47 TFLOPS | `0.00e+00` | PASS |
| `fused_softmax_rmsnorm_ampere` (L2 OFF) | 0.3679 | 365.00 GB/s | `1.45e-08` | PASS |
| `fused_softmax_rmsnorm_ampere` (L2 ON) | 0.5132 | 261.64 GB/s | `1.45e-08` | PASS |
| `warp_wave_sim_cuda135` | 0.5553 | 362.53 GB/s | `6.16e-07` | PASS |
| `w4a16_gemm_ampere` | 0.5323 | 32.27 TFLOPS | `0.00e+00` | PASS |
| `flash_attention2_ampere` (Causal, D=64) | 0.6160 | 1.74 TFLOPS | `4.50e-08` | PASS |
| `nvfp4_bridge_blackwell` (SQNR=20.44 dB) | 0.2165 | 397.16 GB/s | RMSE `0.0951` | PASS |
| `nvfp4_tensorcore_compat_gemm` | 0.4689 | **36.64 TFLOPS** | `0.00e+00` | PASS |

## 4. Residual Risks & Next Steps
- **Residual Risk**: NVIDIA SDK header `cuda_fp4.hpp(480)` emits MSVC `C4100` (unreferenced parameter in third-party CUDA header) under `/W4`; all project source code has 0 warnings.
- **Next Steps**:
  1. When RTX 3080 is installed, run `.\scripts\build-and-verify.ps1 -StrictSm86Only` to benchmark native `sm_86` performance on real hardware.
  2. Use `nvfp4_bridge_blackwell` + `nvfp4_tensorcore_compat_gemm` to share identical NVFP4 checkpoints seamlessly between RTX 3080 (`sm_86`) and RTX 5060 Ti (`sm_120a`).
