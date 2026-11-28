# SO(8)T / Spin(8) Octonion Quantized GGUF v3 Specification (`llama.cpp-spin8` Compatible)

## Overview
This document defines the binary GGUF v3 tensor layouts bridging `zapabob/llama.cpp-spin8`, `zapabob/inkling2-cuda-engine`, and `zapabob/rtx3080-cuda135-kernels` (`59.44 TFLOPS` single-output & `60.95 TFLOPS` Spin(8) Triality triple-inference Tensor Core kernels).

## GGUF Metadata Keys
- `general.architecture` (`string`): `"so8t-spin8"`
- `so8t.algebra` (`string`): `"cayley-dickson-octonion"`
- `so8t.triality_enabled` (`bool`): `true` when one weight tensor drives $(V_8, S_8^+, S_8^-)$ simultaneously
- `so8t.compression_ratio` (`uint32`): `8` (single octonion linear) or `24` (fused Spin(8) Triality Q/K/V or MoE Gate/Up/Aux)

## Tensor Types & Compression Ratios (vs. FP16 Dense)

| GGML Type ID | Name | Binary Layout per Block | Effective Bits / Dense Param | Compression vs. FP16 Dense | Triality 3x Q/K/V Compression |
|---:|---|---|---:|---:|---:|
| `108` | `GGML_TYPE_SO8T_OCT_F16` | `[out_groups, in_groups, 8]` FP16 (`16 B / octonion`) | `2.000 bits` | **`8.0×`** | **`24.0×`** |
| `109` | `GGML_TYPE_SO8T_OCT_NVFP4` | 16-elem (`2 octonions`): `8 B` E2M1 + `2 B` FP16 scale (`10 B`) | `0.625 bits` | **`25.6×`** | **`76.8×`** |

## Direct Hardware Mapping
- `GGML_TYPE_SO8T_OCT_F16` maps **zero-copy** directly into `launch_so8t_octonion_tc_gemm` (`59.44 TFLOPS`) and `launch_so8t_triality_triple_tc_gemm` (`60.95 TFLOPS`) via hardware `SHFL.SYNC.BFLY` expansion.
- `GGML_TYPE_SO8T_OCT_NVFP4` dequantizes 2 octonions per 16-element block directly in registers using Blackwell native `cvt.rn.satfinite.e2m1x2` or Ampere bit-unpack before `SHFL.SYNC.BFLY` expansion.
