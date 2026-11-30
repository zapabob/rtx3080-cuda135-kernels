#pragma once

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rtx3080 {

struct KernelBenchmarkMetrics {
    const char* name{""};
    double elapsed_ms{0.0};
    double throughput_primary{0.0};  // TFLOPS or GB/s depending on kernel
    const char* primary_unit{""};
    double max_abs_error{0.0};
    double max_rel_error{0.0};
    bool passed{false};
    // Non-zero only for evo-swizzle benchmarks: identifies the measured genome.
    int genome_swizzle{0};
    int genome_promote{0};
};

// -----------------------------------------------------------------------------
// 1. Ampere (sm_86) 3rd-Gen Tensor Core + cp.async 3-Stage Pipelined FP16 GEMM
//    C [M x N] (FP32) = A [M x K] (FP16, row-major) * B [K x N] (FP16, row-major)
//    Requirements: M, N must be positive multiples of 64; K a positive multiple of 32.
// -----------------------------------------------------------------------------
void launch_gemm_ampere_wmma_async(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 2. Memory-Bound Attention / LLM Kernel:
//    Fused Row-wise Online Softmax + Residual RMSNorm with:
//    - float4 128-bit vectorized coalesced loads/stores
//    - Ampere sm_86 dynamic Shared Memory opt-in (>48 KB up to 96 KB when needed)
//    - Optional L2 Persisting Cache Window (cudaAccessPolicyWindow) for weights
// -----------------------------------------------------------------------------
void launch_fused_softmax_rmsnorm_ampere(
    const float* d_input,
    const float* d_weight,
    float* d_output,
    int rows,
    int cols,
    float eps,
    bool enable_l2_persisting,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 3. General-Purpose Compute / Simulation Kernel (CUDA 13.5 + Warp Optimized):
//    - Uses CUDA 13.5 __sincos2pif intrinsic when CUDART_VERSION >= 13050
//    - Native warp-shuffle warp-aggregated atomics to eliminate L2/global contention
// -----------------------------------------------------------------------------
void launch_warp_wave_sim_cuda135(
    const float* d_phase_cycles,
    const float* d_amplitude,
    float* d_out_signal,
    float* d_out_total_energy,
    std::uint32_t* d_out_active_count,
    std::size_t n,
    float threshold,
    cudaStream_t stream = nullptr);

int query_warp_wave_sim_max_active_blocks_per_sm(int block_size);

// -----------------------------------------------------------------------------
// 4. W4A16 Group-wise Symmetric INT4 Weight-Only Quantized GEMM (Ampere sm_86):
//    - Cuts weight GDDR6X traffic by 4x vs FP16 (effectively bridging 3080 -> 3080 Ti+)
//    - B_q4 [K x N/2] packed uint8 (2 signed-offset-8 4-bit weights per byte: low/high nibble)
//    - scales [K/group_size x N] FP16 (group_size = 64)
//    - On-the-fly register dequantization -> Shared Memory -> 3rd-Gen Tensor Core WMMA
// -----------------------------------------------------------------------------
constexpr int kW4A16GroupSize = 64;

void launch_w4a16_gemm_ampere(
    const __half* d_a,
    const std::uint8_t* d_b_q4,
    const __half* d_scales,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 5. FlashAttention-2 Tiled Forward Kernel (Ampere sm_86):
//    - Q, K, V, O: [batch_heads, seq_len, head_dim] FP32 (head_dim = 64)
//    - O(N) memory footprint: never materializes N x N attention matrix in GDDR6X
//    - Sub-warp 8-thread register-resident Q/O accumulation + Online Softmax
// -----------------------------------------------------------------------------
void launch_flash_attention2_ampere(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    float* d_o,
    int batch_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 6. Blackwell NVFP4 (E2M1 + 16-element FP8 E4M3 Block Scale) Bidirectional Bridge:
//    - Quantize FP16 -> NVFP4 packed (__nv_fp4x2_storage_t) + FP8 E4M3 block scales
//    - Dequantize NVFP4 -> FP16 for Ampere sm_86 execution or Blackwell interop
//    - Uses CUDA 13.5 <cuda_fp4.h> intrinsics (native HW on Blackwell, portable on sm_86)
// -----------------------------------------------------------------------------
constexpr int kNvfp4BlockSize = 16;

void launch_quantize_fp16_to_nvfp4(
    const __half* d_src_fp16,
    __nv_fp4x2_storage_t* d_dst_fp4_packed,
    __nv_fp8_e4m3* d_dst_block_scales,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream = nullptr);

void launch_dequantize_nvfp4_to_fp16(
    const __nv_fp4x2_storage_t* d_src_fp4_packed,
    const __nv_fp8_e4m3* d_src_block_scales,
    __half* d_dst_fp16,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 7. Cross-Architecture Tensor Core Compatibility Layer (Ampere sm_86 <-> Blackwell sm_120a):
//    - Same NVFP4 checkpoint input (packed E2M1 + 16-elem FP8 E4M3 block scales)
//      executes directly on both RTX 3080 (3rd-Gen Tensor Core) and RTX 5060 Ti (5th-Gen Tensor Core)
//    - Blackwell sm_120a automatically uses native hardware e2m1x2 conversion instructions
// -----------------------------------------------------------------------------
struct TensorCoreCompatInfo {
    int sm_major{0};
    int sm_minor{0};
    bool supports_fp16_mma{false};
    bool supports_bf16_tf32_mma{false};
    bool supports_cp_async{false};
    bool supports_native_fp8_tc{false};
    bool supports_native_nvfp4_tc{false};
    const char* tensorcore_gen{""};
    const char* nvfp4_exec_path{""};
};

TensorCoreCompatInfo query_tensorcore_compat_info(int device_id = 0);

void launch_nvfp4_tensorcore_gemm(
    const __half* d_a,
    const __nv_fp4x2_storage_t* d_b_nvfp4,
    const __nv_fp8_e4m3* d_b_block_scales,
    float global_scale,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 8. Tensor Core FP32-Accumulate Rate Probe (gpu-unlock Before/After Diagnostic):
//    - Measures peak FP16-acc vs FP16/BF16/TF32 (FP32-acc) Tensor Core saturation
//    - Detects GeForce half-rate cap (~0.50x) vs full-rate unlocked (~1.00x)
// -----------------------------------------------------------------------------
struct TensorCoreRateProbeResult {
    double fp16_acc_fp16_tflops{0.0};
    double fp16_acc_fp32_tflops{0.0};
    double bf16_acc_fp32_tflops{0.0};
    double tf32_acc_fp32_tflops{0.0};
    double fp32_to_fp16_ratio{0.0};
    bool full_rate_fp32_acc_detected{false};
    const char* status_label{""};
};

TensorCoreRateProbeResult run_tensorcore_rate_probe(
    bool verify_only,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 9. Windows-Friendly Full-Rate (2x) GeForce Tensor Core GEMM:
//    - Uses FULL-RATE FP16-accumulate Tensor Core (uncapped on stock Windows GeForce)
//    - Promotes FP16 partial sums to FP32 master accumulators every 128 K-elements
//      to prevent overflow/drift while achieving up to 2x throughput without kernel drivers
// -----------------------------------------------------------------------------
void launch_gemm_ampere_fp16acc_promoted(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 10. Evolutionary-Tuned 128x128x32 L2-Swizzled 2x Full-Rate GEMM:
//     - 64 FLOP/Byte arithmetic intensity (2x vs 64x64x32) via 4x2 warp outer-product
//     - 2D L2-cache-friendly CTA swizzling (swizzle_m in {4, 8, 16})
//     - Full-rate FP16-acc inner loop + K-chunk FP32 promotion (promote_interval_tiles in {4, 8})
// -----------------------------------------------------------------------------
void launch_gemm_ampere_evo_swizzle(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int swizzle_m = 8,
    int promote_interval_tiles = 4,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 11. Gen-2 Evolutionary GEMM (Register-Lean Full-Rate FP16-Acc + Reg Double-Buf):
//     variant_id: 0=(128x128,2s,sw8), 1=(128x128,2s,sw4),
//                 2=(128x64,3s,sw8),  3=(128x64,3s,sw4), 4=(128x64,2s,sw8)
// -----------------------------------------------------------------------------
void launch_gemm_ampere_evo_v2(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int variant_id = 0,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 12. Gen-3 SOTA Research Kernel (PTX ldmatrix.x4 + mma.sync.m16n8k16 + XOR Swizzle):
//     - Zero-padding XOR bank-conflict-free 3-stage 48 KB shared memory pipeline
//     - Direct PTX hardware ldmatrix.x4(.trans) & mma.sync.m16n8k16.f16 (2x full-rate)
//     - 2D L2 CTA swizzle + K-chunk FP32 promotion + direct float2 coalesced epilogue
// -----------------------------------------------------------------------------
void launch_gemm_ampere_ptx_ldmatrix_xor(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 13. Fused 8D SO(8)/Hadamard Orthogonal Rotation + Blackwell NVFP4 Quantization:
//     - Disperses LLM activation/weight outliers across 8D orthogonal subspaces in registers
//     - Zero extra memory footprint (H_8^T = H_8 self-inverse)
//     - Substantially boosts NVFP4 (E2M1) SQNR (dB) on heavy-tailed outlier tensors
// -----------------------------------------------------------------------------
void launch_quantize_fp16_so8_nvfp4(
    const __half* d_src_fp16,
    __nv_fp4x2_storage_t* d_dst_fp4_packed,
    __nv_fp8_e4m3* d_dst_block_scales,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream = nullptr);

void launch_dequantize_nvfp4_so8_fp16(
    const __nv_fp4x2_storage_t* d_src_fp4_packed,
    const __nv_fp8_e4m3* d_src_block_scales,
    __half* d_dst_fp16,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 14. SO(8)T Dedicated CUDA 13.5 Kernel: Sub-Warp Width-8 Octonion (O) Triality Projection
//     - Computes Q (x*w_q), K (w_k*x), V (conj(x)*w_v) in a single fused pass
//     - 1/8th parameter count vs dense [D_out, D_in] layers (8 params per 8x8 block)
//     - Zero shared memory: 100% register-resident via __shfl_sync(..., 8)
// -----------------------------------------------------------------------------
void launch_so8t_triality_projection(
    const float* d_x,
    const float* d_w_q,
    const float* d_w_k,
    const float* d_w_v,
    float* d_out_q,
    float* d_out_k,
    float* d_out_v,
    int batch,
    int in_groups,
    int out_groups,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 15. SO(8)T Octonion Tensor Core GEMM (On-the-Fly 8x8 R(w) Expansion + 2x Full-Rate TC):
//     - Keeps 1/8th parameter count in Global Memory (512B/tile vs 4096B dense)
//     - Expands 8x8 octonion right-multiplication matrices in Shared Memory
//     - Executes at full Tensor Core throughput (tens of TFLOPS!) with 2D L2 swizzling
// -----------------------------------------------------------------------------
void launch_so8t_octonion_tc_gemm(
    const __half* d_x,
    const __half* d_w_oct,
    float* d_y,
    int m,
    int in_groups,
    int out_groups,
    cudaStream_t stream = nullptr);

// -----------------------------------------------------------------------------
// 16. Spin(8) Triality Triple-Inference Fused Tensor Core GEMM (1/24 Params!):
//     - Simultaneously computes Y_v (X*W), Y_sp (X*conj(W)), Y_sm (W*X) in ONE pass
//     - 1 single weight read (1/24th of 3 dense matrices!) + 3x register reuse of X
//     - Exact 32 KiB zero-padding XOR 2-stage pipeline + direct PTX ldmatrix+mma
// -----------------------------------------------------------------------------
void launch_so8t_triality_triple_tc_gemm(
    const __half* d_x,
    const __half* d_w_oct,
    float* d_y_v,
    float* d_y_sp,
    float* d_y_sm,
    int m,
    int in_groups,
    int out_groups,
    cudaStream_t stream = nullptr);

}  // namespace rtx3080
