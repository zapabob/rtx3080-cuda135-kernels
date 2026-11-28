#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

constexpr int kNvfp4Threads = 256;
constexpr float kNvfp4E2M1Max = 6.0f;  // Max representable magnitude in FP4 E2M1

/// Blackwell NVFP4 (E2M1 + 16-element FP8 E4M3 block scale) quantization kernel.
/// Each thread processes one 16-element block (8 packed bytes) for maximum ILP and coalescing.
/// Uses CUDA 13.5 <cuda_fp4.h> __nv_cvt_float2_to_fp4x2:
/// - On Blackwell (sm_100a/sm_120a): lowers to native hardware FP4 conversion instructions.
/// - On Ampere (sm_86 RTX 3080): bit-exact portable conversion for cross-GPU checkpoint export.
__global__ void __launch_bounds__(kNvfp4Threads, 4)
quantize_fp16_to_nvfp4_kernel(
    const __half* __restrict__ src_fp16,
    __nv_fp4x2_storage_t* __restrict__ dst_fp4_packed,
    __nv_fp8_e4m3* __restrict__ dst_block_scales,
    std::size_t num_blocks,
    float global_scale) {
    const std::size_t block_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block_idx >= num_blocks) {
        return;
    }

    const std::size_t elem_offset = block_idx * kNvfp4BlockSize;
    float vals[kNvfp4BlockSize];
    float abs_max = 0.0f;

    // Load 16 FP16 elements (32 bytes = two 128-bit uint4 loads)
    const uint4 v0 = *reinterpret_cast<const uint4*>(src_fp16 + elem_offset);
    const uint4 v1 = *reinterpret_cast<const uint4*>(src_fp16 + elem_offset + 8);
    const __half2* h2_0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* h2_1 = reinterpret_cast<const __half2*>(&v1);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2_0[i]);
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        abs_max = fmaxf(abs_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2_1[i]);
        vals[8 + 2 * i] = f.x;
        vals[8 + 2 * i + 1] = f.y;
        abs_max = fmaxf(abs_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    // Compute per-16-element FP8 E4M3 block scale factor
    const float raw_scale = (abs_max > 0.0f) ? (abs_max / (kNvfp4E2M1Max * global_scale)) : 1.0f;
    const __nv_fp8_e4m3 q_scale(raw_scale);
    dst_block_scales[block_idx] = q_scale;

    const float eff_scale = static_cast<float>(q_scale) * global_scale;
    const float inv_scale = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;

    // Pack 16 floats -> 8 __nv_fp4x2_storage_t bytes (64-bit coalesced store)
    std::uint8_t packed_bytes[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 pair = make_float2(vals[2 * i] * inv_scale, vals[2 * i + 1] * inv_scale);
        packed_bytes[i] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
    }

    *reinterpret_cast<std::uint64_t*>(dst_fp4_packed + block_idx * 8U) =
        *reinterpret_cast<const std::uint64_t*>(packed_bytes);
}

/// Blackwell NVFP4 -> FP16 dequantization & Ampere bridge kernel.
/// Enables RTX 3080 (sm_86) to consume Blackwell NVFP4 checkpoints seamlessly and run on FP16 Tensor Cores.
__global__ void __launch_bounds__(kNvfp4Threads, 4)
dequantize_nvfp4_to_fp16_kernel(
    const __nv_fp4x2_storage_t* __restrict__ src_fp4_packed,
    const __nv_fp8_e4m3* __restrict__ src_block_scales,
    __half* __restrict__ dst_fp16,
    std::size_t num_blocks,
    float global_scale) {
    const std::size_t block_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block_idx >= num_blocks) {
        return;
    }

    const std::uint64_t packed64 = *reinterpret_cast<const std::uint64_t*>(src_fp4_packed + block_idx * 8U);
    const float eff_scale = static_cast<float>(src_block_scales[block_idx]) * global_scale;
    const __half2 scale_h2 = __float2half2_rn(eff_scale);

    __half2 out_h2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __nv_fp4x2_storage_t byte_pair = static_cast<__nv_fp4x2_storage_t>((packed64 >> (i * 8)) & 0xFFU);
        const __half2_raw raw_pair = __nv_cvt_fp4x2_to_halfraw2(byte_pair, __NV_E2M1);
        const __half2 val_h2 = __half2(raw_pair);
        out_h2[i] = __hmul2(val_h2, scale_h2);
    }

    const std::size_t elem_offset = block_idx * kNvfp4BlockSize;
    *reinterpret_cast<uint4*>(dst_fp16 + elem_offset) = *reinterpret_cast<const uint4*>(&out_h2[0]);
    *reinterpret_cast<uint4*>(dst_fp16 + elem_offset + 8) = *reinterpret_cast<const uint4*>(&out_h2[4]);
}

}  // namespace detail

void launch_quantize_fp16_to_nvfp4(
    const __half* d_src_fp16,
    __nv_fp4x2_storage_t* d_dst_fp4_packed,
    __nv_fp8_e4m3* d_dst_block_scales,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream) {
    if (d_src_fp16 == nullptr || d_dst_fp4_packed == nullptr || d_dst_block_scales == nullptr) {
        throw std::invalid_argument("launch_quantize_fp16_to_nvfp4 received null device pointer");
    }
    if (num_elements == 0 || (num_elements % kNvfp4BlockSize) != 0 || global_scale <= 0.0f) {
        throw std::invalid_argument("NVFP4 quantization requires num_elements multiple of 16 and global_scale > 0");
    }

    const std::size_t num_blocks = num_elements / kNvfp4BlockSize;
    const unsigned int grid_dim = static_cast<unsigned int>(
        (num_blocks + detail::kNvfp4Threads - 1U) / detail::kNvfp4Threads);

    detail::quantize_fp16_to_nvfp4_kernel<<<grid_dim, detail::kNvfp4Threads, 0, stream>>>(
        d_src_fp16, d_dst_fp4_packed, d_dst_block_scales, num_blocks, global_scale);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

void launch_dequantize_nvfp4_to_fp16(
    const __nv_fp4x2_storage_t* d_src_fp4_packed,
    const __nv_fp8_e4m3* d_src_block_scales,
    __half* d_dst_fp16,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream) {
    if (d_src_fp4_packed == nullptr || d_src_block_scales == nullptr || d_dst_fp16 == nullptr) {
        throw std::invalid_argument("launch_dequantize_nvfp4_to_fp16 received null device pointer");
    }
    if (num_elements == 0 || (num_elements % kNvfp4BlockSize) != 0 || global_scale <= 0.0f) {
        throw std::invalid_argument("NVFP4 dequantization requires num_elements multiple of 16 and global_scale > 0");
    }

    const std::size_t num_blocks = num_elements / kNvfp4BlockSize;
    const unsigned int grid_dim = static_cast<unsigned int>(
        (num_blocks + detail::kNvfp4Threads - 1U) / detail::kNvfp4Threads);

    detail::dequantize_nvfp4_to_fp16_kernel<<<grid_dim, detail::kNvfp4Threads, 0, stream>>>(
        d_src_fp4_packed, d_src_block_scales, d_dst_fp16, num_blocks, global_scale);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
