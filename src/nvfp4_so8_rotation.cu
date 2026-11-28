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

constexpr int kSo8Threads = 256;
constexpr float kSo8Nvfp4E2M1Max = 6.0f;
constexpr float kInvSqrt8 = 0.3535533905932737622f;  // 1 / sqrt(8)

/// In-register 8D orthogonal rotation H_8 in SO(8) (det = +1, H_8^T = H_8 = H_8^{-1}).
/// Uses 3-stage Fast Walsh-Hadamard butterfly (24 add/sub + 8 scale ops, zero shared memory)
/// to incoherently disperse outlier spikes across all 8 dimensions before 4-bit quantization.
__device__ __forceinline__ void apply_so8_hadamard_8d(float v[8]) {
    // Stage 1: stride 1
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    // Stage 2: stride 2
    float b0 = a0 + a2, b1 = a1 + a3;
    float b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7;
    float b6 = a4 - a6, b7 = a5 - a7;

    // Stage 3: stride 4 + orthogonal normalization 1/sqrt(8)
    v[0] = (b0 + b4) * kInvSqrt8;
    v[1] = (b1 + b5) * kInvSqrt8;
    v[2] = (b2 + b6) * kInvSqrt8;
    v[3] = (b3 + b7) * kInvSqrt8;
    v[4] = (b0 - b4) * kInvSqrt8;
    v[5] = (b1 - b5) * kInvSqrt8;
    v[6] = (b2 - b6) * kInvSqrt8;
    v[7] = (b3 - b7) * kInvSqrt8;
}

/// Fused 8D SO(8)/Hadamard Orthogonal Rotation + Blackwell NVFP4 (E2M1 + FP8 E4M3) Quantization.
/// Each thread processes one 16-element NVFP4 block (= two 8D SO(8) blocks) purely in registers.
__global__ void __launch_bounds__(kSo8Threads, 4)
quantize_fp16_so8_nvfp4_kernel(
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
    float v0_8[8];
    float v1_8[8];

    const uint4 raw0 = *reinterpret_cast<const uint4*>(src_fp16 + elem_offset);
    const uint4 raw1 = *reinterpret_cast<const uint4*>(src_fp16 + elem_offset + 8);
    const __half2* h2_0 = reinterpret_cast<const __half2*>(&raw0);
    const __half2* h2_1 = reinterpret_cast<const __half2*>(&raw1);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __half22float2(h2_0[i]);
        const float2 f1 = __half22float2(h2_1[i]);
        v0_8[2 * i] = f0.x;
        v0_8[2 * i + 1] = f0.y;
        v1_8[2 * i] = f1.x;
        v1_8[2 * i + 1] = f1.y;
    }

    // Apply 8D SO(8) orthogonal rotation to both 8-element sub-vectors, then couple via H_2 (H_16 = H_2 x H_8)
    // to match the exact 16-element NVFP4 block geometry (1/sqrt(16) = 0.25x peak outlier dispersion!)
    apply_so8_hadamard_8d(v0_8);
    apply_so8_hadamard_8d(v1_8);
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = v0_8[i];
        const float b = v1_8[i];
        v0_8[i] = (a + b) * kInvSqrt2;
        v1_8[i] = (a - b) * kInvSqrt2;
    }

    float abs_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        abs_max = fmaxf(abs_max, fmaxf(fabsf(v0_8[i]), fabsf(v1_8[i])));
    }

    const float raw_scale = (abs_max > 0.0f) ? (abs_max / (kSo8Nvfp4E2M1Max * global_scale)) : 1.0f;
    const __nv_fp8_e4m3 q_scale(raw_scale);
    dst_block_scales[block_idx] = q_scale;

    const float eff_scale = static_cast<float>(q_scale) * global_scale;
    const float inv_scale = (eff_scale > 1e-12f) ? (1.0f / eff_scale) : 0.0f;

    std::uint8_t packed_bytes[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        packed_bytes[i] = __nv_cvt_float2_to_fp4x2(
            make_float2(v0_8[2 * i] * inv_scale, v0_8[2 * i + 1] * inv_scale),
            __NV_E2M1,
            cudaRoundNearest);
        packed_bytes[4 + i] = __nv_cvt_float2_to_fp4x2(
            make_float2(v1_8[2 * i] * inv_scale, v1_8[2 * i + 1] * inv_scale),
            __NV_E2M1,
            cudaRoundNearest);
    }

    *reinterpret_cast<std::uint64_t*>(dst_fp4_packed + block_idx * 8U) =
        *reinterpret_cast<const std::uint64_t*>(packed_bytes);
}

/// Fused Blackwell NVFP4 Dequantization + Inverse 8D SO(8)/Hadamard Orthogonal Rotation.
__global__ void __launch_bounds__(kSo8Threads, 4)
dequantize_nvfp4_so8_fp16_kernel(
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

    float v0_8[8];
    float v1_8[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto p0 = static_cast<__nv_fp4x2_storage_t>((packed64 >> (i * 8)) & 0xFFU);
        const auto p1 = static_cast<__nv_fp4x2_storage_t>((packed64 >> ((4 + i) * 8)) & 0xFFU);
        const float2 f0 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(p0, __NV_E2M1)));
        const float2 f1 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(p1, __NV_E2M1)));
        v0_8[2 * i] = f0.x * eff_scale;
        v0_8[2 * i + 1] = f0.y * eff_scale;
        v1_8[2 * i] = f1.x * eff_scale;
        v1_8[2 * i + 1] = f1.y * eff_scale;
    }

    // H_16 = H_2 x H_8 is self-inverse (H_16^T = H_16)
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = v0_8[i];
        const float b = v1_8[i];
        v0_8[i] = (a + b) * kInvSqrt2;
        v1_8[i] = (a - b) * kInvSqrt2;
    }
    apply_so8_hadamard_8d(v0_8);
    apply_so8_hadamard_8d(v1_8);

    __half2 out0[4];
    __half2 out1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out0[i] = __floats2half2_rn(v0_8[2 * i], v0_8[2 * i + 1]);
        out1[i] = __floats2half2_rn(v1_8[2 * i], v1_8[2 * i + 1]);
    }

    const std::size_t elem_offset = block_idx * kNvfp4BlockSize;
    *reinterpret_cast<uint4*>(dst_fp16 + elem_offset) = *reinterpret_cast<const uint4*>(out0);
    *reinterpret_cast<uint4*>(dst_fp16 + elem_offset + 8) = *reinterpret_cast<const uint4*>(out1);
}

}  // namespace detail

void launch_quantize_fp16_so8_nvfp4(
    const __half* d_src_fp16,
    __nv_fp4x2_storage_t* d_dst_fp4_packed,
    __nv_fp8_e4m3* d_dst_block_scales,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream) {
    if (d_src_fp16 == nullptr || d_dst_fp4_packed == nullptr || d_dst_block_scales == nullptr) {
        throw std::invalid_argument("launch_quantize_fp16_so8_nvfp4 received null device pointer");
    }
    if (num_elements == 0 || (num_elements % kNvfp4BlockSize) != 0 || global_scale <= 0.0f) {
        throw std::invalid_argument("SO(8)+NVFP4 quantization requires num_elements multiple of 16 and global_scale > 0");
    }

    const std::size_t num_blocks = num_elements / kNvfp4BlockSize;
    const unsigned int grid_dim = static_cast<unsigned int>(
        (num_blocks + detail::kSo8Threads - 1U) / detail::kSo8Threads);

    detail::quantize_fp16_so8_nvfp4_kernel<<<grid_dim, detail::kSo8Threads, 0, stream>>>(
        d_src_fp16, d_dst_fp4_packed, d_dst_block_scales, num_blocks, global_scale);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

void launch_dequantize_nvfp4_so8_fp16(
    const __nv_fp4x2_storage_t* d_src_fp4_packed,
    const __nv_fp8_e4m3* d_src_block_scales,
    __half* d_dst_fp16,
    std::size_t num_elements,
    float global_scale,
    cudaStream_t stream) {
    if (d_src_fp4_packed == nullptr || d_src_block_scales == nullptr || d_dst_fp16 == nullptr) {
        throw std::invalid_argument("launch_dequantize_nvfp4_so8_fp16 received null device pointer");
    }
    if (num_elements == 0 || (num_elements % kNvfp4BlockSize) != 0 || global_scale <= 0.0f) {
        throw std::invalid_argument("SO(8)+NVFP4 dequantization requires num_elements multiple of 16 and global_scale > 0");
    }

    const std::size_t num_blocks = num_elements / kNvfp4BlockSize;
    const unsigned int grid_dim = static_cast<unsigned int>(
        (num_blocks + detail::kSo8Threads - 1U) / detail::kSo8Threads);

    detail::dequantize_nvfp4_so8_fp16_kernel<<<grid_dim, detail::kSo8Threads, 0, stream>>>(
        d_src_fp4_packed, d_src_block_scales, d_dst_fp16, num_blocks, global_scale);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
