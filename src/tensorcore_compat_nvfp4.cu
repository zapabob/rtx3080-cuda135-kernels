#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

// Cross-architecture NVFP4 Tensor Core GEMM tile configuration:
// - CTA tile: 64 x 64 x 32 (8 warps = 256 threads)
// - A tile: 64 x 32 FP16 = 256 chunks of 8 halfs (16B cp.async)
// - B_nvfp4 tile: 32 x 64 NVFP4 = 32 x 4 blocks of 16 elements = 128 blocks total
//   -> First 128 threads each load 1 NVFP4 block (8 bytes packed + 1 byte FP8 E4M3 scale)
//      and unpack 16 FP16 elements into shared memory:
//      * On Ampere sm_86: portable bit-exact E2M1 -> FP16 dequant -> 3rd-Gen Tensor Core mma.sync
//      * On Blackwell sm_120a: native HW cvt.rn.f16x2.e2m1x2 -> 5th-Gen Tensor Core mma.sync
constexpr int kTcBlockM = 64;
constexpr int kTcBlockN = 64;
constexpr int kTcBlockK = 32;
constexpr int kTcWarpM = 32;
constexpr int kTcWarpN = 16;
constexpr int kTcWmmaM = 16;
constexpr int kTcWmmaN = 16;
constexpr int kTcWmmaK = 16;
constexpr int kTcSmemPad = 8;
constexpr int kTcSmemAStride = kTcBlockK + kTcSmemPad;  // 40 halfs
constexpr int kTcSmemBStride = kTcBlockN + kTcSmemPad;  // 72 halfs
constexpr int kTcThreads = 256;

__device__ __forceinline__ void tc_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void tc_cp_async_commit_and_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__global__ void __launch_bounds__(kTcThreads, 2)
nvfp4_tensorcore_compat_gemm_kernel(
    const __half* __restrict__ a,
    const __nv_fp4x2_storage_t* __restrict__ b_nvfp4,
    const __nv_fp8_e4m3* __restrict__ b_block_scales,
    float global_scale,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ alignas(16) __half smem_a[kTcBlockM][kTcSmemAStride];
    __shared__ alignas(16) __half smem_b[kTcBlockK][kTcSmemBStride];

    const int block_row = static_cast<int>(blockIdx.y) * kTcBlockM;
    const int block_col = static_cast<int>(blockIdx.x) * kTcBlockN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / 4) * kTcWarpM;
    const int warp_col = (warp_id % 4) * kTcWarpN;

    // A async copy mapping (256 threads x 8 halfs = 64 x 32)
    const int a_row = tid / 4;
    const int a_col = (tid % 4) * 8;

    // B NVFP4 block mapping: 32 rows x 4 blocks/row (each block = 16 cols) = 128 blocks
    const int b_row = tid / 4;            // 0..31 (for tid < 128)
    const int b_blk_in_row = tid % 4;     // 0..3
    const int b_col = b_blk_in_row * 16;  // 0, 16, 32, 48
    const int packed_n = n / 2;
    const int scale_n = n / kNvfp4BlockSize;

    wmma::fragment<wmma::accumulator, kTcWmmaM, kTcWmmaN, kTcWmmaK, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    const int num_k_tiles = k / kTcBlockK;

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int k_offset = k_tile * kTcBlockK;

        // 1. Async load FP16 activation tile A via cp.async
        tc_cp_async_cg_16b(
            &smem_a[a_row][a_col],
            a + (block_row + a_row) * k + (k_offset + a_col));

        // 2. Load 16-element NVFP4 block (8 bytes packed + 1 byte FP8 E4M3 scale) and unpack to FP16
        if (tid < 128) {
            const int global_k = k_offset + b_row;
            const int global_col = block_col + b_col;
            const std::uint64_t packed64 = *reinterpret_cast<const std::uint64_t*>(
                b_nvfp4 + static_cast<std::size_t>(global_k) * packed_n + (global_col / 2));
            const __nv_fp8_e4m3 q_scale =
                b_block_scales[static_cast<std::size_t>(global_k) * scale_n + (global_col / kNvfp4BlockSize)];
            const __half2 scale_h2 = __float2half2_rn(static_cast<float>(q_scale) * global_scale);

            __half2 out_h2[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_fp4x2_storage_t byte_pair =
                    static_cast<__nv_fp4x2_storage_t>((packed64 >> (i * 8)) & 0xFFU);
                const __half2_raw raw_pair = __nv_cvt_fp4x2_to_halfraw2(byte_pair, __NV_E2M1);
                out_h2[i] = __hmul2(__half2(raw_pair), scale_h2);
            }

            *reinterpret_cast<uint4*>(&smem_b[b_row][b_col]) = *reinterpret_cast<const uint4*>(&out_h2[0]);
            *reinterpret_cast<uint4*>(&smem_b[b_row][b_col + 8]) = *reinterpret_cast<const uint4*>(&out_h2[4]);
        }

        tc_cp_async_commit_and_wait();
        __syncthreads();

        // 3. Tensor Core WMMA accumulation (3rd-Gen on sm_86 / 5th-Gen on sm_120a)
        #pragma unroll
        for (int k_sub = 0; k_sub < kTcBlockK; k_sub += kTcWmmaK) {
            wmma::fragment<wmma::matrix_a, kTcWmmaM, kTcWmmaN, kTcWmmaK, __half, wmma::row_major> frag_a0;
            wmma::fragment<wmma::matrix_a, kTcWmmaM, kTcWmmaN, kTcWmmaK, __half, wmma::row_major> frag_a1;
            wmma::fragment<wmma::matrix_b, kTcWmmaM, kTcWmmaN, kTcWmmaK, __half, wmma::row_major> frag_b;

            wmma::load_matrix_sync(frag_a0, &smem_a[warp_row][k_sub], kTcSmemAStride);
            wmma::load_matrix_sync(frag_a1, &smem_a[warp_row + kTcWmmaM][k_sub], kTcSmemAStride);
            wmma::load_matrix_sync(frag_b, &smem_b[k_sub][warp_col], kTcSmemBStride);

            wmma::mma_sync(acc[0], frag_a0, frag_b, acc[0]);
            wmma::mma_sync(acc[1], frag_a1, frag_b, acc[1]);
        }

        __syncthreads();
    }

    float* c_out0 = c + (block_row + warp_row) * n + (block_col + warp_col);
    float* c_out1 = c + (block_row + warp_row + kTcWmmaM) * n + (block_col + warp_col);
    wmma::store_matrix_sync(c_out0, acc[0], n, wmma::mem_row_major);
    wmma::store_matrix_sync(c_out1, acc[1], n, wmma::mem_row_major);
}

}  // namespace detail

TensorCoreCompatInfo query_tensorcore_compat_info(int device_id) {
    cudaDeviceProp prop{};
    RTX3080_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    TensorCoreCompatInfo info{};
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.supports_fp16_mma = (prop.major >= 7);
    info.supports_bf16_tf32_mma = (prop.major >= 8);
    info.supports_cp_async = (prop.major >= 8);
    info.supports_native_fp8_tc = (prop.major > 8) || (prop.major == 8 && prop.minor >= 9);
    info.supports_native_nvfp4_tc = (prop.major >= 10);

    if (prop.major >= 10) {
        info.tensorcore_gen = "5th-Gen Blackwell Tensor Core (Native FP4/FP8/FP16/BF16/TF32)";
        info.nvfp4_exec_path = "Blackwell Native HW e2m1x2 cvt + Tensor Core MMA";
    } else if (prop.major == 8 && prop.minor == 9) {
        info.tensorcore_gen = "4th-Gen Ada Tensor Core (FP8/FP16/BF16/TF32)";
        info.nvfp4_exec_path = "Portable NVFP4->FP16 On-the-Fly Dequant + 4th-Gen Tensor Core MMA";
    } else if (prop.major == 8) {
        info.tensorcore_gen = "3rd-Gen Ampere Tensor Core (sm_86 RTX 3080 / sm_80 A100: FP16/BF16/TF32/INT8)";
        info.nvfp4_exec_path = "Ampere On-the-Fly NVFP4->FP16 Dequant + 3rd-Gen Tensor Core MMA";
    } else if (prop.major == 7 && prop.minor == 5) {
        info.tensorcore_gen = "2nd-Gen Turing Tensor Core (sm_75 Tesla T4 / RTX 20-series: FP16/INT8)";
        info.nvfp4_exec_path = "Turing On-the-Fly NVFP4->FP16 Dequant + 2nd-Gen Tensor Core MMA (Sync Copy)";
    } else if (prop.major == 7 && prop.minor == 0) {
        info.tensorcore_gen = "1st-Gen Volta Tensor Core (sm_70 Tesla V100: FP16, requires CUDA 12.8 legacy build)";
        info.nvfp4_exec_path = "Volta On-the-Fly NVFP4->FP16 Dequant + 1st-Gen Tensor Core MMA (CUDA 12.8)";
    } else {
        info.tensorcore_gen = "Legacy GPU";
        info.nvfp4_exec_path = "Software Emulation Fallback";
    }
    return info;
}

void launch_nvfp4_tensorcore_gemm(
    const __half* d_a,
    const __nv_fp4x2_storage_t* d_b_nvfp4,
    const __nv_fp8_e4m3* d_b_block_scales,
    float global_scale,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (d_a == nullptr || d_b_nvfp4 == nullptr || d_b_block_scales == nullptr || d_c == nullptr) {
        throw std::invalid_argument("launch_nvfp4_tensorcore_gemm received null device pointer");
    }
    if (m <= 0 || n <= 0 || k <= 0 || global_scale <= 0.0f ||
        (m % detail::kTcBlockM) != 0 || (n % detail::kTcBlockN) != 0 || (k % detail::kTcBlockK) != 0) {
        throw std::invalid_argument("NVFP4 Tensor Core GEMM requires M,N multiples of 64, K multiple of 32, global_scale > 0");
    }

    const dim3 grid(static_cast<unsigned int>(n / detail::kTcBlockN),
                    static_cast<unsigned int>(m / detail::kTcBlockM),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kTcThreads), 1U, 1U);

    detail::nvfp4_tensorcore_compat_gemm_kernel<<<grid, block, 0, stream>>>(
        d_a, d_b_nvfp4, d_b_block_scales, global_scale, d_c, m, n, k);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
