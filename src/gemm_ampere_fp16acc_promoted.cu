#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

// Windows-friendly full-rate (2x) GeForce Tensor Core GEMM:
// Stock GeForce RTX 20/30/40 caps FP32-accumulate Tensor Core to 0.5x rate,
// while FP16-accumulate Tensor Core runs at FULL 1.0x rate (2x throughput)
// even on stock Windows WDDM drivers with Secure Boot enabled.
//
// To preserve FP32 numerical stability over large K dimensions, this kernel:
// 1. Runs inner K-tiles on FULL-RATE FP16-accumulate Tensor Core (wmma::mma_sync ... __half)
// 2. Periodically promotes the FP16 partial sums into FP32 master accumulators every
//    kPromoteIntervalTiles K-tiles (128 K-elements) and resets the FP16 accumulators.
constexpr int kPBlockM = 64;
constexpr int kPBlockN = 64;
constexpr int kPBlockK = 32;
constexpr int kPWarpM = 32;
constexpr int kPWarpN = 16;
constexpr int kPWmmaM = 16;
constexpr int kPWmmaN = 16;
constexpr int kPWmmaK = 16;
constexpr int kPNumStages = 3;
constexpr int kPSmemPad = 8;
constexpr int kPSmemAStride = kPBlockK + kPSmemPad;  // 40 halfs
constexpr int kPSmemBStride = kPBlockN + kPSmemPad;  // 72 halfs
constexpr int kPThreads = 256;
constexpr int kPromoteIntervalTiles = 4;             // Promote FP16 -> FP32 every 128 K-elements

__device__ __forceinline__ void prom_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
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

__device__ __forceinline__ void prom_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void prom_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
#endif
}

__global__ void __launch_bounds__(kPThreads, 2)
gemm_ampere_fp16acc_promoted_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ alignas(16) __half smem_a[kPNumStages][kPBlockM][kPSmemAStride];
    __shared__ alignas(16) __half smem_b[kPNumStages][kPBlockK][kPSmemBStride];

    const int block_row = static_cast<int>(blockIdx.y) * kPBlockM;
    const int block_col = static_cast<int>(blockIdx.x) * kPBlockN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / 4) * kPWarpM;
    const int warp_col = (warp_id % 4) * kPWarpN;

    const int a_row = tid / 4;
    const int a_col = (tid % 4) * 8;
    const int b_row = tid / 8;
    const int b_col = (tid % 8) * 8;

    // Full-rate (2x on GeForce) FP16 inner accumulators + FP32 master accumulators
    wmma::fragment<wmma::accumulator, kPWmmaM, kPWmmaN, kPWmmaK, __half> acc_f16[2];
    wmma::fragment<wmma::accumulator, kPWmmaM, kPWmmaN, kPWmmaK, float> acc_f32[2];
    wmma::fill_fragment(acc_f16[0], __float2half(0.0f));
    wmma::fill_fragment(acc_f16[1], __float2half(0.0f));
    wmma::fill_fragment(acc_f32[0], 0.0f);
    wmma::fill_fragment(acc_f32[1], 0.0f);

    const int num_k_tiles = k / kPBlockK;

    auto issue_tile = [&](int k_tile_idx, int stage) {
        const int k_offset = k_tile_idx * kPBlockK;
        prom_cp_async_cg_16b(&smem_a[stage][a_row][a_col], a + (block_row + a_row) * k + (k_offset + a_col));
        prom_cp_async_cg_16b(&smem_b[stage][b_row][b_col], b + (k_offset + b_row) * n + (block_col + b_col));
        prom_cp_async_commit();
    };

    const int prefetch_tiles = (num_k_tiles < (kPNumStages - 1)) ? num_k_tiles : (kPNumStages - 1);
    for (int t = 0; t < prefetch_tiles; ++t) {
        issue_tile(t, t);
    }

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int next_tile = k_tile + (kPNumStages - 1);
        if (next_tile < num_k_tiles) {
            issue_tile(next_tile, next_tile % kPNumStages);
        }

        if (next_tile < num_k_tiles) {
            prom_cp_async_wait<kPNumStages - 2>();
        } else {
            prom_cp_async_wait<0>();
        }
        __syncthreads();

        const int stage = k_tile % kPNumStages;

        #pragma unroll
        for (int k_sub = 0; k_sub < kPBlockK; k_sub += kPWmmaK) {
            wmma::fragment<wmma::matrix_a, kPWmmaM, kPWmmaN, kPWmmaK, __half, wmma::row_major> frag_a0;
            wmma::fragment<wmma::matrix_a, kPWmmaM, kPWmmaN, kPWmmaK, __half, wmma::row_major> frag_a1;
            wmma::fragment<wmma::matrix_b, kPWmmaM, kPWmmaN, kPWmmaK, __half, wmma::row_major> frag_b;

            wmma::load_matrix_sync(frag_a0, &smem_a[stage][warp_row][k_sub], kPSmemAStride);
            wmma::load_matrix_sync(frag_a1, &smem_a[stage][warp_row + kPWmmaM][k_sub], kPSmemAStride);
            wmma::load_matrix_sync(frag_b, &smem_b[stage][k_sub][warp_col], kPSmemBStride);

            // Full-rate (2x on stock Windows GeForce RTX 3080) FP16-accumulate MMA
            wmma::mma_sync(acc_f16[0], frag_a0, frag_b, acc_f16[0]);
            wmma::mma_sync(acc_f16[1], frag_a1, frag_b, acc_f16[1]);
        }

        // Promote FP16 partial sums to FP32 master accumulator every kPromoteIntervalTiles tiles
        if (((k_tile + 1) % kPromoteIntervalTiles) == 0 || (k_tile + 1) == num_k_tiles) {
            #pragma unroll
            for (int e = 0; e < acc_f16[0].num_elements; ++e) {
                acc_f32[0].x[e] += __half2float(acc_f16[0].x[e]);
                acc_f32[1].x[e] += __half2float(acc_f16[1].x[e]);
                acc_f16[0].x[e] = __float2half(0.0f);
                acc_f16[1].x[e] = __float2half(0.0f);
            }
        }

        __syncthreads();
    }

    float* c_out0 = c + (block_row + warp_row) * n + (block_col + warp_col);
    float* c_out1 = c + (block_row + warp_row + kPWmmaM) * n + (block_col + warp_col);
    wmma::store_matrix_sync(c_out0, acc_f32[0], n, wmma::mem_row_major);
    wmma::store_matrix_sync(c_out1, acc_f32[1], n, wmma::mem_row_major);
}

}  // namespace detail

void launch_gemm_ampere_fp16acc_promoted(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr) {
        throw std::invalid_argument("launch_gemm_ampere_fp16acc_promoted received null device pointer");
    }
    if (m <= 0 || n <= 0 || k <= 0 ||
        (m % detail::kPBlockM) != 0 || (n % detail::kPBlockN) != 0 || (k % detail::kPBlockK) != 0) {
        throw std::invalid_argument("Promoted FP16-acc GEMM requires M,N multiples of 64 and K multiple of 32");
    }

    const dim3 grid(static_cast<unsigned int>(n / detail::kPBlockN),
                    static_cast<unsigned int>(m / detail::kPBlockM),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kPThreads), 1U, 1U);

    detail::gemm_ampere_fp16acc_promoted_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
