#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

// CTA tile dimensions tuned for Ampere sm_86 (RTX 3080: 68 SMs, 100KB SMEM/SM, 3rd-gen Tensor Core)
constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;
constexpr int kWarpM = 32;   // 2 x 16 WMMA tiles per warp along M
constexpr int kWarpN = 16;   // 1 x 16 WMMA tile per warp along N
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kNumStages = 3;
constexpr int kSmemPad = 8;  // +16 bytes keeps 128-bit cp.async alignment while avoiding bank conflicts
constexpr int kSmemAStride = kBlockK + kSmemPad;  // 40 halfs (80 bytes)
constexpr int kSmemBStride = kBlockN + kSmemPad;  // 72 halfs (144 bytes)
constexpr int kThreadsPerBlock = 256;             // 8 warps (2x4 warp grid)

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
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

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPendingGroups>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPendingGroups) : "memory");
#endif
}

__global__ void __launch_bounds__(kThreadsPerBlock, 2)
gemm_ampere_wmma_async_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ alignas(16) __half smem_a[kNumStages][kBlockM][kSmemAStride];
    __shared__ alignas(16) __half smem_b[kNumStages][kBlockK][kSmemBStride];

    const int block_row = static_cast<int>(blockIdx.y) * kBlockM;
    const int block_col = static_cast<int>(blockIdx.x) * kBlockN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / 4) * kWarpM;  // 0 or 32
    const int warp_col = (warp_id % 4) * kWarpN;  // 0, 16, 32, 48

    // Each thread copies one 16B (8 halfs) chunk for A and one for B per K-tile:
    // A tile: 64 x 32 = 2048 halfs = 256 chunks of 8 halfs
    // B tile: 32 x 64 = 2048 halfs = 256 chunks of 8 halfs
    const int a_load_row = tid / 4;        // 0..63
    const int a_load_col = (tid % 4) * 8;  // 0, 8, 16, 24
    const int b_load_row = tid / 8;        // 0..31
    const int b_load_col = (tid % 8) * 8;  // 0, 8, ..., 56

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    const int num_k_tiles = k / kBlockK;

    auto issue_tile_copy = [&](int k_tile_idx, int stage) {
        const int k_offset = k_tile_idx * kBlockK;
        const __half* gmem_a = a + (block_row + a_load_row) * k + (k_offset + a_load_col);
        const __half* gmem_b = b + (k_offset + b_load_row) * n + (block_col + b_load_col);
        cp_async_cg_16b(&smem_a[stage][a_load_row][a_load_col], gmem_a);
        cp_async_cg_16b(&smem_b[stage][b_load_row][b_load_col], gmem_b);
        cp_async_commit_group();
    };

    // Prologue: prefetch first (kNumStages - 1) tiles into shared memory
    const int prefetch_tiles = (num_k_tiles < (kNumStages - 1)) ? num_k_tiles : (kNumStages - 1);
    for (int t = 0; t < prefetch_tiles; ++t) {
        issue_tile_copy(t, t);
    }

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int next_tile = k_tile + (kNumStages - 1);
        if (next_tile < num_k_tiles) {
            issue_tile_copy(next_tile, next_tile % kNumStages);
        }

        // Wait until the oldest in-flight stage is guaranteed to be resident in shared memory
        if (next_tile < num_k_tiles) {
            cp_async_wait_group<kNumStages - 2>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const int stage = k_tile % kNumStages;

        // Compute two 16-wide K sub-steps per 32-wide K tile using 3rd-gen Tensor Core mma.sync
        #pragma unroll
        for (int k_sub = 0; k_sub < kBlockK; k_sub += kWmmaK) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> frag_a0;
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> frag_a1;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> frag_b;

            wmma::load_matrix_sync(frag_a0, &smem_a[stage][warp_row][k_sub], kSmemAStride);
            wmma::load_matrix_sync(frag_a1, &smem_a[stage][warp_row + kWmmaM][k_sub], kSmemAStride);
            wmma::load_matrix_sync(frag_b, &smem_b[stage][k_sub][warp_col], kSmemBStride);

            wmma::mma_sync(acc[0], frag_a0, frag_b, acc[0]);
            wmma::mma_sync(acc[1], frag_a1, frag_b, acc[1]);
        }

        __syncthreads();
    }

    // Store accumulated FP32 output tiles directly to global memory
    float* c_out0 = c + (block_row + warp_row) * n + (block_col + warp_col);
    float* c_out1 = c + (block_row + warp_row + kWmmaM) * n + (block_col + warp_col);
    wmma::store_matrix_sync(c_out0, acc[0], n, wmma::mem_row_major);
    wmma::store_matrix_sync(c_out1, acc[1], n, wmma::mem_row_major);
}

}  // namespace detail

void launch_gemm_ampere_wmma_async(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr) {
        throw std::invalid_argument("launch_gemm_ampere_wmma_async received null device pointer");
    }
    if (m <= 0 || n <= 0 || k <= 0 || (m % detail::kBlockM) != 0 || (n % detail::kBlockN) != 0 || (k % detail::kBlockK) != 0) {
        throw std::invalid_argument("GEMM dimensions must be positive multiples of (M=64, N=64, K=32)");
    }

    const dim3 grid(static_cast<unsigned int>(n / detail::kBlockN), static_cast<unsigned int>(m / detail::kBlockM), 1U);
    const dim3 block(static_cast<unsigned int>(detail::kThreadsPerBlock), 1U, 1U);

    detail::gemm_ampere_wmma_async_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
