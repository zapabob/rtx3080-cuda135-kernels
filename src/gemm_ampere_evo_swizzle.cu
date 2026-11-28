#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

// High-Arithmetic-Intensity (64 FLOP/Byte) Evolutionary-Tuned GEMM Kernel:
// - CTA tile: 128 x 128 x 32 (2x arithmetic intensity vs 64x64x32!)
// - Warp grid: 2 x 4 = 8 warps (256 threads), each warp computes 64 x 32 (4 x 2 = 8 WMMA fragments)
//   -> 6 fragment loads (4 A + 2 B) drive 8 mma_sync ops (outer-product register reuse)
// - 2-stage cp.async.cg.shared.global pipeline:
//   smem_a[2][128][40] (20,480 B) + smem_b[2][32][136] (17,408 B) = 37,888 B (< 48 KB, 2 CTAs/SM on sm_86)
// - 2D L2-cache-friendly CTA swizzling (GroupM = 8) to eliminate L2 thrashing
// - Windows-friendly full-rate (2x) FP16-accumulate inner loop + K-chunk FP32 promotion
constexpr int kEvoBlockM = 128;
constexpr int kEvoBlockN = 128;
constexpr int kEvoBlockK = 32;
constexpr int kEvoWarpM = 64;   // 4 x 16
constexpr int kEvoWarpN = 32;   // 2 x 16
constexpr int kEvoWmmaM = 16;
constexpr int kEvoWmmaN = 16;
constexpr int kEvoWmmaK = 16;
constexpr int kEvoStages = 2;
constexpr int kEvoPad = 8;
constexpr int kEvoAStride = kEvoBlockK + kEvoPad;  // 40 halfs (80 bytes, 16B aligned)
constexpr int kEvoBStride = kEvoBlockN + kEvoPad;  // 136 halfs (272 bytes, 16B aligned)
constexpr int kEvoThreads = 256;

__device__ __forceinline__ void evo_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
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

__device__ __forceinline__ void evo_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void evo_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
#endif
}

template <int kSwizzleM, int kPromoteIntervalTiles>
__global__ void __launch_bounds__(kEvoThreads, 2)
gemm_ampere_evo_swizzle_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ alignas(16) __half smem_a[kEvoStages][kEvoBlockM][kEvoAStride];
    __shared__ alignas(16) __half smem_b[kEvoStages][kEvoBlockK][kEvoBStride];

    // 2D L2-cache-friendly CTA swizzling (group kSwizzleM row-tiles together to maximize B reuse in L2)
    const int grid_m = m / kEvoBlockM;
    const int grid_n = n / kEvoBlockN;
    const int linear_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = kSwizzleM * grid_n;
    const int group_id = linear_id / group_size;
    const int first_tile_m = group_id * kSwizzleM;
    const int active_group_m = (grid_m - first_tile_m < kSwizzleM) ? (grid_m - first_tile_m) : kSwizzleM;
    const int tile_m = first_tile_m + (linear_id % active_group_m);
    const int tile_n = (linear_id % group_size) / active_group_m;

    const int block_row = tile_m * kEvoBlockM;
    const int block_col = tile_n * kEvoBlockN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / 4) * kEvoWarpM;  // 0 or 64
    const int warp_col = (warp_id % 4) * kEvoWarpN;  // 0, 32, 64, 96

    // Cooperative 16B (8 halfs) copy coordinates:
    // A tile: 128 x 32 = 4096 halfs = 512 chunks -> 2 chunks per thread (256 threads)
    // B tile:  32 x 128 = 4096 halfs = 512 chunks -> 2 chunks per thread (256 threads)
    const int a_row0 = tid / 4;          // 0..63
    const int a_col = (tid % 4) * 8;     // 0, 8, 16, 24
    const int b_row0 = tid / 16;         // 0..15
    const int b_col = (tid % 16) * 8;    // 0, 8, ..., 120

    wmma::fragment<wmma::accumulator, kEvoWmmaM, kEvoWmmaN, kEvoWmmaK, __half> acc_f16[4][2];
    wmma::fragment<wmma::accumulator, kEvoWmmaM, kEvoWmmaN, kEvoWmmaK, float> acc_f32[4][2];

    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            wmma::fill_fragment(acc_f16[wi][wj], __float2half(0.0f));
            wmma::fill_fragment(acc_f32[wi][wj], 0.0f);
        }
    }

    const int num_k_tiles = k / kEvoBlockK;

    auto issue_tile = [&](int k_tile_idx, int stage) {
        const int k_offset = k_tile_idx * kEvoBlockK;
        evo_cp_async_cg_16b(&smem_a[stage][a_row0][a_col], a + (block_row + a_row0) * k + (k_offset + a_col));
        evo_cp_async_cg_16b(&smem_a[stage][a_row0 + 64][a_col], a + (block_row + a_row0 + 64) * k + (k_offset + a_col));
        evo_cp_async_cg_16b(&smem_b[stage][b_row0][b_col], b + (k_offset + b_row0) * n + (block_col + b_col));
        evo_cp_async_cg_16b(&smem_b[stage][b_row0 + 16][b_col], b + (k_offset + b_row0 + 16) * n + (block_col + b_col));
        evo_cp_async_commit();
    };

    // Prologue: prefetch stage 0
    issue_tile(0, 0);

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int stage = k_tile & 1;
        const int next_tile = k_tile + 1;
        if (next_tile < num_k_tiles) {
            issue_tile(next_tile, next_tile & 1);
            evo_cp_async_wait<1>();
        } else {
            evo_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_sub = 0; k_sub < kEvoBlockK; k_sub += kEvoWmmaK) {
            wmma::fragment<wmma::matrix_a, kEvoWmmaM, kEvoWmmaN, kEvoWmmaK, __half, wmma::row_major> frag_a[4];
            wmma::fragment<wmma::matrix_b, kEvoWmmaM, kEvoWmmaN, kEvoWmmaK, __half, wmma::row_major> frag_b[2];

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                wmma::load_matrix_sync(frag_a[wi], &smem_a[stage][warp_row + wi * kEvoWmmaM][k_sub], kEvoAStride);
            }
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                wmma::load_matrix_sync(frag_b[wj], &smem_b[stage][k_sub][warp_col + wj * kEvoWmmaN], kEvoBStride);
            }

            // Outer-product 4x2 = 8 full-rate FP16-acc Tensor Core MMA ops per 6 fragment loads
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    wmma::mma_sync(acc_f16[wi][wj], frag_a[wi], frag_b[wj], acc_f16[wi][wj]);
                }
            }
        }

        if (((k_tile + 1) % kPromoteIntervalTiles) == 0 || (k_tile + 1) == num_k_tiles) {
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    #pragma unroll
                    for (int e = 0; e < acc_f16[wi][wj].num_elements; ++e) {
                        acc_f32[wi][wj].x[e] += __half2float(acc_f16[wi][wj].x[e]);
                        acc_f16[wi][wj].x[e] = __float2half(0.0f);
                    }
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            float* c_out = c + (block_row + warp_row + wi * kEvoWmmaM) * n + (block_col + warp_col + wj * kEvoWmmaN);
            wmma::store_matrix_sync(c_out, acc_f32[wi][wj], n, wmma::mem_row_major);
        }
    }
}

}  // namespace detail

void launch_gemm_ampere_evo_swizzle(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int swizzle_m,
    int promote_interval_tiles,
    cudaStream_t stream) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr) {
        throw std::invalid_argument("launch_gemm_ampere_evo_swizzle received null device pointer");
    }
    if (m <= 0 || n <= 0 || k <= 0 ||
        (m % detail::kEvoBlockM) != 0 || (n % detail::kEvoBlockN) != 0 || (k % detail::kEvoBlockK) != 0) {
        throw std::invalid_argument("Evo-Swizzle GEMM requires M,N multiples of 128 and K multiple of 32");
    }

    const dim3 grid(static_cast<unsigned int>(n / detail::kEvoBlockN),
                    static_cast<unsigned int>(m / detail::kEvoBlockM),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kEvoThreads), 1U, 1U);

    // Dispatch evolutionary genome parameters (SwizzleM x PromoteIntervalTiles)
    if (swizzle_m == 4 && promote_interval_tiles <= 4) {
        detail::gemm_ampere_evo_swizzle_kernel<4, 4><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    } else if (swizzle_m == 4 && promote_interval_tiles == 8) {
        detail::gemm_ampere_evo_swizzle_kernel<4, 8><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    } else if (swizzle_m == 8 && promote_interval_tiles >= 8) {
        detail::gemm_ampere_evo_swizzle_kernel<8, 8><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    } else if (swizzle_m == 16 && promote_interval_tiles == 8) {
        detail::gemm_ampere_evo_swizzle_kernel<16, 8><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    } else if (swizzle_m == 16) {
        detail::gemm_ampere_evo_swizzle_kernel<16, 4><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    } else {
        detail::gemm_ampere_evo_swizzle_kernel<8, 4><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    }
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
