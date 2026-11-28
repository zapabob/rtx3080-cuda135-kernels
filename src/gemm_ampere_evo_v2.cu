#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

constexpr int kV2Threads = 256;
constexpr int kV2BlockK = 32;
constexpr int kV2WmmaM = 16;
constexpr int kV2WmmaN = 16;
constexpr int kV2WmmaK = 16;
constexpr int kV2Pad = 8;

__device__ __forceinline__ void v2_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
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

__device__ __forceinline__ void v2_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void v2_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
#endif
}

/// Gen-2 Evolutionary GEMM Kernel:
/// - Register-Lean Full-Rate FP16-Accumulate (eliminates duplicate FP32 accumulator registers
///   during inner loop -> halves register pressure & doubles SM occupancy!)
/// - Register Double-Buffering across K sub-steps (overlaps smem->reg loads with mma_sync)
/// - Configurable CTA tile (128x128 or 128x64), pipeline stages (2 or 3), and 2D L2 CTA swizzle
template <int kBlockM, int kBlockN, int kStages, int kSwizzleM>
__global__ void __launch_bounds__(kV2Threads, 2)
gemm_ampere_evo_v2_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    constexpr int kAStride = kV2BlockK + kV2Pad;  // 40 halfs
    constexpr int kBStride = kBlockN + kV2Pad;    // 136 or 72 halfs
    constexpr int kWarpM = (kBlockM == 128 && kBlockN == 128) ? 64 : 32;
    constexpr int kWarpN = (kBlockM == 128 && kBlockN == 128) ? 32 : 32;
    constexpr int kWarpGridN = kBlockN / kWarpN;  // 4 for 128x128, 2 for 128x64
    constexpr int kWmTiles = kWarpM / kV2WmmaM;   // 4 for 128x128, 2 for 128x64
    constexpr int kWnTiles = kWarpN / kV2WmmaN;   // 2

    __shared__ alignas(16) __half smem_a[kStages][kBlockM][kAStride];
    __shared__ alignas(16) __half smem_b[kStages][kV2BlockK][kBStride];

    // 2D L2-cache-friendly CTA swizzling
    const int grid_m = m / kBlockM;
    const int grid_n = n / kBlockN;
    const int linear_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = kSwizzleM * grid_n;
    const int group_id = linear_id / group_size;
    const int first_tile_m = group_id * kSwizzleM;
    const int active_group_m = (grid_m - first_tile_m < kSwizzleM) ? (grid_m - first_tile_m) : kSwizzleM;
    const int tile_m = first_tile_m + (linear_id % active_group_m);
    const int tile_n = (linear_id % group_size) / active_group_m;

    const int block_row = tile_m * kBlockM;
    const int block_col = tile_n * kBlockN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / kWarpGridN) * kWarpM;
    const int warp_col = (warp_id % kWarpGridN) * kWarpN;

    // A copy: 128 x 32 = 512 chunks of 16B -> 2 chunks/thread (256 threads)
    const int a_row0 = tid / 4;
    const int a_col = (tid % 4) * 8;

    // B copy: 32 x kBlockN -> 1 chunk/thread (kBlockN=64) or 2 chunks/thread (kBlockN=128)
    const int b_chunks_per_row = kBlockN / 8;  // 16 or 8
    const int b_row0 = tid / b_chunks_per_row;
    const int b_col = (tid % b_chunks_per_row) * 8;

    // Register-lean: ONLY FP16 accumulators live in registers during the K-loop
    wmma::fragment<wmma::accumulator, kV2WmmaM, kV2WmmaN, kV2WmmaK, __half> acc[kWmTiles][kWnTiles];
    #pragma unroll
    for (int wi = 0; wi < kWmTiles; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < kWnTiles; ++wj) {
            wmma::fill_fragment(acc[wi][wj], __float2half(0.0f));
        }
    }

    const int num_k_tiles = k / kV2BlockK;

    auto issue_tile = [&](int k_tile_idx, int stage) {
        const int k_offset = k_tile_idx * kV2BlockK;
        v2_cp_async_cg_16b(&smem_a[stage][a_row0][a_col], a + (block_row + a_row0) * k + (k_offset + a_col));
        v2_cp_async_cg_16b(&smem_a[stage][a_row0 + 64][a_col], a + (block_row + a_row0 + 64) * k + (k_offset + a_col));
        v2_cp_async_cg_16b(&smem_b[stage][b_row0][b_col], b + (k_offset + b_row0) * n + (block_col + b_col));
        if constexpr (kBlockN == 128) {
            v2_cp_async_cg_16b(&smem_b[stage][b_row0 + 16][b_col], b + (k_offset + b_row0 + 16) * n + (block_col + b_col));
        }
        v2_cp_async_commit();
    };

    const int prefetch_tiles = (num_k_tiles < (kStages - 1)) ? num_k_tiles : (kStages - 1);
    for (int t = 0; t < prefetch_tiles; ++t) {
        issue_tile(t, t);
    }

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int next_tile = k_tile + (kStages - 1);
        if (next_tile < num_k_tiles) {
            issue_tile(next_tile, next_tile % kStages);
            v2_cp_async_wait<kStages - 2>();
        } else {
            v2_cp_async_wait<0>();
        }
        __syncthreads();

        const int stage = k_tile % kStages;

        // Register double-buffering across k_sub=0 and k_sub=16
        wmma::fragment<wmma::matrix_a, kV2WmmaM, kV2WmmaN, kV2WmmaK, __half, wmma::row_major> frag_a0[kWmTiles];
        wmma::fragment<wmma::matrix_b, kV2WmmaM, kV2WmmaN, kV2WmmaK, __half, wmma::row_major> frag_b0[kWnTiles];
        wmma::fragment<wmma::matrix_a, kV2WmmaM, kV2WmmaN, kV2WmmaK, __half, wmma::row_major> frag_a1[kWmTiles];
        wmma::fragment<wmma::matrix_b, kV2WmmaM, kV2WmmaN, kV2WmmaK, __half, wmma::row_major> frag_b1[kWnTiles];

        // Load k_sub = 0
        #pragma unroll
        for (int wi = 0; wi < kWmTiles; ++wi) {
            wmma::load_matrix_sync(frag_a0[wi], &smem_a[stage][warp_row + wi * kV2WmmaM][0], kAStride);
        }
        #pragma unroll
        for (int wj = 0; wj < kWnTiles; ++wj) {
            wmma::load_matrix_sync(frag_b0[wj], &smem_b[stage][0][warp_col + wj * kV2WmmaN], kBStride);
        }

        // Prefetch k_sub = 16 while issuing k_sub = 0 MMAs
        #pragma unroll
        for (int wi = 0; wi < kWmTiles; ++wi) {
            wmma::load_matrix_sync(frag_a1[wi], &smem_a[stage][warp_row + wi * kV2WmmaM][kV2WmmaK], kAStride);
        }
        #pragma unroll
        for (int wj = 0; wj < kWnTiles; ++wj) {
            wmma::load_matrix_sync(frag_b1[wj], &smem_b[stage][kV2WmmaK][warp_col + wj * kV2WmmaN], kBStride);
        }

        #pragma unroll
        for (int wi = 0; wi < kWmTiles; ++wi) {
            #pragma unroll
            for (int wj = 0; wj < kWnTiles; ++wj) {
                wmma::mma_sync(acc[wi][wj], frag_a0[wi], frag_b0[wj], acc[wi][wj]);
            }
        }

        #pragma unroll
        for (int wi = 0; wi < kWmTiles; ++wi) {
            #pragma unroll
            for (int wj = 0; wj < kWnTiles; ++wj) {
                wmma::mma_sync(acc[wi][wj], frag_a1[wi], frag_b1[wj], acc[wi][wj]);
            }
        }

        __syncthreads();
    }

    // Epilogue: convert FP16 accumulator fragments to FP32 and store
    #pragma unroll
    for (int wi = 0; wi < kWmTiles; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < kWnTiles; ++wj) {
            wmma::fragment<wmma::accumulator, kV2WmmaM, kV2WmmaN, kV2WmmaK, float> out_f32;
            #pragma unroll
            for (int e = 0; e < acc[wi][wj].num_elements; ++e) {
                out_f32.x[e] = __half2float(acc[wi][wj].x[e]);
            }
            float* c_out = c + (block_row + warp_row + wi * kV2WmmaM) * n + (block_col + warp_col + wj * kV2WmmaN);
            wmma::store_matrix_sync(c_out, out_f32, n, wmma::mem_row_major);
        }
    }
}

}  // namespace detail

void launch_gemm_ampere_evo_v2(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    int variant_id,
    cudaStream_t stream) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr) {
        throw std::invalid_argument("launch_gemm_ampere_evo_v2 received null device pointer");
    }
    if (m <= 0 || n <= 0 || k <= 0 || (m % 128) != 0 || (n % 128) != 0 || (k % 32) != 0) {
        throw std::invalid_argument("Evo-v2 GEMM requires M,N multiples of 128 and K multiple of 32");
    }

    const dim3 block(static_cast<unsigned int>(detail::kV2Threads), 1U, 1U);
    switch (variant_id) {
        case 0: {  // 128x128, 2-stage, swizzle=8
            const dim3 grid(static_cast<unsigned int>(n / 128), static_cast<unsigned int>(m / 128), 1U);
            detail::gemm_ampere_evo_v2_kernel<128, 128, 2, 8><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
            break;
        }
        case 1: {  // 128x128, 2-stage, swizzle=4
            const dim3 grid(static_cast<unsigned int>(n / 128), static_cast<unsigned int>(m / 128), 1U);
            detail::gemm_ampere_evo_v2_kernel<128, 128, 2, 4><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
            break;
        }
        case 2: {  // 128x64, 3-stage (28.5KB SMEM -> high occupancy + 2x CTAs!), swizzle=8
            const dim3 grid(static_cast<unsigned int>(n / 64), static_cast<unsigned int>(m / 128), 1U);
            detail::gemm_ampere_evo_v2_kernel<128, 64, 3, 8><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
            break;
        }
        case 3: {  // 128x64, 3-stage, swizzle=4
            const dim3 grid(static_cast<unsigned int>(n / 64), static_cast<unsigned int>(m / 128), 1U);
            detail::gemm_ampere_evo_v2_kernel<128, 64, 3, 4><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
            break;
        }
        default: {  // 128x64, 2-stage, swizzle=8
            const dim3 grid(static_cast<unsigned int>(n / 64), static_cast<unsigned int>(m / 128), 1U);
            detail::gemm_ampere_evo_v2_kernel<128, 64, 2, 8><<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
            break;
        }
    }
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
