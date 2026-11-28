#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

// SO(8)T Octonion Tensor Core GEMM (Gen-2: 128x128x32 + 2-Stage cp.async + Vectorized 128-bit R(w) Expansion):
// Exploits the exact algebraic isomorphism between octonion multiplication (x * w in O)
// and 8x8 real matrix representation y = x * R(w):
//   R(w)[a, k] = s(a, k) * w[a ^ k],  where s(a, k) in {+1, -1} is encoded as an 8-bit bitmask!
//
// Key mathematical & microarchitectural optimizations:
// 1. 1/8th parameter compression: per 32x128 B-tile (8192B dense), only 64 octonions (1024B) are loaded from GMEM.
// 2. Register-only XOR sign-flip + 128-bit (uint4) vectorized STS.128 row expansion into SMEM (zero cmem lookup, zero bank conflicts).
// 3. 128x128x32 CTA tile with 4x2 outer-product Tensor Core register blocking (8 WMMA ops per K-substep, 16 per K-tile).
// 4. 2-stage double-buffered SMEM (37,888 bytes < 48KB default limit) with cp.async overlapping GMEM load and TC compute.
// 5. 2D L2-cache-friendly CTA swizzling (GroupM = 8) + Windows full-rate (2x) FP16-acc with K-chunk FP32 promotion.
constexpr int kOctTcBM = 128;
constexpr int kOctTcBN = 128;
constexpr int kOctTcBK = 32;
constexpr int kOctTcThreads = 256;
constexpr int kOctTcStages = 2;
constexpr int kOctTcPad = 8;
constexpr int kOctTcAStride = kOctTcBK + kOctTcPad;  // 40 halfs (80B)
constexpr int kOctTcBStride = kOctTcBN + kOctTcPad;  // 136 halfs (272B)
constexpr int kOctTcPromoteTiles = 8;                // Promote FP16->FP32 every 256 K-elements

__device__ __forceinline__ void oct_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void oct_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void oct_cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Compile-time exact sign bitmask for each row a of the 8x8 octonion right-multiplication matrix R(w):
// Bit k (0..7) is 1 iff R(w)[a, k] = -w[a ^ k], else +w[a ^ k].
__device__ __forceinline__ std::uint32_t oct_row_neg_mask(int a) {
    // Packed 8 x 8-bit masks into two 32-bit immediates (zero constant-memory latency):
    // a=0:0x00, a=1:0x95, a=2:0x39, a=3:0x53 | a=4:0xe1, a=5:0x8b, a=6:0x27, a=7:0x4d
    const std::uint32_t packed = (a < 4) ? 0x53399500U : 0x4d278be1U;
    return (packed >> ((a & 3) * 8)) & 0xffU;
}

// Expand one row `a = tid & 7` (8 halfs = 16 bytes) of R(w) using warp butterfly shuffle!
// Mathematical isomorphism: the octonion index permutation b = a ^ k is IDENTICAL to
// hardware `__shfl_xor_sync(..., k, 8)` across 8 consecutive warp lanes!
// - Zero local-memory array indexing (eliminates stack frame & spills)
// - 8x fewer global loads per warp (each lane loads 1 half; 8 lanes coalesce to 16B)
// - Single 128-bit uint4 vectorized STS.128 store into SMEM
__device__ __forceinline__ void expand_oct_row_to_smem(
    __half* __restrict__ smem_row_dst,
    const __half* __restrict__ w_oct_ptr,
    int a) {
    const std::uint32_t w_lane = static_cast<std::uint32_t>(__half_as_ushort(w_oct_ptr[a]));
    const std::uint32_t neg_mask = oct_row_neg_mask(a);

    auto fetch_signed = [&](int k) -> std::uint32_t {
        const std::uint32_t val = __shfl_xor_sync(0xffffffffU, w_lane, k, 8);
        const std::uint32_t sign_flip = ((neg_mask >> k) & 1U) << 15;
        return (val ^ sign_flip) & 0xffffU;
    };

    uint4 packed;
    packed.x = fetch_signed(0) | (fetch_signed(1) << 16);
    packed.y = fetch_signed(2) | (fetch_signed(3) << 16);
    packed.z = fetch_signed(4) | (fetch_signed(5) << 16);
    packed.w = fetch_signed(6) | (fetch_signed(7) << 16);
    *reinterpret_cast<uint4*>(smem_row_dst) = packed;
}

__global__ void __launch_bounds__(kOctTcThreads, 2)
so8t_octonion_tc_gemm_kernel(
    const __half* __restrict__ x,      // [M, K] FP16 (K = 8 * in_groups)
    const __half* __restrict__ w_oct,  // [out_groups, in_groups, 8] FP16 (1/8th dense!)
    float* __restrict__ y,             // [M, N] FP32 (N = 8 * out_groups)
    int m,
    int in_groups,
    int out_groups) {
    __shared__ alignas(16) __half smem_a[kOctTcStages][kOctTcBM][kOctTcAStride];
    __shared__ alignas(16) __half smem_b[kOctTcStages][kOctTcBK][kOctTcBStride];

    const int k = in_groups * 8;
    const int n = out_groups * 8;

    // 2D L2-cache-friendly CTA swizzling (GroupM = 8)
    const int grid_m = m / kOctTcBM;
    const int grid_n = n / kOctTcBN;
    const int linear_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int kSwizzleM = 8;
    const int group_size = kSwizzleM * grid_n;
    const int group_id = linear_id / group_size;
    const int first_tile_m = group_id * kSwizzleM;
    const int active_group_m = (grid_m - first_tile_m < kSwizzleM) ? (grid_m - first_tile_m) : kSwizzleM;
    const int tile_m = first_tile_m + (linear_id % active_group_m);
    const int tile_n = (linear_id % group_size) / active_group_m;

    const int block_row = tile_m * kOctTcBM;
    const int block_col = tile_n * kOctTcBN;
    const int block_out_g = tile_n * 16;  // 16 output octonion groups per 128-wide N-tile

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / 4) * 64;  // 0 or 64 (2 warp rows x 64 = 128)
    const int warp_col = (warp_id % 4) * 32;  // 0, 32, 64, 96 (4 warp cols x 32 = 128)

    // A async copy geometry: 128 x 32 halfs = 512 chunks of 8 halfs (16B) -> 2 chunks per thread
    const int a_row0 = tid / 4;          // 0..63
    const int a_row1 = a_row0 + 64;      // 64..127
    const int a_col = (tid % 4) * 8;     // 0, 8, 16, 24

    // B on-the-fly R(w) expansion geometry:
    // 16 out_groups x 4 in_groups = 64 octonions x 8 rows = 512 rows of 8 halfs (16B) -> 2 rows per thread
    // Pass 0 handles local_og 0..7, Pass 1 handles local_og 8..15 (same local_ig & row_a -> coalesced!)
    const int b_oct0 = tid >> 3;         // 0..31 (8 local_og x 4 local_ig)
    const int b_row_a = tid & 7;         // 0..7 (row of 8x8 R(w))
    const int b_og0 = b_oct0 >> 2;       // 0..7
    const int b_ig = b_oct0 & 3;         // 0..3
    const int b_smem_row = b_ig * 8 + b_row_a;
    const int b_smem_col0 = b_og0 * 8;
    const int b_smem_col1 = (b_og0 + 8) * 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc_f16[4][2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_f32[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(acc_f16[i][j], __float2half(0.0f));
            wmma::fill_fragment(acc_f32[i][j], 0.0f);
        }
    }

    const int num_k_tiles = k / kOctTcBK;  // in_groups / 4

    // Prologue: load K-tile 0 into stage 0
    {
        oct_cp_async_cg_16b(&smem_a[0][a_row0][a_col], x + (block_row + a_row0) * k + a_col);
        oct_cp_async_cg_16b(&smem_a[0][a_row1][a_col], x + (block_row + a_row1) * k + a_col);
        oct_cp_async_commit();

        const std::size_t w_off0 = (static_cast<std::size_t>(block_out_g + b_og0) * in_groups + b_ig) * 8;
        const std::size_t w_off1 = (static_cast<std::size_t>(block_out_g + b_og0 + 8) * in_groups + b_ig) * 8;
        expand_oct_row_to_smem(&smem_b[0][b_smem_row][b_smem_col0], w_oct + w_off0, b_row_a);
        expand_oct_row_to_smem(&smem_b[0][b_smem_row][b_smem_col1], w_oct + w_off1, b_row_a);

        oct_cp_async_wait_group<0>();
        __syncthreads();
    }

    // Main double-buffered pipeline loop (1 __syncthreads() per K-tile)
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int cur_stage = k_tile & 1;
        const int next_stage = cur_stage ^ 1;
        const int next_tile = k_tile + 1;

        // 1. Issue async GMEM load for next A-tile before Tensor Core MMA
        if (next_tile < num_k_tiles) {
            const int next_k = next_tile * kOctTcBK;
            oct_cp_async_cg_16b(&smem_a[next_stage][a_row0][a_col], x + (block_row + a_row0) * k + (next_k + a_col));
            oct_cp_async_cg_16b(&smem_a[next_stage][a_row1][a_col], x + (block_row + a_row1) * k + (next_k + a_col));
            oct_cp_async_commit();
        }

        // 2. Full-rate (2x on Windows GeForce) 4x2 outer-product Tensor Core MMA on cur_stage
        #pragma unroll
        for (int k_sub = 0; k_sub < kOctTcBK; k_sub += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_b[2];

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wmma::load_matrix_sync(frag_a[i], &smem_a[cur_stage][warp_row + i * 16][k_sub], kOctTcAStride);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(frag_b[j], &smem_b[cur_stage][k_sub][warp_col + j * 16], kOctTcBStride);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc_f16[i][j], frag_a[i], frag_b[j], acc_f16[i][j]);
                }
            }
        }

        // 3. Expand next K-tile's 64 octonions (1024B) into smem_b[next_stage] while cp.async for A finishes!
        if (next_tile < num_k_tiles) {
            const int next_ig = next_tile * 4 + b_ig;
            const std::size_t w_off0 = (static_cast<std::size_t>(block_out_g + b_og0) * in_groups + next_ig) * 8;
            const std::size_t w_off1 = (static_cast<std::size_t>(block_out_g + b_og0 + 8) * in_groups + next_ig) * 8;
            expand_oct_row_to_smem(&smem_b[next_stage][b_smem_row][b_smem_col0], w_oct + w_off0, b_row_a);
            expand_oct_row_to_smem(&smem_b[next_stage][b_smem_row][b_smem_col1], w_oct + w_off1, b_row_a);
        }

        // 4. Periodic FP16 -> FP32 accumulator promotion
        if (((k_tile + 1) % kOctTcPromoteTiles) == 0 || (k_tile + 1) == num_k_tiles) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int e = 0; e < acc_f16[i][j].num_elements; ++e) {
                        acc_f32[i][j].x[e] += __half2float(acc_f16[i][j].x[e]);
                        acc_f16[i][j].x[e] = __float2half(0.0f);
                    }
                }
            }
        }

        if (next_tile < num_k_tiles) {
            oct_cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    // Store 4x2 FP32 output tiles
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float* y_out = y + (block_row + warp_row + i * 16) * n + (block_col + warp_col + j * 16);
            wmma::store_matrix_sync(y_out, acc_f32[i][j], n, wmma::mem_row_major);
        }
    }
}

}  // namespace detail

void launch_so8t_octonion_tc_gemm(
    const __half* d_x,
    const __half* d_w_oct,
    float* d_y,
    int m,
    int in_groups,
    int out_groups,
    cudaStream_t stream) {
    if (d_x == nullptr || d_w_oct == nullptr || d_y == nullptr) {
        throw std::invalid_argument("launch_so8t_octonion_tc_gemm received null device pointer");
    }
    if (m <= 0 || in_groups <= 0 || out_groups <= 0 ||
        (m % detail::kOctTcBM) != 0 || (in_groups % 4) != 0 || (out_groups % 16) != 0) {
        throw std::invalid_argument("SO(8)T Octonion TC GEMM requires M%128==0, in_groups%4==0, out_groups%16==0");
    }

    const int n = out_groups * 8;
    const dim3 grid(static_cast<unsigned int>(n / detail::kOctTcBN),
                    static_cast<unsigned int>(m / detail::kOctTcBM),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kOctTcThreads), 1U, 1U);

    detail::so8t_octonion_tc_gemm_kernel<<<grid, block, 0, stream>>>(d_x, d_w_oct, d_y, m, in_groups, out_groups);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
