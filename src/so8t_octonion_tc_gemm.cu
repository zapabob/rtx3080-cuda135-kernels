#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

// SO(8)T Octonion Tensor Core GEMM (Gen-3: Direct PTX ldmatrix.x4 + mma.sync.m16n8k16 + XOR 48KB 3-Stage + SHFL.BFLY R(w)):
// Exploits the exact algebraic & hardware isomorphism between Cayley-Dickson octonion multiplication (x * w in O)
// and GPU warp butterfly shuffle + 8x8 real matrix representation y = x * R(w):
//   R(w)[a, k] = s(a, k) * w[a ^ k],  where b = a ^ k is IDENTICAL to `__shfl_xor_sync(..., k, 8)`!
//
// Key breakthroughs:
// 1. 1/8th parameter compression: per 32x128 B-tile (8192B dense), ONLY 64 octonions (1024B) are loaded from GMEM.
// 2. Zero-padding XOR bank-conflict-free 48KB (49,152 B) 3-stage pipeline:
//    Each 8-half octonion row aligns 1:1 with one 16B XOR-swizzled chunk (`c_chunk = local_og`).
// 3. Direct PTX `ldmatrix.sync.aligned.m8n8.x4(.trans)` + `mma.sync.aligned.m16n8k16.f16` (2x full-rate HW TC).
// 4. 2D L2-cache-friendly CTA swizzling (GroupM = 8) + periodic K-chunk FP32 promotion + direct float2 epilogue.
constexpr int kOctTcBM = 128;
constexpr int kOctTcBN = 128;
[[maybe_unused]] constexpr int kOctTcBK = 32;
constexpr int kOctTcThreads = 256;
[[maybe_unused]] constexpr int kOctTcStages = 3;
[[maybe_unused]] constexpr int kOctTcSwizzleM = 8;
[[maybe_unused]] constexpr int kOctTcPromoteTiles = 8;

__device__ __forceinline__ int oct_swizzle_a_chunk(int row, int chunk_idx) {
    return chunk_idx ^ (row & 3);
}

__device__ __forceinline__ int oct_swizzle_b_chunk(int row, int chunk_idx) {
    return chunk_idx ^ (row & 7);
}

// Compile-time exact sign bitmask for each row a of the 8x8 octonion right-multiplication matrix R(w):
// Bit k (0..7) is 1 iff R(w)[a, k] = -w[a ^ k], else +w[a ^ k].
__device__ __forceinline__ std::uint32_t oct_row_neg_mask(int a) {
    // a=0:0x00, a=1:0x95, a=2:0x39, a=3:0x53 | a=4:0xe1, a=5:0x8b, a=6:0x27, a=7:0x4d
    const std::uint32_t packed = (a < 4) ? 0x53399500U : 0x4d278be1U;
    return (packed >> ((a & 3) * 8)) & 0xffU;
}

// Expand one row `a = tid & 7` (8 halfs = 16 bytes) of R(w) using hardware warp butterfly shuffle
// and write via a single 128-bit uint4 vectorized STS.128 store into XOR-swizzled SMEM.
__device__ __forceinline__ void expand_oct_row_shfl_to_smem(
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void oct_ptx_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
    const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void oct_ptx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void oct_ptx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending) : "memory");
}

__device__ __forceinline__ void oct_ptx_ldmatrix_x4(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    const void* smem_ptr) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void oct_ptx_ldmatrix_x4_trans(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    const void* smem_ptr) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void oct_ptx_mma_m16n8k16_f16(
    std::uint32_t& d0,
    std::uint32_t& d1,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1,
    std::uint32_t c0,
    std::uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
#endif

__global__ void __launch_bounds__(kOctTcThreads, 2)
so8t_octonion_tc_gemm_kernel(
    const __half* __restrict__ x,      // [M, K] FP16 (K = 8 * in_groups)
    const __half* __restrict__ w_oct,  // [out_groups, in_groups, 8] FP16 (1/8th dense!)
    float* __restrict__ y,             // [M, N] FP32 (N = 8 * out_groups)
    int m,
    int in_groups,
    int out_groups) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Zero-padding XOR-swizzled 3-stage shared memory:
    // smem_a: 3 * 128 * 32 * 2B = 24,576 B
    // smem_b: 3 *  32 * 128 * 2B = 24,576 B
    // Total = 49,152 B (exact 48 KB!)
    __shared__ alignas(16) __half smem_a[kOctTcStages][kOctTcBM][kOctTcBK];
    __shared__ alignas(16) __half smem_b[kOctTcStages][kOctTcBK][kOctTcBN];

    const int k = in_groups * 8;
    const int n = out_groups * 8;

    // 2D L2-cache-friendly CTA swizzling (GroupM = 8)
    const int grid_m = m / kOctTcBM;
    const int grid_n = n / kOctTcBN;
    const int linear_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = kOctTcSwizzleM * grid_n;
    const int group_id = linear_id / group_size;
    const int first_tile_m = group_id * kOctTcSwizzleM;
    const int active_group_m = (grid_m - first_tile_m < kOctTcSwizzleM) ? (grid_m - first_tile_m) : kOctTcSwizzleM;
    const int tile_m = first_tile_m + (linear_id % active_group_m);
    const int tile_n = (linear_id % group_size) / active_group_m;

    const int block_row = tile_m * kOctTcBM;
    const int block_col = tile_n * kOctTcBN;
    const int block_out_g = tile_n * 16;  // 16 output octonion groups per 128-wide N-tile

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 2 x 4 warp grid: each warp owns 64 x 32 = 4 (m16) x 4 (n8) MMA tiles
    const int warp_row = (warp_id / 4) * 64;  // 0 or 64
    const int warp_col = (warp_id % 4) * 32;  // 0, 32, 64, 96

    // A async copy indices with XOR swizzle (2 x 16B per thread)
    const int a_row0 = tid / 4;          // 0..63
    const int a_chunk = tid % 4;         // 0..3
    const int a_col = a_chunk * 8;
    const int a_swz_col0 = oct_swizzle_a_chunk(a_row0, a_chunk) * 8;
    const int a_swz_col1 = oct_swizzle_a_chunk(a_row0 + 64, a_chunk) * 8;

    // B on-the-fly R(w) expansion indices with XOR swizzle (2 x 16B per thread)
    const int b_oct0 = tid >> 3;         // 0..31 (8 local_og x 4 local_ig)
    const int b_row_a = tid & 7;         // 0..7 (row of 8x8 R(w))
    const int b_og0 = b_oct0 >> 2;       // 0..7
    const int b_ig = b_oct0 & 3;         // 0..3
    const int b_smem_row = b_ig * 8 + b_row_a;
    const int b_swz_col0 = oct_swizzle_b_chunk(b_smem_row, b_og0) * 8;
    const int b_swz_col1 = oct_swizzle_b_chunk(b_smem_row, b_og0 + 8) * 8;

    // Direct PTX FP16 accumulators (4 m16 x 4 n8 x 2 uint32 = 32 regs) + FP32 master accumulators
    std::uint32_t acc_f16[4][4][2];
    float acc_f32[4][4][4];
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            acc_f16[wi][wj][0] = 0U;
            acc_f16[wi][wj][1] = 0U;
            acc_f32[wi][wj][0] = 0.0f;
            acc_f32[wi][wj][1] = 0.0f;
            acc_f32[wi][wj][2] = 0.0f;
            acc_f32[wi][wj][3] = 0.0f;
        }
    }

    const int num_k_tiles = k / kOctTcBK;  // in_groups / 4

    auto issue_a = [&](int k_tile_idx, int stage) {
        const int k_offset = k_tile_idx * kOctTcBK;
        oct_ptx_cp_async_cg_16b(&smem_a[stage][a_row0][a_swz_col0], x + (block_row + a_row0) * k + (k_offset + a_col));
        oct_ptx_cp_async_cg_16b(&smem_a[stage][a_row0 + 64][a_swz_col1], x + (block_row + a_row0 + 64) * k + (k_offset + a_col));
        oct_ptx_cp_async_commit();
    };

    auto expand_b = [&](int k_tile_idx, int stage) {
        const int ig = k_tile_idx * 4 + b_ig;
        const std::size_t w_off0 = (static_cast<std::size_t>(block_out_g + b_og0) * in_groups + ig) * 8;
        const std::size_t w_off1 = (static_cast<std::size_t>(block_out_g + b_og0 + 8) * in_groups + ig) * 8;
        expand_oct_row_shfl_to_smem(&smem_b[stage][b_smem_row][b_swz_col0], w_oct + w_off0, b_row_a);
        expand_oct_row_shfl_to_smem(&smem_b[stage][b_smem_row][b_swz_col1], w_oct + w_off1, b_row_a);
    };

    // Prologue: prefetch 2 stages, then wait only for stage 0
    issue_a(0, 0);
    expand_b(0, 0);
    if (num_k_tiles > 1) {
        issue_a(1, 1);
        expand_b(1, 1);
        oct_ptx_cp_async_wait<1>();
    } else {
        oct_ptx_cp_async_wait<0>();
    }
    __syncthreads();

    const int ld_a_row_off = lane & 15;
    const int ld_a_col_half = (lane >> 4) & 1;
    const int ld_b_k_off = lane & 15;
    const int ld_b_n_half = (lane >> 4) & 1;

    // Main 3-stage pipeline: ONLY ONE __syncthreads() per K-tile!
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int stage = k_tile % kOctTcStages;
        const int next_tile = k_tile + (kOctTcStages - 1);
        const int write_stage = next_tile % kOctTcStages;

        // 1. Issue non-blocking cp.async for A[k_tile + 2] BEFORE Tensor Core MMA
        if (next_tile < num_k_tiles) {
            issue_a(next_tile, write_stage);
        }

        // 2. 32 direct PTX mma.sync.m16n8k16.f16 ops on cur_stage
        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_chunk_base = k_sub * 2;
            const int k_row_base = k_sub * 16;

            std::uint32_t reg_a[4][4];
            std::uint32_t reg_b[4][2];

            // Load 4 A tiles (64 x 16) via 4 hardware ldmatrix.x4 instructions
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const int r = warp_row + wi * 16 + ld_a_row_off;
                const int swz_c = oct_swizzle_a_chunk(r, k_chunk_base + ld_a_col_half) * 8;
                oct_ptx_ldmatrix_x4(reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3], &smem_a[stage][r][swz_c]);
            }

            // Load 4 B tiles (16 x 32) via ONLY 2 hardware ldmatrix.x4.trans instructions
            #pragma unroll
            for (int wj_pair = 0; wj_pair < 2; ++wj_pair) {
                const int r = k_row_base + ld_b_k_off;
                const int c_chunk = (warp_col / 8) + wj_pair * 2 + ld_b_n_half;
                const int swz_c = oct_swizzle_b_chunk(r, c_chunk) * 8;
                oct_ptx_ldmatrix_x4_trans(
                    reg_b[wj_pair * 2][0],
                    reg_b[wj_pair * 2][1],
                    reg_b[wj_pair * 2 + 1][0],
                    reg_b[wj_pair * 2 + 1][1],
                    &smem_b[stage][r][swz_c]);
            }

            // 4 x 4 = 16 direct hardware mma.sync.m16n8k16.f16 instructions (full 2x rate!)
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    oct_ptx_mma_m16n8k16_f16(
                        acc_f16[wi][wj][0], acc_f16[wi][wj][1],
                        reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3],
                        reg_b[wj][0], reg_b[wj][1],
                        acc_f16[wi][wj][0], acc_f16[wi][wj][1]);
                }
            }
        }

        // 3. Expand B[k_tile + 2] via SHFL.BFLY into write_stage while cp.async for A finishes
        if (next_tile < num_k_tiles) {
            expand_b(next_tile, write_stage);
        }

        // 4. Periodic K-chunk FP32 promotion
        if (((k_tile + 1) % kOctTcPromoteTiles) == 0 || (k_tile + 1) == num_k_tiles) {
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[wi][wj][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[wi][wj][1]));
                    acc_f32[wi][wj][0] += f0.x;
                    acc_f32[wi][wj][1] += f0.y;
                    acc_f32[wi][wj][2] += f1.x;
                    acc_f32[wi][wj][3] += f1.y;
                    acc_f16[wi][wj][0] = 0U;
                    acc_f16[wi][wj][1] = 0U;
                }
            }
        }

        // 5. Single barrier ensuring stage (k_tile + 1) % 3 is ready for next iteration
        if (k_tile + 1 < num_k_tiles) {
            if (next_tile < num_k_tiles) {
                oct_ptx_cp_async_wait<1>();
            } else {
                oct_ptx_cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    // Direct coalesced float2 store to Global Memory
    const int group_id_lane = lane >> 2;
    const int col_in_n8 = (lane & 3) * 2;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const int out_r0 = block_row + warp_row + wi * 16 + group_id_lane;
        const int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            const int out_c = block_col + warp_col + wj * 8 + col_in_n8;
            *reinterpret_cast<float2*>(y + out_r0 * n + out_c) =
                make_float2(acc_f32[wi][wj][0], acc_f32[wi][wj][1]);
            *reinterpret_cast<float2*>(y + out_r1 * n + out_c) =
                make_float2(acc_f32[wi][wj][2], acc_f32[wi][wj][3]);
        }
    }
#else
    (void)x; (void)w_oct; (void)y; (void)m; (void)in_groups; (void)out_groups;
#endif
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
