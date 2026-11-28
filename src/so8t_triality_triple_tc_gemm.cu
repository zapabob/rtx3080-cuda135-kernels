#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

// Spin(8) Triality Triple-Inference Fused Tensor Core GEMM:
// Simultaneously computes ALL THREE Cartan Triality projections (V_8, S_8+, S_8-) from a SINGLE
// activation read X and a SINGLE 1/8-compressed octonion weight matrix W_oct (= 1/24th weight
// footprint & bandwidth of 3 dense Q/K/V or Gate/Up/Aux projections!):
//   1. Y_v  (V_8)  = X * W       = X * R(w)
//   2. Y_sp (S_8+) = X * conj(W) = X * R(conj(w))
//   3. Y_sm (S_8-) = W * X       = X * L(w)
//
// Hardware-Algebraic Highlights:
// - 1 single global load of w_oct (512B per 32x64x3 B-tile vs 12,288B dense = 24x compression!)
// - 1 single set of 8 `__shfl_xor_sync(..., k, 8)` shuffles generates ALL THREE R(w), R(conj(w)), L(w)
//   using 3 compile-time 32-bit sign bitmasks (zero cmem lookup, zero local memory).
// - 3x register reuse of activation fragments `reg_a[2][4]` across the 3 Triality outputs!
// - Exact 32 KiB (32,768 B) zero-padding XOR-swizzled 2-stage pipeline (up to 3 active blocks/SM).
// - Direct PTX `ldmatrix.x4(.trans)` + `mma.sync.m16n8k16.f16` + 2D L2 swizzle + FP32 promotion.
constexpr int kTriTcBM = 64;
constexpr int kTriTcBN = 64;
[[maybe_unused]] constexpr int kTriTcBK = 32;
constexpr int kTriTcThreads = 256;
[[maybe_unused]] constexpr int kTriTcStages = 2;
[[maybe_unused]] constexpr int kTriTcSwizzleM = 8;
[[maybe_unused]] constexpr int kTriTcPromoteTiles = 8;

__device__ __forceinline__ int tri_swizzle_a_chunk(int row, int chunk_idx) {
    return chunk_idx ^ (row & 3);
}

__device__ __forceinline__ int tri_swizzle_b_chunk(int row, int chunk_idx) {
    return chunk_idx ^ (row & 7);
}

// Exact packed 32-bit sign masks for Cartan's Spin(8) Triality operators:
//   R(w)       : lo=0x53399500u, hi=0x4d278be1u
//   R(conj(w)) : lo=0xa4c268feu, hi=0x3298540eu
//   L(w)       : lo=0xa5c36900u, hi=0x3399550fu
__device__ __forceinline__ std::uint32_t tri_mask_r(int a) {
    const std::uint32_t packed = (a < 4) ? 0x53399500U : 0x4d278be1U;
    return (packed >> ((a & 3) * 8)) & 0xffU;
}

__device__ __forceinline__ std::uint32_t tri_mask_rconj(int a) {
    const std::uint32_t packed = (a < 4) ? 0xa4c268feU : 0x3298540eU;
    return (packed >> ((a & 3) * 8)) & 0xffU;
}

__device__ __forceinline__ std::uint32_t tri_mask_l(int a) {
    const std::uint32_t packed = (a < 4) ? 0xa5c36900U : 0x3399550fU;
    return (packed >> ((a & 3) * 8)) & 0xffU;
}

// Load 1 half per lane, run ONE set of 8 SHFL.BFLY shuffles, and emit ALL 3 Triality rows!
__device__ __forceinline__ void expand_triality_rows_shfl(
    __half* __restrict__ smem_b0_dst,
    __half* __restrict__ smem_b1_dst,
    __half* __restrict__ smem_b2_dst,
    const __half* __restrict__ w_oct_ptr,
    int a) {
    const std::uint32_t w_lane = static_cast<std::uint32_t>(__half_as_ushort(w_oct_ptr[a]));
    const std::uint32_t m0 = tri_mask_r(a);
    const std::uint32_t m1 = tri_mask_rconj(a);
    const std::uint32_t m2 = tri_mask_l(a);

    std::uint32_t v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = __shfl_xor_sync(0xffffffffU, w_lane, k, 8) & 0xffffU;
    }

    auto pack_signed = [&](std::uint32_t mask) -> uint4 {
        auto s = [&](int k) -> std::uint32_t {
            return (v[k] ^ (((mask >> k) & 1U) << 15)) & 0xffffU;
        };
        uint4 p;
        p.x = s(0) | (s(1) << 16);
        p.y = s(2) | (s(3) << 16);
        p.z = s(4) | (s(5) << 16);
        p.w = s(6) | (s(7) << 16);
        return p;
    };

    *reinterpret_cast<uint4*>(smem_b0_dst) = pack_signed(m0);
    *reinterpret_cast<uint4*>(smem_b1_dst) = pack_signed(m1);
    *reinterpret_cast<uint4*>(smem_b2_dst) = pack_signed(m2);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void tri_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
    const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void tri_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void tri_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending) : "memory");
}

__device__ __forceinline__ void tri_ldmatrix_x4(
    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3, const void* smem_ptr) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void tri_ldmatrix_x4_trans(
    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3, const void* smem_ptr) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void tri_mma_m16n8k16_f16(
    std::uint32_t& d0, std::uint32_t& d1,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1,
    std::uint32_t c0, std::uint32_t c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
#endif

__global__ void __launch_bounds__(kTriTcThreads, 2)
so8t_triality_triple_tc_gemm_kernel(
    const __half* __restrict__ x,      // [M, K] FP16
    const __half* __restrict__ w_oct,  // [out_groups, in_groups, 8] FP16 (1/24th of 3 dense!)
    float* __restrict__ y_v,           // [M, N] FP32: V_8  = X * R(w)
    float* __restrict__ y_sp,          // [M, N] FP32: S_8+ = X * R(conj(w))
    float* __restrict__ y_sm,          // [M, N] FP32: S_8- = X * L(w)
    int m,
    int in_groups,
    int out_groups) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Exact 32 KiB zero-padding XOR-swizzled 2-stage pipeline:
    // smem_a: 2 * 64 * 32 * 2B     =  8,192 B
    // smem_b: 2 * 3 * 32 * 64 * 2B = 24,576 B
    // Total                        = 32,768 B (32 KiB!)
    __shared__ alignas(16) __half smem_a[kTriTcStages][kTriTcBM][kTriTcBK];
    __shared__ alignas(16) __half smem_b[kTriTcStages][3][kTriTcBK][kTriTcBN];

    const int k = in_groups * 8;
    const int n = out_groups * 8;

    // 2D L2-cache-friendly CTA swizzling (GroupM = 8)
    const int grid_m = m / kTriTcBM;
    const int grid_n = n / kTriTcBN;
    const int linear_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = kTriTcSwizzleM * grid_n;
    const int group_id = linear_id / group_size;
    const int first_tile_m = group_id * kTriTcSwizzleM;
    const int active_group_m = (grid_m - first_tile_m < kTriTcSwizzleM) ? (grid_m - first_tile_m) : kTriTcSwizzleM;
    const int tile_m = first_tile_m + (linear_id % active_group_m);
    const int tile_n = (linear_id % group_size) / active_group_m;

    const int block_row = tile_m * kTriTcBM;
    const int block_col = tile_n * kTriTcBN;
    const int block_out_g = tile_n * 8;  // 8 output octonion groups per 64-wide N-tile

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 2 x 4 warp grid: each warp computes 32 x 16 = 2 (m16) x 2 (n8) MMA tiles for ALL 3 outputs!
    const int warp_row = (warp_id / 4) * 32;  // 0 or 32
    const int warp_col = (warp_id % 4) * 16;  // 0, 16, 32, 48

    // A async copy: 64 x 32 halfs = 256 chunks of 16B -> 1 cp.async per thread!
    const int a_row = tid / 4;
    const int a_chunk = tid % 4;
    const int a_col = a_chunk * 8;
    const int a_swz_col = tri_swizzle_a_chunk(a_row, a_chunk) * 8;

    // B Triality expansion: 8 out_groups x 4 in_groups = 32 octonions x 8 rows = 256 rows -> 1 row/thread!
    const int b_oct = tid >> 3;         // 0..31
    const int b_row_a = tid & 7;        // 0..7
    const int b_og = b_oct >> 2;        // 0..7
    const int b_ig = b_oct & 3;         // 0..3
    const int b_smem_row = b_ig * 8 + b_row_a;
    const int b_swz_col = tri_swizzle_b_chunk(b_smem_row, b_og) * 8;

    // 3 outputs x 2 (m16) x 2 (n8) accumulators: 24 FP16 regs + 48 FP32 regs = 72 regs (0 spills!)
    std::uint32_t acc_f16[3][2][2][2];
    float acc_f32[3][2][2][4];
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                acc_f16[t][wi][wj][0] = 0U;
                acc_f16[t][wi][wj][1] = 0U;
                acc_f32[t][wi][wj][0] = 0.0f;
                acc_f32[t][wi][wj][1] = 0.0f;
                acc_f32[t][wi][wj][2] = 0.0f;
                acc_f32[t][wi][wj][3] = 0.0f;
            }
        }
    }

    const int num_k_tiles = k / kTriTcBK;

    auto issue_a = [&](int kt, int st) {
        tri_cp_async_cg_16b(&smem_a[st][a_row][a_swz_col],
                            x + static_cast<std::size_t>(block_row + a_row) * k + (kt * kTriTcBK + a_col));
        tri_cp_async_commit();
    };

    auto expand_b_triality = [&](int kt, int st) {
        const int ig = kt * 4 + b_ig;
        const std::size_t w_off = (static_cast<std::size_t>(block_out_g + b_og) * in_groups + ig) * 8;
        expand_triality_rows_shfl(
            &smem_b[st][0][b_smem_row][b_swz_col],
            &smem_b[st][1][b_smem_row][b_swz_col],
            &smem_b[st][2][b_smem_row][b_swz_col],
            w_oct + w_off,
            b_row_a);
    };

    // Prologue: load K-tile 0 into stage 0
    issue_a(0, 0);
    expand_b_triality(0, 0);
    tri_cp_async_wait<0>();
    __syncthreads();

    const int ld_a_row_off = lane & 15;
    const int ld_a_col_half = (lane >> 4) & 1;
    const int ld_b_k_off = lane & 15;
    const int ld_b_n_half = (lane >> 4) & 1;

    // Main 2-stage pipeline (1 __syncthreads() per K-tile)
    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int cur_stage = k_tile & 1;
        const int next_stage = cur_stage ^ 1;
        const int next_tile = k_tile + 1;

        // 1. Issue non-blocking cp.async for next A-tile before MMA
        if (next_tile < num_k_tiles) {
            issue_a(next_tile, next_stage);
        }

        // 2. Triple-Inference MMA: load reg_a ONCE and reuse 3x across (V_8, S_8+, S_8-)!
        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_chunk_base = k_sub * 2;
            const int k_row_base = k_sub * 16;

            std::uint32_t reg_a[2][4];
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int r = warp_row + wi * 16 + ld_a_row_off;
                const int swz_c = tri_swizzle_a_chunk(r, k_chunk_base + ld_a_col_half) * 8;
                tri_ldmatrix_x4(reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3], &smem_a[cur_stage][r][swz_c]);
            }

            const int b_r = k_row_base + ld_b_k_off;
            const int b_c_chunk = (warp_col / 8) + ld_b_n_half;
            const int b_swz_c = tri_swizzle_b_chunk(b_r, b_c_chunk) * 8;

            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                std::uint32_t reg_b[2][2];
                tri_ldmatrix_x4_trans(
                    reg_b[0][0], reg_b[0][1], reg_b[1][0], reg_b[1][1],
                    &smem_b[cur_stage][t][b_r][b_swz_c]);

                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    #pragma unroll
                    for (int wj = 0; wj < 2; ++wj) {
                        tri_mma_m16n8k16_f16(
                            acc_f16[t][wi][wj][0], acc_f16[t][wi][wj][1],
                            reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3],
                            reg_b[wj][0], reg_b[wj][1],
                            acc_f16[t][wi][wj][0], acc_f16[t][wi][wj][1]);
                    }
                }
            }
        }

        // 3. Expand next K-tile's 3 Triality B-matrices from 1 single 512B weight load
        if (next_tile < num_k_tiles) {
            expand_b_triality(next_tile, next_stage);
        }

        // 4. Periodic FP16 -> FP32 promotion across all 3 Triality channels
        if (((k_tile + 1) % kTriTcPromoteTiles) == 0 || (k_tile + 1) == num_k_tiles) {
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    #pragma unroll
                    for (int wj = 0; wj < 2; ++wj) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[t][wi][wj][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[t][wi][wj][1]));
                        acc_f32[t][wi][wj][0] += f0.x;
                        acc_f32[t][wi][wj][1] += f0.y;
                        acc_f32[t][wi][wj][2] += f1.x;
                        acc_f32[t][wi][wj][3] += f1.y;
                        acc_f16[t][wi][wj][0] = 0U;
                        acc_f16[t][wi][wj][1] = 0U;
                    }
                }
            }
        }

        if (next_tile < num_k_tiles) {
            tri_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Direct coalesced float2 stores for all 3 Triality output tensors
    float* outs[3] = {y_v, y_sp, y_sm};
    const int group_id_lane = lane >> 2;
    const int col_in_n8 = (lane & 3) * 2;
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        float* y_ptr = outs[t];
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            const int out_r0 = block_row + warp_row + wi * 16 + group_id_lane;
            const int out_r1 = out_r0 + 8;
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                const int out_c = block_col + warp_col + wj * 8 + col_in_n8;
                *reinterpret_cast<float2*>(y_ptr + static_cast<std::size_t>(out_r0) * n + out_c) =
                    make_float2(acc_f32[t][wi][wj][0], acc_f32[t][wi][wj][1]);
                *reinterpret_cast<float2*>(y_ptr + static_cast<std::size_t>(out_r1) * n + out_c) =
                    make_float2(acc_f32[t][wi][wj][2], acc_f32[t][wi][wj][3]);
            }
        }
    }
#else
    (void)x; (void)w_oct; (void)y_v; (void)y_sp; (void)y_sm; (void)m; (void)in_groups; (void)out_groups;
#endif
}

}  // namespace detail

void launch_so8t_triality_triple_tc_gemm(
    const __half* d_x,
    const __half* d_w_oct,
    float* d_y_v,
    float* d_y_sp,
    float* d_y_sm,
    int m,
    int in_groups,
    int out_groups,
    cudaStream_t stream) {
    if (d_x == nullptr || d_w_oct == nullptr || d_y_v == nullptr || d_y_sp == nullptr || d_y_sm == nullptr) {
        throw std::invalid_argument("launch_so8t_triality_triple_tc_gemm received null device pointer");
    }
    if (m <= 0 || in_groups <= 0 || out_groups <= 0 ||
        (m % detail::kTriTcBM) != 0 || (in_groups % 4) != 0 || (out_groups % 8) != 0) {
        throw std::invalid_argument("SO(8)T Triality Triple TC GEMM requires M%64==0, in_groups%4==0, out_groups%8==0");
    }

    const int n = out_groups * 8;
    const dim3 grid(static_cast<unsigned int>(n / detail::kTriTcBN),
                    static_cast<unsigned int>(m / detail::kTriTcBM),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kTriTcThreads), 1U, 1U);

    detail::so8t_triality_triple_tc_gemm_kernel<<<grid, block, 0, stream>>>(
        d_x, d_w_oct, d_y_v, d_y_sp, d_y_sm, m, in_groups, out_groups);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
