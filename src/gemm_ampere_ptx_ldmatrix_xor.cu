#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

// Gen-3 SOTA Research Kernel (CUTLASS 3.x / FlashAttention-3 / AI CUDA Engineer techniques):
// 1. Direct PTX `ldmatrix.sync.aligned.m8n8.x4(.trans).shared.b16` (1 instruction loads 16x16!)
// 2. Direct PTX `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (2x full-rate HW Tensor Core)
// 3. Zero-padding XOR Bank-Conflict-Free Shared Memory Swizzling:
//    - 3-stage 128x128x32 pipeline fits in EXACTLY 49,152 B (48 KB, zero padding overhead!)
// 4. 2D L2-cache-friendly CTA swizzling (GroupM = 8) + K-chunk FP32 promotion for accuracy
constexpr int kPtxBlockM = 128;
constexpr int kPtxBlockN = 128;
constexpr int kPtxBlockK = 32;
constexpr int kPtxStages = 3;
constexpr int kPtxThreads = 256;  // 8 warps (2 x 4 warp grid -> each warp owns 64 x 32)
constexpr int kPtxSwizzleM = 8;
constexpr int kPtxPromoteTiles = 8;  // Promote FP16 -> FP32 every 256 K-elements

__device__ __forceinline__ int swizzle_a_chunk(int row, int chunk_idx) {
    return chunk_idx ^ (row & 3);
}

__device__ __forceinline__ int swizzle_b_chunk(int row, int chunk_idx) {
    return chunk_idx ^ (row & 7);
}

__device__ __forceinline__ void ptx_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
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

__device__ __forceinline__ void ptx_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void ptx_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void ptx_ldmatrix_x4(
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

__device__ __forceinline__ void ptx_ldmatrix_x4_trans(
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

__device__ __forceinline__ void ptx_mma_m16n8k16_f16(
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

__global__ void __launch_bounds__(kPtxThreads, 2)
gemm_ampere_ptx_ldmatrix_xor_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Zero-padding XOR-swizzled shared memory:
    // smem_a: 3 * 128 * 32 * 2B = 24,576 B
    // smem_b: 3 *  32 * 128 * 2B = 24,576 B
    // Total = 49,152 B (exact 48 KB -> fits without opt-in penalty!)
    __shared__ alignas(16) __half smem_a[kPtxStages][kPtxBlockM][kPtxBlockK];
    __shared__ alignas(16) __half smem_b[kPtxStages][kPtxBlockK][kPtxBlockN];

    // 2D L2-cache-friendly CTA swizzling
    const int grid_m = m / kPtxBlockM;
    const int grid_n = n / kPtxBlockN;
    const int linear_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = kPtxSwizzleM * grid_n;
    const int group_id = linear_id / group_size;
    const int first_tile_m = group_id * kPtxSwizzleM;
    const int active_group_m = (grid_m - first_tile_m < kPtxSwizzleM) ? (grid_m - first_tile_m) : kPtxSwizzleM;
    const int tile_m = first_tile_m + (linear_id % active_group_m);
    const int tile_n = (linear_id % group_size) / active_group_m;

    const int block_row = tile_m * kPtxBlockM;
    const int block_col = tile_n * kPtxBlockN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 2 x 4 warp grid: each warp computes 64 x 32 = 4 (m16) x 4 (n8) MMA tiles
    const int warp_row = (warp_id / 4) * 64;  // 0 or 64
    const int warp_col = (warp_id % 4) * 32;  // 0, 32, 64, 96

    // Cooperative 16B copy indices with XOR swizzle
    const int a_row0 = tid / 4;          // 0..63
    const int a_chunk = tid % 4;         // 0..3
    const int a_col = a_chunk * 8;
    const int a_swz_col0 = swizzle_a_chunk(a_row0, a_chunk) * 8;
    const int a_swz_col1 = swizzle_a_chunk(a_row0 + 64, a_chunk) * 8;

    const int b_row0 = tid / 16;         // 0..15
    const int b_chunk = tid % 16;        // 0..15
    const int b_col = b_chunk * 8;
    const int b_swz_col0 = swizzle_b_chunk(b_row0, b_chunk) * 8;
    const int b_swz_col1 = swizzle_b_chunk(b_row0 + 16, b_chunk) * 8;

    // Warp-level FP16 accumulators (4 m16 x 4 n8 x 2 uint32 = 32 regs!)
    // + FP32 master accumulators (4 m16 x 4 n8 x 4 floats)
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

    const int num_k_tiles = k / kPtxBlockK;

    auto issue_tile = [&](int k_tile_idx, int stage) {
        const int k_offset = k_tile_idx * kPtxBlockK;
        ptx_cp_async_cg_16b(&smem_a[stage][a_row0][a_swz_col0], a + (block_row + a_row0) * k + (k_offset + a_col));
        ptx_cp_async_cg_16b(&smem_a[stage][a_row0 + 64][a_swz_col1], a + (block_row + a_row0 + 64) * k + (k_offset + a_col));
        ptx_cp_async_cg_16b(&smem_b[stage][b_row0][b_swz_col0], b + (k_offset + b_row0) * n + (block_col + b_col));
        ptx_cp_async_cg_16b(&smem_b[stage][b_row0 + 16][b_swz_col1], b + (k_offset + b_row0 + 16) * n + (block_col + b_col));
        ptx_cp_async_commit();
    };

    // Prologue: prefetch 2 stages
    issue_tile(0, 0);
    if (num_k_tiles > 1) {
        issue_tile(1, 1);
    }

    // Precompute lane addresses for ldmatrix.x4 (A) and ldmatrix.x4.trans (B)
    const int ld_a_row_off = lane & 15;          // 0..15
    const int ld_a_col_half = (lane >> 4) & 1;   // 0 or 1 (chunk +0 or +1)
    const int ld_b_k_off = lane & 15;            // 0..15
    const int ld_b_n_half = (lane >> 4) & 1;     // 0 or 1 (chunk +0 or +1)

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int next_tile = k_tile + (kPtxStages - 1);
        if (next_tile < num_k_tiles) {
            issue_tile(next_tile, next_tile % kPtxStages);
            ptx_cp_async_wait<kPtxStages - 2>();
        } else {
            ptx_cp_async_wait<0>();
        }
        __syncthreads();

        const int stage = k_tile % kPtxStages;

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_chunk_base = k_sub * 2;  // 0 or 2 (each chunk = 8 halfs)
            const int k_row_base = k_sub * 16;   // 0 or 16

            std::uint32_t reg_a[4][4];
            std::uint32_t reg_b[4][2];  // 4 n8 tiles = 2 ldmatrix.x4.trans calls

            // Load 4 A tiles (64 x 16) via 4 hardware ldmatrix.x4 instructions
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const int r = warp_row + wi * 16 + ld_a_row_off;
                const int swz_c = swizzle_a_chunk(r, k_chunk_base + ld_a_col_half) * 8;
                ptx_ldmatrix_x4(reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3], &smem_a[stage][r][swz_c]);
            }

            // Load 4 B tiles (16 x 32) via ONLY 2 hardware ldmatrix.x4.trans instructions!
            #pragma unroll
            for (int wj_pair = 0; wj_pair < 2; ++wj_pair) {
                const int r = k_row_base + ld_b_k_off;
                const int c_chunk = (warp_col / 8) + wj_pair * 2 + ld_b_n_half;
                const int swz_c = swizzle_b_chunk(r, c_chunk) * 8;
                ptx_ldmatrix_x4_trans(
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
                    ptx_mma_m16n8k16_f16(
                        acc_f16[wi][wj][0], acc_f16[wi][wj][1],
                        reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3],
                        reg_b[wj][0], reg_b[wj][1],
                        acc_f16[wi][wj][0], acc_f16[wi][wj][1]);
                }
            }
        }

        // Periodic K-chunk FP32 promotion to prevent FP16 accumulation drift
        if (((k_tile + 1) % kPtxPromoteTiles) == 0 || (k_tile + 1) == num_k_tiles) {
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

        __syncthreads();
    }

    // Direct coalesced float2 store to Global Memory (no epilogue shared memory roundtrip!)
    const int group_id_lane = lane >> 2;         // 0..7
    const int col_in_n8 = (lane & 3) * 2;        // 0, 2, 4, 6
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const int out_r0 = block_row + warp_row + wi * 16 + group_id_lane;
        const int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            const int out_c = block_col + warp_col + wj * 8 + col_in_n8;
            *reinterpret_cast<float2*>(c + out_r0 * n + out_c) =
                make_float2(acc_f32[wi][wj][0], acc_f32[wi][wj][1]);
            *reinterpret_cast<float2*>(c + out_r1 * n + out_c) =
                make_float2(acc_f32[wi][wj][2], acc_f32[wi][wj][3]);
        }
    }
#else
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
#endif
}

}  // namespace detail

void launch_gemm_ampere_ptx_ldmatrix_xor(
    const __half* d_a,
    const __half* d_b,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr) {
        throw std::invalid_argument("launch_gemm_ampere_ptx_ldmatrix_xor received null device pointer");
    }
    if (m <= 0 || n <= 0 || k <= 0 ||
        (m % detail::kPtxBlockM) != 0 || (n % detail::kPtxBlockN) != 0 || (k % detail::kPtxBlockK) != 0) {
        throw std::invalid_argument("PTX ldmatrix XOR GEMM requires M,N multiples of 128 and K multiple of 32");
    }

    int device_id = 0;
    RTX3080_CUDA_CHECK(cudaGetDevice(&device_id));
    cudaDeviceProp prop{};
    RTX3080_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    if (prop.major < 8) {
        // Fallback to portable evo-swizzle kernel on Turing sm_75
        launch_gemm_ampere_evo_swizzle(d_a, d_b, d_c, m, n, k, 8, 8, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned int>(n / detail::kPtxBlockN),
                    static_cast<unsigned int>(m / detail::kPtxBlockM),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kPtxThreads), 1U, 1U);

    detail::gemm_ampere_ptx_ldmatrix_xor_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, m, n, k);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
