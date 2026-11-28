#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

constexpr int kW4BlockM = 64;
constexpr int kW4BlockN = 64;
constexpr int kW4BlockK = 32;
constexpr int kW4WarpM = 32;
constexpr int kW4WarpN = 16;
constexpr int kW4WmmaM = 16;
constexpr int kW4WmmaN = 16;
constexpr int kW4WmmaK = 16;
constexpr int kW4SmemPad = 8;
constexpr int kW4SmemAStride = kW4BlockK + kW4SmemPad;  // 40 halfs
constexpr int kW4SmemBStride = kW4BlockN + kW4SmemPad;  // 72 halfs
constexpr int kW4Threads = 256;

__device__ __forceinline__ void w4_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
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

__device__ __forceinline__ void w4_cp_async_commit_and_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
#endif
}

/// W4A16 Symmetric Group-wise INT4 Weight-Only Quantized GEMM for Ampere sm_86.
/// - B_q4 stores two 4-bit weights per byte (low nibble = col 2j, high nibble = col 2j+1),
///   offset by +8 so unsigned [0..15] maps to signed [-8..+7].
/// - Each thread loads 4 packed bytes (8 INT4 weights = 32 bits) via a single uint32 load,
///   dequantizes in registers using FP16 scales, and feeds 3rd-Gen Tensor Core wmma::mma_sync.
__global__ void __launch_bounds__(kW4Threads, 2)
w4a16_gemm_ampere_kernel(
    const __half* __restrict__ a,
    const std::uint8_t* __restrict__ b_q4,
    const __half* __restrict__ scales,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ alignas(16) __half smem_a[kW4BlockM][kW4SmemAStride];
    __shared__ alignas(16) __half smem_b[kW4BlockK][kW4SmemBStride];

    const int block_row = static_cast<int>(blockIdx.y) * kW4BlockM;
    const int block_col = static_cast<int>(blockIdx.x) * kW4BlockN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / 4) * kW4WarpM;
    const int warp_col = (warp_id % 4) * kW4WarpN;

    // A load coordinates: 64x32 halfs = 256 chunks of 8 halfs (16B)
    const int a_row = tid / 4;
    const int a_col = (tid % 4) * 8;

    // B_q4 load coordinates: 32x64 weights = 256 chunks of 8 INT4 weights (4 bytes = uint32)
    const int b_row = tid / 8;        // 0..31
    const int b_col = (tid % 8) * 8;  // 0, 8, ..., 56 (even column index)
    const int packed_n = n / 2;

    wmma::fragment<wmma::accumulator, kW4WmmaM, kW4WmmaN, kW4WmmaK, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    const int num_k_tiles = k / kW4BlockK;

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int k_offset = k_tile * kW4BlockK;

        // 1. Async copy FP16 activation tile A into shared memory
        w4_cp_async_cg_16b(
            &smem_a[a_row][a_col],
            a + (block_row + a_row) * k + (k_offset + a_col));

        // 2. Coalesced 32-bit load of 8 packed INT4 weights + on-the-fly register dequantization
        const int global_k = k_offset + b_row;
        const int group_idx = global_k / kW4A16GroupSize;
        const std::uint32_t packed8 = *reinterpret_cast<const std::uint32_t*>(
            b_q4 + global_k * packed_n + (block_col + b_col) / 2);

        const __half* scale_ptr = scales + group_idx * n + (block_col + b_col);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t byte_val = (packed8 >> (i * 8)) & 0xFFU;
            const int q0 = static_cast<int>(byte_val & 0x0FU) - 8;
            const int q1 = static_cast<int>((byte_val >> 4) & 0x0FU) - 8;
            const float s0 = __half2float(scale_ptr[2 * i]);
            const float s1 = __half2float(scale_ptr[2 * i + 1]);
            smem_b[b_row][b_col + 2 * i] = __float2half(static_cast<float>(q0) * s0);
            smem_b[b_row][b_col + 2 * i + 1] = __float2half(static_cast<float>(q1) * s1);
        }

        w4_cp_async_commit_and_wait();
        __syncthreads();

        // 3. 3rd-Gen Tensor Core WMMA accumulation
        #pragma unroll
        for (int k_sub = 0; k_sub < kW4BlockK; k_sub += kW4WmmaK) {
            wmma::fragment<wmma::matrix_a, kW4WmmaM, kW4WmmaN, kW4WmmaK, __half, wmma::row_major> frag_a0;
            wmma::fragment<wmma::matrix_a, kW4WmmaM, kW4WmmaN, kW4WmmaK, __half, wmma::row_major> frag_a1;
            wmma::fragment<wmma::matrix_b, kW4WmmaM, kW4WmmaN, kW4WmmaK, __half, wmma::row_major> frag_b;

            wmma::load_matrix_sync(frag_a0, &smem_a[warp_row][k_sub], kW4SmemAStride);
            wmma::load_matrix_sync(frag_a1, &smem_a[warp_row + kW4WmmaM][k_sub], kW4SmemAStride);
            wmma::load_matrix_sync(frag_b, &smem_b[k_sub][warp_col], kW4SmemBStride);

            wmma::mma_sync(acc[0], frag_a0, frag_b, acc[0]);
            wmma::mma_sync(acc[1], frag_a1, frag_b, acc[1]);
        }

        __syncthreads();
    }

    float* c_out0 = c + (block_row + warp_row) * n + (block_col + warp_col);
    float* c_out1 = c + (block_row + warp_row + kW4WmmaM) * n + (block_col + warp_col);
    wmma::store_matrix_sync(c_out0, acc[0], n, wmma::mem_row_major);
    wmma::store_matrix_sync(c_out1, acc[1], n, wmma::mem_row_major);
}

}  // namespace detail

void launch_w4a16_gemm_ampere(
    const __half* d_a,
    const std::uint8_t* d_b_q4,
    const __half* d_scales,
    float* d_c,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    if (d_a == nullptr || d_b_q4 == nullptr || d_scales == nullptr || d_c == nullptr) {
        throw std::invalid_argument("launch_w4a16_gemm_ampere received null device pointer");
    }
    if (m <= 0 || n <= 0 || k <= 0 ||
        (m % detail::kW4BlockM) != 0 || (n % detail::kW4BlockN) != 0 || (k % kW4A16GroupSize) != 0) {
        throw std::invalid_argument("W4A16 GEMM dimensions must be multiples of (M=64, N=64, K=64)");
    }

    const dim3 grid(static_cast<unsigned int>(n / detail::kW4BlockN),
                    static_cast<unsigned int>(m / detail::kW4BlockM),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kW4Threads), 1U, 1U);

    detail::w4a16_gemm_ampere_kernel<<<grid, block, 0, stream>>>(d_a, d_b_q4, d_scales, d_c, m, n, k);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
