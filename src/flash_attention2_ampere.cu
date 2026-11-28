#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

// FlashAttention-2 tiling parameters tuned for Ampere sm_86:
// - Br = 16 query rows per CTA, Bc = 32 key/value columns per tile, D = 64 head dimension
// - 128 threads/CTA = 16 rows x 8 threads/row (each thread holds 8 Q & 8 O_acc elements in registers)
// - Shared memory: K_tile[32][68] + V_tile[32][68] = 17,408 bytes (~17 KB -> high SM occupancy on 100KB/SM)
constexpr int kFaBr = 16;
constexpr int kFaBc = 32;
constexpr int kFaHeadDim = 64;
constexpr int kFaThreadsPerRow = 8;
constexpr int kFaElemsPerThread = kFaHeadDim / kFaThreadsPerRow;  // 8 floats
constexpr int kFaThreads = kFaBr * kFaThreadsPerRow;              // 128 threads
constexpr int kFaSmemStride = kFaHeadDim + 4;                     // +16B bank-conflict padding

__device__ __forceinline__ float subwarp8_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffU;
    val += __shfl_xor_sync(kFullMask, val, 4, 8);
    val += __shfl_xor_sync(kFullMask, val, 2, 8);
    val += __shfl_xor_sync(kFullMask, val, 1, 8);
    return val;
}

__global__ void __launch_bounds__(kFaThreads, 4)
flash_attention2_ampere_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ o,
    int seq_len,
    float scale,
    bool causal) {
    __shared__ alignas(16) float smem_k[kFaBc][kFaSmemStride];
    __shared__ alignas(16) float smem_v[kFaBc][kFaSmemStride];

    const int q_tile_idx = static_cast<int>(blockIdx.x);
    const int bh_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int row_in_tile = tid / kFaThreadsPerRow;  // 0..15
    const int sub_lane = tid % kFaThreadsPerRow;     // 0..7
    const int q_row = q_tile_idx * kFaBr + row_in_tile;

    const std::size_t bh_offset = static_cast<std::size_t>(bh_idx) * seq_len * kFaHeadDim;
    const float* q_base = q + bh_offset;
    const float* k_base = k + bh_offset;
    const float* v_base = v + bh_offset;
    float* o_base = o + bh_offset;

    // Load Q row slice permanently into registers (two float4 loads = 8 floats/thread)
    float q_reg[kFaElemsPerThread];
    float o_acc[kFaElemsPerThread];
    const int d_base = sub_lane * kFaElemsPerThread;
    const float4 q0 = *reinterpret_cast<const float4*>(q_base + static_cast<std::size_t>(q_row) * kFaHeadDim + d_base);
    const float4 q1 = *reinterpret_cast<const float4*>(q_base + static_cast<std::size_t>(q_row) * kFaHeadDim + d_base + 4);
    q_reg[0] = q0.x; q_reg[1] = q0.y; q_reg[2] = q0.z; q_reg[3] = q0.w;
    q_reg[4] = q1.x; q_reg[5] = q1.y; q_reg[6] = q1.z; q_reg[7] = q1.w;

    #pragma unroll
    for (int i = 0; i < kFaElemsPerThread; ++i) {
        o_acc[i] = 0.0f;
    }

    float m_prev = -1e30f;
    float l_prev = 0.0f;

    const int total_kv_tiles = seq_len / kFaBc;
    const int max_kv_tiles = causal
        ? ((q_tile_idx * kFaBr + kFaBr - 1) / kFaBc + 1)
        : total_kv_tiles;
    const int loop_tiles = (max_kv_tiles < total_kv_tiles) ? max_kv_tiles : total_kv_tiles;

    // Cooperative load mapping: 32 rows x 64 cols = 2048 floats = 512 float4s -> 4 float4s per thread (128 threads)
    const int kv_load_row0 = tid / 16;          // 0..7
    const int kv_load_col = (tid % 16) * 4;     // 0, 4, ..., 60

    for (int kv_tile = 0; kv_tile < loop_tiles; ++kv_tile) {
        const int kv_row_base = kv_tile * kFaBc;

        // 1. Coalesced 128-bit float4 load of K_tile and V_tile into Shared Memory
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = kv_load_row0 + step * 8;
            const std::size_t g_off = static_cast<std::size_t>(kv_row_base + r) * kFaHeadDim + kv_load_col;
            *reinterpret_cast<float4*>(&smem_k[r][kv_load_col]) = *reinterpret_cast<const float4*>(k_base + g_off);
            *reinterpret_cast<float4*>(&smem_v[r][kv_load_col]) = *reinterpret_cast<const float4*>(v_base + g_off);
        }
        __syncthreads();

        // 2. Compute S[c] = dot(Q[q_row], K[kv_row_base + c]) * scale for c in [0..31]
        float scores[kFaBc];
        float m_tile = -1e30f;

        #pragma unroll
        for (int c = 0; c < kFaBc; ++c) {
            const int kv_col = kv_row_base + c;
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < kFaElemsPerThread; ++i) {
                partial = fmaf(q_reg[i], smem_k[c][d_base + i], partial);
            }
            // All 32 lanes in a warp must participate in __shfl_xor_sync(0xffffffffU, ...) unconditionally
            const float s_val = subwarp8_reduce_sum(partial) * scale;
            const bool masked = causal && (kv_col > q_row);
            scores[c] = masked ? -1e30f : s_val;
            if (!masked) {
                m_tile = fmaxf(m_tile, s_val);
            }
        }

        // 3. FlashAttention-2 Online Softmax rescaling and V accumulation
        const float m_new = fmaxf(m_prev, m_tile);
        const float rescale_prev = __expf(m_prev - m_new);

        #pragma unroll
        for (int i = 0; i < kFaElemsPerThread; ++i) {
            o_acc[i] *= rescale_prev;
        }

        float l_tile = 0.0f;
        #pragma unroll
        for (int c = 0; c < kFaBc; ++c) {
            const float p = (causal && (kv_row_base + c) > q_row) ? 0.0f : __expf(scores[c] - m_new);
            l_tile += p;
            #pragma unroll
            for (int i = 0; i < kFaElemsPerThread; ++i) {
                o_acc[i] = fmaf(p, smem_v[c][d_base + i], o_acc[i]);
            }
        }

        l_prev = l_prev * rescale_prev + l_tile;
        m_prev = m_new;

        __syncthreads();
    }

    // 4. Final normalization and coalesced float4 store to Global Memory
    const float inv_l = 1.0f / fmaxf(l_prev, 1e-20f);
    float4 out0{o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l};
    float4 out1{o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l};
    *reinterpret_cast<float4*>(o_base + static_cast<std::size_t>(q_row) * kFaHeadDim + d_base) = out0;
    *reinterpret_cast<float4*>(o_base + static_cast<std::size_t>(q_row) * kFaHeadDim + d_base + 4) = out1;
}

}  // namespace detail

void launch_flash_attention2_ampere(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    float* d_o,
    int batch_heads,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream) {
    if (d_q == nullptr || d_k == nullptr || d_v == nullptr || d_o == nullptr) {
        throw std::invalid_argument("launch_flash_attention2_ampere received null device pointer");
    }
    if (batch_heads <= 0 || seq_len <= 0 || (seq_len % detail::kFaBc) != 0 || head_dim != detail::kFaHeadDim) {
        throw std::invalid_argument("FlashAttention-2 requires batch_heads > 0, seq_len multiple of 32, head_dim == 64");
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(seq_len / detail::kFaBr),
                    static_cast<unsigned int>(batch_heads),
                    1U);
    const dim3 block(static_cast<unsigned int>(detail::kFaThreads), 1U, 1U);

    detail::flash_attention2_ampere_kernel<<<grid, block, 0, stream>>>(
        d_q, d_k, d_v, d_o, seq_len, scale, causal);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
