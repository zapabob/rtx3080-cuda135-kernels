#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

constexpr int kSo8tThreads = 256;          // 32 sub-warps of width 8 per CTA
constexpr int kSo8tSubWarpsPerBlock = 32;  // 256 / 8

// Standard Fano-plane Octonion (O) multiplication table:
//   e_a * e_b = sign * e_c
//   Cyclic triples: (1,2,3), (1,4,5), (1,7,6), (2,4,6), (2,5,7), (3,4,7), (3,6,5)
// For output component k (lane 0..7) and weight component b (0..7),
// kOctAIdx[k][b] gives the unique input component a such that e_a * e_b = +-e_k.
__device__ __constant__ std::int8_t kOctAIdx[8][8] = {
    {0, 1, 2, 3, 4, 5, 6, 7},  // k = 0 (real)
    {1, 0, 3, 2, 5, 4, 7, 6},  // k = 1 (e1)
    {2, 3, 0, 1, 6, 7, 4, 5},  // k = 2 (e2)
    {3, 2, 1, 0, 7, 6, 5, 4},  // k = 3 (e3)
    {4, 5, 6, 7, 0, 1, 2, 3},  // k = 4 (e4)
    {5, 4, 7, 6, 1, 0, 3, 2},  // k = 5 (e5)
    {6, 7, 4, 5, 2, 3, 0, 1},  // k = 6 (e6)
    {7, 6, 5, 4, 3, 2, 1, 0},  // k = 7 (e7)
};

__device__ __constant__ float kOctSign[8][8] = {
    { 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f},  // k = 0
    { 1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f},  // k = 1
    { 1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f},  // k = 2
    { 1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f,  1.0f},  // k = 3
    { 1.0f,  1.0f,  1.0f,  1.0f,  1.0f, -1.0f, -1.0f, -1.0f},  // k = 4
    { 1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f, -1.0f},  // k = 5
    { 1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f},  // k = 6
    { 1.0f,  1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f},  // k = 7
};

/// Register-resident sub-warp (width=8) Octonion multiply-accumulate:
///   acc += (x * w)_k  where each of the 8 sub-warp lanes holds one octonion component k in [0..7].
/// Uses zero shared memory; all cross-component communication happens via warp shuffle!
__device__ __forceinline__ float subwarp8_octonion_mac(
    float x_lane,
    float w_lane,
    float acc,
    int sub_lane) {
    constexpr unsigned int kFullMask = 0xffffffffU;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int a_idx = static_cast<int>(kOctAIdx[sub_lane][b]);
        const float sgn = kOctSign[sub_lane][b];
        const float xa = __shfl_sync(kFullMask, x_lane, a_idx, 8);
        const float wb = __shfl_sync(kFullMask, w_lane, b, 8);
        acc = fmaf(sgn * xa, wb, acc);
    }
    return acc;
}

/// Fused SO(8)T Spin(8) Triality Projection Kernel (Q, K, V <-> V_8, S_8+, S_8-):
/// - Input X:  [batch, in_groups, 8] FP32  (D_in  = 8 * in_groups)
/// - Weights:  W_q, W_k, W_v each [out_groups, in_groups, 8] FP32
///             (1/8th the parameters of dense [D_out, D_in] projections!)
/// - Outputs:  Q (x * w_q), K (w_k * x), V (conj(x) * w_v) each [batch, out_groups, 8] FP32
/// - Each 8-thread sub-warp computes 1 output octonion group across all 3 triality branches
///   from a SINGLE coalesced load of X!
__global__ void __launch_bounds__(kSo8tThreads, 4)
so8t_triality_projection_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    int batch,
    int in_groups,
    int out_groups) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_warp_in_block = tid >> 3;  // 0..31
    const int sub_lane = tid & 7;            // 0..7 (octonion component k)

    const int global_sub_warp = static_cast<int>(blockIdx.x) * kSo8tSubWarpsPerBlock + sub_warp_in_block;
    const int total_out_octs = batch * out_groups;
    if (global_sub_warp >= total_out_octs) {
        return;
    }

    const int b_idx = global_sub_warp / out_groups;
    const int o_idx = global_sub_warp % out_groups;

    const float* x_row = x + static_cast<std::size_t>(b_idx) * in_groups * 8;
    const std::size_t w_row_off = static_cast<std::size_t>(o_idx) * in_groups * 8;
    const float* wq_row = w_q + w_row_off;
    const float* wk_row = w_k + w_row_off;
    const float* wv_row = w_v + w_row_off;

    float acc_q = 0.0f;
    float acc_k = 0.0f;
    float acc_v = 0.0f;

    const float conj_sign = (sub_lane == 0) ? 1.0f : -1.0f;

    for (int g = 0; g < in_groups; ++g) {
        const std::size_t elem = static_cast<std::size_t>(g) * 8 + sub_lane;
        const float xv = x_row[elem];
        const float xv_conj = xv * conj_sign;
        const float wqv = wq_row[elem];
        const float wkv = wk_row[elem];
        const float wvv = wv_row[elem];

        // Triality 3-way projection:
        // V_8  (Q): x * w_q
        // S_8+ (K): w_k * x  (non-commutative dual order!)
        // S_8- (V): conj(x) * w_v
        acc_q = subwarp8_octonion_mac(xv, wqv, acc_q, sub_lane);
        acc_k = subwarp8_octonion_mac(wkv, xv, acc_k, sub_lane);
        acc_v = subwarp8_octonion_mac(xv_conj, wvv, acc_v, sub_lane);
    }

    const std::size_t out_off = static_cast<std::size_t>(global_sub_warp) * 8 + sub_lane;
    out_q[out_off] = acc_q;
    out_k[out_off] = acc_k;
    out_v[out_off] = acc_v;
}

}  // namespace detail

void launch_so8t_triality_projection(
    const float* d_x,
    const float* d_w_q,
    const float* d_w_k,
    const float* d_w_v,
    float* d_out_q,
    float* d_out_k,
    float* d_out_v,
    int batch,
    int in_groups,
    int out_groups,
    cudaStream_t stream) {
    if (d_x == nullptr || d_w_q == nullptr || d_w_k == nullptr || d_w_v == nullptr ||
        d_out_q == nullptr || d_out_k == nullptr || d_out_v == nullptr) {
        throw std::invalid_argument("launch_so8t_triality_projection received null device pointer");
    }
    if (batch <= 0 || in_groups <= 0 || out_groups <= 0) {
        throw std::invalid_argument("SO(8)T triality projection requires positive batch, in_groups, out_groups");
    }

    const int total_out_octs = batch * out_groups;
    const unsigned int grid_dim = static_cast<unsigned int>(
        (total_out_octs + detail::kSo8tSubWarpsPerBlock - 1) / detail::kSo8tSubWarpsPerBlock);

    detail::so8t_triality_projection_kernel<<<grid_dim, detail::kSo8tThreads, 0, stream>>>(
        d_x, d_w_q, d_w_k, d_w_v, d_out_q, d_out_k, d_out_v, batch, in_groups, out_groups);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

}  // namespace rtx3080
