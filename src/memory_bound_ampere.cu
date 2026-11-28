#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;

struct OnlineSoftmaxState {
    float max_val;
    float sum_exp;
};

__device__ __forceinline__ OnlineSoftmaxState combine_online_softmax(
    OnlineSoftmaxState a,
    OnlineSoftmaxState b) {
    if (a.sum_exp == 0.0f) return b;
    if (b.sum_exp == 0.0f) return a;
    const float new_max = fmaxf(a.max_val, b.max_val);
    const float new_sum = a.sum_exp * __expf(a.max_val - new_max) +
                          b.sum_exp * __expf(b.max_val - new_max);
    return {new_max, new_sum};
}

__device__ __forceinline__ OnlineSoftmaxState warp_reduce_online_softmax(OnlineSoftmaxState state) {
    constexpr unsigned int kFullMask = 0xffffffffU;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        OnlineSoftmaxState other{};
        other.max_val = __shfl_down_sync(kFullMask, state.max_val, offset);
        other.sum_exp = __shfl_down_sync(kFullMask, state.sum_exp, offset);
        state = combine_online_softmax(state, other);
    }
    return state;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffU;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

/// Fused Row-wise Online Softmax + Weighted RMSNorm kernel tuned for Ampere sm_86.
/// Exploits 128-bit float4 vectorized loads/stores and dynamic shared memory opt-in (>48 KB).
__global__ void __launch_bounds__(kThreadsPerBlock, 1)
fused_softmax_rmsnorm_ampere_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int cols,
    float eps) {
    extern __shared__ float smem[];
    // Layout: [0 .. cols-1] cached row values, followed by warp reduction scratch
    float* row_cache = smem;
    float* red_max = smem + cols;
    float* red_sum = red_max + kWarpsPerBlock;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    const int vec_cols = cols / 4;
    const float4* row_in_vec = reinterpret_cast<const float4*>(input + static_cast<std::size_t>(row) * cols);
    const float4* weight_vec = reinterpret_cast<const float4*>(weight);
    float4* row_out_vec = reinterpret_cast<float4*>(output + static_cast<std::size_t>(row) * cols);
    float4* cache_vec = reinterpret_cast<float4*>(row_cache);

    // Pass 1: single coalesced 128-bit load from global memory into shared memory + online max/sum
    OnlineSoftmaxState local_state{-1e30f, 0.0f};
    for (int v = tid; v < vec_cols; v += kThreadsPerBlock) {
        const float4 x = row_in_vec[v];
        cache_vec[v] = x;

        const float vals[4] = {x.x, x.y, x.z, x.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float new_max = fmaxf(local_state.max_val, vals[i]);
            local_state.sum_exp = local_state.sum_exp * __expf(local_state.max_val - new_max) +
                                  __expf(vals[i] - new_max);
            local_state.max_val = new_max;
        }
    }

    local_state = warp_reduce_online_softmax(local_state);
    if (lane == 0) {
        red_max[warp_id] = local_state.max_val;
        red_sum[warp_id] = local_state.sum_exp;
    }
    __syncthreads();

    if (warp_id == 0) {
        OnlineSoftmaxState warp_state{-1e30f, 0.0f};
        if (lane < kWarpsPerBlock) {
            warp_state.max_val = red_max[lane];
            warp_state.sum_exp = red_sum[lane];
        }
        warp_state = warp_reduce_online_softmax(warp_state);
        if (lane == 0) {
            red_max[0] = warp_state.max_val;
            red_sum[0] = 1.0f / fmaxf(warp_state.sum_exp, 1e-20f);
        }
    }
    __syncthreads();

    const float row_max = red_max[0];
    const float inv_sum = red_sum[0];

    // Pass 2: normalize in shared memory and accumulate sum of squares for RMSNorm
    float local_sq_sum = 0.0f;
    for (int v = tid; v < vec_cols; v += kThreadsPerBlock) {
        float4 x = cache_vec[v];
        x.x = __expf(x.x - row_max) * inv_sum;
        x.y = __expf(x.y - row_max) * inv_sum;
        x.z = __expf(x.z - row_max) * inv_sum;
        x.w = __expf(x.w - row_max) * inv_sum;
        cache_vec[v] = x;

        local_sq_sum += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }

    local_sq_sum = warp_reduce_sum(local_sq_sum);
    if (lane == 0) {
        red_sum[warp_id] = local_sq_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sq = (lane < kWarpsPerBlock) ? red_sum[lane] : 0.0f;
        block_sq = warp_reduce_sum(block_sq);
        if (lane == 0) {
            red_sum[0] = rsqrtf(block_sq / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = red_sum[0];

    // Pass 3: apply shared weight vector (L2-persisting candidate) and 128-bit store
    for (int v = tid; v < vec_cols; v += kThreadsPerBlock) {
        const float4 p = cache_vec[v];
        const float4 w = weight_vec[v];
        float4 out{};
        out.x = p.x * inv_rms * w.x;
        out.y = p.y * inv_rms * w.y;
        out.z = p.z * inv_rms * w.z;
        out.w = p.w * inv_rms * w.w;
        row_out_vec[v] = out;
    }
}

}  // namespace detail

void launch_fused_softmax_rmsnorm_ampere(
    const float* d_input,
    const float* d_weight,
    float* d_output,
    int rows,
    int cols,
    float eps,
    bool enable_l2_persisting,
    cudaStream_t stream) {
    if (d_input == nullptr || d_weight == nullptr || d_output == nullptr) {
        throw std::invalid_argument("launch_fused_softmax_rmsnorm_ampere received null device pointer");
    }
    if (rows <= 0 || cols <= 0 || (cols % 4) != 0) {
        throw std::invalid_argument("rows must be > 0 and cols must be a positive multiple of 4");
    }

    const std::size_t smem_bytes =
        (static_cast<std::size_t>(cols) + static_cast<std::size_t>(2 * detail::kWarpsPerBlock)) * sizeof(float);

    int device_id = 0;
    RTX3080_CUDA_CHECK(cudaGetDevice(&device_id));
    cudaDeviceProp prop{};
    RTX3080_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    if (smem_bytes > static_cast<std::size_t>(prop.sharedMemPerBlockOptin)) {
        throw std::invalid_argument("Requested dynamic shared memory exceeds device opt-in limit");
    }

    // Opt-in to Ampere sm_86 extended shared memory (up to 99 KB/block on RTX 3080)
    if (smem_bytes > 48U * 1024U) {
        RTX3080_CUDA_CHECK(cudaFuncSetAttribute(
            detail::fused_softmax_rmsnorm_ampere_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
    }

    bool l2_window_active = false;
    const std::size_t weight_bytes = static_cast<std::size_t>(cols) * sizeof(float);
    if (enable_l2_persisting && prop.persistingL2CacheMaxSize > 0 && stream != nullptr) {
        const std::size_t max_persist = static_cast<std::size_t>(prop.persistingL2CacheMaxSize);
        const std::size_t persist_bytes = (weight_bytes < max_persist) ? weight_bytes : max_persist;
        RTX3080_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes));

        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = const_cast<float*>(d_weight);
        attr.accessPolicyWindow.num_bytes = persist_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        RTX3080_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        l2_window_active = true;
    }

    detail::fused_softmax_rmsnorm_ampere_kernel<<<static_cast<unsigned int>(rows), detail::kThreadsPerBlock, smem_bytes, stream>>>(
        d_input, d_weight, d_output, cols, eps);
    RTX3080_CUDA_CHECK(cudaGetLastError());

    if (l2_window_active) {
        cudaStreamAttrValue reset_attr{};
        reset_attr.accessPolicyWindow.num_bytes = 0;
        RTX3080_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &reset_attr));
    }
}

}  // namespace rtx3080
