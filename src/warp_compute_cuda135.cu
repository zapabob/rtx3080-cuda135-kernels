#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

constexpr int kThreadsPerBlock = 256;

__device__ __forceinline__ void fast_sincos_2pi(float cycles, float* s, float* c) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13050)
    // CUDA 13.5 fast approximate trigonometric intrinsic for cycle-expressed inputs (2*pi*x)
    __sincos2pif(cycles, s, c);
#else
    sincospif(2.0f * cycles, s, c);
#endif
}

/// General-purpose compute / wave simulation kernel:
/// - CUDA 13.5 __sincos2pif intrinsic
/// - Native warp-shuffle warp-aggregated atomics (cuts global atomic contention up to 32x,
///   zero external CCCL header dependency)
/// - Tuned __launch_bounds__ for high occupancy on Ampere sm_86 (max 1536 threads/SM)
__global__ void __launch_bounds__(kThreadsPerBlock, 4)
warp_wave_sim_cuda135_kernel(
    const float* __restrict__ phase_cycles,
    const float* __restrict__ amplitude,
    float* __restrict__ out_signal,
    float* __restrict__ out_total_energy,
    std::uint32_t* __restrict__ out_active_count,
    std::size_t n,
    float threshold) {
    const std::size_t grid_stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    const std::size_t start_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    float thread_energy = 0.0f;
    std::uint32_t thread_hits = 0U;

    for (std::size_t idx = start_idx; idx < n; idx += grid_stride) {
        float s = 0.0f;
        float c = 0.0f;
        fast_sincos_2pi(phase_cycles[idx], &s, &c);

        const float amp = amplitude[idx];
        const float sig = amp * (s + 0.5f * c);
        out_signal[idx] = sig;

        if (fabsf(sig) >= threshold) {
            thread_energy += sig * sig;
            thread_hits += 1U;
        }
    }

    // Warp-level aggregation before touching global memory atomics
    constexpr unsigned int kFullMask = 0xffffffffU;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        thread_energy += __shfl_down_sync(kFullMask, thread_energy, offset);
        thread_hits += __shfl_down_sync(kFullMask, thread_hits, offset);
    }

    const int lane_id = static_cast<int>(threadIdx.x) & 31;
    if (lane_id == 0) {
        if (thread_hits > 0U) {
            atomicAdd(out_active_count, thread_hits);
        }
        if (thread_energy > 0.0f) {
            atomicAdd(out_total_energy, thread_energy);
        }
    }
}

}  // namespace detail

void launch_warp_wave_sim_cuda135(
    const float* d_phase_cycles,
    const float* d_amplitude,
    float* d_out_signal,
    float* d_out_total_energy,
    std::uint32_t* d_out_active_count,
    std::size_t n,
    float threshold,
    cudaStream_t stream) {
    if (d_phase_cycles == nullptr || d_amplitude == nullptr || d_out_signal == nullptr ||
        d_out_total_energy == nullptr || d_out_active_count == nullptr) {
        throw std::invalid_argument("launch_warp_wave_sim_cuda135 received null device pointer");
    }
    if (n == 0) {
        return;
    }

    int device_id = 0;
    RTX3080_CUDA_CHECK(cudaGetDevice(&device_id));
    int sm_count = 0;
    RTX3080_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));

    // Grid-stride loop sized to saturate all SMs with multiple resident blocks per SM
    const std::size_t max_blocks = static_cast<std::size_t>(sm_count) * 16U;
    const std::size_t needed_blocks = (n + detail::kThreadsPerBlock - 1U) / detail::kThreadsPerBlock;
    const unsigned int grid_dim = static_cast<unsigned int>(
        (needed_blocks < max_blocks) ? needed_blocks : max_blocks);

    detail::warp_wave_sim_cuda135_kernel<<<grid_dim, detail::kThreadsPerBlock, 0, stream>>>(
        d_phase_cycles,
        d_amplitude,
        d_out_signal,
        d_out_total_energy,
        d_out_active_count,
        n,
        threshold);
    RTX3080_CUDA_CHECK(cudaGetLastError());
}

int query_warp_wave_sim_max_active_blocks_per_sm(int block_size) {
    int max_blocks = 0;
    RTX3080_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks,
        detail::warp_wave_sim_cuda135_kernel,
        block_size,
        0));
    return max_blocks;
}

}  // namespace rtx3080
