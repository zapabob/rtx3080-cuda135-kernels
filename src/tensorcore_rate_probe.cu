#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>

namespace rtx3080 {
namespace detail {

using namespace nvcuda;

constexpr int kProbeThreads = 256;
constexpr int kProbeWarps = kProbeThreads / 32;
constexpr int kProbeInnerIters = 256;

// High-arithmetic-intensity Tensor Core saturation microbenchmark kernels
// designed to distinguish GeForce stock half-rate FP32-accumulate Tensor Core cap
// from full-rate unlocked (gpu-unlock) / workstation / Blackwell full-rate execution.

__global__ void __launch_bounds__(kProbeThreads, 2)
tc_probe_fp16_acc_fp16_kernel(float* __restrict__ sink, int outer_iters) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc1;

    wmma::fill_fragment(frag_a, __float2half(0.01f));
    wmma::fill_fragment(frag_b, __float2half(0.01f));
    wmma::fill_fragment(acc0, __float2half(0.0f));
    wmma::fill_fragment(acc1, __float2half(0.0f));

    for (int o = 0; o < outer_iters; ++o) {
        #pragma unroll 8
        for (int i = 0; i < kProbeInnerIters; ++i) {
            wmma::mma_sync(acc0, frag_a, frag_b, acc0);
            wmma::mma_sync(acc1, frag_a, frag_b, acc1);
        }
    }

    const int gid = static_cast<int>(blockIdx.x) * kProbeWarps + (static_cast<int>(threadIdx.x) >> 5);
    if ((threadIdx.x & 31) == 0) {
        sink[gid] = __half2float(acc0.x[0]) + __half2float(acc1.x[0]);
    }
}

__global__ void __launch_bounds__(kProbeThreads, 2)
tc_probe_fp16_acc_fp32_kernel(float* __restrict__ sink, int outer_iters) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc1;

    wmma::fill_fragment(frag_a, __float2half(0.01f));
    wmma::fill_fragment(frag_b, __float2half(0.01f));
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int o = 0; o < outer_iters; ++o) {
        #pragma unroll 8
        for (int i = 0; i < kProbeInnerIters; ++i) {
            wmma::mma_sync(acc0, frag_a, frag_b, acc0);
            wmma::mma_sync(acc1, frag_a, frag_b, acc1);
        }
    }

    const int gid = static_cast<int>(blockIdx.x) * kProbeWarps + (static_cast<int>(threadIdx.x) >> 5);
    if ((threadIdx.x & 31) == 0) {
        sink[gid] = acc0.x[0] + acc1.x[0];
    }
}

__global__ void __launch_bounds__(kProbeThreads, 2)
tc_probe_bf16_acc_fp32_kernel(float* __restrict__ sink, int outer_iters) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc1;

    wmma::fill_fragment(frag_a, __float2bfloat16(0.01f));
    wmma::fill_fragment(frag_b, __float2bfloat16(0.01f));
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int o = 0; o < outer_iters; ++o) {
        #pragma unroll 8
        for (int i = 0; i < kProbeInnerIters; ++i) {
            wmma::mma_sync(acc0, frag_a, frag_b, acc0);
            wmma::mma_sync(acc1, frag_a, frag_b, acc1);
        }
    }

    const int gid = static_cast<int>(blockIdx.x) * kProbeWarps + (static_cast<int>(threadIdx.x) >> 5);
    if ((threadIdx.x & 31) == 0) {
        sink[gid] = acc0.x[0] + acc1.x[0];
    }
#else
    (void)sink;
    (void)outer_iters;
#endif
}

__global__ void __launch_bounds__(kProbeThreads, 2)
tc_probe_tf32_acc_fp32_kernel(float* __restrict__ sink, int outer_iters) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc0;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc1;

    wmma::fill_fragment(frag_a, 0.01f);
    wmma::fill_fragment(frag_b, 0.01f);
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int o = 0; o < outer_iters; ++o) {
        #pragma unroll 8
        for (int i = 0; i < kProbeInnerIters; ++i) {
            wmma::mma_sync(acc0, frag_a, frag_b, acc0);
            wmma::mma_sync(acc1, frag_a, frag_b, acc1);
        }
    }

    const int gid = static_cast<int>(blockIdx.x) * kProbeWarps + (static_cast<int>(threadIdx.x) >> 5);
    if ((threadIdx.x & 31) == 0) {
        sink[gid] = acc0.x[0] + acc1.x[0];
    }
#else
    (void)sink;
    (void)outer_iters;
#endif
}

template <typename KernelFn>
double measure_tc_probe_tflops(
    KernelFn kernel,
    float* d_sink,
    int blocks,
    int outer_iters,
    double flops_per_mma,
    cudaStream_t stream) {
    // Warmup
    kernel<<<static_cast<unsigned int>(blocks), kProbeThreads, 0, stream>>>(d_sink, 1);
    RTX3080_CUDA_CHECK(cudaGetLastError());
    RTX3080_CUDA_CHECK(cudaStreamSynchronize(stream));

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream);
    kernel<<<static_cast<unsigned int>(blocks), kProbeThreads, 0, stream>>>(d_sink, outer_iters);
    RTX3080_CUDA_CHECK(cudaGetLastError());
    stop_ev.record(stream);
    stop_ev.synchronize();

    const double elapsed_s = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) * 1e-3;
    const double total_warps = static_cast<double>(blocks) * kProbeWarps;
    // 2 mma_sync instructions per inner iteration
    const double total_flops =
        total_warps * static_cast<double>(outer_iters) * kProbeInnerIters * 2.0 * flops_per_mma;
    return (total_flops / elapsed_s) / 1e12;
}

}  // namespace detail

TensorCoreRateProbeResult run_tensorcore_rate_probe(bool verify_only, cudaStream_t stream) {
    int device_id = 0;
    RTX3080_CUDA_CHECK(cudaGetDevice(&device_id));
    cudaDeviceProp prop{};
    RTX3080_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    const int blocks = prop.multiProcessorCount * 4;
    const int outer_iters = verify_only ? 8 : 64;
    const std::size_t sink_elems = static_cast<std::size_t>(blocks) * detail::kProbeWarps;
    DeviceBuffer<float> d_sink(sink_elems);

    // 16x16x16 MMA = 2 * 16 * 16 * 16 = 8192 FLOPs; 16x16x8 TF32 MMA = 4096 FLOPs
    constexpr double kFlops16x16x16 = 8192.0;
    constexpr double kFlops16x16x8 = 4096.0;

    TensorCoreRateProbeResult res{};
    res.fp16_acc_fp16_tflops = detail::measure_tc_probe_tflops(
        detail::tc_probe_fp16_acc_fp16_kernel, d_sink.data(), blocks, outer_iters, kFlops16x16x16, stream);
    res.fp16_acc_fp32_tflops = detail::measure_tc_probe_tflops(
        detail::tc_probe_fp16_acc_fp32_kernel, d_sink.data(), blocks, outer_iters, kFlops16x16x16, stream);

    if (prop.major >= 8) {
        res.bf16_acc_fp32_tflops = detail::measure_tc_probe_tflops(
            detail::tc_probe_bf16_acc_fp32_kernel, d_sink.data(), blocks, outer_iters, kFlops16x16x16, stream);
        res.tf32_acc_fp32_tflops = detail::measure_tc_probe_tflops(
            detail::tc_probe_tf32_acc_fp32_kernel, d_sink.data(), blocks, outer_iters, kFlops16x16x8, stream);
    }

    res.fp32_to_fp16_ratio =
        (res.fp16_acc_fp16_tflops > 1e-6) ? (res.fp16_acc_fp32_tflops / res.fp16_acc_fp16_tflops) : 0.0;
    // Stock GeForce RTX 20/30/40 caps FP32-accumulate Tensor Core to ~0.50x of FP16-accumulate.
    // With gpu-unlock (Linux) or workstation/datacenter GPUs, ratio approaches ~0.85-1.00x.
    res.full_rate_fp32_acc_detected = (res.fp32_to_fp16_ratio >= 0.78);
    res.status_label = res.full_rate_fp32_acc_detected
        ? "FULL-RATE FP32-ACC (Unlocked / Workstation Class)"
        : "HALF-RATE FP32-ACC (Stock GeForce Cap - eligible for Linux gpu-unlock)";
    return res;
}

}  // namespace rtx3080
