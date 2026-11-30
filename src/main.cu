#include "rtx3080/cli_options.hpp"
#include "rtx3080/cuda_runtime_utils.hpp"
#include "rtx3080/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace rtx3080 {
namespace {

constexpr double kTwoPi = 6.28318530717958647692;

KernelBenchmarkMetrics run_gemm_benchmark(bool verify_only, const CudaStream& stream) {
    const int m = verify_only ? 512 : 2048;
    const int n = verify_only ? 512 : 2048;
    const int k = verify_only ? 512 : 2048;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 20;

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__half> h_a(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_b(static_cast<std::size_t>(k) * n);
    for (auto& v : h_a) v = __float2half(dist(rng));
    for (auto& v : h_b) v = __float2half(dist(rng));

    DeviceBuffer<__half> d_a(h_a.size());
    DeviceBuffer<__half> d_b(h_b.size());
    DeviceBuffer<float> d_c(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_c_ref(static_cast<std::size_t>(m) * n);

    d_a.copy_from_host(h_a.data(), h_a.size(), stream.get());
    d_b.copy_from_host(h_b.data(), h_b.size(), stream.get());
    d_c.zero_async(stream.get());
    d_c_ref.zero_async(stream.get());

    // Reference: cuBLAS FP16->FP32 Tensor Core GEMM
    // Row-major C = A * B is equivalent to column-major C^T = B^T * A^T
    CublasHandle cublas;
    cublas.set_stream(stream.get());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    RTX3080_CUBLAS_CHECK(cublasGemmEx(
        cublas.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_b.data(),
        CUDA_R_16F,
        n,
        d_a.data(),
        CUDA_R_16F,
        k,
        &beta,
        d_c_ref.data(),
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    for (int i = 0; i < warmup_iters; ++i) {
        launch_gemm_ampere_wmma_async(d_a.data(), d_b.data(), d_c.data(), m, n, k, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_gemm_ampere_wmma_async(d_a.data(), d_b.data(), d_c.data(), m, n, k, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_c(d_c.size());
    std::vector<float> h_ref(d_c_ref.size());
    d_c.copy_to_host(h_c.data(), h_c.size(), stream.get());
    d_c_ref.copy_to_host(h_ref.data(), h_ref.size(), stream.get());
    stream.synchronize();

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_c.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(h_c[i]) - static_cast<double>(h_ref[i]));
        const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "gemm_ampere_wmma_async (FP16->FP32 cp.async 3-stage)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 1e-2) && (max_rel < 5e-3);
    return metrics;
}

KernelBenchmarkMetrics run_memory_bound_benchmark(
    bool verify_only,
    bool enable_l2_persisting,
    const CudaStream& stream) {
    // cols = 16384 -> 64 KB dynamic shared memory per block (>48 KB opt-in for Ampere 100KB/SM!)
    const int rows = verify_only ? 32 : 1024;
    const int cols = 16384;
    const float eps = 1e-5f;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 25;

    std::mt19937 rng(1337U);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> h_in(static_cast<std::size_t>(rows) * cols);
    std::vector<float> h_w(static_cast<std::size_t>(cols));
    for (auto& v : h_in) v = dist(rng);
    for (auto& v : h_w) v = 0.5f + 0.25f * dist(rng);

    DeviceBuffer<float> d_in(h_in.size());
    DeviceBuffer<float> d_w(h_w.size());
    DeviceBuffer<float> d_out(h_in.size());

    d_in.copy_from_host(h_in.data(), h_in.size(), stream.get());
    d_w.copy_from_host(h_w.data(), h_w.size(), stream.get());

    for (int i = 0; i < warmup_iters; ++i) {
        launch_fused_softmax_rmsnorm_ampere(
            d_in.data(), d_w.data(), d_out.data(), rows, cols, eps, enable_l2_persisting, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_fused_softmax_rmsnorm_ampere(
            d_in.data(), d_w.data(), d_out.data(), rows, cols, eps, enable_l2_persisting, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    if (enable_l2_persisting) {
        RTX3080_CUDA_CHECK(cudaCtxResetPersistingL2Cache());
    }

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    // Traffic: read input (rows*cols) + read weight (cols, cached) + write output (rows*cols)
    const double bytes = (2.0 * static_cast<double>(rows) * cols + static_cast<double>(cols)) * sizeof(float);
    const double gbps = (bytes / (avg_ms * 1e-3)) / 1e9;

    std::vector<float> h_out(h_in.size());
    d_out.copy_to_host(h_out.data(), h_out.size(), stream.get());
    stream.synchronize();

    // Verify first 4 rows against FP64 CPU reference
    const int check_rows = std::min(rows, 4);
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::vector<double> probs(static_cast<std::size_t>(cols));
    for (int r = 0; r < check_rows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * cols;
        double max_v = -1e30;
        for (int c = 0; c < cols; ++c) {
            max_v = std::max(max_v, static_cast<double>(h_in[base + c]));
        }
        double sum_exp = 0.0;
        for (int c = 0; c < cols; ++c) {
            probs[c] = std::exp(static_cast<double>(h_in[base + c]) - max_v);
            sum_exp += probs[c];
        }
        double sq_sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            probs[c] /= sum_exp;
            sq_sum += probs[c] * probs[c];
        }
        const double inv_rms = 1.0 / std::sqrt(sq_sum / static_cast<double>(cols) + static_cast<double>(eps));
        for (int c = 0; c < cols; ++c) {
            const double ref = probs[c] * inv_rms * static_cast<double>(h_w[c]);
            const double got = static_cast<double>(h_out[base + c]);
            const double diff = std::fabs(got - ref);
            const double denom = std::max(1.0, std::fabs(ref));
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / denom);
        }
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = enable_l2_persisting
        ? "fused_softmax_rmsnorm_ampere (64KB SMEM + L2 Persisting ON)"
        : "fused_softmax_rmsnorm_ampere (64KB SMEM + L2 Persisting OFF)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = gbps;
    metrics.primary_unit = "GB/s";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 1e-4) && (max_rel < 1e-4);
    return metrics;
}

KernelBenchmarkMetrics run_warp_compute_benchmark(bool verify_only, const CudaStream& stream) {
    const std::size_t n = verify_only ? 262144U : (16U * 1024U * 1024U);
    const float threshold = 0.35f;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    std::mt19937 rng(2026U);
    std::uniform_real_distribution<float> phase_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> amp_dist(0.1f, 1.5f);

    std::vector<float> h_phase(n);
    std::vector<float> h_amp(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_phase[i] = phase_dist(rng);
        h_amp[i] = amp_dist(rng);
    }

    DeviceBuffer<float> d_phase(n);
    DeviceBuffer<float> d_amp(n);
    DeviceBuffer<float> d_out(n);
    DeviceBuffer<float> d_energy(1);
    DeviceBuffer<std::uint32_t> d_count(1);

    d_phase.copy_from_host(h_phase.data(), n, stream.get());
    d_amp.copy_from_host(h_amp.data(), n, stream.get());

    for (int i = 0; i < warmup_iters; ++i) {
        d_energy.zero_async(stream.get());
        d_count.zero_async(stream.get());
        launch_warp_wave_sim_cuda135(
            d_phase.data(), d_amp.data(), d_out.data(), d_energy.data(), d_count.data(), n, threshold, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        d_energy.zero_async(stream.get());
        d_count.zero_async(stream.get());
        launch_warp_wave_sim_cuda135(
            d_phase.data(), d_amp.data(), d_out.data(), d_energy.data(), d_count.data(), n, threshold, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double bytes = 3.0 * static_cast<double>(n) * sizeof(float);
    const double gbps = (bytes / (avg_ms * 1e-3)) / 1e9;

    // Fresh single run for exact count/energy verification
    d_energy.zero_async(stream.get());
    d_count.zero_async(stream.get());
    launch_warp_wave_sim_cuda135(
        d_phase.data(), d_amp.data(), d_out.data(), d_energy.data(), d_count.data(), n, threshold, stream.get());

    std::vector<float> h_out(n);
    float gpu_energy = 0.0f;
    std::uint32_t gpu_count = 0U;
    d_out.copy_to_host(h_out.data(), n, stream.get());
    d_energy.copy_to_host(&gpu_energy, 1, stream.get());
    d_count.copy_to_host(&gpu_count, 1, stream.get());
    stream.synchronize();

    double max_abs = 0.0;
    double ref_energy = 0.0;
    std::uint32_t ref_count = 0U;
    for (std::size_t i = 0; i < n; ++i) {
        const double angle = kTwoPi * static_cast<double>(h_phase[i]);
        const double ref_sig = static_cast<double>(h_amp[i]) * (std::sin(angle) + 0.5 * std::cos(angle));
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_out[i]) - ref_sig));
        if (std::fabs(ref_sig) >= static_cast<double>(threshold)) {
            ref_energy += ref_sig * ref_sig;
            ref_count += 1U;
        }
    }

    const double energy_rel = std::fabs(static_cast<double>(gpu_energy) - ref_energy) / std::max(1.0, ref_energy);
    const double count_rel = std::fabs(static_cast<double>(gpu_count) - static_cast<double>(ref_count)) /
                             std::max(1.0, static_cast<double>(ref_count));

    KernelBenchmarkMetrics metrics{};
    metrics.name = "warp_wave_sim_cuda135 (__sincos2pif + warp-aggregated atomics)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = gbps;
    metrics.primary_unit = "GB/s";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = std::max(energy_rel, count_rel);
    // __sincos2pif is a fast approximate intrinsic (~1e-3..1e-5 ULP tolerance)
    metrics.passed = (max_abs < 2e-3) && (energy_rel < 2e-3) && (count_rel < 2e-3);
    return metrics;
}

KernelBenchmarkMetrics run_w4a16_gemm_benchmark(bool verify_only, const CudaStream& stream) {
    const int m = verify_only ? 512 : 2048;
    const int n = verify_only ? 512 : 2048;
    const int k = verify_only ? 512 : 2048;
    const int num_groups = k / kW4A16GroupSize;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 20;

    std::mt19937 rng(3080U);
    std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> q4_dist(-8, 7);
    std::uniform_real_distribution<float> scale_dist(0.02f, 0.08f);

    std::vector<__half> h_a(static_cast<std::size_t>(m) * k);
    for (auto& v : h_a) v = __float2half(act_dist(rng));

    std::vector<__half> h_scales(static_cast<std::size_t>(num_groups) * n);
    for (auto& s : h_scales) s = __float2half(scale_dist(rng));

    std::vector<std::uint8_t> h_b_q4(static_cast<std::size_t>(k) * (n / 2));
    std::vector<__half> h_b_fp16_ref(static_cast<std::size_t>(k) * n);
    for (int row = 0; row < k; ++row) {
        const int grp = row / kW4A16GroupSize;
        for (int col = 0; col < n; col += 2) {
            const int q0 = q4_dist(rng);
            const int q1 = q4_dist(rng);
            const std::uint8_t u0 = static_cast<std::uint8_t>(q0 + 8);
            const std::uint8_t u1 = static_cast<std::uint8_t>(q1 + 8);
            h_b_q4[static_cast<std::size_t>(row) * (n / 2) + (col / 2)] =
                static_cast<std::uint8_t>((u1 << 4) | (u0 & 0x0FU));

            const float s0 = __half2float(h_scales[static_cast<std::size_t>(grp) * n + col]);
            const float s1 = __half2float(h_scales[static_cast<std::size_t>(grp) * n + col + 1]);
            h_b_fp16_ref[static_cast<std::size_t>(row) * n + col] = __float2half(static_cast<float>(q0) * s0);
            h_b_fp16_ref[static_cast<std::size_t>(row) * n + col + 1] = __float2half(static_cast<float>(q1) * s1);
        }
    }

    DeviceBuffer<__half> d_a(h_a.size());
    DeviceBuffer<std::uint8_t> d_b_q4(h_b_q4.size());
    DeviceBuffer<__half> d_scales(h_scales.size());
    DeviceBuffer<__half> d_b_fp16_ref(h_b_fp16_ref.size());
    DeviceBuffer<float> d_c(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_c_ref(static_cast<std::size_t>(m) * n);

    d_a.copy_from_host(h_a.data(), h_a.size(), stream.get());
    d_b_q4.copy_from_host(h_b_q4.data(), h_b_q4.size(), stream.get());
    d_scales.copy_from_host(h_scales.data(), h_scales.size(), stream.get());
    d_b_fp16_ref.copy_from_host(h_b_fp16_ref.data(), h_b_fp16_ref.size(), stream.get());

    // Reference via cuBLAS on dequantized FP16 matrix
    CublasHandle cublas;
    cublas.set_stream(stream.get());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    RTX3080_CUBLAS_CHECK(cublasGemmEx(
        cublas.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_b_fp16_ref.data(),
        CUDA_R_16F,
        n,
        d_a.data(),
        CUDA_R_16F,
        k,
        &beta,
        d_c_ref.data(),
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    for (int i = 0; i < warmup_iters; ++i) {
        launch_w4a16_gemm_ampere(d_a.data(), d_b_q4.data(), d_scales.data(), d_c.data(), m, n, k, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_w4a16_gemm_ampere(d_a.data(), d_b_q4.data(), d_scales.data(), d_c.data(), m, n, k, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_c(d_c.size());
    std::vector<float> h_ref(d_c_ref.size());
    d_c.copy_to_host(h_c.data(), h_c.size(), stream.get());
    d_c_ref.copy_to_host(h_ref.data(), h_ref.size(), stream.get());
    stream.synchronize();

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_c.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(h_c[i]) - static_cast<double>(h_ref[i]));
        const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "w4a16_gemm_ampere (INT4 weights -> FP16 WMMA, 4x weight compression)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 1e-2) && (max_rel < 5e-3);
    return metrics;
}

KernelBenchmarkMetrics run_flash_attention2_benchmark(bool verify_only, const CudaStream& stream) {
    const int batch_heads = verify_only ? 4 : 32;
    const int seq_len = verify_only ? 128 : 512;
    const int head_dim = 64;
    const bool causal = true;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 20;

    const std::size_t elems = static_cast<std::size_t>(batch_heads) * seq_len * head_dim;
    std::mt19937 rng(202611U);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_q(elems);
    std::vector<float> h_k(elems);
    std::vector<float> h_v(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        h_q[i] = dist(rng);
        h_k[i] = dist(rng);
        h_v[i] = dist(rng);
    }

    DeviceBuffer<float> d_q(elems);
    DeviceBuffer<float> d_k(elems);
    DeviceBuffer<float> d_v(elems);
    DeviceBuffer<float> d_o(elems);

    d_q.copy_from_host(h_q.data(), elems, stream.get());
    d_k.copy_from_host(h_k.data(), elems, stream.get());
    d_v.copy_from_host(h_v.data(), elems, stream.get());

    for (int i = 0; i < warmup_iters; ++i) {
        launch_flash_attention2_ampere(
            d_q.data(), d_k.data(), d_v.data(), d_o.data(), batch_heads, seq_len, head_dim, causal, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_flash_attention2_ampere(
            d_q.data(), d_k.data(), d_v.data(), d_o.data(), batch_heads, seq_len, head_dim, causal, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    // Causal FlashAttention-2 FLOPs ~= 2 * B*H * N^2 * D (half of 4*B*H*N^2*D due to causal triangle)
    const double flops = 2.0 * static_cast<double>(batch_heads) * seq_len * seq_len * head_dim;
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_o(elems);
    d_o.copy_to_host(h_o.data(), elems, stream.get());
    stream.synchronize();

    // Verify first batch_head against FP64 CPU Causal Attention reference
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::vector<double> probs(static_cast<std::size_t>(seq_len));
    for (int r = 0; r < seq_len; ++r) {
        const int col_limit = causal ? (r + 1) : seq_len;
        double m_val = -1e30;
        for (int c = 0; c < col_limit; ++c) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(h_q[r * head_dim + d]) * static_cast<double>(h_k[c * head_dim + d]);
            }
            probs[c] = dot * scale;
            m_val = std::max(m_val, probs[c]);
        }
        double sum_exp = 0.0;
        for (int c = 0; c < col_limit; ++c) {
            probs[c] = std::exp(probs[c] - m_val);
            sum_exp += probs[c];
        }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int c = 0; c < col_limit; ++c) {
                acc += (probs[c] / sum_exp) * static_cast<double>(h_v[c * head_dim + d]);
            }
            const double got = static_cast<double>(h_o[r * head_dim + d]);
            const double diff = std::fabs(got - acc);
            const double denom = std::max(1.0, std::fabs(acc));
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / denom);
        }
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "flash_attention2_ampere (Causal O(N) tiled Online Softmax, D=64)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 1e-4) && (max_rel < 1e-4);
    return metrics;
}

KernelBenchmarkMetrics run_nvfp4_bridge_benchmark(bool verify_only, const CudaStream& stream) {
    const std::size_t n = verify_only ? (256U * 1024U) : (16U * 1024U * 1024U);
    const std::size_t num_blocks = n / kNvfp4BlockSize;
    const float global_scale = 1.0f;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    std::mt19937 rng(5060U);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<__half> h_src(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_src[i] = __float2half(std::clamp(dist(rng), -6.0f, 6.0f));
    }

    DeviceBuffer<__half> d_src(n);
    DeviceBuffer<__nv_fp4x2_storage_t> d_fp4(n / 2U);
    DeviceBuffer<__nv_fp8_e4m3> d_scales(num_blocks);
    DeviceBuffer<__half> d_dst(n);

    d_src.copy_from_host(h_src.data(), n, stream.get());

    for (int i = 0; i < warmup_iters; ++i) {
        launch_quantize_fp16_to_nvfp4(d_src.data(), d_fp4.data(), d_scales.data(), n, global_scale, stream.get());
        launch_dequantize_nvfp4_to_fp16(d_fp4.data(), d_scales.data(), d_dst.data(), n, global_scale, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_quantize_fp16_to_nvfp4(d_src.data(), d_fp4.data(), d_scales.data(), n, global_scale, stream.get());
        launch_dequantize_nvfp4_to_fp16(d_fp4.data(), d_scales.data(), d_dst.data(), n, global_scale, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    // Total traffic for roundtrip (FP16 read + FP4/FP8 write + FP4/FP8 read + FP16 write)
    const double bytes = static_cast<double>(n) * (2.0 + 0.5625 + 0.5625 + 2.0);
    const double gbps = (bytes / (avg_ms * 1e-3)) / 1e9;

    std::vector<__half> h_dst(n);
    d_dst.copy_to_host(h_dst.data(), n, stream.get());
    stream.synchronize();

    double signal_power = 0.0;
    double noise_power = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(__half2float(h_src[i]));
        const double y = static_cast<double>(__half2float(h_dst[i]));
        const double err = x - y;
        signal_power += x * x;
        noise_power += err * err;
        max_abs = std::max(max_abs, std::fabs(err));
    }
    const double rmse = std::sqrt(noise_power / static_cast<double>(n));
    const double sqnr_db = 10.0 * std::log10(signal_power / std::max(1e-12, noise_power));
    {
        std::ostringstream oss;
        oss << "NVFP4 roundtrip quality: SQNR=" << std::fixed << std::setprecision(2) << sqnr_db
            << " dB, RMSE=" << std::setprecision(4) << rmse;
        log_info("NVFP4", oss.str());
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "nvfp4_bridge_blackwell (FP16<->NVFP4 E2M1 + FP8 E4M3 16-elem block)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = gbps;
    metrics.primary_unit = "GB/s";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = rmse;  // Report RMSE in rel slot for quantization fidelity
    // Theoretical SQNR for NVFP4 (E2M1 + 16-elem FP8 block scale) on N(0,1) is ~16-18 dB
    metrics.passed = (sqnr_db >= 14.0) && (rmse < 0.25);
    return metrics;
}

KernelBenchmarkMetrics run_nvfp4_tensorcore_compat_benchmark(bool verify_only, const CudaStream& stream) {
    const int m = verify_only ? 512 : 2048;
    const int n = verify_only ? 512 : 2048;
    const int k = verify_only ? 512 : 2048;
    const float global_scale = 1.0f;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 20;

    std::mt19937 rng(12086U);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__half> h_a(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_b_fp16(static_cast<std::size_t>(k) * n);
    for (auto& v : h_a) v = __float2half(dist(rng));
    for (auto& v : h_b_fp16) v = __float2half(dist(rng));

    const std::size_t b_elems = h_b_fp16.size();
    DeviceBuffer<__half> d_a(h_a.size());
    DeviceBuffer<__half> d_b_fp16(b_elems);
    DeviceBuffer<__nv_fp4x2_storage_t> d_b_nvfp4(b_elems / 2U);
    DeviceBuffer<__nv_fp8_e4m3> d_b_scales(b_elems / kNvfp4BlockSize);
    DeviceBuffer<__half> d_b_dequant(b_elems);
    DeviceBuffer<float> d_c(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_c_ref(static_cast<std::size_t>(m) * n);

    d_a.copy_from_host(h_a.data(), h_a.size(), stream.get());
    d_b_fp16.copy_from_host(h_b_fp16.data(), b_elems, stream.get());

    // Quantize B into Blackwell NVFP4 format and dequantize a copy for cuBLAS exact reference
    launch_quantize_fp16_to_nvfp4(
        d_b_fp16.data(), d_b_nvfp4.data(), d_b_scales.data(), b_elems, global_scale, stream.get());
    launch_dequantize_nvfp4_to_fp16(
        d_b_nvfp4.data(), d_b_scales.data(), d_b_dequant.data(), b_elems, global_scale, stream.get());

    CublasHandle cublas;
    cublas.set_stream(stream.get());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    RTX3080_CUBLAS_CHECK(cublasGemmEx(
        cublas.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_b_dequant.data(),
        CUDA_R_16F,
        n,
        d_a.data(),
        CUDA_R_16F,
        k,
        &beta,
        d_c_ref.data(),
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    for (int i = 0; i < warmup_iters; ++i) {
        launch_nvfp4_tensorcore_gemm(
            d_a.data(), d_b_nvfp4.data(), d_b_scales.data(), global_scale, d_c.data(), m, n, k, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_nvfp4_tensorcore_gemm(
            d_a.data(), d_b_nvfp4.data(), d_b_scales.data(), global_scale, d_c.data(), m, n, k, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_c(d_c.size());
    std::vector<float> h_ref(d_c_ref.size());
    d_c.copy_to_host(h_c.data(), h_c.size(), stream.get());
    d_c_ref.copy_to_host(h_ref.data(), h_ref.size(), stream.get());
    stream.synchronize();

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_c.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(h_c[i]) - static_cast<double>(h_ref[i]));
        const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "nvfp4_tensorcore_compat_gemm (Ampere sm_86 <-> Blackwell sm_120a TC)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 1e-2) && (max_rel < 5e-3);
    return metrics;
}

KernelBenchmarkMetrics run_fp16acc_promoted_gemm_benchmark(bool verify_only, const CudaStream& stream) {
    const int m = verify_only ? 512 : 2048;
    const int n = verify_only ? 512 : 2048;
    const int k = verify_only ? 512 : 2048;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 20;

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__half> h_a(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_b(static_cast<std::size_t>(k) * n);
    for (auto& v : h_a) v = __float2half(dist(rng));
    for (auto& v : h_b) v = __float2half(dist(rng));

    DeviceBuffer<__half> d_a(h_a.size());
    DeviceBuffer<__half> d_b(h_b.size());
    DeviceBuffer<float> d_c(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_c_ref(static_cast<std::size_t>(m) * n);

    d_a.copy_from_host(h_a.data(), h_a.size(), stream.get());
    d_b.copy_from_host(h_b.data(), h_b.size(), stream.get());

    CublasHandle cublas;
    cublas.set_stream(stream.get());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    RTX3080_CUBLAS_CHECK(cublasGemmEx(
        cublas.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_b.data(),
        CUDA_R_16F,
        n,
        d_a.data(),
        CUDA_R_16F,
        k,
        &beta,
        d_c_ref.data(),
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    for (int i = 0; i < warmup_iters; ++i) {
        launch_gemm_ampere_fp16acc_promoted(d_a.data(), d_b.data(), d_c.data(), m, n, k, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_gemm_ampere_fp16acc_promoted(d_a.data(), d_b.data(), d_c.data(), m, n, k, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_c(d_c.size());
    std::vector<float> h_ref(d_c_ref.size());
    d_c.copy_to_host(h_c.data(), h_c.size(), stream.get());
    d_c_ref.copy_to_host(h_ref.data(), h_ref.size(), stream.get());
    stream.synchronize();

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_c.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(h_c[i]) - static_cast<double>(h_ref[i]));
        const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "gemm_ampere_fp16acc_promoted (Windows 2x Full-Rate FP16-acc + FP32 Promotion)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    // FP16 inner accumulation with 128-K FP32 promotion maintains < 5e-2 abs error vs pure FP32-acc
    metrics.passed = (max_abs < 5e-2) && (max_rel < 2e-2);
    return metrics;
}

// Repeated tuning samples differ only by genome; the inputs, cuBLAS reference
// and device buffers are identical. Setup was measured at ~144 ms per sample
// versus ~0.25 ms of kernel time, so sharing it removes the dominant cost while
// keeping an independent timing and numerical check for every sample.
std::vector<KernelBenchmarkMetrics> run_evo_swizzle_batch_benchmark(
    bool verify_only,
    const std::vector<std::pair<int, int>>& genomes,
    const CudaStream& stream) {
    if (genomes.empty()) {
        return {};
    }
    const int m = verify_only ? 512 : 2048;
    const int n = verify_only ? 512 : 2048;
    const int k = verify_only ? 512 : 2048;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 20;

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__half> h_a(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_b(static_cast<std::size_t>(k) * n);
    for (auto& v : h_a) v = __float2half(dist(rng));
    for (auto& v : h_b) v = __float2half(dist(rng));

    DeviceBuffer<__half> d_a(h_a.size());
    DeviceBuffer<__half> d_b(h_b.size());
    DeviceBuffer<float> d_c(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_c_ref(static_cast<std::size_t>(m) * n);
    d_a.copy_from_host(h_a.data(), h_a.size(), stream.get());
    d_b.copy_from_host(h_b.data(), h_b.size(), stream.get());

    CublasHandle cublas;
    cublas.set_stream(stream.get());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    RTX3080_CUBLAS_CHECK(cublasGemmEx(
        cublas.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_b.data(),
        CUDA_R_16F,
        n,
        d_a.data(),
        CUDA_R_16F,
        k,
        &beta,
        d_c_ref.data(),
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    std::vector<float> h_ref(d_c_ref.size());
    d_c_ref.copy_to_host(h_ref.data(), h_ref.size(), stream.get());
    stream.synchronize();

    std::vector<float> h_c(d_c.size());
    std::vector<KernelBenchmarkMetrics> results;
    results.reserve(genomes.size());
    for (const auto& genome : genomes) {
        const int swizzle_m = genome.first;
        const int promote_tiles = genome.second;
        for (int i = 0; i < warmup_iters; ++i) {
            launch_gemm_ampere_evo_swizzle(
                d_a.data(), d_b.data(), d_c.data(), m, n, k, swizzle_m, promote_tiles,
                stream.get());
        }
        stream.synchronize();

        CudaEvent start_ev;
        CudaEvent stop_ev;
        start_ev.record(stream.get());
        for (int i = 0; i < bench_iters; ++i) {
            launch_gemm_ampere_evo_swizzle(
                d_a.data(), d_b.data(), d_c.data(), m, n, k, swizzle_m, promote_tiles,
                stream.get());
        }
        stop_ev.record(stream.get());
        stop_ev.synchronize();

        const double avg_ms =
            static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
        const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) *
                             static_cast<double>(k);
        const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

        d_c.copy_to_host(h_c.data(), h_c.size(), stream.get());
        stream.synchronize();
        double max_abs = 0.0;
        double max_rel = 0.0;
        for (std::size_t i = 0; i < h_c.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(h_c[i]) - static_cast<double>(h_ref[i]));
            const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / denom);
        }

        KernelBenchmarkMetrics metrics{};
        metrics.name = "gemm_ampere_evo_swizzle (128x128x32 L2-Swizzle + 4x2 Outer-Product 2x TC)";
        metrics.elapsed_ms = avg_ms;
        metrics.throughput_primary = tflops;
        metrics.primary_unit = "TFLOPS";
        metrics.max_abs_error = max_abs;
        metrics.max_rel_error = max_rel;
        metrics.passed = (max_abs < 5e-2) && (max_rel < 2e-2);
        metrics.genome_swizzle = swizzle_m;
        metrics.genome_promote = promote_tiles;
        results.push_back(metrics);
    }
    return results;
}

KernelBenchmarkMetrics run_evo_v2_gemm_benchmark(
    bool verify_only,
    int variant_id,
    const CudaStream& stream) {
    const int m = verify_only ? 512 : 2048;
    const int n = verify_only ? 512 : 2048;
    const int k = verify_only ? 512 : 2048;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__half> h_a(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_b(static_cast<std::size_t>(k) * n);
    for (auto& v : h_a) v = __float2half(dist(rng));
    for (auto& v : h_b) v = __float2half(dist(rng));

    DeviceBuffer<__half> d_a(h_a.size());
    DeviceBuffer<__half> d_b(h_b.size());
    DeviceBuffer<float> d_c(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_c_ref(static_cast<std::size_t>(m) * n);

    d_a.copy_from_host(h_a.data(), h_a.size(), stream.get());
    d_b.copy_from_host(h_b.data(), h_b.size(), stream.get());

    CublasHandle cublas;
    cublas.set_stream(stream.get());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    RTX3080_CUBLAS_CHECK(cublasGemmEx(
        cublas.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_b.data(),
        CUDA_R_16F,
        n,
        d_a.data(),
        CUDA_R_16F,
        k,
        &beta,
        d_c_ref.data(),
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // Auto-select best variant when variant_id < 0, otherwise run specific evolutionary genome
    int best_var = (variant_id >= 0) ? variant_id : 0;
    double best_ms = 1e9;
    const int var_begin = (variant_id >= 0) ? variant_id : 0;
    const int var_end = (variant_id >= 0) ? (variant_id + 1) : 5;

    for (int v = var_begin; v < var_end; ++v) {
        for (int i = 0; i < warmup_iters; ++i) {
            launch_gemm_ampere_evo_v2(d_a.data(), d_b.data(), d_c.data(), m, n, k, v, stream.get());
        }
        stream.synchronize();

        CudaEvent s_ev;
        CudaEvent e_ev;
        s_ev.record(stream.get());
        for (int i = 0; i < bench_iters; ++i) {
            launch_gemm_ampere_evo_v2(d_a.data(), d_b.data(), d_c.data(), m, n, k, v, stream.get());
        }
        e_ev.record(stream.get());
        e_ev.synchronize();

        const double ms = static_cast<double>(CudaEvent::elapsed_ms(s_ev, e_ev)) / bench_iters;
        const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
        const double tf = (flops / (ms * 1e-3)) / 1e12;
        {
            std::ostringstream oss;
            oss << "EvoV2 variant=" << v << " | time=" << std::fixed << std::setprecision(4) << ms
                << " ms | perf=" << std::setprecision(2) << tf << " TFLOPS";
            log_info("EvoV2", oss.str());
        }
        if (ms < best_ms) {
            best_ms = ms;
            best_var = v;
        }
    }

    // Re-run best variant once for accuracy verification
    launch_gemm_ampere_evo_v2(d_a.data(), d_b.data(), d_c.data(), m, n, k, best_var, stream.get());
    std::vector<float> h_c(d_c.size());
    std::vector<float> h_ref(d_c_ref.size());
    d_c.copy_to_host(h_c.data(), h_c.size(), stream.get());
    d_c_ref.copy_to_host(h_ref.data(), h_ref.size(), stream.get());
    stream.synchronize();

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_c.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(h_c[i]) - static_cast<double>(h_ref[i]));
        const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
    }

    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double best_tflops = (flops / (best_ms * 1e-3)) / 1e12;

    KernelBenchmarkMetrics metrics{};
    metrics.name = "gemm_ampere_evo_v2 (Gen-2 Register-Lean + Reg-DoubleBuf + 3-Stage Auto-Best)";
    metrics.elapsed_ms = best_ms;
    metrics.throughput_primary = best_tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 0.15) && (max_rel < 5e-2);
    return metrics;
}

KernelBenchmarkMetrics run_ptx_ldmatrix_xor_gemm_benchmark(bool verify_only, const CudaStream& stream) {
    const int m = verify_only ? 512 : 2048;
    const int n = verify_only ? 512 : 2048;
    const int k = verify_only ? 512 : 2048;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__half> h_a(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_b(static_cast<std::size_t>(k) * n);
    for (auto& v : h_a) v = __float2half(dist(rng));
    for (auto& v : h_b) v = __float2half(dist(rng));

    DeviceBuffer<__half> d_a(h_a.size());
    DeviceBuffer<__half> d_b(h_b.size());
    DeviceBuffer<float> d_c(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_c_ref(static_cast<std::size_t>(m) * n);

    d_a.copy_from_host(h_a.data(), h_a.size(), stream.get());
    d_b.copy_from_host(h_b.data(), h_b.size(), stream.get());

    CublasHandle cublas;
    cublas.set_stream(stream.get());
    const float alpha = 1.0f;
    const float beta = 0.0f;
    RTX3080_CUBLAS_CHECK(cublasGemmEx(
        cublas.get(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_b.data(),
        CUDA_R_16F,
        n,
        d_a.data(),
        CUDA_R_16F,
        k,
        &beta,
        d_c_ref.data(),
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    for (int i = 0; i < warmup_iters; ++i) {
        launch_gemm_ampere_ptx_ldmatrix_xor(d_a.data(), d_b.data(), d_c.data(), m, n, k, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_gemm_ampere_ptx_ldmatrix_xor(d_a.data(), d_b.data(), d_c.data(), m, n, k, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_c(d_c.size());
    std::vector<float> h_ref(d_c_ref.size());
    d_c.copy_to_host(h_c.data(), h_c.size(), stream.get());
    d_c_ref.copy_to_host(h_ref.data(), h_ref.size(), stream.get());
    stream.synchronize();

    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_c.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(h_c[i]) - static_cast<double>(h_ref[i]));
        const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "gemm_ampere_ptx_ldmatrix_xor (Gen-3 PTX ldmatrix.x4 + mma.m16n8k16 + XOR 48KB 3-Stage)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 5e-2) && (max_rel < 2e-2);
    return metrics;
}

KernelBenchmarkMetrics run_so8_nvfp4_outlier_benchmark(bool verify_only, const CudaStream& stream) {
    const std::size_t n = verify_only ? (256U * 1024U) : (16U * 1024U * 1024U);
    const std::size_t num_blocks = n / kNvfp4BlockSize;
    const float global_scale = 1.0f;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    // Realistic heavy-tailed LLM activation/weight distribution with channel/element outliers:
    // Base N(0, 0.5) + sparse 3% extreme outlier spikes (~12x magnitude)
    std::mt19937 rng(8080U);
    std::normal_distribution<float> base_dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> prob_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> spike_dist(8.0f, 14.0f);

    std::vector<__half> h_src(n);
    for (std::size_t i = 0; i < n; ++i) {
        float v = base_dist(rng);
        if (prob_dist(rng) < 0.03f) {
            v = (v >= 0.0f ? 1.0f : -1.0f) * spike_dist(rng);
        }
        h_src[i] = __float2half(v);
    }

    DeviceBuffer<__half> d_src(n);
    DeviceBuffer<__nv_fp4x2_storage_t> d_fp4(n / 2U);
    DeviceBuffer<__nv_fp8_e4m3> d_scales(num_blocks);
    DeviceBuffer<__half> d_dst_plain(n);
    DeviceBuffer<__half> d_dst_so8(n);

    d_src.copy_from_host(h_src.data(), n, stream.get());

    // 1. Plain NVFP4 roundtrip on outlier tensor
    launch_quantize_fp16_to_nvfp4(d_src.data(), d_fp4.data(), d_scales.data(), n, global_scale, stream.get());
    launch_dequantize_nvfp4_to_fp16(d_fp4.data(), d_scales.data(), d_dst_plain.data(), n, global_scale, stream.get());

    // 2. Fused 8D SO(8)/Hadamard + NVFP4 roundtrip benchmark
    for (int i = 0; i < warmup_iters; ++i) {
        launch_quantize_fp16_so8_nvfp4(d_src.data(), d_fp4.data(), d_scales.data(), n, global_scale, stream.get());
        launch_dequantize_nvfp4_so8_fp16(d_fp4.data(), d_scales.data(), d_dst_so8.data(), n, global_scale, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_quantize_fp16_so8_nvfp4(d_src.data(), d_fp4.data(), d_scales.data(), n, global_scale, stream.get());
        launch_dequantize_nvfp4_so8_fp16(d_fp4.data(), d_scales.data(), d_dst_so8.data(), n, global_scale, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double bytes = static_cast<double>(n) * (2.0 + 0.5625 + 0.5625 + 2.0);
    const double gbps = (bytes / (avg_ms * 1e-3)) / 1e9;

    std::vector<__half> h_plain(n);
    std::vector<__half> h_so8(n);
    d_dst_plain.copy_to_host(h_plain.data(), n, stream.get());
    d_dst_so8.copy_to_host(h_so8.data(), n, stream.get());
    stream.synchronize();

    double sig_pow = 0.0;
    double noise_plain = 0.0;
    double noise_so8 = 0.0;
    double norm_sig_pow = 0.0;
    double norm_noise_plain = 0.0;
    double norm_noise_so8 = 0.0;
    double max_abs_so8 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(__half2float(h_src[i]));
        const double ep = x - static_cast<double>(__half2float(h_plain[i]));
        const double es = x - static_cast<double>(__half2float(h_so8[i]));
        sig_pow += x * x;
        noise_plain += ep * ep;
        noise_so8 += es * es;
        max_abs_so8 = std::max(max_abs_so8, std::fabs(es));
        if (std::fabs(x) < 4.0) {  // Non-outlier normal channels (97% of tensor)
            norm_sig_pow += x * x;
            norm_noise_plain += ep * ep;
            norm_noise_so8 += es * es;
        }
    }

    const double sqnr_plain = 10.0 * std::log10(sig_pow / std::max(1e-12, noise_plain));
    const double sqnr_so8 = 10.0 * std::log10(sig_pow / std::max(1e-12, noise_so8));
    const double norm_sqnr_plain = 10.0 * std::log10(norm_sig_pow / std::max(1e-12, norm_noise_plain));
    const double norm_sqnr_so8 = 10.0 * std::log10(norm_sig_pow / std::max(1e-12, norm_noise_so8));
    const double norm_gain = norm_sqnr_so8 - norm_sqnr_plain;
    const double rmse_so8 = std::sqrt(noise_so8 / static_cast<double>(n));

    {
        std::ostringstream oss;
        oss << "Outlier NVFP4 | Total SQNR: Plain=" << std::fixed << std::setprecision(2) << sqnr_plain
            << " dB -> SO(8)xH2=" << sqnr_so8 << " dB"
            << " | Non-Outlier (97%) SQNR: Plain=" << norm_sqnr_plain
            << " dB -> SO(8)xH2=" << norm_sqnr_so8 << " dB (Gain=" << std::showpos << norm_gain << " dB)";
        log_info("SO8-NVFP4", oss.str());
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "nvfp4_so8_rotation (Fused SO(8)xH2 16D Orthogonal + NVFP4, zero-overhead)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = gbps;
    metrics.primary_unit = "GB/s";
    metrics.max_abs_error = max_abs_so8;
    metrics.max_rel_error = rmse_so8;
    // Verify fidelity on the reduced smoke-test input. Enforce the bandwidth
    // floor only in full benchmarks, where the tensor is large enough to
    // measure kernel throughput without launch overhead dominating the result.
    metrics.passed = (sqnr_so8 >= 17.0) && (verify_only || gbps >= 300.0);
    return metrics;
}

KernelBenchmarkMetrics run_so8t_triality_benchmark(bool verify_only, const CudaStream& stream) {
    // D_in = 1024 (128 octonions), D_out = 1024 (128 octonions), batch = 128 tokens
    const int batch = verify_only ? 16 : 128;
    const int in_groups = 128;
    const int out_groups = 128;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    const std::size_t x_elems = static_cast<std::size_t>(batch) * in_groups * 8;
    const std::size_t w_elems = static_cast<std::size_t>(out_groups) * in_groups * 8;
    const std::size_t o_elems = static_cast<std::size_t>(batch) * out_groups * 8;

    std::mt19937 rng(8888U);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> h_x(x_elems);
    std::vector<float> h_wq(w_elems);
    std::vector<float> h_wk(w_elems);
    std::vector<float> h_wv(w_elems);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_wq) v = dist(rng);
    for (auto& v : h_wk) v = dist(rng);
    for (auto& v : h_wv) v = dist(rng);

    DeviceBuffer<float> d_x(x_elems);
    DeviceBuffer<float> d_wq(w_elems);
    DeviceBuffer<float> d_wk(w_elems);
    DeviceBuffer<float> d_wv(w_elems);
    DeviceBuffer<float> d_oq(o_elems);
    DeviceBuffer<float> d_ok(o_elems);
    DeviceBuffer<float> d_ov(o_elems);

    d_x.copy_from_host(h_x.data(), x_elems, stream.get());
    d_wq.copy_from_host(h_wq.data(), w_elems, stream.get());
    d_wk.copy_from_host(h_wk.data(), w_elems, stream.get());
    d_wv.copy_from_host(h_wv.data(), w_elems, stream.get());

    for (int i = 0; i < warmup_iters; ++i) {
        launch_so8t_triality_projection(
            d_x.data(), d_wq.data(), d_wk.data(), d_wv.data(),
            d_oq.data(), d_ok.data(), d_ov.data(),
            batch, in_groups, out_groups, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_so8t_triality_projection(
            d_x.data(), d_wq.data(), d_wk.data(), d_wv.data(),
            d_oq.data(), d_ok.data(), d_ov.data(),
            batch, in_groups, out_groups, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    // Exact FLOPs: 3 triality branches * batch * out_groups * in_groups * (2 * 64 FLOPs per octonion mul)
    const double flops = 3.0 * static_cast<double>(batch) * out_groups * in_groups * 128.0;
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_oq(o_elems);
    std::vector<float> h_ok(o_elems);
    std::vector<float> h_ov(o_elems);
    d_oq.copy_to_host(h_oq.data(), o_elems, stream.get());
    d_ok.copy_to_host(h_ok.data(), o_elems, stream.get());
    d_ov.copy_to_host(h_ov.data(), o_elems, stream.get());
    stream.synchronize();

    // CPU FP64 exact Octonion Triality reference verification on first 2 batch items
    static constexpr int kHostOctA[8][8] = {
        {0, 1, 2, 3, 4, 5, 6, 7}, {1, 0, 3, 2, 5, 4, 7, 6},
        {2, 3, 0, 1, 6, 7, 4, 5}, {3, 2, 1, 0, 7, 6, 5, 4},
        {4, 5, 6, 7, 0, 1, 2, 3}, {5, 4, 7, 6, 1, 0, 3, 2},
        {6, 7, 4, 5, 2, 3, 0, 1}, {7, 6, 5, 4, 3, 2, 1, 0},
    };
    static constexpr double kHostOctS[8][8] = {
        { 1, -1, -1, -1, -1, -1, -1, -1}, { 1,  1, -1,  1, -1,  1,  1, -1},
        { 1,  1,  1, -1, -1, -1,  1,  1}, { 1, -1,  1,  1, -1,  1, -1,  1},
        { 1,  1,  1,  1,  1, -1, -1, -1}, { 1, -1,  1, -1,  1,  1,  1, -1},
        { 1, -1, -1,  1,  1, -1,  1,  1}, { 1,  1, -1, -1,  1,  1, -1,  1},
    };

    double max_abs = 0.0;
    double max_rel = 0.0;
    const int check_b = std::min(batch, 2);
    for (int bi = 0; bi < check_b; ++bi) {
        for (int oi = 0; oi < out_groups; ++oi) {
            for (int k = 0; k < 8; ++k) {
                double ref_q = 0.0, ref_k = 0.0, ref_v = 0.0;
                for (int gi = 0; gi < in_groups; ++gi) {
                    const std::size_t xb = (static_cast<std::size_t>(bi) * in_groups + gi) * 8;
                    const std::size_t wb = (static_cast<std::size_t>(oi) * in_groups + gi) * 8;
                    for (int b = 0; b < 8; ++b) {
                        const int a = kHostOctA[k][b];
                        const double s = kHostOctS[k][b];
                        const double xa = static_cast<double>(h_x[xb + a]);
                        const double xa_c = (a == 0) ? xa : -xa;
                        ref_q += s * xa * static_cast<double>(h_wq[wb + b]);
                        ref_k += s * static_cast<double>(h_wk[wb + a]) * static_cast<double>(h_x[xb + b]);
                        ref_v += s * xa_c * static_cast<double>(h_wv[wb + b]);
                    }
                }
                const std::size_t out_idx = (static_cast<std::size_t>(bi) * out_groups + oi) * 8 + k;
                const double dq = std::fabs(static_cast<double>(h_oq[out_idx]) - ref_q);
                const double dk = std::fabs(static_cast<double>(h_ok[out_idx]) - ref_k);
                const double dv = std::fabs(static_cast<double>(h_ov[out_idx]) - ref_v);
                max_abs = std::max({max_abs, dq, dk, dv});
                max_rel = std::max({
                    max_rel,
                    dq / std::max(1.0, std::fabs(ref_q)),
                    dk / std::max(1.0, std::fabs(ref_k)),
                    dv / std::max(1.0, std::fabs(ref_v)),
                });
            }
        }
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "so8t_octonion_triality (Sub-Warp 8 Register-Resident Fused Q/K/V, 1/8 Params)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 1e-4) && (max_rel < 1e-4);
    return metrics;
}

KernelBenchmarkMetrics run_so8t_octonion_tc_gemm_benchmark(bool verify_only, const CudaStream& stream) {
    // M = 2048 tokens, D_in = 2048 (256 octonions), D_out = 2048 (256 octonions)
    // Global weight size: ONLY 256*256*8*2B = 1.0 MB (vs 8.0 MB dense FP16!)
    const int m = verify_only ? 256 : 2048;
    const int in_groups = verify_only ? 64 : 256;
    const int out_groups = verify_only ? 64 : 256;
    const int k = in_groups * 8;
    const int n = out_groups * 8;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    std::mt19937 rng(8088U);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<__half> h_x(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_w(static_cast<std::size_t>(out_groups) * in_groups * 8);
    for (auto& v : h_x) v = __float2half(dist(rng));
    for (auto& v : h_w) v = __float2half(dist(rng));

    DeviceBuffer<__half> d_x(h_x.size());
    DeviceBuffer<__half> d_w(h_w.size());
    DeviceBuffer<float> d_y(static_cast<std::size_t>(m) * n);

    d_x.copy_from_host(h_x.data(), h_x.size(), stream.get());
    d_w.copy_from_host(h_w.data(), h_w.size(), stream.get());

    for (int i = 0; i < warmup_iters; ++i) {
        launch_so8t_octonion_tc_gemm(d_x.data(), d_w.data(), d_y.data(), m, in_groups, out_groups, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_so8t_octonion_tc_gemm(d_x.data(), d_w.data(), d_y.data(), m, in_groups, out_groups, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_y(d_y.size());
    d_y.copy_to_host(h_y.data(), h_y.size(), stream.get());
    stream.synchronize();

    // Verify first 2 rows against exact FP64 CPU Octonion multiplication
    static constexpr int kHostOctA[8][8] = {
        {0, 1, 2, 3, 4, 5, 6, 7}, {1, 0, 3, 2, 5, 4, 7, 6},
        {2, 3, 0, 1, 6, 7, 4, 5}, {3, 2, 1, 0, 7, 6, 5, 4},
        {4, 5, 6, 7, 0, 1, 2, 3}, {5, 4, 7, 6, 1, 0, 3, 2},
        {6, 7, 4, 5, 2, 3, 0, 1}, {7, 6, 5, 4, 3, 2, 1, 0},
    };
    static constexpr double kHostOctS[8][8] = {
        { 1, -1, -1, -1, -1, -1, -1, -1}, { 1,  1, -1,  1, -1,  1,  1, -1},
        { 1,  1,  1, -1, -1, -1,  1,  1}, { 1, -1,  1,  1, -1,  1, -1,  1},
        { 1,  1,  1,  1,  1, -1, -1, -1}, { 1, -1,  1, -1,  1,  1,  1, -1},
        { 1, -1, -1,  1,  1, -1,  1,  1}, { 1,  1, -1, -1,  1,  1, -1,  1},
    };

    double max_abs = 0.0;
    double max_rel = 0.0;
    const int check_m = std::min(m, 2);
    for (int row = 0; row < check_m; ++row) {
        for (int og = 0; og < out_groups; ++og) {
            for (int col = 0; col < 8; ++col) {
                double ref = 0.0;
                for (int ig = 0; ig < in_groups; ++ig) {
                    const std::size_t xb = static_cast<std::size_t>(row) * k + ig * 8;
                    const std::size_t wb = (static_cast<std::size_t>(og) * in_groups + ig) * 8;
                    for (int b = 0; b < 8; ++b) {
                        const int a = kHostOctA[col][b];
                        ref += kHostOctS[col][b] * static_cast<double>(__half2float(h_x[xb + a])) *
                               static_cast<double>(__half2float(h_w[wb + b]));
                    }
                }
                const double got = static_cast<double>(h_y[static_cast<std::size_t>(row) * n + og * 8 + col]);
                const double diff = std::fabs(got - ref);
                max_abs = std::max(max_abs, diff);
                max_rel = std::max(max_rel, diff / std::max(1.0, std::fabs(ref)));
            }
        }
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "so8t_octonion_tc_gemm (8x8 R(w) On-the-Fly TC + 1/8 Params + L2 Swizzle)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 5e-2) && (max_rel < 2e-2);
    return metrics;
}

void write_probe_report(
    const std::string& path,
    const DeviceProfile& profile,
    const TensorCoreRateProbeResult& rate) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open probe report path for writing: " + path);
    }
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n";
    ofs << "  \"device\": {\n";
    ofs << "    \"name\": \"" << profile.name << "\",\n";
    ofs << "    \"compute_capability\": \"" << profile.sm_major << "." << profile.sm_minor << "\"\n";
    ofs << "  },\n";
    ofs << "  \"tensorcore_rate\": {\n";
    ofs << "    \"fp16_acc16_tflops\": " << rate.fp16_acc_fp16_tflops << ",\n";
    ofs << "    \"fp16_acc32_tflops\": " << rate.fp16_acc_fp32_tflops << ",\n";
    ofs << "    \"bf16_acc32_tflops\": " << rate.bf16_acc_fp32_tflops << ",\n";
    ofs << "    \"tf32_acc32_tflops\": " << rate.tf32_acc_fp32_tflops << ",\n";
    ofs << "    \"fp32_acc_to_fp16_acc_ratio\": " << rate.fp32_to_fp16_ratio << ",\n";
    ofs << "    \"full_rate_fp32_acc_detected\": "
        << (rate.full_rate_fp32_acc_detected ? "true" : "false") << ",\n";
    ofs << "    \"status_label\": \"" << rate.status_label << "\"\n";
    ofs << "  }\n";
    ofs << "}\n";
    ofs.flush();
    if (!ofs) {
        throw std::runtime_error("Failed to write probe report: " + path);
    }
}

void write_json_report(
    const std::string& path,
    const DeviceProfile& profile,
    bool verify_only,
    int warp_occ_blocks,
    const std::vector<KernelBenchmarkMetrics>& results) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open report path for writing: " + path);
    }

    ofs << "{\n";
    ofs << "  \"verify_only\": " << (verify_only ? "true" : "false") << ",\n";
    ofs << "  \"device\": {\n";
    ofs << "    \"index\": " << profile.device_id << ",\n";
    ofs << "    \"name\": \"" << profile.name << "\",\n";
    ofs << "    \"compute_capability\": \"" << profile.sm_major << "." << profile.sm_minor << "\",\n";
    ofs << "    \"is_rtx3080_sm86\": " << (profile.is_ampere_sm86() ? "true" : "false") << ",\n";
    ofs << "    \"sm_count\": " << profile.sm_count << ",\n";
    ofs << "    \"l2_cache_bytes\": " << profile.l2_cache_bytes << ",\n";
    ofs << "    \"persisting_l2_max_bytes\": " << profile.persisting_l2_max_bytes << ",\n";
    ofs << "    \"shared_mem_per_sm_bytes\": " << profile.shared_mem_per_sm_bytes << ",\n";
    ofs << "    \"shared_mem_per_block_optin_bytes\": " << profile.shared_mem_per_block_optin_bytes << ",\n";
    ofs << "    \"cuda_runtime_version\": " << profile.runtime_version << ",\n";
    ofs << "    \"cuda_driver_version\": " << profile.driver_version << ",\n";
    ofs << "    \"warp_wave_sim_max_active_blocks_per_sm\": " << warp_occ_blocks << "\n";
    ofs << "  },\n";
    ofs << "  \"benchmarks\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {\n";
        ofs << "      \"name\": \"" << r.name << "\",\n";
        ofs << "      \"elapsed_ms\": " << std::fixed << std::setprecision(4) << r.elapsed_ms << ",\n";
        ofs << "      \"throughput\": " << std::fixed << std::setprecision(3) << r.throughput_primary << ",\n";
        ofs << "      \"unit\": \"" << r.primary_unit << "\",\n";
        ofs << "      \"max_abs_error\": " << std::scientific << std::setprecision(3) << r.max_abs_error << ",\n";
        ofs << "      \"max_rel_error\": " << std::scientific << std::setprecision(3) << r.max_rel_error << ",\n";
        ofs << "      \"genome_swizzle\": " << r.genome_swizzle << ",\n";
        ofs << "      \"genome_promote\": " << r.genome_promote << ",\n";
        ofs << "      \"passed\": " << (r.passed ? "true" : "false") << "\n";
        ofs << "    }" << ((i + 1U < results.size()) ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.flush();
    if (!ofs) {
        throw std::runtime_error("Failed to write JSON report: " + path);
    }
}

KernelBenchmarkMetrics run_so8t_triality_triple_tc_gemm_benchmark(
    bool verify_only,
    const CudaStream& stream) {
    const int m = verify_only ? 512 : 2048;
    const int in_groups = verify_only ? 64 : 256;   // K = 512 or 2048
    const int out_groups = verify_only ? 64 : 256;  // N = 512 or 2048
    const int k = in_groups * 8;
    const int n = out_groups * 8;
    const int warmup_iters = verify_only ? 1 : 5;
    const int bench_iters = verify_only ? 1 : 30;

    std::mt19937 rng(777U);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<__half> h_x(static_cast<std::size_t>(m) * k);
    std::vector<__half> h_w(static_cast<std::size_t>(out_groups) * in_groups * 8);
    for (auto& v : h_x) v = __float2half(dist(rng));
    for (auto& v : h_w) v = __float2half(dist(rng));

    DeviceBuffer<__half> d_x(h_x.size());
    DeviceBuffer<__half> d_w(h_w.size());
    DeviceBuffer<float> d_yv(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_ysp(static_cast<std::size_t>(m) * n);
    DeviceBuffer<float> d_ysm(static_cast<std::size_t>(m) * n);
    d_x.copy_from_host(h_x.data(), h_x.size(), stream.get());
    d_w.copy_from_host(h_w.data(), h_w.size(), stream.get());

    for (int i = 0; i < warmup_iters; ++i) {
        launch_so8t_triality_triple_tc_gemm(
            d_x.data(), d_w.data(), d_yv.data(), d_ysp.data(), d_ysm.data(),
            m, in_groups, out_groups, stream.get());
    }
    stream.synchronize();

    CudaEvent start_ev;
    CudaEvent stop_ev;
    start_ev.record(stream.get());
    for (int i = 0; i < bench_iters; ++i) {
        launch_so8t_triality_triple_tc_gemm(
            d_x.data(), d_w.data(), d_yv.data(), d_ysp.data(), d_ysm.data(),
            m, in_groups, out_groups, stream.get());
    }
    stop_ev.record(stream.get());
    stop_ev.synchronize();

    const double avg_ms = static_cast<double>(CudaEvent::elapsed_ms(start_ev, stop_ev)) / bench_iters;
    // 3 simultaneous M x N x K GEMMs (V_8, S_8+, S_8-)
    const double flops = 3.0 * 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double tflops = (flops / (avg_ms * 1e-3)) / 1e12;

    std::vector<float> h_yv(d_yv.size()), h_ysp(d_ysp.size()), h_ysm(d_ysm.size());
    d_yv.copy_to_host(h_yv.data(), h_yv.size(), stream.get());
    d_ysp.copy_to_host(h_ysp.data(), h_ysp.size(), stream.get());
    d_ysm.copy_to_host(h_ysm.data(), h_ysm.size(), stream.get());
    stream.synchronize();

    // Exact FP64 CPU verification of ALL THREE Cartan Triality outputs (V_8, S_8+, S_8-)
    static constexpr int kSign[8][8] = {
        { 1, -1, -1, -1, -1, -1, -1, -1},
        { 1,  1, -1,  1, -1,  1,  1, -1},
        { 1,  1,  1, -1, -1, -1,  1,  1},
        { 1, -1,  1,  1, -1,  1, -1,  1},
        { 1,  1,  1,  1,  1, -1, -1, -1},
        { 1, -1,  1, -1,  1,  1,  1, -1},
        { 1, -1, -1,  1,  1, -1,  1,  1},
        { 1,  1, -1, -1,  1,  1, -1,  1},
    };
    double max_abs = 0.0;
    double max_rel = 0.0;
    const int row_step = std::max(1, m / 8);
    const int og_step = std::max(1, out_groups / 8);
    for (int r = 0; r < m; r += row_step) {
        for (int og = 0; og < out_groups; og += og_step) {
            double ref_v[8] = {}, ref_sp[8] = {}, ref_sm[8] = {};
            for (int ig = 0; ig < in_groups; ++ig) {
                double xv[8], wv[8], wc[8];
                for (int e = 0; e < 8; ++e) {
                    xv[e] = static_cast<double>(__half2float(h_x[static_cast<std::size_t>(r) * k + ig * 8 + e]));
                    wv[e] = static_cast<double>(__half2float(h_w[(static_cast<std::size_t>(og) * in_groups + ig) * 8 + e]));
                    wc[e] = (e == 0) ? wv[e] : -wv[e];
                }
                for (int c = 0; c < 8; ++c) {
                    for (int b = 0; b < 8; ++b) {
                        const double s = static_cast<double>(kSign[c][b]);
                        ref_v[c]  += s * xv[c ^ b] * wv[b];  // x * w
                        ref_sp[c] += s * xv[c ^ b] * wc[b];  // x * conj(w)
                        ref_sm[c] += s * wv[c ^ b] * xv[b];  // w * x
                    }
                }
            }
            for (int c = 0; c < 8; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r) * n + og * 8 + c;
                const double diffs[3] = {
                    std::fabs(static_cast<double>(h_yv[idx]) - ref_v[c]),
                    std::fabs(static_cast<double>(h_ysp[idx]) - ref_sp[c]),
                    std::fabs(static_cast<double>(h_ysm[idx]) - ref_sm[c]),
                };
                const double refs[3] = {ref_v[c], ref_sp[c], ref_sm[c]};
                for (int t = 0; t < 3; ++t) {
                    max_abs = std::max(max_abs, diffs[t]);
                    max_rel = std::max(max_rel, diffs[t] / std::max(1.0, std::fabs(refs[t])));
                }
            }
        }
    }

    KernelBenchmarkMetrics metrics{};
    metrics.name = "so8t_triality_triple_tc_gemm (Spin(8) Triple-Inference V8/S8+/S8-, 1/24 Params)";
    metrics.elapsed_ms = avg_ms;
    metrics.throughput_primary = tflops;
    metrics.primary_unit = "TFLOPS";
    metrics.max_abs_error = max_abs;
    metrics.max_rel_error = max_rel;
    metrics.passed = (max_abs < 2e-2) && (max_rel < 2e-2);
    return metrics;
}

}  // namespace
}  // namespace rtx3080

int main(int argc, char** argv) {
    try {
        const auto options = rtx3080::parse_cli_options(argc, argv);
        if (options.show_help) {
            std::fputs(rtx3080::kCliUsage, stdout);
            return 0;
        }

        int device_count = 0;
        RTX3080_CUDA_CHECK(cudaGetDeviceCount(&device_count));
        if (options.list_devices) {
            std::fputs("Visible CUDA devices (indices follow CUDA_VISIBLE_DEVICES):\n", stdout);
            if (device_count == 0) {
                std::fputs("No CUDA devices are visible to this process.\n", stdout);
            }
            for (int index = 0; index < device_count; ++index) {
                const auto device = rtx3080::query_device_profile(index);
                std::ostringstream oss;
                oss << "[" << index << "] " << device.name
                    << " | sm_" << device.sm_major << device.sm_minor
                    << " | memory=" << (device.global_mem_bytes / (1024U * 1024U)) << " MiB\n";
                std::fputs(oss.str().c_str(), stdout);
            }
            return 0;
        }
        if (options.list_kernels) {
            constexpr const char* kKernelNames[] = {
                "gemm", "memory", "memory-l2", "warp", "w4a16", "attention", "nvfp4",
                "nvfp4-gemm", "fp16acc", "evo-swizzle", "evo-v2", "ldmatrix",
                "so8-nvfp4", "so8t-triality", "so8t-gemm", "so8t-triple",
            };
            for (const char* name : kKernelNames) {
                rtx3080::log_info("Kernel", name);
            }
            return 0;
        }

        int requested_device = options.device_index;
        if (!options.device_pci_bus.empty()) {
            RTX3080_CUDA_CHECK(
                cudaDeviceGetByPCIBusId(&requested_device, options.device_pci_bus.c_str())
            );
        }
        rtx3080::validate_device_index(requested_device, device_count);
        // Select the process-visible ordinal before creating a stream, cuBLAS
        // handle, event, or device allocation. Never fall back to another GPU.
        RTX3080_CUDA_CHECK(cudaSetDevice(requested_device));
        int selected_device = -1;
        RTX3080_CUDA_CHECK(cudaGetDevice(&selected_device));
        if (selected_device != requested_device) {
            throw std::runtime_error("CUDA did not select the requested device");
        }
        const auto profile = rtx3080::query_device_profile(selected_device);
        const bool verify_only = options.verify_only;
        const auto& report_path = options.report_path;
        const int evo_swizzle = options.evo_swizzle;
        const int evo_promote = options.evo_promote;
        std::string effective_only = options.only_benchmark;
        if (effective_only.empty() && !options.selected_kernel.empty()) {
            effective_only = rtx3080::kernel_name_to_only(options.selected_kernel);
        }
        const auto selected = [&effective_only, sweep = options.evo_sweep](const char* name) {
            if (sweep) {
                return false;  // --evo-sweep runs only the four evo genomes
            }
            return effective_only.empty() || effective_only == name;
        };
        {
            std::ostringstream oss;
            oss << "VisibleDevice=" << selected_device << " GPU=" << profile.name
                << " sm_" << profile.sm_major << profile.sm_minor
                << " SMs=" << profile.sm_count
                << " L2=" << (profile.l2_cache_bytes / 1024) << "KB"
                << " PersistL2Max=" << (profile.persisting_l2_max_bytes / 1024) << "KB"
                << " SMEM/SM=" << (profile.shared_mem_per_sm_bytes / 1024) << "KB"
                << " OptInSMEM/Blk=" << (profile.shared_mem_per_block_optin_bytes / 1024) << "KB"
                << " Runtime=" << profile.runtime_version
                << " Driver=" << profile.driver_version;
            rtx3080::log_info("Device", oss.str());
        }

        if (!profile.is_ampere_sm86()) {
            rtx3080::log_warn(
                "Device",
                "Current GPU is not sm_86 (RTX 3080). Running functional & benchmark smoke test on host GPU; "
                "native sm_86 SASS is embedded in fatbin for direct RTX 3080 execution.");
        }

        // Probe kernels are independent of the tuned kernel; skip them on the
        // --only fast path so a tuner evaluation pays just one kernel launch.
        int warp_occ_blocks = 0;
        if (effective_only.empty() && !options.evo_sweep) {
            warp_occ_blocks = rtx3080::query_warp_wave_sim_max_active_blocks_per_sm(256);
            std::ostringstream oss;
            oss << "warp_wave_sim_cuda135 occupancy: max_active_blocks_per_sm=" << warp_occ_blocks
                << " (256 threads/block)";
            rtx3080::log_info("Occupancy", oss.str());

            const auto tc_info = rtx3080::query_tensorcore_compat_info(selected_device);
            std::ostringstream tc_oss;
            tc_oss << "TensorCore=" << tc_info.tensorcore_gen
                   << " | NVFP4Path=" << tc_info.nvfp4_exec_path
                   << " | NativeFP4TC=" << (tc_info.supports_native_nvfp4_tc ? "true" : "false");
            rtx3080::log_info("TensorCore", tc_oss.str());
        }

        rtx3080::CudaStream stream;
        if (options.daemon) {
            std::string line;
            while (std::getline(std::cin, line)) {
                std::istringstream parser(line);
                int swizzle = 0;
                int promote = 0;
                std::string report;
                if (!(parser >> swizzle >> promote >> report) || report.empty()) {
                    std::cout << "ERR invalid request" << std::endl;
                    continue;
                }
                if (swizzle != 4 && swizzle != 8 && swizzle != 16) {
                    std::cout << "ERR invalid swizzle" << std::endl;
                    continue;
                }
                if (promote != 4 && promote != 8) {
                    std::cout << "ERR invalid promote" << std::endl;
                    continue;
                }
                try {
                    const std::vector<std::pair<int, int>> genomes{{swizzle, promote}};
                    const auto measured = rtx3080::run_evo_swizzle_batch_benchmark(
                        false, genomes, stream
                    );
                    if (measured.empty()) {
                        std::cout << "ERR empty benchmark result" << std::endl;
                        continue;
                    }
                    rtx3080::write_json_report(report, profile, false, 0, measured);
                    std::cout << "OK " << report << std::endl;
                } catch (const std::exception& ex) {
                    std::cout << "ERR " << ex.what() << std::endl;
                }
            }
            return 0;
        }
        if (options.probe_only) {
            const auto tc_rate = rtx3080::run_tensorcore_rate_probe(verify_only, stream.get());
            rtx3080::write_probe_report(report_path, profile, tc_rate);
            std::ostringstream oss;
            oss << "FP16(acc16)=" << std::fixed << std::setprecision(2) << tc_rate.fp16_acc_fp16_tflops
                << " TFLOPS | FP16(acc32)=" << tc_rate.fp16_acc_fp32_tflops << " TFLOPS"
                << " | Ratio=" << std::setprecision(3) << tc_rate.fp32_to_fp16_ratio
                << " | Status=" << tc_rate.status_label;
            rtx3080::log_info("ProbeOnly", oss.str());
            return 0;
        }
        if (effective_only.empty() && !options.evo_sweep) {
            const auto tc_rate = rtx3080::run_tensorcore_rate_probe(verify_only, stream.get());
            std::ostringstream oss;
            oss << "FP16(acc16)=" << std::fixed << std::setprecision(2) << tc_rate.fp16_acc_fp16_tflops << " TFLOPS"
                << " | FP16(acc32)=" << tc_rate.fp16_acc_fp32_tflops << " TFLOPS"
                << " | BF16(acc32)=" << tc_rate.bf16_acc_fp32_tflops << " TFLOPS"
                << " | TF32(acc32)=" << tc_rate.tf32_acc_fp32_tflops << " TFLOPS"
                << " | Ratio(acc32/acc16)=" << std::setprecision(3) << tc_rate.fp32_to_fp16_ratio
                << " | Status=" << tc_rate.status_label;
            rtx3080::log_info("TCRateProbe", oss.str());
        }

        std::vector<rtx3080::KernelBenchmarkMetrics> results;
        if (selected("gemm")) {
            results.push_back(rtx3080::run_gemm_benchmark(verify_only, stream));
        }
        if (selected("memory_off")) {
            results.push_back(rtx3080::run_memory_bound_benchmark(verify_only, false, stream));
        }
        if (selected("memory_on")) {
            results.push_back(rtx3080::run_memory_bound_benchmark(verify_only, true, stream));
        }
        if (selected("warp")) {
            results.push_back(rtx3080::run_warp_compute_benchmark(verify_only, stream));
        }
        if (selected("w4a16")) {
            results.push_back(rtx3080::run_w4a16_gemm_benchmark(verify_only, stream));
        }
        if (selected("flash")) {
            results.push_back(rtx3080::run_flash_attention2_benchmark(verify_only, stream));
        }
        if (selected("nvfp4_bridge")) {
            results.push_back(rtx3080::run_nvfp4_bridge_benchmark(verify_only, stream));
        }
        if (selected("nvfp4_tc")) {
            results.push_back(rtx3080::run_nvfp4_tensorcore_compat_benchmark(verify_only, stream));
        }
        if (selected("fp16acc")) {
            results.push_back(rtx3080::run_fp16acc_promoted_gemm_benchmark(verify_only, stream));
        }
        if (options.evo_sweep) {
            // One process and one shared setup cover the whole dispatch space and
            // all N repeats; each sample still gets its own timing and error check.
            std::vector<std::pair<int, int>> genomes;
            genomes.reserve(static_cast<std::size_t>(options.evo_repeat) * 4U);
            for (int rep = 0; rep < options.evo_repeat; ++rep) {
                for (const int sw : {4, 8, 16}) {
                    for (const int pr : {4, 8}) {
                        if (pr == 8 && sw != 8) {
                            continue;  // dispatcher would silently substitute another genome
                        }
                        genomes.emplace_back(sw, pr);
                    }
                }
            }
            auto measured = rtx3080::run_evo_swizzle_batch_benchmark(
                verify_only, genomes, stream);
            for (auto& metrics : measured) {
                results.push_back(std::move(metrics));
            }
        } else if (selected("evo_swizzle")) {
            const std::vector<std::pair<int, int>> genomes(
                static_cast<std::size_t>(options.evo_repeat),
                std::make_pair(evo_swizzle, evo_promote));
            auto measured = rtx3080::run_evo_swizzle_batch_benchmark(
                verify_only, genomes, stream);
            for (auto& metrics : measured) {
                results.push_back(std::move(metrics));
            }
        }
        if (selected("evo_v2")) {
            results.push_back(rtx3080::run_evo_v2_gemm_benchmark(verify_only, -1, stream));
        }
        if (selected("ldmatrix_xor")) {
            results.push_back(rtx3080::run_ptx_ldmatrix_xor_gemm_benchmark(verify_only, stream));
        }
        if (selected("so8_outlier")) {
            results.push_back(rtx3080::run_so8_nvfp4_outlier_benchmark(verify_only, stream));
        }
        if (selected("so8t_triality")) {
            results.push_back(rtx3080::run_so8t_triality_benchmark(verify_only, stream));
        }
        if (selected("so8t_octonion")) {
            results.push_back(rtx3080::run_so8t_octonion_tc_gemm_benchmark(verify_only, stream));
        }
        if (selected("so8t_triple")) {
            results.push_back(rtx3080::run_so8t_triality_triple_tc_gemm_benchmark(verify_only, stream));
        }

        bool all_passed = true;
        for (const auto& r : results) {
            std::ostringstream oss;
            oss << r.name << " | time=" << std::fixed << std::setprecision(4) << r.elapsed_ms << " ms"
                << " | perf=" << std::setprecision(2) << r.throughput_primary << " " << r.primary_unit
                << " | max_abs=" << std::scientific << std::setprecision(2) << r.max_abs_error
                << " | max_rel=" << r.max_rel_error
                << " | status=" << (r.passed ? "PASS" : "FAIL");
            if (r.passed) {
                rtx3080::log_info("Benchmark", oss.str());
            } else {
                rtx3080::log_error("Benchmark", oss.str());
                all_passed = false;
            }
        }

        if (!report_path.empty()) {
            rtx3080::write_json_report(report_path, profile, verify_only, warp_occ_blocks, results);
            rtx3080::log_info("Report", "Wrote JSON benchmark report to " + report_path);
        }

        return all_passed ? 0 : 1;
    } catch (const std::exception& ex) {
        rtx3080::log_error("Main", ex.what());
        return 1;
    }
}
