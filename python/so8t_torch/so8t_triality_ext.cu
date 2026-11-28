#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

#include "rtx3080/kernels.hpp"

namespace {

torch::Tensor octonion_tc_gemm_forward(const torch::Tensor& x, const torch::Tensor& w_oct) {
    TORCH_CHECK(x.is_cuda() && w_oct.is_cuda(), "x and w_oct must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && w_oct.scalar_type() == torch::kFloat16,
                "x and w_oct must be float16");
    TORCH_CHECK(x.dim() == 2 && w_oct.dim() == 3 && w_oct.size(2) == 8,
                "Expected x:[M, 8*in_groups] and w_oct:[out_groups, in_groups, 8]");

    auto x_contig = x.contiguous();
    auto w_contig = w_oct.contiguous();
    const int m = static_cast<int>(x_contig.size(0));
    const int out_groups = static_cast<int>(w_contig.size(0));
    const int in_groups = static_cast<int>(w_contig.size(1));
    TORCH_CHECK(x_contig.size(1) == static_cast<int64_t>(in_groups) * 8, "x.size(1) must equal 8 * in_groups");

    auto y = torch::empty({m, out_groups * 8}, x_contig.options().dtype(torch::kFloat32));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    rtx3080::launch_so8t_octonion_tc_gemm(
        reinterpret_cast<const __half*>(x_contig.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w_contig.data_ptr<at::Half>()),
        y.data_ptr<float>(),
        m,
        in_groups,
        out_groups,
        stream);
    return y;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> triality_triple_tc_gemm_forward(
    const torch::Tensor& x,
    const torch::Tensor& w_oct) {
    TORCH_CHECK(x.is_cuda() && w_oct.is_cuda(), "x and w_oct must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat16 && w_oct.scalar_type() == torch::kFloat16,
                "x and w_oct must be float16");
    TORCH_CHECK(x.dim() == 2 && w_oct.dim() == 3 && w_oct.size(2) == 8,
                "Expected x:[M, 8*in_groups] and w_oct:[out_groups, in_groups, 8]");

    auto x_contig = x.contiguous();
    auto w_contig = w_oct.contiguous();
    const int m = static_cast<int>(x_contig.size(0));
    const int out_groups = static_cast<int>(w_contig.size(0));
    const int in_groups = static_cast<int>(w_contig.size(1));
    TORCH_CHECK(x_contig.size(1) == static_cast<int64_t>(in_groups) * 8, "x.size(1) must equal 8 * in_groups");

    auto opts = x_contig.options().dtype(torch::kFloat32);
    auto y_v = torch::empty({m, out_groups * 8}, opts);
    auto y_sp = torch::empty({m, out_groups * 8}, opts);
    auto y_sm = torch::empty({m, out_groups * 8}, opts);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    rtx3080::launch_so8t_triality_triple_tc_gemm(
        reinterpret_cast<const __half*>(x_contig.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w_contig.data_ptr<at::Half>()),
        y_v.data_ptr<float>(),
        y_sp.data_ptr<float>(),
        y_sm.data_ptr<float>(),
        m,
        in_groups,
        out_groups,
        stream);
    return {y_v, y_sp, y_sm};
}

}  // namespace

TORCH_LIBRARY(so8t, m) {
    m.def("octonion_tc_gemm(Tensor x, Tensor w_oct) -> Tensor");
    m.def("triality_triple_tc_gemm(Tensor x, Tensor w_oct) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(so8t, CUDA, m) {
    m.impl("octonion_tc_gemm", &octonion_tc_gemm_forward);
    m.impl("triality_triple_tc_gemm", &triality_triple_tc_gemm_forward);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("octonion_tc_gemm", &octonion_tc_gemm_forward, "SO(8)T Octonion Tensor Core GEMM (1/8 params)");
    m.def("triality_triple_tc_gemm", &triality_triple_tc_gemm_forward,
          "Spin(8) Triality Triple-Inference Fused Tensor Core GEMM (V8/S8+/S8-, 1/24 params)");
}
