from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

REPO_ROOT = Path(__file__).resolve().parents[2]

setup(
    name="so8t_cuda_ops",
    version="0.1.0",
    description="CUDA 13.5 SO(8)T Octonion & Spin(8) Triality Tensor Core Custom Ops",
    ext_modules=[
        CUDAExtension(
            name="so8t_cuda_ops",
            sources=[
                "so8t_triality_ext.cu",
                str(REPO_ROOT / "src" / "so8t_octonion_tc_gemm.cu"),
                str(REPO_ROOT / "src" / "so8t_triality_triple_tc_gemm.cu"),
            ],
            include_dirs=[str(REPO_ROOT / "include")],
            extra_compile_args={
                "cxx": ["/O2", "/utf-8"],
                "nvcc": ["-O3", "--use_fast_math", "--expt-relaxed-constexpr"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
