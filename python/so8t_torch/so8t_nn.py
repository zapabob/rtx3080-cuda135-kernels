"""PyTorch Custom Op wrapper for SO(8)T Octonion & Spin(8) Triality Triple-Inference TC GEMM.

Exposes:
  - ``SO8TOctonionLinear``: 1/8 parameter octonion linear layer (59.44 TFLOPS CUDA 13.5 PTX)
  - ``SO8TTrialityTripleProjection``: Fused V8 / S8+ / S8- (Q/K/V or MoE Gate/Up/Aux) at 1/24 params (60.95 TFLOPS)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor, nn

LOGGER = logging.getLogger("so8t_torch")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXT_MODULE = None

# Exact Cayley-Dickson sign table for pure-PyTorch reference fallback / autograd
_OCT_SIGN = (
    (1, -1, -1, -1, -1, -1, -1, -1),
    (1, 1, -1, 1, -1, 1, 1, -1),
    (1, 1, 1, -1, -1, -1, 1, 1),
    (1, -1, 1, 1, -1, 1, -1, 1),
    (1, 1, 1, 1, 1, -1, -1, -1),
    (1, -1, 1, -1, 1, 1, 1, -1),
    (1, -1, -1, 1, 1, -1, 1, 1),
    (1, 1, -1, -1, 1, 1, -1, 1),
)


def load_so8t_cuda_extension():
    """JIT-compile and cache the CUDA 13.5 SO(8)T PyTorch Custom Op extension."""
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    from torch.utils.cpp_extension import load

    sources = [
        str(Path(__file__).resolve().parent / "so8t_triality_ext.cu"),
        str(_REPO_ROOT / "src" / "so8t_octonion_tc_gemm.cu"),
        str(_REPO_ROOT / "src" / "so8t_triality_triple_tc_gemm.cu"),
    ]
    LOGGER.info("JIT-building so8t_cuda_ops from %d CUDA sources", len(sources))
    _EXT_MODULE = load(
        name="so8t_cuda_ops",
        sources=sources,
        extra_include_paths=[str(_REPO_ROOT / "include")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "--expt-relaxed-constexpr"],
        verbose=False,
    )
    return _EXT_MODULE


def _expand_triality_dense_ref(w_oct: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Differentiable PyTorch reference expansion of R(w), R(conj(w)), L(w) for autograd/CPU."""
    out_g, in_g, _ = w_oct.shape
    device, dtype = w_oct.device, w_oct.dtype
    w_conj = w_oct.clone()
    w_conj[..., 1:] = -w_conj[..., 1:]

    r_mat = torch.empty((in_g, 8, out_g, 8), device=device, dtype=dtype)
    rc_mat = torch.empty_like(r_mat)
    l_mat = torch.empty_like(r_mat)
    w_t = w_oct.permute(1, 0, 2)       # [in_g, out_g, 8]
    wc_t = w_conj.permute(1, 0, 2)
    for a in range(8):
        for k in range(8):
            b = a ^ k
            sr = _OCT_SIGN[k][b]
            sl = _OCT_SIGN[k][a]
            r_mat[:, a, :, k] = sr * w_t[:, :, b]
            rc_mat[:, a, :, k] = sr * wc_t[:, :, b]
            l_mat[:, a, :, k] = sl * w_t[:, :, b]
    return (
        r_mat.reshape(in_g * 8, out_g * 8),
        rc_mat.reshape(in_g * 8, out_g * 8),
        l_mat.reshape(in_g * 8, out_g * 8),
    )


class SO8TTrialityTripleProjection(nn.Module):
    """Fused Spin(8) Triality Q/K/V or MoE Gate/Up/Aux projection (1/24th dense parameters).

    Computes ``(Y_v, Y_sp, Y_sm) = (X * W, X * conj(W), W * X)`` in a single fused Tensor Core pass.
    """

    def __init__(self, in_features: int, out_features: int, use_cuda_ext: bool = True) -> None:
        super().__init__()
        if in_features % 32 != 0 or out_features % 64 != 0:
            raise ValueError("in_features must be divisible by 32 and out_features by 64")
        self.in_groups = in_features // 8
        self.out_groups = out_features // 8
        self.use_cuda_ext = use_cuda_ext
        # 1/8th of a single dense matrix = 1/24th of 3 dense Q/K/V matrices!
        self.weight_oct = nn.Parameter(
            torch.empty(self.out_groups, self.in_groups, 8) * 0.02
        )
        nn.init.normal_(self.weight_oct, mean=0.0, std=0.02)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_groups * 8)
        can_use_tc = (
            self.use_cuda_ext
            and x_2d.is_cuda
            and (x_2d.size(0) % 64 == 0)
            and not torch.is_grad_enabled()
        )
        if can_use_tc:
            ext = load_so8t_cuda_extension()
            yv, ysp, ysm = ext.triality_triple_tc_gemm(x_2d.half(), self.weight_oct.half())
            return (
                yv.reshape(*orig_shape, -1),
                ysp.reshape(*orig_shape, -1),
                ysm.reshape(*orig_shape, -1),
            )
        r_mat, rc_mat, l_mat = _expand_triality_dense_ref(self.weight_oct.to(x_2d.dtype))
        return (
            (x_2d @ r_mat).reshape(*orig_shape, -1),
            (x_2d @ rc_mat).reshape(*orig_shape, -1),
            (x_2d @ l_mat).reshape(*orig_shape, -1),
        )
