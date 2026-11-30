"""F32: GroupNorm weight/bias gradients for (N, C) inputs across many SMs in Triton.

For N > 128 rows and HxW == 1, PyTorch's native_group_norm_backward computes
dgamma/dbeta using 32 residue chains per channel summed sequentially in float in
ascending row order, then combined with a 32-way tree reduction and rounded once
to the parameter dtype. Forward and the input gradient remain PyTorch's own kernels.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gamma_beta_chains_kernel(
    dy_ptr,
    x_ptr,
    mean_ptr,
    rstd_ptr,
    partial_ptr,
    N,
    G: tl.constexpr,
):
    r = tl.program_id(0)
    kind = tl.program_id(1)
    c = tl.arange(0, 32)
    D: tl.constexpr = 32 // G
    g = c // D

    acc = tl.zeros((32,), dtype=tl.float32)
    num_steps = (N - r + 31) // 32

    for step in range(num_steps):
        row = r + step * 32
        dy_val = tl.load(dy_ptr + row * 32 + c).to(tl.float32)
        if kind == 0:
            x_val = tl.load(x_ptr + row * 32 + c).to(tl.float32)
            mean_val = tl.load(mean_ptr + row * G + g).to(tl.float32)
            rstd_val = tl.load(rstd_ptr + row * G + g).to(tl.float32)
            diff = tl.math.fma(dy_val, x_val, -(dy_val * mean_val))
            acc = tl.math.fma(diff, rstd_val, acc)
        else:
            acc = acc + dy_val

    tl.store(partial_ptr + (kind * 32 + r) * 32 + c, acc)


@triton.jit
def _gamma_beta_tree_kernel(partial_ptr, dgamma_ptr, dbeta_ptr):
    kind = tl.program_id(0)
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 32)[None, :]
    vals = tl.load(partial_ptr + (kind * 32 + r) * 32 + c)
    reduced = tl.sum(vals, axis=0)
    if kind == 0:
        tl.store(dgamma_ptr + tl.arange(0, 32), reduced.to(dgamma_ptr.dtype.element_ty))
    else:
        tl.store(dbeta_ptr + tl.arange(0, 32), reduced.to(dbeta_ptr.dtype.element_ty))


def kernel(dtype):
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported exact GroupNorm dtype: {dtype}")
    return {
        "gamma_beta_chains": _gamma_beta_chains_kernel,
        "gamma_beta_tree": _gamma_beta_tree_kernel,
    }


def gamma_beta_backward(grad: torch.Tensor, x: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor, groups: int):
    """dgamma, dbeta of native_group_norm for contiguous (N > 128, 32) inputs."""
    N = x.shape[0]
    partial = torch.empty((2, 32, 32), device=x.device, dtype=torch.float32)
    dgamma = torch.empty(32, device=x.device, dtype=x.dtype)
    dbeta = torch.empty(32, device=x.device, dtype=x.dtype)
    _gamma_beta_chains_kernel[(32, 2)](grad, x, mean, rstd, partial, N, G=int(groups))
    _gamma_beta_tree_kernel[(2,)](partial, dgamma, dbeta)
    return dgamma, dbeta


class ExactGroupNorm(torch.autograd.Function):
    """torch.nn.GroupNorm on a contiguous (N, 32) input with affine weight and bias."""

    @staticmethod
    def forward(ctx, x, weight, bias, groups: int, eps: float):
        if (
            not x.is_cuda
            or x.dim() != 2
            or x.shape[1] != 32
            or not x.is_contiguous()
            or x.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError("Exact GroupNorm requires a contiguous 2-D CUDA float32/BF16 input with 32 channels")
        N, C = x.shape
        out, mean, rstd = torch.ops.aten.native_group_norm(x, weight, bias, N, C, 1, groups, eps)
        ctx.save_for_backward(x, weight, mean, rstd)
        ctx.groups = groups
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, mean, rstd = ctx.saved_tensors
        N, C = x.shape
        grad = grad.contiguous()
        if N <= 128:
            dx, dgamma, dbeta = torch.ops.aten.native_group_norm_backward(
                grad, x, mean, rstd, weight, N, C, 1, ctx.groups, [True, True, True]
            )
        else:
            dx, _, _ = torch.ops.aten.native_group_norm_backward(
                grad, x, mean, rstd, weight, N, C, 1, ctx.groups, [True, False, False]
            )
            dgamma, dbeta = gamma_beta_backward(grad, x, mean, rstd, ctx.groups)
        return dx, dgamma, dbeta, None, None
