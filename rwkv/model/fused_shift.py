"""Experimental F08: Triton kernels for time-shift gathering and eight lerps."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK_SIZE = 256


@triton.jit
def _shift_lerp_kernel(x_ptr, select_ptr, w_ptr, out_ptr, B, T, C, BLOCK_SIZE: tl.constexpr):
    n = B * T * C
    total = 8 * n
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    k = offs // n
    j = offs % n
    c = j % C
    bt = j // C
    b = bt // T

    sel = tl.load(select_ptr + bt, mask=mask, other=0)
    a = tl.load(x_ptr + j, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(x_ptr + (b * T + sel) * C + c, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(w_ptr + k * C + c, mask=mask, other=0.0).to(tl.float32)

    d = z - a
    res = tl.where(tl.abs(weight) < 0.5, a + weight * d, z - d * (1.0 - weight))
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _lerp_partials_kernel(x_ptr, select_ptr, w_ptr, grad_ptr, out_ptr, B, T, C, BLOCK_SIZE: tl.constexpr):
    n = B * T * C
    total = 8 * n
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    out_dtype = out_ptr.dtype.element_ty
    k = offs // n
    j = offs % n
    c = j % C
    bt = j // C
    b = bt // T

    sel = tl.load(select_ptr + bt, mask=mask, other=0)
    a = tl.load(x_ptr + j, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(x_ptr + (b * T + sel) * C + c, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(w_ptr + k * C + c, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Round at each original tensor-operation boundary before multiplication.
    complement = (1.0 - weight).to(out_dtype).to(tl.float32)
    delta = (z - a).to(out_dtype).to(tl.float32)

    tl.store(out_ptr + offs, (g * complement).to(out_dtype), mask=mask)
    tl.store(out_ptr + total + offs, (g * weight).to(out_dtype), mask=mask)
    tl.store(out_ptr + 2 * total + offs, (g * delta).to(out_dtype), mask=mask)


def kernel(dtype, backward: bool = False):
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported fused shift dtype: {dtype}")
    return _lerp_partials_kernel if backward else _shift_lerp_kernel


def _launch_shift_lerp(x: torch.Tensor, select: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x, select, weight = x.contiguous(), select.contiguous(), weight.contiguous()
    B, T, C = x.shape
    out = torch.empty((8, B, T, C), device=x.device, dtype=x.dtype)
    total = out.numel()
    if total > 0:
        _shift_lerp_kernel[(triton.cdiv(total, BLOCK_SIZE),)](x, select, weight, out, B, T, C, BLOCK_SIZE=BLOCK_SIZE)
    return out


class FusedShiftLerp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, select, weight):
        if not x.is_cuda or x.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Fused shift requires CUDA float32 or BF16")
        x, select, weight = x.contiguous(), select.contiguous(), weight.contiguous()
        out = _launch_shift_lerp(x, select, weight)
        ctx.save_for_backward(x, select, weight)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, select, weight = ctx.saved_tensors
        indices = select.unsqueeze(-1).expand_as(x)
        shifted = torch.gather(x, 1, indices)
        dx = (grad * (1 - weight)).sum(0)
        ds = (grad * weight).sum(0)
        dx = dx + torch.zeros_like(x).scatter_add_(1, indices, ds)
        dw = (grad * (shifted - x).unsqueeze(0)).sum((1, 2), keepdim=True)
        return dx, None, dw


class ExactShiftLerp(torch.autograd.Function):
    """F34e fused forward, with the original autograd reduction graph backward."""

    @staticmethod
    def forward(ctx, x, select, weight):
        x, select, weight = x.contiguous(), select.contiguous(), weight.contiguous()
        out = _launch_shift_lerp(x, select, weight)
        ctx.save_for_backward(x, select, weight)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, select, weight = ctx.saved_tensors
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            weight = weight.detach().requires_grad_()
            shifted = torch.gather(x, 1, select.unsqueeze(-1).expand_as(x))
            output = torch.lerp(x.unsqueeze(0), shifted.unsqueeze(0), weight)
            dx, dw = torch.autograd.grad(output, (x, weight), grad)
        return dx, None, dw


class ExplicitShiftLerp(ExactShiftLerp):
    """F34f: original derivative operations/reductions without graph rebuilding."""

    @staticmethod
    def backward(ctx, grad):
        x, select, weight = ctx.saved_tensors
        indices = select.unsqueeze(-1).expand_as(x)
        shifted = torch.gather(x, 1, indices)
        dx = (grad * (1 - weight)).sum(0)
        ds = (grad * weight).sum(0)
        dw = grad * (shifted - x).unsqueeze(0)
        reduce_dims = tuple(i for i in (1, 2) if dw.shape[i] != 1)
        if reduce_dims:
            dw = dw.sum(reduce_dims, keepdim=True)
        shifted_dx = torch.zeros_like(x).scatter_add_(1, indices, ds)
        return dx + shifted_dx, None, dw


class PartialShiftLerp(ExactShiftLerp):
    """F34g: fuse rounded derivative elements, retain original reduction kernels."""

    @staticmethod
    def backward(ctx, grad):
        x, select, weight = ctx.saved_tensors
        grad = grad.contiguous()
        B, T, C = x.shape
        partials = torch.empty((3, 8, B, T, C), device=x.device, dtype=x.dtype)
        total = grad.numel()
        if total > 0:
            _lerp_partials_kernel[(triton.cdiv(total, BLOCK_SIZE),)](
                x, select, weight, grad, partials, B, T, C, BLOCK_SIZE=BLOCK_SIZE
            )
        dx = partials[0].sum(0)
        ds = partials[1].sum(0)
        dw = partials[2]
        reduce_dims = tuple(i for i in (1, 2) if dw.shape[i] != 1)
        if reduce_dims:
            dw = dw.sum(reduce_dims, keepdim=True)
        indices = select.unsqueeze(-1).expand_as(x)
        shifted_dx = torch.zeros_like(x).scatter_add_(1, indices, ds)
        return dx + shifted_dx, None, dw
