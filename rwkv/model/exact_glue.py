"""F34 pointwise glue in Triton; preserves dtype rounding at every original op boundary."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK_SIZE = 256


@triton.jit
def _gate_forward_kernel(a_ptr, b_ptr, g_ptr, s_ptr, y_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    out_dtype = a_ptr.dtype.element_ty
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = (a + b).to(out_dtype)
    y = (g * z.to(tl.float32)).to(out_dtype)
    tl.store(s_ptr + offs, z, mask=mask)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _gate_backward_kernel(dy_ptr, s_ptr, g_ptr, ds_ptr, dg_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    out_dtype = dy_ptr.dtype.element_ty
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(ds_ptr + offs, (dy * g).to(out_dtype), mask=mask)
    tl.store(dg_ptr + offs, (dy * s).to(out_dtype), mask=mask)


@triton.jit
def _bonus_forward_kernel(r_ptr, b_ptr, k_ptr, rb_ptr, y_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    out_dtype = r_ptr.dtype.element_ty
    r = tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + (offs % 32), mask=mask, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = (r * b).to(out_dtype)
    y = (z.to(tl.float32) * k).to(out_dtype)
    tl.store(rb_ptr + offs, z, mask=mask)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _padded_forward_kernel(x_ptr, index_ptr, y_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    row = tl.load(index_ptr + (offs // 32), mask=mask, other=0)
    clamped = tl.maximum(row, 0)
    val = tl.load(x_ptr + clamped * 32 + (offs % 32), mask=mask, other=0.0)
    tl.store(y_ptr + offs, val, mask=mask)


@triton.jit
def _channel_forward_kernel(x_ptr, r_ptr, y_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    out_dtype = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.maximum(x, 0.0).to(out_dtype)
    zf = z.to(tl.float32)
    y = (zf * zf).to(out_dtype)
    tl.store(r_ptr + offs, z, mask=mask)
    tl.store(y_ptr + offs, y, mask=mask)


_KERNELS = {
    "gate_forward": _gate_forward_kernel,
    "gate_backward": _gate_backward_kernel,
    "bonus_forward": _bonus_forward_kernel,
    "padded_forward": _padded_forward_kernel,
    "channel_forward": _channel_forward_kernel,
}


def kernel(dtype, name: str):
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported glue dtype: {dtype}")
    if name not in _KERNELS:
        raise ValueError(f"Unknown glue kernel: {name}")
    return _KERNELS[name]


def launch(name: str, inputs: tuple[torch.Tensor, ...], outputs: tuple[torch.Tensor, ...]) -> None:
    x = inputs[0]
    n = outputs[0].numel() if name == "padded_forward" else x.numel()
    if n == 0:
        return
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    kernel(x.dtype, name)[grid](*inputs, *outputs, n, BLOCK_SIZE=BLOCK_SIZE)


class ExactGateGlue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, g, fused_backward):
        a, b, g = a.contiguous(), b.contiguous(), g.contiguous()
        s, y = torch.empty_like(a), torch.empty_like(a)
        launch("gate_forward", (a, b, g), (s, y))
        ctx.save_for_backward(s, g)
        ctx.fused_backward = fused_backward
        return y

    @staticmethod
    def backward(ctx, dy):
        s, g = ctx.saved_tensors
        if ctx.fused_backward:
            dy = dy.contiguous()
            ds, dg = torch.empty_like(s), torch.empty_like(g)
            launch("gate_backward", (dy, s, g), (ds, dg))
        else:
            ds, dg = dy * g, dy * s
        return ds, ds, dg, None


class ExactChannelGlue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        r, y = torch.empty_like(x), torch.empty_like(x)
        launch("channel_forward", (x,), (r, y))
        ctx.save_for_backward(r)
        return y

    @staticmethod
    def backward(ctx, dy):
        (r,) = ctx.saved_tensors
        return torch.ops.aten.threshold_backward(dy * (2 * r), r, 0)


class ExactBonusProducts(torch.autograd.Function):
    """F34: fuse products, retaining op-boundary rounding and reduction order."""

    @staticmethod
    def forward(ctx, r, bonus, k):
        r, bonus, k = r.contiguous(), bonus.contiguous(), k.contiguous()
        rb, y = torch.empty_like(r), torch.empty_like(r)
        launch("bonus_forward", (r, bonus, k), (rb, y))
        ctx.save_for_backward(r, bonus, k, rb)
        return y

    @staticmethod
    def backward(ctx, dy):
        r, bonus, k, rb = ctx.saved_tensors
        drb = dy * k
        return drb * bonus, (drb * r).sum_to_size(bonus.shape), dy * rb
