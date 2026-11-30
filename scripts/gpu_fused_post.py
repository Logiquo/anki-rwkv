"""Isolated F08 normalization/bonus/gate prototype in Triton.

Replaces `scripts/kernels/rwkv_fused_post.cu` with Triton forward and backward
kernels. CPU uses the original eager expression. Parameter-gradient atomic
reductions can be nondeterministic on CUDA; numerical and predictive validation
remain necessary even when CPU math checks pass.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import torch
import torch.nn.functional as functional
import triton
import triton.language as tl


@triton.jit
def _fused_post_forward_kernel(
    x_ptr,
    r_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    bonus_ptr,
    gamma_ptr,
    beta_ptr,
    output_ptr,
    means_ptr,
    inverses_ptr,
    groups,
    heads,
    eps,
):
    row = tl.program_id(0)
    if row >= groups:
        return

    lane = tl.arange(0, 32)
    out_dtype = x_ptr.dtype.element_ty
    idx = row * 32 + lane
    param_idx = (row % heads) * 32 + lane

    val = tl.load(x_ptr + idx).to(tl.float32)
    r_val = tl.load(r_ptr + idx).to(tl.float32)
    k_val = tl.load(k_ptr + idx).to(tl.float32)
    v_val = tl.load(v_ptr + idx).to(tl.float32)
    g_val = tl.load(g_ptr + idx).to(tl.float32)
    bonus_val = tl.load(bonus_ptr + param_idx).to(tl.float32)
    gamma_val = tl.load(gamma_ptr + param_idx).to(tl.float32)
    beta_val = tl.load(beta_ptr + param_idx).to(tl.float32)

    unrounded_mean = tl.sum(val, axis=0) / 32.0
    delta = val - unrounded_mean
    eps_rounded = tl.full((), eps, dtype=tl.float32).to(out_dtype).to(tl.float32)
    mean = unrounded_mean.to(out_dtype).to(tl.float32)
    var = tl.sum(delta * delta, axis=0) / 32.0
    inv = tl.math.rsqrt(var + eps_rounded).to(out_dtype).to(tl.float32)

    centered = val - mean
    normalized = (centered * inv * gamma_val + beta_val).to(out_dtype).to(tl.float32)
    rb = (r_val * bonus_val).to(out_dtype).to(tl.float32)
    rk = (rb * k_val).to(out_dtype).to(tl.float32)
    inner = tl.sum(rk, axis=0).to(out_dtype).to(tl.float32)
    extra = (inner * v_val).to(out_dtype).to(tl.float32)
    total = (normalized + extra).to(out_dtype).to(tl.float32)
    out_val = (g_val * total).to(out_dtype)

    tl.store(output_ptr + idx, out_val)
    tl.store(means_ptr + row, mean)
    tl.store(inverses_ptr + row, inv)


@triton.jit
def _fused_post_backward_kernel(
    grad_ptr,
    x_ptr,
    r_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    bonus_ptr,
    gamma_ptr,
    beta_ptr,
    means_ptr,
    inverses_ptr,
    dx_ptr,
    dr_ptr,
    dk_ptr,
    dv_ptr,
    dg_ptr,
    dbonus_ptr,
    dgamma_ptr,
    dbeta_ptr,
    groups,
    heads,
):
    row = tl.program_id(0)
    if row >= groups:
        return

    lane = tl.arange(0, 32)
    out_dtype = x_ptr.dtype.element_ty
    idx = row * 32 + lane
    param_idx = (row % heads) * 32 + lane

    grad_val = tl.load(grad_ptr + idx).to(tl.float32)
    x_val = tl.load(x_ptr + idx).to(tl.float32)
    r_val = tl.load(r_ptr + idx).to(tl.float32)
    k_val = tl.load(k_ptr + idx).to(tl.float32)
    v_val = tl.load(v_ptr + idx).to(tl.float32)
    g_val = tl.load(g_ptr + idx).to(tl.float32)
    bonus_val = tl.load(bonus_ptr + param_idx).to(tl.float32)
    gamma_val = tl.load(gamma_ptr + param_idx).to(tl.float32)
    beta_val = tl.load(beta_ptr + param_idx).to(tl.float32)

    mean = tl.load(means_ptr + row)
    inv = tl.load(inverses_ptr + row)

    centered = x_val - mean
    xhat = centered * inv
    normalized = (xhat * gamma_val + beta_val).to(out_dtype).to(tl.float32)
    r_bonus = (r_val * bonus_val).to(out_dtype).to(tl.float32)
    rk = (r_bonus * k_val).to(out_dtype).to(tl.float32)
    inner = tl.sum(rk, axis=0).to(out_dtype).to(tl.float32)
    extra = (inner * v_val).to(out_dtype).to(tl.float32)

    dy = (grad_val * g_val).to(out_dtype).to(tl.float32)
    dg_val = (grad_val * (normalized + extra).to(out_dtype).to(tl.float32)).to(out_dtype)
    dv_val = (dy * inner).to(out_dtype)

    dy_v = (dy * v_val).to(out_dtype).to(tl.float32)
    dinner = tl.sum(dy_v, axis=0).to(out_dtype).to(tl.float32)
    dk_val = (dinner * r_bonus).to(out_dtype)
    d_r_bonus = (dinner * k_val).to(out_dtype).to(tl.float32)
    dr_val = (d_r_bonus * bonus_val).to(out_dtype)
    dbonus_contrib = (d_r_bonus * r_val).to(out_dtype).to(tl.float32)

    dy_x = (dy * x_val).to(out_dtype).to(tl.float32)
    sum1 = tl.sum(dy_x * gamma_val, axis=0)
    sum2 = tl.sum(dy * gamma_val, axis=0)
    c2 = (sum2 * mean - sum1) * inv * inv * inv / 32.0
    c3 = -c2 * mean - sum2 * inv / 32.0
    dx_val = ((inv * gamma_val) * dy + c2 * x_val + c3).to(out_dtype)

    dgamma_contrib = (dy * x_val - dy * mean) * inv

    tl.store(dg_ptr + idx, dg_val)
    tl.store(dv_ptr + idx, dv_val)
    tl.store(dk_ptr + idx, dk_val)
    tl.store(dr_ptr + idx, dr_val)
    tl.store(dx_ptr + idx, dx_val)

    tl.atomic_add(dbonus_ptr + param_idx, dbonus_contrib)
    tl.atomic_add(dgamma_ptr + param_idx, dgamma_contrib)
    tl.atomic_add(dbeta_ptr + param_idx, dy)


def compile_module(device, dtype):
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Fused post supports FP32 and BF16")
    return _fused_post_forward_kernel, _fused_post_backward_kernel


def eager_post(x, r, k, v, gate, bonus, gamma, beta, eps):
    b, t, h, width = x.shape
    normalized = functional.group_norm(x.reshape(b * t, h * width), h, gamma, beta, eps).view(b, t, h * width)
    extra = ((r * bonus * k).sum(-1, keepdim=True) * v).view(b, t, h * width)
    return gate * (normalized + extra)


def _layout(x, r, k, v, gate, bonus, gamma, beta):
    if x.ndim != 4 or x.shape[-1] != 32 or x.numel() == 0:
        raise ValueError("Fused post requires nonempty B,T,H,32 recurrence output")
    b, t, h, width = x.shape
    if any(value.shape != x.shape for value in (r, k, v)) or gate.shape != (b, t, h * width):
        raise ValueError("Recurrence/gate shapes differ")
    if bonus.shape != (1, 1, h, width) or gamma.shape != (h * width,) or beta.shape != gamma.shape:
        raise ValueError("Bonus/normalization parameter shapes differ")
    if any(value.dtype != x.dtype or value.device != x.device for value in (r, k, v, gate, bonus, gamma, beta)):
        raise ValueError("Inputs must share dtype and device")
    return b * t * h, h


class FusedPost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, k, v, gate, bonus, gamma, beta, eps):
        groups, heads = _layout(x, r, k, v, gate, bonus, gamma, beta)
        if not x.is_cuda:
            raise ValueError("Custom fused post requires CUDA")
        if x.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Fused post supports FP32 and BF16")
        values = tuple(value.contiguous() for value in (x, r, k, v, gate, bonus, gamma, beta))
        output = torch.empty_like(values[4])
        means = torch.empty(groups, device=x.device, dtype=torch.float32)
        inverses = torch.empty_like(means)
        _fused_post_forward_kernel[(groups,)](
            *values, output, means, inverses, groups, heads, float(eps)
        )
        ctx.save_for_backward(*values, means, inverses)
        ctx.groups, ctx.heads = groups, heads
        return output

    @staticmethod
    def backward(ctx, gradient):
        values = ctx.saved_tensors[:8]
        means, inverses = ctx.saved_tensors[8:]
        x, r, k, v, gate, bonus, gamma, beta = values
        outputs = tuple(torch.empty_like(value) for value in (x, r, k, v, gate))
        parameter_grads = tuple(
            torch.zeros(value.shape, device=x.device, dtype=torch.float32) for value in (bonus, gamma, beta)
        )
        _fused_post_backward_kernel[(ctx.groups,)](
            gradient.contiguous(), *values, means, inverses, *outputs, *parameter_grads, ctx.groups, ctx.heads
        )
        return (*outputs, *(value.to(x.dtype) for value in parameter_grads), None)


def fused_post(x, r, k, v, gate, bonus, gamma, beta, eps):
    _layout(x, r, k, v, gate, bonus, gamma, beta)
    if x.is_cuda:
        return FusedPost.apply(x, r, k, v, gate, bonus, gamma, beta, eps)
    return eager_post(x, r, k, v, gate, bonus, gamma, beta, eps)


def install_fused_post(model):
    """Replace only the cloned Python mixer's three post-recurrence expressions."""
    installed = []
    for name, mixer in model.named_modules():
        if type(mixer).__name__ != "RWKV7TimeMixer":
            continue
        if isinstance(mixer, torch.jit.ScriptModule):
            raise ValueError("Use the isolated Python model with its own matched control")
        tree = ast.parse(textwrap.dedent(inspect.getsource(type(mixer).forward)))
        method = tree.body[0]
        method.decorator_list = []
        starts = [
            index
            for index, node in enumerate(method.body)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "view"
            and isinstance(node.value.func.value, ast.Call)
            and isinstance(node.value.func.value.func, ast.Attribute)
            and node.value.func.value.func.attr == "out_group_norm"
        ]
        if len(starts) != 1:
            raise ValueError("Expected exactly one original post-recurrence normalization block")
        index = starts[0]
        targets = [
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None
            for node in method.body[index : index + 3]
        ]
        if targets != ["out_BTC", "bonus_BTC", "out_BTC"]:
            raise ValueError("Original post-recurrence block changed")
        replacement = ast.parse(
            """out_BTC = _fused_post(out_BTHK, r_BTHK, k_BTHK, v_BTHK, g_BTC, self.bonus,
    self.out_group_norm.weight, self.out_group_norm.bias, self.out_group_norm.eps)
out_BTC = self.W_o(out_BTC)
"""
        ).body
        method.body[index : index + 3] = replacement
        namespace = {**type(mixer).forward.__globals__, "_fused_post": fused_post}
        exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
        mixer.forward = types.MethodType(namespace[method.name], mixer)
        installed.append(name)
    if not installed:
        raise ValueError("No eligible Python time mixer found")
    return {
        "modules": installed,
        "region": "GroupNorm, bonus reduction, output gate; W_o/dropout remain outside",
        "cuda_backward": "FP32 atomic parameter reductions; nondeterminism must be assessed",
        "cpu": "original eager expression",
        "cuda": "Triton kernel, no compiler-error fallback",
    }


def backward_math(inputs, gradient, eps):
    """CPU coefficient/chain-rule diagnostic against eager autograd."""
    x, r, k, v, gate, bonus, gamma, beta = inputs
    b, t, h, width = x.shape
    cast = lambda value: value.to(x.dtype)
    xfloat = x.float()
    normalized, native_mean, native_inv = torch.ops.aten.native_group_norm.default(
        x.reshape(b * t, h * width), gamma, beta, b * t, h * width, 1, h, eps
    )
    mean = native_mean.float().view(b, t, h, 1)
    inv = native_inv.float().view(b, t, h, 1)
    normalized = normalized.view_as(x)
    inner = (r * bonus * k).sum(-1, keepdim=True)
    extra = inner * v
    dy = (gradient * gate).view_as(x)
    dg = gradient * (normalized + extra).view_as(gate)
    dv = dy * inner
    dinner = (dy * v).sum(-1, keepdim=True)
    dk = dinner * (r * bonus)
    drbonus = dinner * k
    dr = drbonus * bonus
    dbonus = (drbonus * r).sum((0, 1), keepdim=True)
    weighted = dy.float() * gamma.float().view(h, width)
    sum1 = (weighted * xfloat).sum(-1, keepdim=True)
    sum2 = weighted.sum(-1, keepdim=True)
    c2 = (sum2 * mean - sum1) * inv * inv * inv / width
    c3 = -c2 * mean - sum2 * inv / width
    dx = cast((inv * gamma.float().view(h, width)) * dy.float() + c2 * xfloat + c3)
    dgamma = cast(((dy.float() * xfloat - dy.float() * mean) * inv).sum((0, 1)).flatten())
    dbeta = cast(dy.float().sum((0, 1)).flatten())
    return dx, dr, dk, dv, dg, dbonus, dgamma, dbeta
