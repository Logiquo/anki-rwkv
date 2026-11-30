"""F08 opt-in masked loss reductions in Triton (replaces `scripts/kernels/rwkv_masked_means.cu`).

Seven FP32 per-position losses feed nine means. Original loss creation, objective
weights, binary predictions, label counts and finite-value checks are retained.
CUDA uses fixed partial/final Triton reductions with no global atomics.
CPU exercises the analytic custom backward with the original eager reductions.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import torch
import triton
import triton.language as tl

FIELDS = (
    "ahead_avg",
    "ahead_raw_avg",
    "immediate_avg",
    "w_avg",
    "ahead_logits_mag_avg",
    "ahead_logits_diff_avg",
    "ahead_equalize_avg",
    "ahead_raw_equalize_avg",
    "immediate_binary_equalize_avg",
)
PAIRS = ((0, 0), (1, 0), (2, 1), (3, 0), (4, 0), (5, 0), (0, 2), (1, 2), (6, 3))
BLOCK_SIZE = 256


@triton.jit
def _masked_partial_kernel(
    curve_ptr,
    raw_ptr,
    ratings_ptr,
    kl_ptr,
    magnitude_ptr,
    difference_ptr,
    binary_ptr,
    ahead_ptr,
    immediate_ptr,
    equal_ahead_ptr,
    equal_immediate_ptr,
    partials_ptr,
    n,
    chunks,
    BLOCK_SIZE: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    field = tl.program_id(1)
    offs = chunk_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    if field == 0:
        val = tl.load(curve_ptr + offs, mask=mask, other=0.0) * tl.load(ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 1:
        val = tl.load(raw_ptr + offs, mask=mask, other=0.0) * tl.load(ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 2:
        val = tl.load(ratings_ptr + offs, mask=mask, other=0.0) * tl.load(immediate_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 3:
        val = tl.load(kl_ptr + offs, mask=mask, other=0.0) * tl.load(ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 4:
        val = tl.load(magnitude_ptr + offs, mask=mask, other=0.0) * tl.load(ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 5:
        val = tl.load(difference_ptr + offs, mask=mask, other=0.0) * tl.load(ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 6:
        val = tl.load(curve_ptr + offs, mask=mask, other=0.0) * tl.load(equal_ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 7:
        val = tl.load(raw_ptr + offs, mask=mask, other=0.0) * tl.load(equal_ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 8:
        val = tl.load(binary_ptr + offs, mask=mask, other=0.0) * tl.load(equal_immediate_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 9:
        val = tl.load(ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 10:
        val = tl.load(immediate_ptr + offs, mask=mask, other=0).to(tl.float32)
    elif field == 11:
        val = tl.load(equal_ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    else:
        val = tl.load(equal_immediate_ptr + offs, mask=mask, other=0).to(tl.float32)

    tl.store(partials_ptr + field * chunks + chunk_id, tl.sum(val, axis=0))


@triton.jit
def _masked_finish_kernel(partials_ptr, output_ptr, chunks, BLOCK_SIZE: tl.constexpr):
    field = tl.program_id(0)
    count_field = 10 if field == 2 else (11 if (field == 6 or field == 7) else (12 if field == 8 else 9))

    num_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    den_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    offs_base = tl.arange(0, BLOCK_SIZE)

    for start in range(0, chunks, BLOCK_SIZE):
        offs = start + offs_base
        mask = offs < chunks
        num_acc += tl.load(partials_ptr + field * chunks + offs, mask=mask, other=0.0)
        if field < 9:
            den_acc += tl.load(partials_ptr + count_field * chunks + offs, mask=mask, other=0.0)

    numerator = tl.sum(num_acc, axis=0)
    denominator = tl.sum(den_acc, axis=0)
    out_val = numerator / (1e-8 + denominator) if field < 9 else numerator
    tl.store(output_ptr + field, out_val)


@triton.jit
def _masked_backward_kernel(
    grad_ptr,
    ahead_ptr,
    immediate_ptr,
    equal_ahead_ptr,
    equal_immediate_ptr,
    output_ptr,
    dcurve_ptr,
    draw_ptr,
    dratings_ptr,
    dkl_ptr,
    dmagnitude_ptr,
    ddifference_ptr,
    dbinary_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    da = 1e-8 + tl.load(output_ptr + 9)
    di = 1e-8 + tl.load(output_ptr + 10)
    dea = 1e-8 + tl.load(output_ptr + 11)
    dei = 1e-8 + tl.load(output_ptr + 12)

    g0 = tl.load(grad_ptr + 0) / da
    g1 = tl.load(grad_ptr + 1) / da
    g2 = tl.load(grad_ptr + 2) / di
    g3 = tl.load(grad_ptr + 3) / da
    g4 = tl.load(grad_ptr + 4) / da
    g5 = tl.load(grad_ptr + 5) / da
    g6 = tl.load(grad_ptr + 6) / dea
    g7 = tl.load(grad_ptr + 7) / dea
    g8 = tl.load(grad_ptr + 8) / dei

    m_a = tl.load(ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    m_i = tl.load(immediate_ptr + offs, mask=mask, other=0).to(tl.float32)
    m_ea = tl.load(equal_ahead_ptr + offs, mask=mask, other=0).to(tl.float32)
    m_ei = tl.load(equal_immediate_ptr + offs, mask=mask, other=0).to(tl.float32)

    tl.store(dcurve_ptr + offs, g0 * m_a + g6 * m_ea, mask=mask)
    tl.store(draw_ptr + offs, g1 * m_a + g7 * m_ea, mask=mask)
    tl.store(dratings_ptr + offs, g2 * m_i, mask=mask)
    tl.store(dkl_ptr + offs, g3 * m_a, mask=mask)
    tl.store(dmagnitude_ptr + offs, g4 * m_a, mask=mask)
    tl.store(ddifference_ptr + offs, g5 * m_a, mask=mask)
    tl.store(dbinary_ptr + offs, g8 * m_ei, mask=mask)


def _layout(losses, masks):
    source = losses[0]
    if source.dtype != torch.float32 or source.numel() == 0 or source.numel() > 2**24:
        raise ValueError("Masked means require nonempty FP32 losses with at most 2^24 positions")
    if any(value.shape != source.shape or value.dtype != source.dtype or value.device != source.device for value in losses):
        raise ValueError("All seven per-position losses must share shape, dtype and device")
    if any(
        value.shape != source.shape
        or value.device != source.device
        or value.dtype not in (torch.int32, torch.int64, torch.bool)
        for value in masks
    ):
        raise ValueError("Four binary masks must match the loss shape/device and use integer or bool dtype")
    return source.numel()


def eager_means(losses, masks):
    return torch.stack([(losses[index] * masks[mask]).sum() / (1e-8 + masks[mask].sum()) for index, mask in PAIRS])


def compile_module(device):
    return _masked_partial_kernel, _masked_finish_kernel, _masked_backward_kernel


class MaskedMeans(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *values):
        losses, masks = values[:7], values[7:]
        n = _layout(losses, masks)
        masks = tuple(value.to(torch.int32).contiguous() for value in masks)
        source = losses[0]
        if source.is_cuda:
            chunks = triton.cdiv(n, BLOCK_SIZE)
            partials = torch.empty(13, chunks, device=source.device, dtype=torch.float32)
            output = torch.empty(13, device=source.device, dtype=torch.float32)
            contig_losses = tuple(value.contiguous() for value in losses)
            _masked_partial_kernel[(chunks, 13)](
                *contig_losses, *masks, partials, n, chunks, BLOCK_SIZE=BLOCK_SIZE
            )
            _masked_finish_kernel[(13,)](partials, output, chunks, BLOCK_SIZE=BLOCK_SIZE)
        else:
            output = torch.cat((eager_means(losses, masks), torch.stack([value.sum().float() for value in masks])))
        ctx.save_for_backward(*masks, output)
        ctx.shape, ctx.n = source.shape, n
        return output[:9]

    @staticmethod
    def backward(ctx, gradient):
        masks, output = ctx.saved_tensors[:4], ctx.saved_tensors[4]
        if gradient.is_cuda:
            gradients = tuple(torch.empty(ctx.shape, device=gradient.device, dtype=torch.float32) for _ in range(7))
            _masked_backward_kernel[(triton.cdiv(ctx.n, BLOCK_SIZE),)](
                gradient.contiguous(), *masks, output, *gradients, ctx.n, BLOCK_SIZE=BLOCK_SIZE
            )
        else:
            contributions = [[] for _ in range(7)]
            for field, (index, mask) in enumerate(PAIRS):
                contributions[index].append((gradient[field] / (1e-8 + output[9 + mask])) * masks[mask])
            gradients = tuple(sum(parts) for parts in contributions)
        return (*gradients, None, None, None, None)


def masked_means(*values):
    if len(values) != 11:
        raise ValueError("Expected seven losses and four masks")
    return MaskedMeans.apply(*values)


def install_fused_loss(model):
    """Bind a rewritten original loss method only on an isolated Python model."""
    if isinstance(model, torch.jit.ScriptModule):
        raise ValueError("Use a Python model with its own matched control")
    tree = ast.parse(textwrap.dedent(inspect.getsource(type(model)._get_loss)))
    method = tree.body[0]
    method.decorator_list = []
    found = []
    retained = []
    for node in method.body:
        target = (
            node.targets[0].id
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            else None
        )
        if target in FIELDS:
            found.append(target)
        else:
            retained.append(node)
    if set(found) != set(FIELDS) or len(found) != 9:
        raise ValueError("Expected the original nine masked averages exactly once")
    insert = [
        index
        for index, node in enumerate(retained)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "loss_avg"
    ]
    if len(insert) != 1:
        raise ValueError("Original composite objective changed")
    replacement = ast.parse(
        ", ".join(FIELDS)
        + " = _masked_means(curve_loss, curve_raw_loss, p_loss, w_loss, "
        "ahead_logits_mag_loss, ahead_logits_diff_loss, p_binary_loss, ahead_mask, immediate_mask, "
        "ahead_equalize_mask, immediate_equalize_mask).unbind()\n"
    ).body
    retained[insert[0] : insert[0]] = replacement
    method.body = retained
    namespace = {**type(model)._get_loss.__globals__, "_masked_means": masked_means}
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    model._get_loss = types.MethodType(namespace[method.name], model)
    return {
        "means": list(FIELDS),
        "cuda": "fixed partial/final FP32 Triton reductions and one backward kernel; no global atomics",
        "cpu": "original means with analytic custom backward",
        "preserved": "loss creation, objective weights, detached reports, label counts, binary predictions and finite checks",
        "scope": "does not fuse BCE/CE/regularizer creation or hierarchy gather/cat",
    }
