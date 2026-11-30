"""Forward-only RWKV-7 WKV recurrence for arbitrary sequence length on CUDA in Triton,
with optional per-row state quantization (the fork's int8/int4 card/note state). Inference only (no backward).

Per step (identical to rwkv.model.rwkv_ops.single_timestep / reference_rwkv7, summation order aside):
    x_i   = sum_j S_ij kd_j
    S'_ij = S_ij w_j - x_i a_j kd_j + v_i k_j
    out_i = sum_j S'_ij r_j                 (output always from the unrounded update)
    S     = S if skip_t else Q(S')          (Q = per-row symmetric abs-max rounding when bits > 0)

Registered as torch.ops.compress.wkv_q(r, k, v, w, a, kd, skip, bits) -> out; the schema is always defined
(so the TorchScript model compiles on CPU too), the CUDA implementation only by register_cuda().
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_defined = False
_registered_cuda = False


@triton.jit
def _wkv_q_kernel(
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    out_ptr,
    B,
    T,
    H,
    BITS: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H
    h = bh - b * H

    offs = tl.arange(0, 32)
    S = tl.zeros((32, 32), dtype=tl.float32)

    stride = H * 32
    base = (b * T * H + h) * 32 + offs
    qmax = 127.0 if BITS == 8 else 7.0

    for t in range(T):
        off = base + t * stride
        r_vec = tl.load(r_ptr + off)
        k_vec = tl.load(k_ptr + off)
        v_vec = tl.load(v_ptr + off)
        w_vec = tl.load(w_ptr + off)
        a_vec = tl.load(a_ptr + off)
        kd_vec = tl.load(kd_ptr + off)
        skip_t = tl.load(skip_ptr + b * T + t) != 0

        x = tl.sum(S * kd_vec[None, :], axis=1)
        N = S * w_vec[None, :] - x[:, None] * (a_vec * kd_vec)[None, :] + v_vec[:, None] * k_vec[None, :]
        o = tl.sum(N * r_vec[None, :], axis=1)
        tl.store(out_ptr + off, o)

        if BITS > 0:
            m = tl.max(tl.abs(N), axis=1)
            scale = m / qmax
            scale = tl.where(scale > 0.0, scale, 1.0)
            q = tl.extra.cuda.libdevice.rint(N / scale[:, None])
            q = tl.clamp(q, -qmax, qmax) * scale[:, None]
            S = tl.where(skip_t, S, q)
        else:
            S = tl.where(skip_t, S, N)


def define():
    """Define the op schema (idempotent). Needed before the patched TorchScript model is built."""
    global _defined
    if _defined:
        return
    try:
        torch.ops.compress.wkv_q  # already defined in this process
    except (AttributeError, RuntimeError):
        torch.library.define(
            "compress::wkv_q",
            "(Tensor r, Tensor k, Tensor v, Tensor w, Tensor a, Tensor kd, Tensor skip, int bits) -> Tensor",
        )
    _defined = True


def _forward(r, k, v, w, a, kd, skip, bits):
    B, T, H, K = r.shape
    if K != 32:
        raise ValueError("head size must be 32")
    tensors = [x.float().contiguous() for x in (r, k, v, w, a, kd)]
    skip_u8 = skip.to(torch.uint8).contiguous()
    out = torch.empty_like(tensors[0])
    if B * H == 0 or T == 0:
        return out
    _wkv_q_kernel[(B * H,)](*tensors, skip_u8, out, B, T, H, BITS=int(bits))
    return out


def register_cuda():
    global _registered_cuda
    define()
    if _registered_cuda:
        return
    torch.library.impl("compress::wkv_q", "CUDA", _forward)
    _registered_cuda = True


def self_test(device="cuda", seed=0):
    """Compare against the float32 reference recurrence on random inputs incl. skips; returns max abs errors."""
    from rwkv.model.rwkv_ops import single_timestep

    g = torch.Generator().manual_seed(seed)
    B, T, H, K = 3, 300, 4, 32
    r, k, v, a, kd = (torch.randn(B, T, H, K, generator=g) * 0.3 for _ in range(5))
    kd = torch.nn.functional.normalize(kd, dim=-1)
    a = torch.sigmoid(a)
    w = torch.exp(-torch.exp(-0.5 - torch.rand(B, T, H, K, generator=g)))
    skip = torch.rand(B, T, generator=g) < 0.3
    results = {}
    for bits in (0, 8, 4):
        state = torch.zeros(B, H, K, K, dtype=torch.float32)
        ref = torch.empty(B, T, H, K, dtype=torch.float32)
        for t in range(T):
            o, nxt = single_timestep(r[:, t], k[:, t] * a[:, t], v[:, t], w[:, t], a[:, t], kd[:, t], state)
            ref[:, t] = o
            if bits:
                qmax = 127.0 if bits == 8 else 7.0
                scale = nxt.abs().amax(-1, keepdim=True) / qmax
                scale = torch.where(scale > 0, scale, torch.ones_like(scale))
                nxt = torch.clamp(torch.round(nxt / scale), -qmax, qmax) * scale
            state = torch.where(skip[:, t, None, None, None], state, nxt)
        got = torch.ops.compress.wkv_q(*(x.to(device) for x in (r, k * a, v, w, a, kd)), skip.to(device), bits).cpu()
        results[bits] = float((got - ref).abs().max())
    return results
