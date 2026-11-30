"""Triton implementation of the RWKV-7 WKV recurrence (forward, backward, and time-parallel scan).

Replaces the custom CUDA C++ extension (`rwkv/model/csrc/cuda/*.cu`) and NVRTC/CuPy
kernels with pure Triton kernels supporting head sizes K in {16, 32}, checkpoint tiles
in {8, 16, 32}, dtypes {float32, bfloat16, float16}, and both sequential and
time-parallel execution for long sequences.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_library = None
_checkpoint_length = 32
BASE_COARSE_FORWARD = 512
BASE_COARSE_BACKWARD = 128
SCAN_COARSE = 5


def set_checkpoint_length(length: int = 32) -> None:
    """Select recomputation checkpoint tile size (8, 16, or 32)."""
    global _checkpoint_length
    if length not in (8, 16, 32):
        raise ValueError("Triton WKV checkpoint length must be 8, 16, or 32")
    _checkpoint_length = int(length)


def get_checkpoint_length() -> int:
    return _checkpoint_length


@triton.jit
def _wkv_forward_kernel(
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    out_ptr,
    ckpt_ptr,
    B,
    T,
    H,
    L,
    K: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    offs_k = tl.arange(0, K)
    state = tl.zeros((K, K), dtype=tl.float32)

    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K
    ckpt_base = ((b * L * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    ckpt_stride_l = H * K * K

    for t in range(T):
        if t % CHUNK_LEN == 0:
            l = t // CHUNK_LEN
            tl.store(ckpt_ptr + ckpt_base + l * ckpt_stride_l, state)

        vec_off = base_vec + t * stride_t
        r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
        k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
        v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
        w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
        a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
        kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
        skip = tl.load(skip_ptr + b * T + t) != 0

        state_k_dot = tl.sum(state * kd_vec[None, :], axis=1)
        new_state = (
            state * w_vec[None, :]
            - state_k_dot[:, None] * (a_vec * kd_vec)[None, :]
            + v_vec[:, None] * k_vec[None, :]
        )
        out_vec = tl.sum(new_state * r_vec[None, :], axis=1)
        tl.store(out_ptr + vec_off, out_vec.to(out_ptr.dtype.element_ty))

        state = tl.where(skip, state, new_state)


@triton.jit
def _wkv_forward_with_state_kernel(
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    state0_ptr,
    out_ptr,
    ckpt_ptr,
    final_ptr,
    B,
    T,
    H,
    L,
    K: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    offs_k = tl.arange(0, K)
    st_off = ((b * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    state = tl.load(state0_ptr + st_off).to(tl.float32)

    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K
    ckpt_base = ((b * L * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    ckpt_stride_l = H * K * K

    for t in range(T):
        if t % CHUNK_LEN == 0:
            l = t // CHUNK_LEN
            tl.store(ckpt_ptr + ckpt_base + l * ckpt_stride_l, state)

        vec_off = base_vec + t * stride_t
        r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
        k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
        v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
        w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
        a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
        kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
        skip = tl.load(skip_ptr + b * T + t) != 0

        state_k_dot = tl.sum(state * kd_vec[None, :], axis=1)
        new_state = (
            state * w_vec[None, :]
            - state_k_dot[:, None] * (a_vec * kd_vec)[None, :]
            + v_vec[:, None] * k_vec[None, :]
        )
        out_vec = tl.sum(new_state * r_vec[None, :], axis=1)
        tl.store(out_ptr + vec_off, out_vec.to(out_ptr.dtype.element_ty))

        state = tl.where(skip, state, new_state)

    tl.store(final_ptr + st_off, state)


@triton.jit
def _wkv_backward_kernel(
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    grad_ptr,
    ckpt_ptr,
    buf_s_ptr,
    buf_p_ptr,
    dr_ptr,
    dk_ptr,
    dv_ptr,
    dw_ptr,
    da_ptr,
    dkd_ptr,
    B,
    T,
    H,
    L,
    K: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    offs_k = tl.arange(0, K)
    eye = (offs_k[:, None] == offs_k[None, :]).to(tl.float32)

    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K
    ckpt_base = ((b * L * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    ckpt_stride_l = H * K * K

    bh = b * H + h
    buf_base = (bh * CHUNK_LEN * K * K) + offs_k[:, None] * K + offs_k[None, :]
    buf_stride_c = K * K

    zero_vec = tl.zeros((K,), dtype=tl.float32)
    tl.store(da_ptr + base_vec, zero_vec.to(da_ptr.dtype.element_ty))
    tl.store(dkd_ptr + base_vec, zero_vec.to(dkd_ptr.dtype.element_ty))

    dS_contrib = tl.zeros((K, K), dtype=tl.float32)

    for l_rev in range(L):
        l = L - 1 - l_rev
        state = tl.load(ckpt_ptr + ckpt_base + l * ckpt_stride_l)

        # Forward recomputation across the checkpoint tile
        t_start = l * CHUNK_LEN
        t_end = tl.minimum(T, t_start + CHUNK_LEN)
        tile_len = t_end - t_start

        for c in range(tile_len):
            t = t_start + c
            vec_off = base_vec + t * stride_t
            tl.store(buf_p_ptr + buf_base + c * buf_stride_c, state)

            k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
            v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
            w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
            a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
            kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
            skip = tl.load(skip_ptr + b * T + t) != 0

            state_k_dot = tl.sum(state * kd_vec[None, :], axis=1)
            new_state = (
                state * w_vec[None, :]
                - state_k_dot[:, None] * (a_vec * kd_vec)[None, :]
                + v_vec[:, None] * k_vec[None, :]
            )
            tl.store(buf_s_ptr + buf_base + c * buf_stride_c, new_state)
            state = tl.where(skip, state, new_state)

        # Reverse pass through the tile
        for c_rev in range(tile_len):
            c = tile_len - 1 - c_rev
            t = t_start + c
            vec_off = base_vec + t * stride_t

            S = tl.load(buf_s_ptr + buf_base + c * buf_stride_c)
            S_prev = tl.load(buf_p_ptr + buf_base + c * buf_stride_c)

            r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
            k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
            v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
            w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
            a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
            kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
            grad_vec = tl.load(grad_ptr + vec_off).to(tl.float32)
            skip = tl.load(skip_ptr + b * T + t) != 0

            dS = grad_vec[:, None] * r_vec[None, :]
            dS = tl.where(skip, dS, dS + dS_contrib)
            dS_contrib = tl.where(skip, dS_contrib, tl.zeros((K, K), dtype=tl.float32))

            dS_decay = dS * w_vec[None, :]
            dS_remove_vec = tl.sum(dS * (a_vec * kd_vec)[None, :], axis=1)

            # G = S_prev^T @ dS
            G = tl.dot(tl.trans(S_prev), dS, input_precision="ieee")
            dw_vec = tl.sum(G * eye, axis=1)
            tl.store(dw_ptr + vec_off, dw_vec)

            dr_vec = tl.sum(S * grad_vec[:, None], axis=0)
            dv_vec = tl.sum(dS * k_vec[None, :], axis=1)
            dk_vec = tl.sum(dS * v_vec[:, None], axis=0)
            tl.store(dr_ptr + vec_off, dr_vec.to(dr_ptr.dtype.element_ty))
            tl.store(dv_ptr + vec_off, dv_vec.to(dv_ptr.dtype.element_ty))
            tl.store(dk_ptr + vec_off, dk_vec.to(dk_ptr.dtype.element_ty))

            G_T_kd = tl.sum(G * kd_vec[:, None], axis=0)
            da_vec = -G_T_kd * kd_vec
            dkd_t1 = -tl.sum(G * (a_vec * kd_vec)[None, :], axis=1)
            dkd_t2 = -a_vec * G_T_kd
            dkd_vec = dkd_t1 + dkd_t2
            tl.store(da_ptr + vec_off, da_vec.to(da_ptr.dtype.element_ty))
            tl.store(dkd_ptr + vec_off, dkd_vec.to(dkd_ptr.dtype.element_ty))

            dS_contrib = dS_contrib + dS_decay - dS_remove_vec[:, None] * kd_vec[None, :]


@triton.jit
def _wkv_forward_time_parallel_base_kernel(
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    partial_mul_ptr,
    partial_add_ptr,
    B,
    T,
    H,
    COARSE,
    M,
    K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    chunk_i = tl.program_id(2)

    offs_k = tl.arange(0, K)
    mul_mat = (offs_k[:, None] == offs_k[None, :]).to(tl.float32)
    add_mat = tl.zeros((K, K), dtype=tl.float32)

    start_t = chunk_i * COARSE
    end_t = tl.minimum(T, (chunk_i + 1) * COARSE)
    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K

    for t in range(start_t, end_t):
        skip = tl.load(skip_ptr + b * T + t) != 0
        if not skip:
            vec_off = base_vec + t * stride_t
            k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
            v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
            w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
            a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
            kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
            akd = a_vec * kd_vec

            mul_dot = tl.sum(mul_mat * kd_vec[None, :], axis=1)
            mul_mat = mul_mat * w_vec[None, :] - mul_dot[:, None] * akd[None, :]

            add_dot = tl.sum(add_mat * kd_vec[None, :], axis=1)
            add_mat = add_mat * w_vec[None, :] - add_dot[:, None] * akd[None, :] + v_vec[:, None] * k_vec[None, :]

    out_off = (((b * M + chunk_i) * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    tl.store(partial_mul_ptr + out_off, mul_mat)
    tl.store(partial_add_ptr + out_off, add_mat)


@triton.jit
def _wkv_forward_time_parallel_final_kernel(
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    out_ptr,
    partial_add_ptr,
    ckpt_ptr,
    B,
    T,
    H,
    COARSE,
    M,
    L,
    K: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    chunk_i = tl.program_id(2)

    offs_k = tl.arange(0, K)
    start_t = chunk_i * COARSE
    end_t = tl.minimum(T, (chunk_i + 1) * COARSE)

    if chunk_i > 0:
        in_off = (((b * M + (chunk_i - 1)) * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
        state = tl.load(partial_add_ptr + in_off)
    else:
        state = tl.zeros((K, K), dtype=tl.float32)

    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K
    ckpt_base = ((b * L * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    ckpt_stride_l = H * K * K

    for t in range(start_t, end_t):
        if t % CHUNK_LEN == 0:
            tl.store(ckpt_ptr + ckpt_base + (t // CHUNK_LEN) * ckpt_stride_l, state)

        vec_off = base_vec + t * stride_t
        r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
        k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
        v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
        w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
        a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
        kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
        skip = tl.load(skip_ptr + b * T + t) != 0

        state_k_dot = tl.sum(state * kd_vec[None, :], axis=1)
        new_state = (
            state * w_vec[None, :]
            - state_k_dot[:, None] * (a_vec * kd_vec)[None, :]
            + v_vec[:, None] * k_vec[None, :]
        )
        out_vec = tl.sum(new_state * r_vec[None, :], axis=1)
        tl.store(out_ptr + vec_off, out_vec.to(out_ptr.dtype.element_ty))

        state = tl.where(skip, state, new_state)


@triton.jit
def _wkv_forward_time_parallel_final_with_state_kernel(
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    state0_ptr,
    out_ptr,
    partial_add_ptr,
    ckpt_ptr,
    B,
    T,
    H,
    COARSE,
    M,
    L,
    K: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    chunk_i = tl.program_id(2)

    offs_k = tl.arange(0, K)
    start_t = chunk_i * COARSE
    end_t = tl.minimum(T, (chunk_i + 1) * COARSE)

    if chunk_i > 0:
        in_off = (((b * M + (chunk_i - 1)) * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
        state = tl.load(partial_add_ptr + in_off)
    else:
        st_off = ((b * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
        state = tl.load(state0_ptr + st_off).to(tl.float32)

    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K
    ckpt_base = ((b * L * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    ckpt_stride_l = H * K * K

    for t in range(start_t, end_t):
        if t % CHUNK_LEN == 0:
            tl.store(ckpt_ptr + ckpt_base + (t // CHUNK_LEN) * ckpt_stride_l, state)

        vec_off = base_vec + t * stride_t
        r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
        k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
        v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
        w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
        a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
        kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
        skip = tl.load(skip_ptr + b * T + t) != 0

        state_k_dot = tl.sum(state * kd_vec[None, :], axis=1)
        new_state = (
            state * w_vec[None, :]
            - state_k_dot[:, None] * (a_vec * kd_vec)[None, :]
            + v_vec[:, None] * k_vec[None, :]
        )
        out_vec = tl.sum(new_state * r_vec[None, :], axis=1)
        tl.store(out_ptr + vec_off, out_vec.to(out_ptr.dtype.element_ty))

        state = tl.where(skip, state, new_state)


@triton.jit
def _wkv_backward_time_parallel_base_kernel(
    grad_ptr,
    r_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    partial_mul_ptr,
    partial_add_ptr,
    B,
    T,
    H,
    COARSE,
    M,
    K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    chunk_i = tl.program_id(2)

    offs_k = tl.arange(0, K)
    mul_mat = (offs_k[:, None] == offs_k[None, :]).to(tl.float32)
    add_mat = tl.zeros((K, K), dtype=tl.float32)

    end_t = chunk_i * COARSE
    start_t = tl.minimum(T - 1, (chunk_i + 1) * COARSE - 1)
    n_steps = start_t - end_t + 1
    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K

    for step in range(n_steps):
        t = start_t - step
        vec_off = base_vec + t * stride_t
        skip = tl.load(skip_ptr + b * T + t) != 0
        grad_vec = tl.load(grad_ptr + vec_off).to(tl.float32)
        r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
        w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
        a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
        kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
        akd = a_vec * kd_vec

        gr = grad_vec[:, None] * r_vec[None, :]
        if not skip:
            mul_dot = tl.sum(mul_mat * akd[None, :], axis=1)
            mul_mat = mul_mat * w_vec[None, :] - mul_dot[:, None] * kd_vec[None, :]

            add_mat = add_mat + gr
            add_dot = tl.sum(add_mat * akd[None, :], axis=1)
            add_mat = add_mat * w_vec[None, :] - add_dot[:, None] * kd_vec[None, :]
        else:
            gr_dot = tl.sum(gr * akd[None, :], axis=1)
            in_grad = gr * w_vec[None, :] - gr_dot[:, None] * kd_vec[None, :]
            add_mat = add_mat + in_grad

    out_off = (((b * M + chunk_i) * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    tl.store(partial_mul_ptr + out_off, mul_mat)
    tl.store(partial_add_ptr + out_off, add_mat)


@triton.jit
def _wkv_backward_time_parallel_final_kernel(
    grad_ptr,
    r_ptr,
    k_ptr,
    v_ptr,
    w_ptr,
    a_ptr,
    kd_ptr,
    skip_ptr,
    partial_add_ptr,
    ckpt_ptr,
    buf_s_ptr,
    buf_p_ptr,
    dr_ptr,
    dk_ptr,
    dv_ptr,
    dw_ptr,
    da_ptr,
    dkd_ptr,
    B,
    T,
    H,
    COARSE,
    M,
    L,
    K: tl.constexpr,
    CHUNK_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    coarse_i = tl.program_id(2)

    offs_k = tl.arange(0, K)
    eye = (offs_k[:, None] == offs_k[None, :]).to(tl.float32)

    end_t = coarse_i * COARSE
    start_t = tl.minimum(T - 1, (coarse_i + 1) * COARSE - 1)
    base_vec = (b * T * H + h) * K + offs_k
    stride_t = H * K
    ckpt_base = ((b * L * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
    ckpt_stride_l = H * K * K

    bhm = (b * H + h) * M + coarse_i
    buf_base = (bhm * CHUNK_LEN * K * K) + offs_k[:, None] * K + offs_k[None, :]
    buf_stride_c = K * K

    if end_t == 0:
        zero_vec = tl.zeros((K,), dtype=tl.float32)
        tl.store(da_ptr + base_vec, zero_vec.to(da_ptr.dtype.element_ty))
        tl.store(dkd_ptr + base_vec, zero_vec.to(dkd_ptr.dtype.element_ty))

    if start_t < T - 1:
        in_off = (((b * M + (coarse_i + 1)) * H + h) * K + offs_k[:, None]) * K + offs_k[None, :]
        dS_contrib = tl.load(partial_add_ptr + in_off)
    else:
        dS_contrib = tl.zeros((K, K), dtype=tl.float32)

    ckpt_start = start_t // CHUNK_LEN
    ckpt_end = end_t // CHUNK_LEN
    n_ckpts = ckpt_start - ckpt_end + 1

    for l_rev in range(n_ckpts):
        l = ckpt_start - l_rev
        state = tl.load(ckpt_ptr + ckpt_base + l * ckpt_stride_l)
        t_start = l * CHUNK_LEN
        t_end = tl.minimum(T, t_start + CHUNK_LEN)
        tile_len = t_end - t_start

        for c in range(tile_len):
            t = t_start + c
            vec_off = base_vec + t * stride_t
            tl.store(buf_p_ptr + buf_base + c * buf_stride_c, state)

            k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
            v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
            w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
            a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
            kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
            skip = tl.load(skip_ptr + b * T + t) != 0

            state_k_dot = tl.sum(state * kd_vec[None, :], axis=1)
            new_state = (
                state * w_vec[None, :]
                - state_k_dot[:, None] * (a_vec * kd_vec)[None, :]
                + v_vec[:, None] * k_vec[None, :]
            )
            tl.store(buf_s_ptr + buf_base + c * buf_stride_c, new_state)
            state = tl.where(skip, state, new_state)

        for c_rev in range(tile_len):
            c = tile_len - 1 - c_rev
            t = t_start + c
            vec_off = base_vec + t * stride_t

            S = tl.load(buf_s_ptr + buf_base + c * buf_stride_c)
            S_prev = tl.load(buf_p_ptr + buf_base + c * buf_stride_c)

            r_vec = tl.load(r_ptr + vec_off).to(tl.float32)
            k_vec = tl.load(k_ptr + vec_off).to(tl.float32)
            v_vec = tl.load(v_ptr + vec_off).to(tl.float32)
            w_vec = tl.load(w_ptr + vec_off).to(tl.float32)
            a_vec = tl.load(a_ptr + vec_off).to(tl.float32)
            kd_vec = tl.load(kd_ptr + vec_off).to(tl.float32)
            grad_vec = tl.load(grad_ptr + vec_off).to(tl.float32)
            skip = tl.load(skip_ptr + b * T + t) != 0

            dS = grad_vec[:, None] * r_vec[None, :]
            dS = tl.where(skip, dS, dS + dS_contrib)
            dS_contrib = tl.where(skip, dS_contrib, tl.zeros((K, K), dtype=tl.float32))

            dS_decay = dS * w_vec[None, :]
            dS_remove_vec = tl.sum(dS * (a_vec * kd_vec)[None, :], axis=1)

            G = tl.dot(tl.trans(S_prev), dS, input_precision="ieee")
            dw_vec = tl.sum(G * eye, axis=1)
            tl.store(dw_ptr + vec_off, dw_vec)

            dr_vec = tl.sum(S * grad_vec[:, None], axis=0)
            dv_vec = tl.sum(dS * k_vec[None, :], axis=1)
            dk_vec = tl.sum(dS * v_vec[:, None], axis=0)
            tl.store(dr_ptr + vec_off, dr_vec.to(dr_ptr.dtype.element_ty))
            tl.store(dv_ptr + vec_off, dv_vec.to(dv_ptr.dtype.element_ty))
            tl.store(dk_ptr + vec_off, dk_vec.to(dk_ptr.dtype.element_ty))

            G_T_kd = tl.sum(G * kd_vec[:, None], axis=0)
            da_vec = -G_T_kd * kd_vec
            dkd_t1 = -tl.sum(G * (a_vec * kd_vec)[None, :], axis=1)
            dkd_t2 = -a_vec * G_T_kd
            dkd_vec = dkd_t1 + dkd_t2
            tl.store(da_ptr + vec_off, da_vec.to(da_ptr.dtype.element_ty))
            tl.store(dkd_ptr + vec_off, dkd_vec.to(dkd_ptr.dtype.element_ty))

            dS_contrib = dS_contrib + dS_decay - dS_remove_vec[:, None] * kd_vec[None, :]


@triton.jit
def _rwkv7_scan_kernel(
    in_mul_ptr,
    in_add_ptr,
    partial_mul_ptr,
    partial_add_ptr,
    B,
    H,
    COARSE,
    N,
    M,
    K: tl.constexpr,
    FORWARD: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    chunk_i = tl.program_id(2)

    offs_k = tl.arange(0, K)
    mat_off = offs_k[:, None] * K + offs_k[None, :]

    if FORWARD:
        start_t = chunk_i * COARSE
        end_t = tl.minimum(N - 1, (chunk_i + 1) * COARSE - 1)
        steps = end_t - start_t
    else:
        start_t = tl.minimum(N - 1, (chunk_i + 1) * COARSE - 1)
        end_t = chunk_i * COARSE
        steps = start_t - end_t

    start_off = (((b * N + start_t) * H + h) * K * K) + mat_off
    mul_a = tl.load(in_mul_ptr + start_off)
    add_a = tl.load(in_add_ptr + start_off)

    for s in range(steps):
        t = start_t + 1 + s if FORWARD else start_t - 1 - s
        cur_off = (((b * N + t) * H + h) * K * K) + mat_off
        mul_b = tl.load(in_mul_ptr + cur_off)
        t_add = tl.load(in_add_ptr + cur_off)

        mul_a = tl.dot(mul_a, mul_b, input_precision="ieee")
        add_a = tl.dot(add_a, mul_b, input_precision="ieee") + t_add

        tl.store(in_mul_ptr + cur_off, mul_a)
        tl.store(in_add_ptr + cur_off, add_a)

    part_off = (((b * M + chunk_i) * H + h) * K * K) + mat_off
    tl.store(partial_mul_ptr + part_off, mul_a)
    tl.store(partial_add_ptr + part_off, add_a)


@triton.jit
def _rwkv7_add_kernel(
    partial_add_ptr,
    out_mul_ptr,
    out_add_ptr,
    B,
    H,
    PARTIAL_FACTOR,
    M,
    N,
    K: tl.constexpr,
    FORWARD: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.program_id(2)

    if FORWARD:
        partial_i = (t // PARTIAL_FACTOR) - 1
        valid = partial_i >= 0
    else:
        partial_i = (t // PARTIAL_FACTOR) + 1
        valid = partial_i < M

    if not valid:
        return

    offs_k = tl.arange(0, K)
    mat_off = offs_k[:, None] * K + offs_k[None, :]
    part_off = (((b * M + partial_i) * H + h) * K * K) + mat_off
    cur_off = (((b * N + t) * H + h) * K * K) + mat_off

    partial_add = tl.load(partial_add_ptr + part_off)
    mul_mat = tl.load(out_mul_ptr + cur_off)
    cur_add = tl.load(out_add_ptr + cur_off)

    tot = tl.dot(partial_add, mul_mat, input_precision="ieee")
    tl.store(out_add_ptr + cur_off, cur_add + tot)


def _rwkv7_scan(in_mul: torch.Tensor, in_add: torch.Tensor, forward_dir: bool) -> None:
    B, N, H, K, _ = in_mul.shape
    M = (N + SCAN_COARSE - 1) // SCAN_COARSE
    partial_mul = torch.empty((B, M, H, K, K), device=in_mul.device, dtype=torch.float32)
    partial_add = torch.empty((B, M, H, K, K), device=in_mul.device, dtype=torch.float32)
    _rwkv7_scan_kernel[(B, H, M)](
        in_mul,
        in_add,
        partial_mul,
        partial_add,
        B,
        H,
        SCAN_COARSE,
        N,
        M,
        K=K,
        FORWARD=forward_dir,
    )
    if M > 1:
        _rwkv7_scan(partial_mul, partial_add, forward_dir)
        _rwkv7_add_kernel[(B, H, N)](
            partial_add,
            in_mul,
            in_add,
            B,
            H,
            SCAN_COARSE,
            M,
            N,
            K=K,
            FORWARD=forward_dir,
        )


def validate(inputs: tuple[torch.Tensor, ...], skip: torch.Tensor) -> tuple[int, int, int, int]:
    r = inputs[0]
    if r.ndim != 4 or r.shape[-1] not in (16, 32) or r.shape[1] <= 0:
        raise ValueError("Triton WKV recurrence requires head dimension 16 or 32 and T > 0")
    if r.dtype not in (torch.float32, torch.bfloat16, torch.float16) or any(
        x.dtype != (torch.float32 if i == 3 else r.dtype)
        or x.device != r.device
        or x.shape != r.shape
        or not x.is_contiguous()
        for i, x in enumerate(inputs)
    ):
        raise ValueError("Triton WKV requires contiguous FP32/BF16/FP16 inputs, FP32 decay, and matching shapes")
    if not r.is_cuda or skip.dtype != torch.bool or skip.device != r.device or skip.shape != r.shape[:2]:
        raise ValueError("Invalid Triton WKV device or skip mask")
    if not skip.is_contiguous():
        raise ValueError("Triton WKV skip mask must be contiguous")
    return tuple(r.shape)


def wkv_forward(
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    kd: torch.Tensor,
    skip: torch.Tensor,
    chunk_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = (r, k, v, w, a, kd)
    B, T, H, K = validate(inputs, skip)
    tile = _checkpoint_length if chunk_len is None else int(chunk_len)
    if tile not in (8, 16, 32):
        raise ValueError("Checkpoint tile must be 8, 16, or 32")

    L = (T + tile - 1) // tile
    out = torch.empty_like(r)
    checkpoints = torch.empty((B, L, H, K, K), device=r.device, dtype=torch.float32)

    if T >= 3 * BASE_COARSE_FORWARD:
        M = (T + BASE_COARSE_FORWARD - 1) // BASE_COARSE_FORWARD
        partial_mul = torch.empty((B, M, H, K, K), device=r.device, dtype=torch.float32)
        partial_add = torch.empty((B, M, H, K, K), device=r.device, dtype=torch.float32)
        _wkv_forward_time_parallel_base_kernel[(B, H, M)](
            k, v, w, a, kd, skip, partial_mul, partial_add, B, T, H, BASE_COARSE_FORWARD, M, K=K
        )
        _rwkv7_scan(partial_mul, partial_add, forward_dir=True)
        _wkv_forward_time_parallel_final_kernel[(B, H, M)](
            r, k, v, w, a, kd, skip, out, partial_add, checkpoints,
            B, T, H, BASE_COARSE_FORWARD, M, L, K=K, CHUNK_LEN=tile,
        )
    else:
        _wkv_forward_kernel[(B, H)](
            r, k, v, w, a, kd, skip, out, checkpoints, B, T, H, L, K=K, CHUNK_LEN=tile
        )
    return out, checkpoints


def wkv_forward_with_state(
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    kd: torch.Tensor,
    skip: torch.Tensor,
    state0: torch.Tensor,
    chunk_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton WKV forward started from float32 `state0` [B, H, K, K]; returns (out, checkpoints, final_state)."""
    inputs = (r, k, v, w, a, kd)
    B, T, H, K = validate(inputs, skip)
    tile = _checkpoint_length if chunk_len is None else int(chunk_len)
    if tile not in (8, 16, 32):
        raise ValueError("Checkpoint tile must be 8, 16, or 32")
    st0 = state0.detach().to(device=r.device, dtype=torch.float32).contiguous()
    if tuple(st0.shape) != (B, H, K, K):
        raise ValueError(f"Expected state0 shape {(B, H, K, K)}, got {tuple(st0.shape)}")

    L = (T + tile - 1) // tile
    out = torch.empty_like(r)
    checkpoints = torch.empty((B, L, H, K, K), device=r.device, dtype=torch.float32)

    if T >= 3 * BASE_COARSE_FORWARD:
        M = (T + BASE_COARSE_FORWARD - 1) // BASE_COARSE_FORWARD
        partial_mul = torch.empty((B, M, H, K, K), device=r.device, dtype=torch.float32)
        partial_add = torch.empty((B, M, H, K, K), device=r.device, dtype=torch.float32)
        _wkv_forward_time_parallel_base_kernel[(B, H, M)](
            k, v, w, a, kd, skip, partial_mul, partial_add, B, T, H, BASE_COARSE_FORWARD, M, K=K
        )
        partial_add[:, 0] = torch.matmul(st0, partial_mul[:, 0]) + partial_add[:, 0]
        _rwkv7_scan(partial_mul, partial_add, forward_dir=True)
        final_state = partial_add[:, M - 1].contiguous()
        _wkv_forward_time_parallel_final_with_state_kernel[(B, H, M)](
            r, k, v, w, a, kd, skip, st0, out, partial_add, checkpoints,
            B, T, H, BASE_COARSE_FORWARD, M, L, K=K, CHUNK_LEN=tile,
        )
    else:
        final_state = torch.empty((B, H, K, K), device=r.device, dtype=torch.float32)
        _wkv_forward_with_state_kernel[(B, H)](
            r, k, v, w, a, kd, skip, st0, out, checkpoints, final_state, B, T, H, L, K=K, CHUNK_LEN=tile
        )
    return out, checkpoints, final_state


def wkv_backward(
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    kd: torch.Tensor,
    skip: torch.Tensor,
    states: torch.Tensor,
    grad: torch.Tensor,
    chunk_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs = (r, k, v, w, a, kd)
    B, T, H, K = validate(inputs, skip)
    grad = grad.contiguous()
    if grad.shape != r.shape or grad.dtype != r.dtype or grad.device != r.device:
        raise ValueError("Invalid Triton WKV output gradient")

    tile = _checkpoint_length if chunk_len is None else int(chunk_len)
    L = states.shape[1]
    expected_L = (T + tile - 1) // tile
    if states.ndim != 5 or states.shape[0] != B or states.shape[2:] != (H, K, K) or states.dtype != torch.float32:
        raise ValueError("Invalid Triton WKV state checkpoints")
    if L not in (expected_L, (T + tile) // tile):
        raise ValueError(f"Checkpoint count mismatch: got {L}, expected {expected_L}")

    dr = torch.empty_like(r)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dw = torch.empty_like(w)
    da = torch.empty_like(a)
    dkd = torch.empty_like(kd)

    # Cap backward recomputation scratch (buf_s + buf_p) to <= 256 MiB via bit-exact B-chunking:
    # prevents multi-GiB OOMs when a user has tens of thousands of short cards in one bucket!
    max_scratch_bytes = 256 * 1024 * 1024
    if T >= 3 * BASE_COARSE_BACKWARD and BASE_COARSE_BACKWARD % tile == 0:
        M = (T + BASE_COARSE_BACKWARD - 1) // BASE_COARSE_BACKWARD
        bytes_per_b = H * M * tile * K * K * 8
        b_chunk = max(1, min(B, max_scratch_bytes // max(1, bytes_per_b)))
        buf_s = torch.empty((b_chunk * H * M, tile, K, K), device=r.device, dtype=torch.float32)
        buf_p = torch.empty((b_chunk * H * M, tile, K, K), device=r.device, dtype=torch.float32)
        for b0 in range(0, B, b_chunk):
            b1 = min(B, b0 + b_chunk)
            bc = b1 - b0
            partial_mul = torch.empty((bc, M, H, K, K), device=r.device, dtype=torch.float32)
            partial_add = torch.empty((bc, M, H, K, K), device=r.device, dtype=torch.float32)
            _wkv_backward_time_parallel_base_kernel[(bc, H, M)](
                grad[b0:b1], r[b0:b1], w[b0:b1], a[b0:b1], kd[b0:b1], skip[b0:b1],
                partial_mul, partial_add, bc, T, H, BASE_COARSE_BACKWARD, M, K=K
            )
            _rwkv7_scan(partial_mul, partial_add, forward_dir=False)
            _wkv_backward_time_parallel_final_kernel[(bc, H, M)](
                grad[b0:b1], r[b0:b1], k[b0:b1], v[b0:b1], w[b0:b1], a[b0:b1], kd[b0:b1], skip[b0:b1],
                partial_add, states[b0:b1], buf_s, buf_p,
                dr[b0:b1], dk[b0:b1], dv[b0:b1], dw[b0:b1], da[b0:b1], dkd[b0:b1],
                bc, T, H, BASE_COARSE_BACKWARD, M, L, K=K, CHUNK_LEN=tile,
            )
    else:
        bytes_per_b = H * tile * K * K * 8
        b_chunk = max(1, min(B, max_scratch_bytes // max(1, bytes_per_b)))
        buf_s = torch.empty((b_chunk * H, tile, K, K), device=r.device, dtype=torch.float32)
        buf_p = torch.empty((b_chunk * H, tile, K, K), device=r.device, dtype=torch.float32)
        for b0 in range(0, B, b_chunk):
            b1 = min(B, b0 + b_chunk)
            bc = b1 - b0
            _wkv_backward_kernel[(bc, H)](
                r[b0:b1], k[b0:b1], v[b0:b1], w[b0:b1], a[b0:b1], kd[b0:b1], skip[b0:b1],
                grad[b0:b1], states[b0:b1], buf_s, buf_p,
                dr[b0:b1], dk[b0:b1], dv[b0:b1], dw[b0:b1], da[b0:b1], dkd[b0:b1],
                bc, T, H, L, K=K, CHUNK_LEN=tile,
            )
    return dr, dk, dv, dw, da, dkd


def register() -> None:
    """Register Triton implementations for `torch.ops.rwkv.rwkv7_wkv_{forward,backward}_{float,bfloat16,half}`."""
    global _library
    if _library is not None:
        return
    library = torch.library.Library("rwkv", "FRAGMENT")
    arguments = "Tensor r, Tensor k, Tensor v, Tensor w, Tensor a, Tensor kd, Tensor skip"
    for suffix in ("float", "bfloat16", "half"):
        library.define(f"rwkv7_wkv_forward_{suffix}({arguments}) -> (Tensor, Tensor)")
        library.define(
            f"rwkv7_wkv_backward_{suffix}({arguments}, Tensor states, Tensor grad) -> "
            "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
        )
        library.impl(f"rwkv7_wkv_forward_{suffix}", wkv_forward, "CUDA")
        library.impl(f"rwkv7_wkv_backward_{suffix}", wkv_backward, "CUDA")
    _library = library
