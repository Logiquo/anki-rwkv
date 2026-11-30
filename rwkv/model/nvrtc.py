"""Triton-backed WKV registration module (replaces legacy CuPy/NVRTC CUDA compilation).

Retains the `rwkv.model.nvrtc` public API so existing training, evaluation, and
benchmarking scripts continue to work without custom CUDA C++ or CuPy/NVRTC.
"""

from __future__ import annotations

import torch

from rwkv.model import triton_wkv

_checkpoint_length = 32
_raw_pointer_launch = False
_stream_launch = False
_driver_launch = False


def set_driver_launch(enabled: bool = False) -> None:
    """No-op compatibility hook (Triton launches kernels directly on Torch's stream)."""
    global _driver_launch
    _driver_launch = bool(enabled)


def set_stream_launch(enabled: bool = False) -> None:
    """No-op compatibility hook (Triton launches kernels directly on Torch's stream)."""
    global _stream_launch
    _stream_launch = bool(enabled)


def set_raw_pointer_launch(enabled: bool = False) -> None:
    """No-op compatibility hook (Triton accepts PyTorch tensors directly)."""
    global _raw_pointer_launch
    _raw_pointer_launch = bool(enabled)


def set_checkpoint_length(length: int = 32) -> None:
    """Select recomputation checkpoint tiles before a forward/backward pair."""
    global _checkpoint_length
    triton_wkv.set_checkpoint_length(length)
    _checkpoint_length = triton_wkv.get_checkpoint_length()


def module(device, dtype, head: int = 32):
    """Return the Triton forward and backward kernel callables."""
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported Triton WKV dtype: {dtype}")
    if head not in (16, 32):
        raise ValueError("Triton WKV recurrence supports head dimensions 16 and 32")
    return triton_wkv._wkv_forward_kernel, triton_wkv._wkv_backward_kernel


def validate(inputs, skip):
    return triton_wkv.validate(inputs, skip)


def forward(r, k, v, w, a, kd, skip):
    return triton_wkv.wkv_forward(r, k, v, w, a, kd, skip, chunk_len=_checkpoint_length)


def forward_with_state(r, k, v, w, a, kd, skip, state0):
    return triton_wkv.wkv_forward_with_state(r, k, v, w, a, kd, skip, state0, chunk_len=_checkpoint_length)


def backward(r, k, v, w, a, kd, skip, states, grad):
    return triton_wkv.wkv_backward(r, k, v, w, a, kd, skip, states, grad, chunk_len=_checkpoint_length)


def register() -> None:
    """Install Triton operators used by RWKV7_WKV."""
    triton_wkv.register()
