"""Opt-in F09/F31 row-tiled recurrence in Triton (replaces `scripts/kernels/rwkv_row_tiles*.cu`)."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from rwkv.model import nvrtc, triton_wkv


def compile_module(
    device,
    dtype,
    rows: int = 4,
    tile: int = 32,
    exact: bool = False,
    compact_previous: bool = False,
    next_step_prefetch: bool = False,
    load_pipeline: int = 0,
):
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("Row-tiled recurrence supports float32, BF16, or FP16")
    if rows not in (1, 2, 4, 8) or tile not in (8, 16, 32):
        raise ValueError("Rows must be 1, 2, 4 or 8; checkpoint tile must be 8, 16 or 32")
    if load_pipeline not in (0, 1, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError("Invalid recurrence load pipeline")
    return triton_wkv._wkv_forward_kernel, triton_wkv._wkv_backward_kernel


@contextmanager
def row_tiled_backend(
    rows: int = 4,
    tile: int = 8,
    exact: bool = False,
    compact_previous: bool = False,
    next_step_prefetch: bool = False,
    wave_aware: bool = False,
    load_pipeline: int = 0,
):
    """Hold this context through every associated forward AND backward call."""
    if rows not in (1, 2, 4, 8) or tile not in (8, 16, 32):
        raise ValueError("Invalid row/tile configuration")
    nvrtc.register()
    original_tile = triton_wkv.get_checkpoint_length()
    nvrtc.set_checkpoint_length(tile)
    try:
        yield {
            "backend": "triton",
            "rows_per_thread": rows,
            "checkpoint_tile": tile,
            "threads_per_block": 1024 // rows,
            "compact_previous_state": compact_previous,
            "recurrence_prefetch": next_step_prefetch,
            "wave_aware_backward": wave_aware,
            "recurrence_load_pipeline": load_pipeline,
        }
    finally:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        finally:
            nvrtc.set_checkpoint_length(original_tile)
