"""F26/F27: time-shift gather and row-selection backward in Triton.

Reproduces PyTorch's deterministic index_put_/index_add_ accumulation order in FP32:
- `shift_backward`: accumulates full 32-element passes per lane, reduces across the
  32 lanes with a tree reduction, then accumulates remaining tail elements sequentially.
- `rows_backward`: accumulates all source rows for each destination sequentially in FP32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_shared_orders = False
_orders = {}
_row_orders = {}
_prefetch_rows = False
_prefetch_shift = False

BLOCK_C = 32


def set_prefetch_shift(enabled: bool = False) -> None:
    """Compatibility hook for F46 shift-load pipelining."""
    global _prefetch_shift
    _prefetch_shift = bool(enabled)


def set_prefetch_rows(enabled: bool = False) -> None:
    """Compatibility hook for F35 row-selection load pipelining."""
    global _prefetch_rows
    _prefetch_rows = bool(enabled)


def set_shared_orders(enabled: bool = False) -> None:
    """F38: reuse a split's shift-backward sort across its layers and mixers."""
    global _shared_orders
    _shared_orders = bool(enabled)
    _orders.clear()
    _row_orders.clear()


def shift_order(select: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable source order and per-destination starts for a contiguous (B, T) select."""
    B, T = select.shape
    if _shared_orders:
        key = (select.data_ptr(), B, T, select.stride(), select.dtype, select._version, select.device)
        cached = _orders.get(key)
        if cached is not None:
            return cached[1], cached[2]
    keys = (torch.arange(B, device=select.device).unsqueeze(1) * T + select).reshape(-1)
    sorted_keys, order = torch.sort(keys, stable=True)
    starts = torch.searchsorted(sorted_keys, torch.arange(B * T + 1, device=select.device))
    if _shared_orders:
        if len(_orders) >= 64:
            del _orders[next(iter(_orders))]
        _orders[key] = (select, order, starts)
    return order, starts


@triton.jit
def _shift_backward_kernel(
    grad_ptr,
    order_ptr,
    starts_ptr,
    out_ptr,
    rows,
    C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    c_block = tl.program_id(1)
    offs_c = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    start = tl.load(starts_ptr + row)
    end = tl.load(starts_ptr + row + 1)
    count = end - start
    passes = count // 32

    lanes = tl.zeros((32, BLOCK_C), dtype=tl.float32)
    offs_l = tl.arange(0, 32)

    for p in range(passes):
        src_rows = tl.load(order_ptr + start + p * 32 + offs_l)
        vals = tl.load(
            grad_ptr + src_rows[:, None] * C + offs_c[None, :],
            mask=mask_c[None, :],
            other=0.0,
        ).to(tl.float32)
        lanes += vals

    gradient = tl.sum(lanes, axis=0)

    rem_start = passes * 32
    rem = count - rem_start
    for j in range(rem):
        src_row = tl.load(order_ptr + start + rem_start + j)
        val = tl.load(grad_ptr + src_row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        gradient += val

    tl.store(out_ptr + row * C + offs_c, gradient.to(out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _rows_backward_kernel(
    grad_ptr,
    order_ptr,
    starts_ptr,
    out_ptr,
    rows,
    C,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    c_block = tl.program_id(1)
    offs_c = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    start = tl.load(starts_ptr + row)
    end = tl.load(starts_ptr + row + 1)
    count = end - start

    gradient = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for j in range(count):
        src_row = tl.load(order_ptr + start + j)
        val = tl.load(grad_ptr + src_row * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        gradient += val

    tl.store(out_ptr + row * C + offs_c, gradient.to(out_ptr.dtype.element_ty), mask=mask_c)


def kernel(dtype):
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Unsupported exact index dtype: {dtype}")
    return {
        "shift_backward": _shift_backward_kernel,
        "shift_backward_prefetch": _shift_backward_kernel,
        "rows_backward": _rows_backward_kernel,
        "rows_backward_prefetch": _rows_backward_kernel,
    }


def shift_backward_with_order(grad: torch.Tensor, order: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    grad = grad.contiguous()
    B, T, C = grad.shape
    rows = B * T
    out = torch.empty_like(grad)
    if rows > 0 and C > 0:
        grid = (rows, triton.cdiv(C, BLOCK_C))
        _shift_backward_kernel[grid](grad, order, starts, out, rows, C, BLOCK_C=BLOCK_C)
    return out


def shift_backward(grad: torch.Tensor, select: torch.Tensor) -> torch.Tensor:
    """Gradient of torch.gather(x, 1, select[..., None].expand(-1, -1, C)) with respect to x."""
    grad, select = grad.contiguous(), select.contiguous()
    order, starts = shift_order(select)
    return shift_backward_with_order(grad, order, starts)


class ExactShiftGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, select):
        if not x.is_cuda or x.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Exact shift gather requires CUDA float32 or BF16")
        ctx.save_for_backward(select)
        return torch.gather(x, 1, select.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

    @staticmethod
    def backward(ctx, grad):
        (select,) = ctx.saved_tensors
        return shift_backward(grad, select), None


def rows_backward(grad: torch.Tensor, index: torch.Tensor, rows: int) -> torch.Tensor:
    """Gradient of torch.index_select(x, 0, index) for a 2-D x with `rows` rows."""
    grad, index = grad.contiguous(), index.contiguous().long()
    C = grad.shape[1]
    cached = _row_orders.get((index.data_ptr(), index.numel(), index._version, index.device))
    if cached is None:
        sorted_rows, order = torch.sort(index, stable=True)
        starts = torch.searchsorted(sorted_rows, torch.arange(rows + 1, device=index.device))
    else:
        _, order, starts = cached
        if starts.numel() != rows + 1:
            raise ValueError("F53 row-order destination count mismatch")
    out = torch.empty((rows, C), device=grad.device, dtype=grad.dtype)
    if rows > 0 and C > 0:
        grid = (rows, triton.cdiv(C, BLOCK_C))
        _rows_backward_kernel[grid](grad, order, starts, out, rows, C, BLOCK_C=BLOCK_C)
    return out


class ExactIndexSelect(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index):
        if not x.is_cuda or x.dim() != 2 or x.shape[1] > 32 or x.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Exact row selection requires 2-D CUDA float32/BF16 rows of width <= 32")
        ctx.save_for_backward(index)
        ctx.rows = x.shape[0]
        return torch.index_select(x, 0, index)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        return rows_backward(grad, index, ctx.rows), None


class ExactPaddedIndexSelect(ExactIndexSelect):
    """F50: forward maps padding to row zero; backward omits proven zero sources."""

    @staticmethod
    def forward(ctx, x, index):
        if not x.is_cuda or x.dim() != 2 or x.shape[1] > 32 or x.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Exact padded row selection requires CUDA float32/BF16 rows of width <= 32")
        ctx.save_for_backward(index)
        ctx.rows = x.shape[0]
        return torch.index_select(x, 0, index.clamp(min=0))


class PreGatheredIndexSelect(ExactIndexSelect):
    """F51: independent original backward nodes after batched forward loads."""

    @staticmethod
    def forward(ctx, x, index, loaded):
        ctx.save_for_backward(index)
        ctx.rows = x.shape[0]
        return loaded

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        return rows_backward(grad, index, ctx.rows), None, None


class FusedPaddedIndexSelect(ExactIndexSelect):
    """F52: clamp padding directly in the Triton row-load kernel."""

    @staticmethod
    def forward(ctx, x, index):
        from rwkv.model.exact_glue import launch

        if not x.is_cuda or x.dim() != 2 or x.shape[1] != 32 or x.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Fused padding gather requires CUDA float32/BF16 width 32")
        x, index = x.contiguous(), index.contiguous().long()
        ctx.save_for_backward(index)
        ctx.rows = x.shape[0]
        out = torch.empty((index.numel(), x.shape[1]), device=x.device, dtype=x.dtype)
        launch("padded_forward", (x, index), (out,))
        return out
