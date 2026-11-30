"""Triton-backed `torch.ops.rwkv_native` operator registrations.

Replaces the custom C++/CUDA driver extension (`rwkv/model/csrc/native_launch.cpp`)
while preserving the exact `torch.ops.rwkv_native.*` schemas and `configure(model, options)`
interface used by `expertium` and R01 training scripts.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch

from rwkv.model import triton_wkv
from rwkv.model.exact_glue import ExactBonusProducts, ExactChannelGlue, ExactGateGlue
from rwkv.model.exact_group_norm import ExactGroupNorm
from rwkv.model.exact_index import rows_backward, shift_backward_with_order

ROOT = Path(__file__).resolve().parents[2]
_schemas = torch.library.Library("rwkv_native", "DEF")
_schemas.define(
    "wkv(Tensor r, Tensor k, Tensor v, Tensor w, Tensor a, Tensor kd, Tensor skip, "
    "int forward_handle, int backward_handle, int rows, int tile) -> Tensor"
)
_schemas.define(
    "group_norm(Tensor x, Tensor weight, Tensor bias, int groups, float eps, int chains, int tree) -> Tensor"
)
_schemas.define("shift_gather(Tensor x, Tensor select, Tensor order, Tensor starts, int handle) -> Tensor")
_schemas.define("padded_rows(Tensor x, Tensor index, int handle) -> Tensor")
_schemas.define("gate_glue(Tensor a, Tensor b, Tensor g, int forward_handle, int backward_handle) -> Tensor")
_schemas.define("bonus_products(Tensor r, Tensor bonus, Tensor k, int handle) -> Tensor")
_schemas.define("channel_glue(Tensor x, int handle) -> Tensor")
_loaded = None


class _TritonNativeWKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, k, v, w, a, kd, skip, tile: int):
        out, states = triton_wkv.wkv_forward(r, k, v, w, a, kd, skip, chunk_len=tile)
        ctx.save_for_backward(r, k, v, w, a, kd, skip, states)
        ctx.tile = tile
        return out

    @staticmethod
    def backward(ctx, grad):
        r, k, v, w, a, kd, skip, states = ctx.saved_tensors
        dr, dk, dv, dw, da, dkd = triton_wkv.wkv_backward(
            r, k, v, w, a, kd, skip, states, grad, chunk_len=ctx.tile
        )
        return dr, dk, dv, dw, da, dkd, None, None


class _TritonNativeShiftGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, select, order, starts):
        ctx.save_for_backward(order, starts)
        return torch.gather(x, 1, select.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

    @staticmethod
    def backward(ctx, grad):
        order, starts = ctx.saved_tensors
        return shift_backward_with_order(grad, order, starts), None, None, None


class _TritonNativePaddedRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index):
        ctx.save_for_backward(index)
        ctx.rows = x.shape[0]
        return torch.index_select(x, 0, index.clamp(min=0))

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        return rows_backward(grad, index, ctx.rows), None


def _op_wkv(r, k, v, w, a, kd, skip, forward_handle, backward_handle, rows, tile):
    return _TritonNativeWKV.apply(r, k, v, w, a, kd, skip, int(tile))


def _op_group_norm(x, weight, bias, groups, eps, chains, tree):
    return ExactGroupNorm.apply(x, weight, bias, int(groups), float(eps))


def _op_shift_gather(x, select, order, starts, handle):
    return _TritonNativeShiftGather.apply(x, select, order, starts)


def _op_padded_rows(x, index, handle):
    return _TritonNativePaddedRows.apply(x, index)


def _op_gate_glue(a, b, g, forward_handle, backward_handle):
    return ExactGateGlue.apply(a, b, g, True)


def _op_bonus_products(r, bonus, k, handle):
    return ExactBonusProducts.apply(r, bonus, k)


def _op_channel_glue(x, handle):
    return ExactChannelGlue.apply(x)


@lru_cache(maxsize=1)
def build_identity():
    source = Path(__file__)
    record = {
        "backend": "triton",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }
    return record, hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def load():
    """Register Triton implementations for `torch.ops.rwkv_native.*`."""
    global _loaded
    if _loaded is None:
        _schemas.impl("wkv", _op_wkv, "CompositeImplicitAutograd")
        _schemas.impl("group_norm", _op_group_norm, "CompositeImplicitAutograd")
        _schemas.impl("shift_gather", _op_shift_gather, "CompositeImplicitAutograd")
        _schemas.impl("padded_rows", _op_padded_rows, "CompositeImplicitAutograd")
        _schemas.impl("gate_glue", _op_gate_glue, "CompositeImplicitAutograd")
        _schemas.impl("bonus_products", _op_bonus_products, "CompositeImplicitAutograd")
        _schemas.impl("channel_glue", _op_channel_glue, "CompositeImplicitAutograd")
        identity, key = build_identity()
        _loaded = {"identity": identity, "binary_sha256": key, "status": "triton"}
    return _loaded


def configure(model, options):
    if not (
        options.get("native_wkv")
        or options.get("native_group_norm")
        or options.get("native_index")
        or options.get("native_glue")
    ):
        return None
    if options.get("wkv_tile", 32) != 32 and not options.get("native_wkv"):
        raise ValueError("F90 checkpoint tile applies to the native WKV path only")
    load()

    if options.get("native_wkv"):
        tile = int(options.get("wkv_tile", 32))
        if tile not in (8, 16, 32):
            raise ValueError("Native WKV checkpoint tile must be 8, 16 or 32")
        rows = int(options.get("wkv_rows", 4))
        if rows not in (1, 2, 4, 8):
            raise ValueError("Native WKV rows must be 1, 2, 4 or 8")
        for module in model.modules():
            if hasattr(module, "native_wkv"):
                module.native_wkv = True
                module.native_forward_handle = 1
                module.native_backward_handle = 2
                module.native_tile = tile
                module.native_wkv_rows = rows

    if options.get("native_group_norm"):
        if not options.get("exact_group_norm"):
            raise ValueError("Native GroupNorm requires the accepted exact normalization path")
        for module in model.modules():
            if hasattr(module, "native_group_norm"):
                module.native_group_norm = True
                module.native_group_chains_handle = 1
                module.native_group_tree_handle = 2

    if options.get("native_index"):
        if (
            not (options.get("exact_shift") and options.get("exact_index"))
            or options.get("worker_scatter_orders")
            or options.get("fused_shift")
        ):
            raise ValueError("Native index requires the accepted exact shift/row paths without F53 or fused shift")
        for module in model.modules():
            if hasattr(module, "native_shift"):
                module.native_shift = True
                module.native_shift_handle = 1
            if hasattr(module, "native_rows"):
                module.native_rows = True
                module.native_rows_handle = 2
        configured = [sum(bool(getattr(m, name, False)) for m in model.modules()) for name in ("native_shift", "native_rows")]
        if not all(configured):
            raise ValueError(f"Native index found no shift/row modules to configure: {configured}")

    if options.get("native_glue"):
        handles = {
            "gate_forward": 1,
            "gate_backward": 2,
            "bonus_forward": 3,
            "channel_forward": 4,
        }
        for module in model.modules():
            if hasattr(module, "native_glue"):
                module.native_glue = True
                for name, handle in handles.items():
                    setattr(module, "native_" + name + "_handle", handle)
        if not any(getattr(m, "native_glue", False) for m in model.modules()):
            raise ValueError("Native glue found no mixer modules to configure")

    return {
        "identity": _loaded["identity"],
        "binary_sha256": _loaded["binary_sha256"],
        "build_key": build_identity()[1],
    }
