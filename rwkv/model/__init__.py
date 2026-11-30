"""RWKV model package; registers Triton WKV operators when Triton is available."""

try:
    from . import triton_wkv as RWKV_CUDA

    RWKV_CUDA.register()
except ImportError:
    RWKV_CUDA = None
