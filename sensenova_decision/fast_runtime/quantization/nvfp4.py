"""Extensible NVFP4 and FP8 quantization modules, SM backend registry, and dispatcher.

Implements:
  - Extensible SM Backend Registry (``NVFP4BackendSpec``, ``register_nvfp4_backend``,
    ``resolve_nvfp4_backend``, ``list_registered_nvfp4_backends``) shipping with the
    verified NVIDIA Blackwell ``sm_120`` backend registered by default.
  - ``BlackwellNVFP4Linear``: fused Triton BF16->NVFP4 E2M1 + cuBLASLt 128x4 swizzled
    FP8 block-16 scales + ``torch._scaled_mm`` (plus fused SwiGLU->NVFP4 epilogue).
  - ``DirectFP8Linear``: single-pass Triton rowwise FP8 e4m3fn quantization +
    ``torch._scaled_mm`` (supported on sm_89+, including Ada, Hopper, and Blackwell).
  - Hardware capability probe and mode dispatcher with zero external dependencies
    (never requires ``torchao``) and graceful fallback on unsupported GPUs/CPUs.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import gc
import time
from typing import Any, Callable, Sequence

from ..constants import (
    DEFAULT_QUANTIZATION_MODE,
    clear_module_tree_owner,
    resolve_quantization_mode,
    tag_module_tree_owner,
)
from .fusion import (
    _cuda_device_context,
    _fuse_decision_model_projections_with_rollback,
    assert_model_ready_for_quantization,
)
from .policy import QuantizationPolicy, QuantizationReport, audit_protected_heads, is_quantizable_linear

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


# Balanced prescaling (4.0 * 0.25 == 1.0) keeps FP8 block scales well inside the
# normal range while eliminating a post-GEMM output rescale kernel.
_NVFP4_WEIGHT_PRESCALE: float = 4.0
_NVFP4_ACT_PRESCALE: float = 0.25
_NVFP4_MAX_VALUE: float = 6.0
_NVFP4_SCALE_MIN: float = 1e-6
_NVFP4_INV_SCALE_EPS: float = 1e-12
_FP8_E4M3_MAX: float = 448.0
_FP8_SCALE_EPS: float = 1e-12
_NVFP4_MIN_ROWS: int = 16
_NVFP4_GROUP_SIZE: int = 16
_NVFP4_BLOCK_K: int = 64
_NVFP4_OUT_ALIGN: int = 16
_FP8_DIM_ALIGN: int = 16
_NVFP4_SCALE_BLOCK_ROWS: int = 128
_NVFP4_SCALE_BLOCK_COLS: int = 4
_OUT_SCALE_ATOL: float = 1e-7
_SM120_ARCH: tuple[int, int] = (12, 0)
_MIN_SM_FP8: tuple[int, int] = (8, 9)
_PROBE_DIM: int = 256
_PROBE_ROWS: int = 32

_DEVICE_CAPABILITY_CACHE: dict[int, tuple[int, int]] = {}


class QuantizationCapabilityError(RuntimeError):
    """Raised when hardware or software lacks required quantization capabilities."""


_FATAL_CUDA_EXECUTION_MARKERS: tuple[str, ...] = (
    "illegal memory access",
    "illegal instruction",
    "device-side assert",
    "out of memory",
    "launch failure",
    "unspecified launch",
    "ecc error",
    "misaligned address",
    "hardware stack",
    "invalid device context",
    "driver shutting down",
    "cublas_status_execution_failed",
    "cublas_status_internal_error",
)

_UNSUPPORTED_CAPABILITY_MARKERS: tuple[str, ...] = (
    "cublas_status_not_supported",
    "cublas_status_arch_mismatch",
    "no kernel image is available",
    "invalid device function",
    "operation not supported",
    "not supported",
    "does not support",
    "unsupported",
    "not implemented",
    "only supported on",
    "requires compute capability",
    "requires sm_",
)


def _is_unsupported_capability_error(exc: BaseException) -> bool:
    """Return True only for controlled unsupported-hardware/feature errors, never CUDA runtime faults."""
    if isinstance(exc, (QuantizationCapabilityError, NotImplementedError, ImportError)):
        return True
    if isinstance(exc, MemoryError):
        return False
    allowed_runtime_types: tuple[type[BaseException], ...] = (RuntimeError,)
    if torch is not None:
        oom_types = tuple(
            cls
            for cls in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
            )
            if isinstance(cls, type) and issubclass(cls, BaseException)
        )
        if oom_types and isinstance(exc, oom_types):
            return False
        accel_err = getattr(torch, "AcceleratorError", None)
        if isinstance(accel_err, type) and issubclass(accel_err, BaseException):
            allowed_runtime_types = (RuntimeError, accel_err)
    if not isinstance(exc, allowed_runtime_types):
        return False
    msg = str(exc).lower()
    if any(marker in msg for marker in _FATAL_CUDA_EXECUTION_MARKERS):
        return False
    return any(marker in msg for marker in _UNSUPPORTED_CAPABILITY_MARKERS)


def _resolve_cuda_device(device: Any) -> Any:
    """Normalize ``device`` to a concrete ``torch.device`` with an explicit CUDA index."""
    if torch is None:
        return device
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", int(torch.cuda.current_device()))
    return dev


@dataclass(frozen=True)
class NVFP4BackendSpec:
    """Descriptor for an SM-specific NVFP4 quantization backend."""

    sm_arch: tuple[int, int]
    name: str
    linear_cls: type[Any]
    quantize_fn: Callable[..., tuple[Any, Any]]
    fused_swiglu_quantize_fn: Callable[..., tuple[Any, Any]] | None = None
    probe_fn: Callable[[Any], tuple[bool, str]] | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sm_arch, tuple)
            or len(self.sm_arch) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in self.sm_arch)
        ):
            raise ValueError(f"sm_arch must be a 2-tuple of non-negative ints, got {self.sm_arch!r}")
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"Backend name must be a non-empty string, got {self.name!r}")


_NVFP4_BACKENDS: dict[tuple[int, int], NVFP4BackendSpec] = {}


def _normalize_sm_arch(cc: tuple[int, int] | Sequence[int] | None) -> tuple[int, int] | None:
    if cc is None:
        return None
    if len(cc) != 2:
        raise ValueError(f"Expected 2-element SM capability (major, minor), got {cc!r}")
    major, minor = int(cc[0]), int(cc[1])
    if major < 0 or minor < 0:
        raise ValueError(f"SM capability components must be non-negative, got {(major, minor)!r}")
    return (major, minor)


def register_nvfp4_backend(
    spec: NVFP4BackendSpec,
    *,
    overwrite: bool = False,
) -> NVFP4BackendSpec:
    """Register an SM-specific NVFP4 backend in the global dispatch table."""
    if not isinstance(spec, NVFP4BackendSpec):
        raise TypeError(f"Expected NVFP4BackendSpec, got {type(spec).__name__}")
    if spec.sm_arch in _NVFP4_BACKENDS and not overwrite:
        raise ValueError(
            f"NVFP4 backend for sm_{spec.sm_arch[0]}{spec.sm_arch[1]} is already registered; "
            f"pass overwrite=True to replace it"
        )
    _NVFP4_BACKENDS[spec.sm_arch] = spec
    return spec


def resolve_nvfp4_backend(
    cc: tuple[int, int] | Sequence[int] | None,
) -> NVFP4BackendSpec | None:
    """Look up the registered NVFP4 backend for CUDA compute capability ``cc``."""
    norm = _normalize_sm_arch(cc)
    if norm is None:
        return None
    return _NVFP4_BACKENDS.get(norm)


def list_registered_nvfp4_backends() -> tuple[tuple[int, int], ...]:
    """Return sorted compute capabilities ``(major, minor)`` with registered NVFP4 backends."""
    return tuple(sorted(_NVFP4_BACKENDS.keys()))


if triton is not None and tl is not None:

    @triton.jit
    def _encode_e2m1_half(vals):
        """Encode normalized FP32 values in ``[-6.0, 6.0]`` into 4-bit E2M1 nibbles."""
        mag = tl.abs(vals)
        code = (
            (mag >= 0.25).to(tl.uint8)
            + (mag >= 0.75).to(tl.uint8)
            + (mag >= 1.25).to(tl.uint8)
            + (mag >= 1.75).to(tl.uint8)
            + (mag >= 2.50).to(tl.uint8)
            + (mag >= 3.50).to(tl.uint8)
            + (mag >= 5.00).to(tl.uint8)
        )
        return ((vals < 0.0).to(tl.uint8) << 3) | code

    @triton.jit
    def _swizzle_128x4_base(rows, pid_c, num_c_outer: tl.constexpr):
        """Compute 64-bit cuBLASLt 128x4 blocked scale base offset for ``rows`` and ``pid_c``."""
        r_outer = rows // 128
        r_rem = rows % 128
        r_inner_4 = r_rem // 32
        r_inner_32 = r_rem % 32
        return (((r_outer * num_c_outer + pid_c) * 32 + r_inner_32) * 4 + r_inner_4) * 4

    @triton.jit
    def _quantize_and_store_nvfp4_block(
        v16,
        out_fp4_ptr,
        out_scale_ptr,
        rows,
        mask_r,
        stride_om,
        k_base,
        swizzle_base,
        block_idx,
        BLOCK_R: tl.constexpr,
    ):
        """Quantize a ``[BLOCK_R, 16]`` FP32 block to packed E2M1 + swizzled FP8 scale."""
        k_pair = tl.arange(0, 8).to(tl.int64)
        ve, vo = tl.split(tl.reshape(v16, (BLOCK_R, 8, 2)))

        amax = tl.maximum(tl.max(tl.abs(ve), axis=1), tl.max(tl.abs(vo), axis=1))
        sc_f32 = tl.minimum(tl.maximum(amax / 6.0, 1e-6), 448.0)
        sc_fp8 = sc_f32.to(tl.float8e4nv)
        tl.store(out_scale_ptr + swizzle_base + block_idx, sc_fp8, mask=mask_r)

        inv_sc = 1.0 / tl.maximum(sc_fp8.to(tl.float32), 1e-12)
        ne = tl.minimum(tl.maximum(ve * inv_sc[:, None], -6.0), 6.0)
        no = tl.minimum(tl.maximum(vo * inv_sc[:, None], -6.0), 6.0)

        qe = _encode_e2m1_half(ne)
        qo = _encode_e2m1_half(no)
        packed = (qo << 4) | qe
        out_ptrs = out_fp4_ptr + rows[:, None] * stride_om + (k_base // 2 + k_pair[None, :])
        tl.store(out_ptrs, packed, mask=mask_r[:, None])

    @triton.jit
    def _nvfp4_quant_swizzle_kernel(
        x_ptr,
        out_fp4_ptr,
        out_scale_ptr,
        M,
        K: tl.constexpr,
        stride_xm,
        stride_om,
        num_c_outer: tl.constexpr,
        prescale: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Single-pass BF16 -> NVFP4 E2M1 packed + cuBLASLt 128x4 swizzled FP8 scales."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        m_i64 = M.to(tl.int64)
        stride_xm_i64 = stride_xm.to(tl.int64)
        stride_om_i64 = stride_om.to(tl.int64)
        mask_r = rows < m_i64
        swizzle_base = _swizzle_128x4_base(rows, pid_c, num_c_outer)
        k_16 = tl.arange(0, 16).to(tl.int64)

        for b in tl.static_range(4):
            k_base = pid_c * 64 + b * 16
            x16 = tl.load(
                x_ptr + rows[:, None] * stride_xm_i64 + (k_base + k_16[None, :]),
                mask=mask_r[:, None],
                other=0.0,
            ).to(tl.float32) * prescale
            _quantize_and_store_nvfp4_block(
                x16,
                out_fp4_ptr,
                out_scale_ptr,
                rows,
                mask_r,
                stride_om_i64,
                k_base,
                swizzle_base,
                b,
                BLOCK_R,
            )

    @triton.jit
    def _fused_swiglu_to_nvfp4_kernel(
        gu_ptr,
        out_fp4_ptr,
        out_scale_ptr,
        M,
        W: tl.constexpr,
        stride_gum,
        stride_om,
        num_c_outer: tl.constexpr,
        prescale: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused SwiGLU(gate, up) + NVFP4 quantization + cuBLASLt 128x4 scale swizzle."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        m_i64 = M.to(tl.int64)
        stride_gum_i64 = stride_gum.to(tl.int64)
        stride_om_i64 = stride_om.to(tl.int64)
        mask_r = rows < m_i64
        swizzle_base = _swizzle_128x4_base(rows, pid_c, num_c_outer)
        k_16 = tl.arange(0, 16).to(tl.int64)

        for b in tl.static_range(4):
            k_base = pid_c * 64 + b * 16
            g_ptrs = gu_ptr + rows[:, None] * stride_gum_i64 + (k_base + k_16[None, :])
            g16 = tl.load(g_ptrs, mask=mask_r[:, None], other=0.0).to(tl.float32)
            u16 = tl.load(g_ptrs + W, mask=mask_r[:, None], other=0.0).to(tl.float32)
            v16 = (g16 * tl.sigmoid(g16)) * u16 * prescale
            _quantize_and_store_nvfp4_block(
                v16,
                out_fp4_ptr,
                out_scale_ptr,
                rows,
                mask_r,
                stride_om_i64,
                k_base,
                swizzle_base,
                b,
                BLOCK_R,
            )

    @triton.jit
    def _fp8_rowwise_quant_kernel(
        x_ptr,
        y_ptr,
        scale_ptr,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-pass BF16 -> FP8 e4m3fn dynamic rowwise quantization."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < K
        vals = tl.load(x_ptr + row * K + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(vals), axis=0), 1e-12) / 448.0
        tl.store(scale_ptr + row, sc)
        q = tl.minimum(tl.maximum(vals / sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(y_ptr + row * K + cols, q, mask=mask)

else:
    _nvfp4_quant_swizzle_kernel = None
    _fused_swiglu_to_nvfp4_kernel = None
    _fp8_rowwise_quant_kernel = None


def _get_cached_device_capability(device: Any) -> tuple[int, int]:
    dev = _resolve_cuda_device(device)
    if dev.type != "cuda":
        return (0, 0)
    idx = int(dev.index)
    cap = _DEVICE_CAPABILITY_CACHE.get(idx)
    if cap is None:
        raw = torch.cuda.get_device_capability(idx)
        cap = (int(raw[0]), int(raw[1]))
        _DEVICE_CAPABILITY_CACHE[idx] = cap
    return cap


def _validate_cuda_bf16_triton(
    tensor: Any,
    *,
    require_nvfp4_backend: bool,
    min_sm: tuple[int, int] | None,
    k_dim: int,
    k_align: int,
    op_name: str,
    require_2d: bool = True,
) -> None:
    if require_2d and getattr(tensor, "ndim", None) != 2:
        raise ValueError(f"{op_name} requires a 2D tensor, got ndim={getattr(tensor, 'ndim', None)}")
    if k_dim <= 0 or k_dim % k_align != 0:
        raise ValueError(f"{op_name} requires K > 0 and K % {k_align} == 0, got K={k_dim}")
    if torch is None:
        raise QuantizationCapabilityError(f"{op_name} requires PyTorch")
    if triton is None:
        raise QuantizationCapabilityError(f"{op_name} requires Triton")
    if require_nvfp4_backend and not hasattr(torch, "float4_e2m1fn_x2"):
        raise QuantizationCapabilityError(
            f"{op_name} requires PyTorch with torch.float4_e2m1fn_x2 support"
        )
    if not hasattr(torch, "float8_e4m3fn"):
        raise QuantizationCapabilityError(
            f"{op_name} requires PyTorch with torch.float8_e4m3fn support"
        )
    if not getattr(tensor, "is_cuda", False):
        raise QuantizationCapabilityError(
            f"{op_name} requires a CUDA tensor, got device={getattr(tensor, 'device', None)}"
        )
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"{op_name} requires torch.bfloat16 input, got dtype={tensor.dtype}")
    cap = _get_cached_device_capability(tensor.device)
    if require_nvfp4_backend:
        if resolve_nvfp4_backend(cap) is None:
            registered = ", ".join(f"sm_{a}{b}" for a, b in list_registered_nvfp4_backends()) or "none"
            raise QuantizationCapabilityError(
                f"{op_name} has no registered NVFP4 backend for sm_{cap[0]}{cap[1]} "
                f"(registered: {registered})"
            )
    elif min_sm is not None and cap < min_sm:
        raise QuantizationCapabilityError(
            f"{op_name} requires CUDA sm_{min_sm[0]}{min_sm[1]}+, got sm_{cap[0]}{cap[1]}"
        )


def _padded_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    r_pad = ((rows + _NVFP4_SCALE_BLOCK_ROWS - 1) // _NVFP4_SCALE_BLOCK_ROWS) * _NVFP4_SCALE_BLOCK_ROWS
    c_pad = (
        (cols // _NVFP4_GROUP_SIZE + _NVFP4_SCALE_BLOCK_COLS - 1) // _NVFP4_SCALE_BLOCK_COLS
    ) * _NVFP4_SCALE_BLOCK_COLS
    return r_pad, c_pad


def to_cublaslt_blocked_128x4_torch(scales_2d: Any) -> Any:
    """Swizzle ``[R, C]`` block scales into cuBLASLt 128x4 blocked layout."""
    r, c = int(scales_2d.shape[0]), int(scales_2d.shape[1])
    r_pad = ((r + _NVFP4_SCALE_BLOCK_ROWS - 1) // _NVFP4_SCALE_BLOCK_ROWS) * _NVFP4_SCALE_BLOCK_ROWS
    c_pad = ((c + _NVFP4_SCALE_BLOCK_COLS - 1) // _NVFP4_SCALE_BLOCK_COLS) * _NVFP4_SCALE_BLOCK_COLS
    if r_pad != r or c_pad != c:
        padded = torch.zeros((r_pad, c_pad), device=scales_2d.device, dtype=scales_2d.dtype)
        padded[:r, :c] = scales_2d
    else:
        padded = scales_2d
    return (
        padded.view(r_pad // _NVFP4_SCALE_BLOCK_ROWS, 4, 32, c_pad // _NVFP4_SCALE_BLOCK_COLS, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )


def triton_quantize_nvfp4_cuda(
    x_2d: Any,
    *,
    prescale: float = _NVFP4_ACT_PRESCALE,
) -> tuple[Any, Any]:
    """Quantize ``[M, K]`` CUDA BF16 tensor into ``(float4_e2m1fn_x2, swizzled_fp8_scales)``."""
    if getattr(x_2d, "ndim", None) != 2:
        raise ValueError(f"triton_quantize_nvfp4_cuda requires a 2D tensor, got ndim={getattr(x_2d, 'ndim', None)}")
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    _validate_cuda_bf16_triton(
        x_2d,
        require_nvfp4_backend=True,
        min_sm=None,
        k_dim=k,
        k_align=_NVFP4_BLOCK_K,
        op_name="triton_quantize_nvfp4_cuda",
        require_2d=True,
    )
    with _cuda_device_context(x_2d.device):
        if m == 0:
            empty_fp4 = torch.empty((0, k // 2), device=x_2d.device, dtype=torch.uint8).view(
                torch.float4_e2m1fn_x2
            )
            empty_sc = torch.zeros((0,), device=x_2d.device, dtype=torch.float8_e4m3fn)
            return empty_fp4, empty_sc
        if x_2d.stride(1) != 1:
            x_2d = x_2d.contiguous()
        m_pad, k_pad = _padded_scale_shape(m, k)
        out_fp4 = torch.empty((m, k // 2), device=x_2d.device, dtype=torch.uint8)
        # Zero-initialize padded rows [m:m_pad] so allocator garbage never yields FP8 NaN scales.
        out_sc = torch.zeros((m_pad * k_pad,), device=x_2d.device, dtype=torch.float8_e4m3fn)
        block_r = 16 if m <= 64 else 32
        _nvfp4_quant_swizzle_kernel[(triton.cdiv(m, block_r), k // _NVFP4_BLOCK_K)](
            x_2d,
            out_fp4,
            out_sc,
            m,
            K=k,
            stride_xm=x_2d.stride(0),
            stride_om=out_fp4.stride(0),
            num_c_outer=k // _NVFP4_BLOCK_K,
            prescale=float(prescale),
            BLOCK_R=block_r,
            num_warps=4,
        )
        return out_fp4.view(torch.float4_e2m1fn_x2), out_sc


def triton_fused_swiglu_to_nvfp4_cuda(
    gu_2d: Any,
    width: int,
    *,
    prescale: float = _NVFP4_ACT_PRESCALE,
) -> tuple[Any, Any]:
    """Fused SwiGLU + NVFP4 quantization + 128x4 scale swizzle for ``[M, 2 * width]`` BF16 input."""
    if getattr(gu_2d, "ndim", None) != 2:
        raise ValueError(
            f"triton_fused_swiglu_to_nvfp4_cuda requires a 2D tensor, got ndim={getattr(gu_2d, 'ndim', None)}"
        )
    width_i = int(width)
    if width_i <= 0 or width_i % _NVFP4_BLOCK_K != 0:
        raise ValueError(
            f"triton_fused_swiglu_to_nvfp4_cuda requires width > 0 and width % {_NVFP4_BLOCK_K} == 0, "
            f"got width={width_i}"
        )
    if int(gu_2d.shape[1]) != 2 * width_i:
        raise ValueError(
            f"triton_fused_swiglu_to_nvfp4_cuda requires gu_2d.shape[1] == 2 * width ({2 * width_i}), "
            f"got {int(gu_2d.shape[1])}"
        )
    _validate_cuda_bf16_triton(
        gu_2d,
        require_nvfp4_backend=True,
        min_sm=None,
        k_dim=width_i,
        k_align=_NVFP4_BLOCK_K,
        op_name="triton_fused_swiglu_to_nvfp4_cuda",
        require_2d=True,
    )
    m = int(gu_2d.shape[0])
    with _cuda_device_context(gu_2d.device):
        if m == 0:
            empty_fp4 = torch.empty((0, width_i // 2), device=gu_2d.device, dtype=torch.uint8).view(
                torch.float4_e2m1fn_x2
            )
            empty_sc = torch.zeros((0,), device=gu_2d.device, dtype=torch.float8_e4m3fn)
            return empty_fp4, empty_sc
        if gu_2d.stride(1) != 1:
            gu_2d = gu_2d.contiguous()
        m_pad, k_pad = _padded_scale_shape(m, width_i)
        out_fp4 = torch.empty((m, width_i // 2), device=gu_2d.device, dtype=torch.uint8)
        out_sc = torch.zeros((m_pad * k_pad,), device=gu_2d.device, dtype=torch.float8_e4m3fn)
        block_r = 16 if m <= 64 else 32
        _fused_swiglu_to_nvfp4_kernel[(triton.cdiv(m, block_r), width_i // _NVFP4_BLOCK_K)](
            gu_2d,
            out_fp4,
            out_sc,
            m,
            W=width_i,
            stride_gum=gu_2d.stride(0),
            stride_om=out_fp4.stride(0),
            num_c_outer=width_i // _NVFP4_BLOCK_K,
            prescale=float(prescale),
            BLOCK_R=block_r,
            num_warps=4,
        )
        return out_fp4.view(torch.float4_e2m1fn_x2), out_sc


def _quantize_nvfp4_weight_torch(
    weight_nk: Any,
    *,
    prescale: float = _NVFP4_WEIGHT_PRESCALE,
) -> tuple[Any, Any]:
    """Quantize ``[N, K]`` weight into ``(float4_e2m1fn_x2, swizzled_fp8_scales)``."""
    if not hasattr(torch, "float4_e2m1fn_x2"):
        raise RuntimeError("BlackwellNVFP4Linear requires PyTorch with torch.float4_e2m1fn_x2 support")
    if getattr(weight_nk, "ndim", None) != 2:
        raise ValueError(f"NVFP4 weight must be 2D, got ndim={getattr(weight_nk, 'ndim', None)}")
    n, k = int(weight_nk.shape[0]), int(weight_nk.shape[1])
    if n <= 0 or k <= 0:
        raise ValueError(f"NVFP4 weight dimensions must be positive, got ({n}, {k})")
    if k % _NVFP4_BLOCK_K != 0 or n % _NVFP4_OUT_ALIGN != 0:
        raise ValueError(
            f"NVFP4 weight quantization requires K % {_NVFP4_BLOCK_K} == 0 and "
            f"N % {_NVFP4_OUT_ALIGN} == 0, got ({n}, {k})"
        )
    with _cuda_device_context(weight_nk.device):
        if (
            _nvfp4_quant_swizzle_kernel is not None
            and weight_nk.is_cuda
            and weight_nk.dtype == torch.bfloat16
            and resolve_nvfp4_backend(_get_cached_device_capability(weight_nk.device)) is not None
        ):
            return triton_quantize_nvfp4_cuda(weight_nk.contiguous(), prescale=prescale)

        wf = weight_nk.detach().float() * float(prescale)
        blocks = wf.view(n, k // _NVFP4_GROUP_SIZE, _NVFP4_GROUP_SIZE)
        amax = blocks.abs().amax(dim=-1)
        sc_fp8 = (amax / _NVFP4_MAX_VALUE).clamp(min=_NVFP4_SCALE_MIN, max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        normed = (blocks / sc_fp8.float().unsqueeze(-1).clamp(min=_NVFP4_INV_SCALE_EPS)).clamp(
            -_NVFP4_MAX_VALUE, _NVFP4_MAX_VALUE
        )
        sign = (normed < 0.0).to(torch.uint8)
        mag = normed.abs()
        code = (
            (mag >= 0.25).to(torch.uint8)
            + (mag >= 0.75).to(torch.uint8)
            + (mag >= 1.25).to(torch.uint8)
            + (mag >= 1.75).to(torch.uint8)
            + (mag >= 2.50).to(torch.uint8)
            + (mag >= 3.50).to(torch.uint8)
            + (mag >= 5.00).to(torch.uint8)
        )
        e2m1 = ((sign << 3) | code).view(n, k)
        packed = ((e2m1[:, 1::2] << 4) | e2m1[:, 0::2]).contiguous().view(torch.float4_e2m1fn_x2)
        return packed, to_cublaslt_blocked_128x4_torch(sc_fp8)


def _move_buffer_preserving_dtype(buf: Any, target_device: Any) -> Any:
    if hasattr(torch, "float4_e2m1fn_x2") and buf.dtype == torch.float4_e2m1fn_x2:
        return buf.view(torch.uint8).to(device=target_device).view(torch.float4_e2m1fn_x2)
    return buf.to(device=target_device)


def _validate_linear_dims(
    in_features: int,
    out_features: int,
    *,
    k_align: int,
    n_align: int,
    cls_name: str,
) -> tuple[int, int]:
    in_f = int(in_features)
    out_f = int(out_features)
    if in_f <= 0 or out_f <= 0:
        raise ValueError(f"{cls_name} requires positive dimensions, got ({in_f}, {out_f})")
    if in_f % k_align != 0 or out_f % n_align != 0:
        raise ValueError(
            f"{cls_name} requires in_features % {k_align} == 0 and "
            f"out_features % {n_align} == 0, got ({in_f}, {out_f})"
        )
    return in_f, out_f


if nn is not None:

    class _QuantizedLinearBase(nn.Module):
        """Base module protecting low-precision quantized buffers from recursive dtype casts."""

        _is_quantized_linear: bool = True
        _PROTECTED_QUANT_BUFFERS: frozenset[str] = frozenset()

        def _apply(self, fn: Callable[[Any], Any], recurse: bool = True):
            if recurse:
                for module in self.children():
                    module._apply(fn)

            for key, param in self._parameters.items():
                if param is not None:
                    with torch.no_grad():
                        param_applied = fn(param)
                    if param_applied is not param:
                        self._parameters[key] = nn.Parameter(
                            param_applied, requires_grad=param.requires_grad
                        )

            for key, buf in self._buffers.items():
                if buf is None:
                    continue
                if key in self._PROTECTED_QUANT_BUFFERS:
                    # Probe target device via an int8 sentinel so dtype casts (.bfloat16/.half/.float)
                    # never corrupt FP4/FP8/scale buffers while device moves (.to("cuda")/.cpu()) work.
                    probe = fn(torch.empty(0, device=buf.device, dtype=torch.int8))
                    if probe.device != buf.device:
                        self._buffers[key] = _move_buffer_preserving_dtype(buf, probe.device)
                else:
                    self._buffers[key] = fn(buf)
            return self

    class BlackwellNVFP4Linear(_QuantizedLinearBase):
        """Native Blackwell (sm_120) NVFP4 W4A4 linear layer via Triton + ``torch._scaled_mm``."""

        _PROTECTED_QUANT_BUFFERS = frozenset({"weight_fp4", "weight_scales"})

        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            w_prescale: float = _NVFP4_WEIGHT_PRESCALE,
            a_prescale: float = _NVFP4_ACT_PRESCALE,
            has_bias: bool = False,
            device: Any = None,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            if not hasattr(torch, "float4_e2m1fn_x2"):
                raise RuntimeError("BlackwellNVFP4Linear requires PyTorch with torch.float4_e2m1fn_x2")
            in_f, out_f = _validate_linear_dims(
                in_features,
                out_features,
                k_align=_NVFP4_BLOCK_K,
                n_align=_NVFP4_OUT_ALIGN,
                cls_name="BlackwellNVFP4Linear",
            )
            self.in_features = in_f
            self.out_features = out_f
            self.w_prescale = float(w_prescale)
            self.a_prescale = float(a_prescale)
            self.out_inv_scale = 1.0 / (self.w_prescale * self.a_prescale)
            self._needs_out_scale = abs(self.out_inv_scale - 1.0) > _OUT_SCALE_ATOL

            n_pad, k_pad = _padded_scale_shape(self.out_features, self.in_features)
            self.register_buffer(
                "weight_fp4",
                torch.empty(
                    (self.out_features, self.in_features // 2),
                    device=device,
                    dtype=torch.uint8,
                ).view(torch.float4_e2m1fn_x2),
            )
            self.register_buffer(
                "weight_scales",
                torch.zeros((n_pad * k_pad,), device=device, dtype=torch.float8_e4m3fn),
            )
            if has_bias:
                self.bias = nn.Parameter(
                    torch.zeros(self.out_features, device=device, dtype=dtype or torch.bfloat16)
                )
            else:
                self.register_parameter("bias", None)

        @classmethod
        def from_linear(
            cls,
            linear: nn.Linear,
            *,
            w_prescale: float = _NVFP4_WEIGHT_PRESCALE,
            a_prescale: float = _NVFP4_ACT_PRESCALE,
        ) -> "BlackwellNVFP4Linear":
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
            with _cuda_device_context(linear.weight.device):
                mod = cls(
                    linear.in_features,
                    linear.out_features,
                    w_prescale=w_prescale,
                    a_prescale=a_prescale,
                    has_bias=linear.bias is not None,
                    device=linear.weight.device,
                    dtype=linear.weight.dtype,
                )
                w_fp4, w_sc = _quantize_nvfp4_weight_torch(linear.weight.data, prescale=w_prescale)
                mod.weight_fp4.view(torch.uint8).copy_(w_fp4.view(torch.uint8))
                mod.weight_scales.copy_(w_sc)
                if linear.bias is not None and mod.bias is not None:
                    mod.bias.data.copy_(linear.bias.data)
            return mod

        def _scaled_mm_forward(
            self,
            inp_2d: torch.Tensor,
            orig_shape: tuple[int, ...],
            quantize_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        ) -> torch.Tensor:
            with _cuda_device_context(inp_2d.device):
                if not inp_2d.is_contiguous():
                    inp_2d = inp_2d.contiguous()
                m = int(inp_2d.shape[0])
                if m == 0:
                    return torch.empty(
                        (*orig_shape[:-1], self.out_features),
                        device=inp_2d.device,
                        dtype=inp_2d.dtype,
                    )
                pad_m = 0
                if m < _NVFP4_MIN_ROWS:
                    pad_m = _NVFP4_MIN_ROWS - m
                    inp_2d = torch.nn.functional.pad(inp_2d, (0, 0, 0, pad_m))
                a_fp4, scale_a = quantize_fn(inp_2d)
                out = torch._scaled_mm(
                    a_fp4,
                    self.weight_fp4.t(),
                    scale_a=scale_a,
                    scale_b=self.weight_scales,
                    out_dtype=torch.bfloat16,
                )
                if self._needs_out_scale:
                    out.mul_(self.out_inv_scale)
                if pad_m:
                    out = out[:m]
                if self.bias is not None:
                    bias = self.bias if self.bias.dtype == out.dtype else self.bias.to(dtype=out.dtype)
                    out = out + bias
                return out.reshape(*orig_shape[:-1], self.out_features)

        def forward_from_gate_up(self, gate_up: torch.Tensor, width: int) -> torch.Tensor:
            """Fused epilogue: SwiGLU(gate_up) -> NVFP4 quant+swizzle -> ``_scaled_mm``."""
            width_i = int(width)
            if width_i != self.in_features:
                raise ValueError(
                    f"BlackwellNVFP4Linear.forward_from_gate_up expected width={self.in_features}, "
                    f"got {width_i}"
                )
            if gate_up.ndim < 1 or int(gate_up.shape[-1]) != 2 * self.in_features:
                raise ValueError(
                    f"BlackwellNVFP4Linear.forward_from_gate_up expected last dim {2 * self.in_features}, "
                    f"got shape {tuple(gate_up.shape)}"
                )
            gu_2d = gate_up.reshape(-1, 2 * width_i)
            return self._scaled_mm_forward(
                gu_2d,
                tuple(gate_up.shape),
                lambda t: triton_fused_swiglu_to_nvfp4_cuda(t, width_i, prescale=self.a_prescale),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim < 1 or int(x.shape[-1]) != self.in_features:
                raise ValueError(
                    f"BlackwellNVFP4Linear.forward expected last dim {self.in_features}, "
                    f"got shape {tuple(x.shape)}"
                )
            x_2d = x.reshape(-1, self.in_features)
            return self._scaled_mm_forward(
                x_2d,
                tuple(x.shape),
                lambda t: triton_quantize_nvfp4_cuda(t, prescale=self.a_prescale),
            )

    class DirectFP8Linear(_QuantizedLinearBase):
        """Native FP8 W8A8 linear layer via Triton rowwise quant + ``torch._scaled_mm``."""

        _PROTECTED_QUANT_BUFFERS = frozenset({"weight_fp8", "weight_scale"})

        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            has_bias: bool = False,
            device: Any = None,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            if not hasattr(torch, "float8_e4m3fn"):
                raise RuntimeError("DirectFP8Linear requires PyTorch with torch.float8_e4m3fn")
            in_f, out_f = _validate_linear_dims(
                in_features,
                out_features,
                k_align=_FP8_DIM_ALIGN,
                n_align=_FP8_DIM_ALIGN,
                cls_name="DirectFP8Linear",
            )
            self.in_features = in_f
            self.out_features = out_f
            self.register_buffer(
                "weight_fp8",
                torch.empty(
                    (self.out_features, self.in_features),
                    device=device,
                    dtype=torch.float8_e4m3fn,
                ),
            )
            self.register_buffer(
                "weight_scale",
                torch.ones((1, self.out_features), device=device, dtype=torch.float32),
            )
            if has_bias:
                self.bias = nn.Parameter(
                    torch.zeros(self.out_features, device=device, dtype=dtype or torch.bfloat16)
                )
            else:
                self.register_parameter("bias", None)

        @classmethod
        def from_linear(cls, linear: nn.Linear) -> "DirectFP8Linear":
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
            with _cuda_device_context(linear.weight.device):
                mod = cls(
                    linear.in_features,
                    linear.out_features,
                    has_bias=linear.bias is not None,
                    device=linear.weight.device,
                    dtype=linear.weight.dtype,
                )
                with torch.no_grad():
                    wf = linear.weight.detach().float()
                    sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=_FP8_SCALE_EPS) / _FP8_E4M3_MAX
                    w_q = (wf / sc).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
                    mod.weight_fp8.copy_(w_q)
                    mod.weight_scale.copy_(sc.t().contiguous())
                    if linear.bias is not None and mod.bias is not None:
                        mod.bias.data.copy_(linear.bias.data)
            return mod

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim < 1 or int(x.shape[-1]) != self.in_features:
                raise ValueError(
                    f"DirectFP8Linear.forward expected last dim {self.in_features}, "
                    f"got shape {tuple(x.shape)}"
                )
            orig_shape = x.shape
            k = self.in_features
            x_2d = x.reshape(-1, k)
            _validate_cuda_bf16_triton(
                x_2d,
                require_nvfp4_backend=False,
                min_sm=_MIN_SM_FP8,
                k_dim=k,
                k_align=_FP8_DIM_ALIGN,
                op_name="DirectFP8Linear.forward",
                require_2d=True,
            )
            with _cuda_device_context(x_2d.device):
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                m = int(x_2d.shape[0])
                if m == 0:
                    return torch.empty(
                        (*orig_shape[:-1], self.out_features),
                        device=x.device,
                        dtype=x.dtype,
                    )
                y_fp8 = torch.empty((m, k), device=x_2d.device, dtype=torch.float8_e4m3fn)
                sa = torch.empty((m, 1), device=x_2d.device, dtype=torch.float32)
                block = triton.next_power_of_2(k)
                warps = 8 if block >= 2048 else 4
                _fp8_rowwise_quant_kernel[(m,)](x_2d, y_fp8, sa, K=k, BLOCK=block, num_warps=warps)
                out = torch._scaled_mm(
                    y_fp8,
                    self.weight_fp8.t(),
                    scale_a=sa,
                    scale_b=self.weight_scale,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
                if self.bias is not None:
                    bias = self.bias if self.bias.dtype == out.dtype else self.bias.to(dtype=out.dtype)
                    out = out + bias
                return out.reshape(*orig_shape[:-1], self.out_features)

    def _probe_nvfp4_sm120(dev: Any) -> tuple[bool, str]:
        target_dev = _resolve_cuda_device(dev)
        try:
            with _cuda_device_context(target_dev), torch.no_grad():
                lin = nn.Linear(_PROBE_DIM, _PROBE_DIM, bias=False, device=target_dev, dtype=torch.bfloat16)
                mod = BlackwellNVFP4Linear.from_linear(lin)
                x = torch.randn(_PROBE_ROWS, _PROBE_DIM, device=target_dev, dtype=torch.bfloat16)
                y = mod(x)
                torch.cuda.synchronize(target_dev)
                if torch.isfinite(y).all():
                    return True, "ok:BlackwellNVFP4Linear"
                return False, "non_finite_output"
        except (QuantizationCapabilityError, NotImplementedError, ImportError, RuntimeError) as exc:
            if not _is_unsupported_capability_error(exc):
                raise
            return False, f"{type(exc).__name__}:{str(exc)[:160]}"

    register_nvfp4_backend(
        NVFP4BackendSpec(
            sm_arch=_SM120_ARCH,
            name="blackwell_sm120_triton_scaled_mm",
            linear_cls=BlackwellNVFP4Linear,
            quantize_fn=triton_quantize_nvfp4_cuda,
            fused_swiglu_quantize_fn=triton_fused_swiglu_to_nvfp4_cuda,
            probe_fn=_probe_nvfp4_sm120,
        ),
        overwrite=True,
    )

else:  # pragma: no cover
    BlackwellNVFP4Linear = None  # type: ignore[assignment]
    DirectFP8Linear = None  # type: ignore[assignment]


def is_quantized_linear(module: Any) -> bool:
    """Return True if ``module`` is a quantized linear module managed by this package."""
    return bool(getattr(module, "_is_quantized_linear", False))


def probe_quantization_capabilities(
    device: Any = "cuda",
    *,
    run_kernel_probe: bool = True,
) -> dict[str, Any]:
    """Probe native PyTorch + Triton NVFP4/FP8 capabilities using registered SM backends."""
    info: dict[str, Any] = {
        "torch_version": getattr(torch, "__version__", None) if torch is not None else None,
        "cuda_version": getattr(getattr(torch, "version", None), "cuda", None) if torch is not None else None,
        "triton_available": triton is not None,
        "cuda_available": False,
        "device": str(device),
        "sm": None,
        "has_float4_e2m1fn_x2": bool(torch is not None and hasattr(torch, "float4_e2m1fn_x2")),
        "has_float8_e4m3fn": bool(torch is not None and hasattr(torch, "float8_e4m3fn")),
        "registered_nvfp4_backends": [list(sm) for sm in list_registered_nvfp4_backends()],
        "nvfp4_backend": None,
        "nvfp4_supported": False,
        "fp8_supported": False,
        "details": {},
    }
    if torch is None:
        info["details"]["reason"] = "torch_unavailable"
        return info

    dev = torch.device(device)
    info["device"] = str(dev)
    if dev.type != "cuda":
        info["details"]["reason"] = f"device_{dev.type}"
        return info
    if not torch.cuda.is_available():
        info["details"]["reason"] = "cuda_unavailable"
        return info

    info["cuda_available"] = True
    dev = _resolve_cuda_device(dev)
    info["device"] = str(dev)
    cap = _get_cached_device_capability(dev)
    info["sm"] = [cap[0], cap[1]]

    if not info["triton_available"]:
        info["details"]["reason"] = "triton_unavailable"
        return info

    has_scaled_mm = bool(hasattr(torch, "_scaled_mm"))
    nvfp4_backend = resolve_nvfp4_backend(cap)
    can_nvfp4 = (
        nvfp4_backend is not None
        and has_scaled_mm
        and info["has_float4_e2m1fn_x2"]
        and info["has_float8_e4m3fn"]
    )
    can_fp8 = cap >= _MIN_SM_FP8 and has_scaled_mm and info["has_float8_e4m3fn"]

    if not run_kernel_probe:
        info["nvfp4_supported"] = can_nvfp4
        info["nvfp4_backend"] = nvfp4_backend.name if can_nvfp4 and nvfp4_backend is not None else None
        info["fp8_supported"] = can_fp8
        info["details"]["nvfp4"] = (
            f"capability_ok:{nvfp4_backend.name}"
            if can_nvfp4 and nvfp4_backend is not None
            else f"no_registered_nvfp4_backend_for_sm{cap[0]}{cap[1]}"
        )
        info["details"]["fp8"] = "capability_ok" if can_fp8 else f"unsupported_sm_{cap[0]}{cap[1]}"
        return info

    with _cuda_device_context(dev):
        if can_nvfp4 and nvfp4_backend is not None:
            if nvfp4_backend.probe_fn is not None:
                ok, detail = nvfp4_backend.probe_fn(dev)
            else:
                ok, detail = True, f"ok:{nvfp4_backend.name}"
            info["nvfp4_supported"] = ok
            info["nvfp4_backend"] = nvfp4_backend.name if ok else None
            info["details"]["nvfp4"] = detail
        else:
            info["details"]["nvfp4"] = f"no_registered_nvfp4_backend_for_sm{cap[0]}{cap[1]}"

        if can_fp8 and DirectFP8Linear is not None:
            try:
                with torch.no_grad():
                    lin = nn.Linear(_PROBE_DIM, _PROBE_DIM, bias=False, device=dev, dtype=torch.bfloat16)
                    mod = DirectFP8Linear.from_linear(lin)
                    x = torch.randn(_PROBE_ROWS, _PROBE_DIM, device=dev, dtype=torch.bfloat16)
                    y = mod(x)
                    torch.cuda.synchronize(dev)
                    if torch.isfinite(y).all():
                        info["fp8_supported"] = True
                        info["details"]["fp8"] = "ok:DirectFP8Linear"
                    else:
                        info["details"]["fp8"] = "non_finite_output"
            except (QuantizationCapabilityError, NotImplementedError, ImportError, RuntimeError) as exc:
                if not _is_unsupported_capability_error(exc):
                    raise
                info["details"]["fp8"] = f"{type(exc).__name__}:{str(exc)[:160]}"
        else:
            info["details"]["fp8"] = f"requires_sm89_and_float8_got_sm{cap[0]}{cap[1]}"

    return info


def _describe_unavailable_hardware(capabilities: dict[str, Any]) -> str:
    sm = capabilities.get("sm")
    if sm is not None:
        return f"sm_{sm[0]}{sm[1]}"
    return str(capabilities.get("details", {}).get("reason") or capabilities.get("device", "unknown"))


def resolve_effective_quantization_mode(
    requested_mode: str,
    capabilities: dict[str, Any],
    *,
    allow_fallback: bool = False,
) -> tuple[str, str]:
    """Resolve ``requested_mode`` against hardware capabilities and registered SM backends.

    Contract:
      - ``"none"``: always returns ``("none", "disabled")``.
      - ``"auto"``: selects ``"nvfp4_fp8down"`` when an NVFP4 SM backend and FP8 are both
        supported (e.g. Blackwell sm_120), ``"nvfp4"`` if only NVFP4 is supported, ``"fp8"``
        on sm_89/sm_90 or unregistered SMs with FP8 support, or gracefully falls back to
        ``"none"`` (BF16) on unsupported hardware.
      - Explicit modes (``"nvfp4_fp8down"``, ``"nvfp4"``, ``"fp8"``): succeed when
        supported; otherwise raise ``RuntimeError`` (fail-closed) unless
        ``allow_fallback=True``, in which case they fall back to ``"none"``.
    """
    mode = resolve_quantization_mode(requested_mode, env={})
    if mode == "none":
        return "none", "disabled"

    nvfp4_ok = bool(capabilities.get("nvfp4_supported"))
    fp8_ok = bool(capabilities.get("fp8_supported"))
    hw = _describe_unavailable_hardware(capabilities)

    if mode == "auto":
        if nvfp4_ok and fp8_ok:
            return "nvfp4_fp8down", f"auto_selected_{hw.replace('_', '')}_nvfp4_fp8down"
        if nvfp4_ok:
            return "nvfp4", f"auto_selected_{hw.replace('_', '')}_nvfp4"
        if fp8_ok:
            return "fp8", f"auto_selected_fp8_{hw}"
        return "none", f"fallback_bf16:{hw}"

    supported = {
        "nvfp4_fp8down": nvfp4_ok and fp8_ok,
        "nvfp4": nvfp4_ok,
        "fp8": fp8_ok,
    }[mode]
    if supported:
        return mode, "requested"

    if allow_fallback:
        return "none", f"fallback_bf16:{mode}_unsupported_on_{hw}"

    raise QuantizationCapabilityError(
        f"Quantization mode {mode!r} is not supported on {hw} "
        f"(nvfp4_supported={nvfp4_ok}, fp8_supported={fp8_ok}). "
        f"Use quantization='auto' for hardware-aware fallback or quantization='none' for BF16."
    )


def _set_submodule(root: Any, qual_name: str, new_mod: Any) -> None:
    parts = qual_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _infer_device(model: Any) -> Any:
    if hasattr(model, "parameters"):
        first_param = next(model.parameters(), None)
        if first_param is not None:
            return first_param.device
    if hasattr(model, "buffers"):
        first_buf = next(model.buffers(), None)
        if first_buf is not None:
            return first_buf.device
    return torch.device("cpu")


def _build_quantized_linear(
    linear: Any,
    *,
    active_mode: str,
    domain: str,
    leaf: str,
    vision_mode: str,
    nvfp4_linear_cls: type[Any],
) -> Any:
    if domain == "vision":
        if vision_mode == "nvfp4":
            return nvfp4_linear_cls.from_linear(linear)
        return DirectFP8Linear.from_linear(linear)

    if active_mode == "fp8":
        return DirectFP8Linear.from_linear(linear)
    if active_mode == "nvfp4_fp8down" and leaf == "down_proj":
        return DirectFP8Linear.from_linear(linear)
    return nvfp4_linear_cls.from_linear(linear)


def apply_quantization(
    model: Any,
    *,
    mode: str | None = DEFAULT_QUANTIZATION_MODE,
    policy: QuantizationPolicy | None = None,
    device: Any = None,
    fuse_projections: bool = True,
    allow_fallback: bool = False,
    run_kernel_probe: bool = True,
) -> QuantizationReport:
    """Apply optional NVFP4 or FP8 quantization to a ``DecisionModel`` in-place."""
    requested = resolve_quantization_mode(mode, env={})
    pol = policy or QuantizationPolicy()

    if requested == "none":
        return QuantizationReport(
            requested_mode="none",
            active_mode="none",
            enabled=False,
            reason="disabled",
            vision_mode=pol.vision_mode,
        )

    if torch is None or nn is None:
        raise QuantizationCapabilityError("PyTorch is required to apply quantization")

    assert_model_ready_for_quantization(model)
    if not hasattr(model, "named_modules") or not callable(getattr(model, "named_modules", None)):
        raise TypeError("apply_quantization requires an nn.Module with named_modules().")

    target_device = _infer_device(model) if device is None else torch.device(device)
    cuda_available = False
    if target_device.type == "cuda":
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            target_device = _resolve_cuda_device(target_device)

    exec_ctx = _cuda_device_context(target_device) if cuda_available else nullcontext()
    with exec_ctx:
        capabilities = probe_quantization_capabilities(
            target_device, run_kernel_probe=run_kernel_probe
        )
        active_mode, reason = resolve_effective_quantization_mode(
            requested,
            capabilities,
            allow_fallback=allow_fallback,
        )

        if active_mode == "none":
            return QuantizationReport(
                requested_mode=requested,
                active_mode="none",
                enabled=False,
                reason=reason,
                vision_mode=pol.vision_mode,
                capabilities=capabilities,
            )

        pre_head_audit = audit_protected_heads(model)
        if not pre_head_audit["passed"]:
            raise RuntimeError(
                f"Protected head FP32 pre-flight audit failed: {pre_head_audit['violations']}"
            )

        nvfp4_backend = resolve_nvfp4_backend(capabilities.get("sm"))
        nvfp4_linear_cls = (
            nvfp4_backend.linear_cls if nvfp4_backend is not None else BlackwellNVFP4Linear
        )

        t0 = time.perf_counter()
        fusion_dict: dict[str, int] = {}
        rollback_fusion: Callable[[], None] | None = None
        committed_originals: list[tuple[str, Any]] = []
        skipped_reasons: dict[str, int] = {}
        llm_count = 0
        vision_count = 0
        skipped_count = 0

        try:
            if fuse_projections:
                fusion_summary, rollback_fusion = _fuse_decision_model_projections_with_rollback(model)
                fusion_dict = fusion_summary.to_dict()

            candidates = [
                (qual_name, mod)
                for qual_name, mod in model.named_modules()
                if isinstance(mod, nn.Linear)
            ]

            staged_replacements: list[tuple[str, Any, Any, str]] = []
            with torch.no_grad():
                for qual_name, mod in candidates:
                    eligible, domain, skip_reason = is_quantizable_linear(
                        qual_name,
                        in_features=mod.in_features,
                        out_features=mod.out_features,
                        has_bias=mod.bias is not None,
                        policy=pol,
                    )
                    if not eligible:
                        skipped_count += 1
                        skipped_reasons[skip_reason] = skipped_reasons.get(skip_reason, 0) + 1
                        continue

                    leaf = qual_name.rsplit(".", 1)[-1].lower()
                    quant_mod = _build_quantized_linear(
                        mod,
                        active_mode=active_mode,
                        domain=domain,
                        leaf=leaf,
                        vision_mode=pol.vision_mode,
                        nvfp4_linear_cls=nvfp4_linear_cls,
                    )
                    staged_replacements.append((qual_name, mod, quant_mod, domain))

                for qual_name, orig_mod, quant_mod, domain in staged_replacements:
                    _set_submodule(model, qual_name, quant_mod)
                    committed_originals.append((qual_name, orig_mod))
                    if domain == "vision":
                        vision_count += 1
                    else:
                        llm_count += 1

            head_audit = audit_protected_heads(model)
            if not head_audit["passed"]:
                raise RuntimeError(f"Protected head FP32 audit failed: {head_audit['violations']}")

            setattr(model, "_quantization_active", True)
            tag_module_tree_owner(model, "_sensenova_quant_owner_ref", model)
        except BaseException:
            for qual_name, orig_mod in reversed(committed_originals):
                try:
                    _set_submodule(model, qual_name, orig_mod)
                except Exception:
                    pass
            if rollback_fusion is not None:
                rollback_fusion()
            clear_module_tree_owner(model, "_sensenova_quant_owner_ref", model)
            if hasattr(model, "_quantization_active") and rollback_fusion is None:
                try:
                    delattr(model, "_quantization_active")
                except (AttributeError, TypeError):
                    pass
            raise

        rollback_fusion = None
        del committed_originals
        del candidates
        del staged_replacements
        gc.collect()
        if cuda_available:
            torch.cuda.empty_cache()

    return QuantizationReport(
        requested_mode=requested,
        active_mode=active_mode,
        enabled=True,
        reason=reason,
        vision_mode=pol.vision_mode,
        quantized_llm_layers=llm_count,
        quantized_vision_layers=vision_count,
        skipped_layers=skipped_count,
        quantize_time_s=time.perf_counter() - t0,
        fusion=fusion_dict,
        head_audit=head_audit,
        skipped_reasons=skipped_reasons,
        capabilities=capabilities,
    )
