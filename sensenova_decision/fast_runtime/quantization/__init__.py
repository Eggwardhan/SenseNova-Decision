"""Optional Blackwell NVFP4 and FP8 quantization plugin for ``fast_runtime``.

Provides hardware-aware, zero-dependency quantization using native PyTorch
``torch._scaled_mm`` and Triton kernels, with strict FP32 protection for all
decision, localization, confidence, and readout-norm modules.
"""

from __future__ import annotations

from .fusion import (
    FusionSummary,
    apply_fused_swiglu,
    clear_fusion_caches,
    fuse_decision_model_projections,
)
from .nvfp4 import (
    BlackwellNVFP4Linear,
    DirectFP8Linear,
    NVFP4BackendSpec,
    QuantizationCapabilityError,
    apply_quantization,
    is_quantized_linear,
    list_registered_nvfp4_backends,
    probe_quantization_capabilities,
    register_nvfp4_backend,
    resolve_effective_quantization_mode,
    resolve_nvfp4_backend,
    triton_fused_swiglu_to_nvfp4_cuda,
    triton_quantize_nvfp4_cuda,
)
from .policy import (
    ELIGIBLE_LLM_PROJ_NAMES,
    ELIGIBLE_VISION_PROJ_NAMES,
    PROTECTED_PATH_SEGMENTS,
    VALID_VISION_MODES,
    QuantizationPolicy,
    QuantizationReport,
    audit_protected_heads,
    is_quantizable_linear,
)

__all__ = [
    "BlackwellNVFP4Linear",
    "DirectFP8Linear",
    "ELIGIBLE_LLM_PROJ_NAMES",
    "ELIGIBLE_VISION_PROJ_NAMES",
    "FusionSummary",
    "NVFP4BackendSpec",
    "PROTECTED_PATH_SEGMENTS",
    "QuantizationCapabilityError",
    "QuantizationPolicy",
    "QuantizationReport",
    "VALID_VISION_MODES",
    "apply_fused_swiglu",
    "apply_quantization",
    "audit_protected_heads",
    "clear_fusion_caches",
    "fuse_decision_model_projections",
    "is_quantizable_linear",
    "is_quantized_linear",
    "list_registered_nvfp4_backends",
    "probe_quantization_capabilities",
    "register_nvfp4_backend",
    "resolve_effective_quantization_mode",
    "resolve_nvfp4_backend",
    "triton_fused_swiglu_to_nvfp4_cuda",
    "triton_quantize_nvfp4_cuda",
]
