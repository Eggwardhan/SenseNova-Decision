"""Optional CUDA acceleration runtime with lazy PyTorch and Triton imports."""

from __future__ import annotations

import importlib
from typing import Any

from .constants import (
    CUDA_GRAPH_MODES,
    DEFAULT_GRAPH_BUCKETS,
    DEFAULT_QUANTIZATION_MODE,
    HIGH_SMEM_MIN_BYTES,
    MAX_FUSED_SWIGLU_TOKENS,
    PROTECTED_AUX_HEAD_NAMES,
    QUANTIZATION_MODES,
    WARMUP_GRAPH_BUCKETS,
    build_bucket_mask_and_readout,
    has_expandable_segments,
    resolve_cuda_graph_mode,
    resolve_quantization_mode,
    select_bucket,
)

_LAZY_EXPORTS: dict[str, str] = {
    "_autocast_disabled_ctx": ".precision",
    "_is_low_precision_float_dtype": ".precision",
    "cast_backbone_preserving_fp32_norm": ".precision",
    "describe_readout_precision": ".precision",
    "discover_auxiliary_heads": ".precision",
    "enforce_fp32_heads": ".precision",
    "fp32_lm_head_logits": ".precision",
    "install_fp32_final_norm": ".precision",
    "is_qwen35_one_plus_w_rmsnorm": ".precision",
    "qwen35_rmsnorm_fp32": ".precision",
    "safe_decision_model_to": ".precision",
    "uninstall_fp32_final_norm": ".precision",
    "FLAKernelSpec": ".fla_cache",
    "FLA_8_KERNEL_SPECS": ".fla_cache",
    "configure_fla_kernels": ".fla_cache",
    "is_high_smem_capability": ".fla_cache",
    "probe_linear_attention_fast_path": ".fla_cache",
    "release_fla_lease": ".fla_cache",
    "unconfigure_fla_kernels": ".fla_cache",
    "install_fast_prefill": ".fused_ops",
    "sync_fast_prefill": ".fused_ops",
    "uninstall_fast_prefill": ".fused_ops",
    "BucketedCUDAGraphRunner": ".cuda_graph",
    "CUDAGraphStats": ".cuda_graph",
    "_GraphBucketSlot": ".cuda_graph",
    "SingleThreadInferenceExecutor": ".executor",
    "resolve_target_device": ".executor",
    "BlackwellNVFP4Linear": ".quantization",
    "DirectFP8Linear": ".quantization",
    "FusionSummary": ".quantization",
    "NVFP4BackendSpec": ".quantization",
    "QuantizationCapabilityError": ".quantization",
    "QuantizationPolicy": ".quantization",
    "QuantizationReport": ".quantization",
    "apply_fused_swiglu": ".quantization",
    "apply_quantization": ".quantization",
    "audit_protected_heads": ".quantization",
    "clear_fusion_caches": ".quantization",
    "fuse_decision_model_projections": ".quantization",
    "is_quantizable_linear": ".quantization",
    "is_quantized_linear": ".quantization",
    "list_registered_nvfp4_backends": ".quantization",
    "probe_quantization_capabilities": ".quantization",
    "register_nvfp4_backend": ".quantization",
    "resolve_effective_quantization_mode": ".quantization",
    "resolve_nvfp4_backend": ".quantization",
}

__all__ = [
    "CUDA_GRAPH_MODES",
    "DEFAULT_GRAPH_BUCKETS",
    "DEFAULT_QUANTIZATION_MODE",
    "HIGH_SMEM_MIN_BYTES",
    "MAX_FUSED_SWIGLU_TOKENS",
    "PROTECTED_AUX_HEAD_NAMES",
    "QUANTIZATION_MODES",
    "WARMUP_GRAPH_BUCKETS",
    "build_bucket_mask_and_readout",
    "has_expandable_segments",
    "resolve_cuda_graph_mode",
    "resolve_quantization_mode",
    "select_bucket",
    *sorted(_LAZY_EXPORTS),
]


def __getattr__(name: str) -> Any:
    rel_mod = _LAZY_EXPORTS.get(name)
    if rel_mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(rel_mod, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val
