"""Optional CUDA acceleration runtime with lazy PyTorch and Triton imports."""

from __future__ import annotations

import importlib
from typing import Any

from .constants import (
    BLOCK_BIDIRECTIONAL_MODES,
    CUDA_GRAPH_MODES,
    DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_KV_BYTES,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_MASK_BYTES,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_PAD_RATIO,
    DEFAULT_BLOCK_BIDIR_MAX_EAGER_SUFFIX_TOKENS,
    DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS,
    DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS,
    DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS,
    DEFAULT_GRAPH_BUCKETS,
    HIGH_SMEM_MIN_BYTES,
    MAX_FUSED_SWIGLU_TOKENS,
    PROTECTED_AUX_HEAD_NAMES,
    WARMUP_GRAPH_BUCKETS,
    build_bucket_mask_and_readout,
    extract_attention_config_dict,
    has_expandable_segments,
    parse_strict_bool,
    resolve_attention_config_flags,
    resolve_block_bidirectional_mode,
    resolve_cuda_graph_mode,
    select_block_bidir_bucket,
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
    "BlockBidirectionalRunner": ".block_bidirectional",
    "BlockBidirectionalStats": ".block_bidirectional",
    "PackedSharedStateBatch": ".block_bidirectional",
    "build_block_bidirectional_mask": ".block_bidirectional",
    "detect_block_bidirectional_capability": ".block_bidirectional",
    "estimate_shared_state_token_savings": ".block_bidirectional",
    "longest_common_token_prefix": ".block_bidirectional",
    "pack_shared_state_questions": ".block_bidirectional",
    "SingleThreadInferenceExecutor": ".executor",
    "resolve_target_device": ".executor",
}

__all__ = [
    "BLOCK_BIDIRECTIONAL_MODES",
    "CUDA_GRAPH_MODES",
    "DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS",
    "DEFAULT_BLOCK_BIDIR_MAX_EAGER_KV_BYTES",
    "DEFAULT_BLOCK_BIDIR_MAX_EAGER_MASK_BYTES",
    "DEFAULT_BLOCK_BIDIR_MAX_EAGER_PAD_RATIO",
    "DEFAULT_BLOCK_BIDIR_MAX_EAGER_SUFFIX_TOKENS",
    "DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS",
    "DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS",
    "DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS",
    "DEFAULT_GRAPH_BUCKETS",
    "HIGH_SMEM_MIN_BYTES",
    "MAX_FUSED_SWIGLU_TOKENS",
    "PROTECTED_AUX_HEAD_NAMES",
    "WARMUP_GRAPH_BUCKETS",
    "build_bucket_mask_and_readout",
    "extract_attention_config_dict",
    "has_expandable_segments",
    "parse_strict_bool",
    "resolve_attention_config_flags",
    "resolve_block_bidirectional_mode",
    "resolve_cuda_graph_mode",
    "select_block_bidir_bucket",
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
