"""Module-level quantization eligibility and FP32 readout protection policy.

Reuses ``fast_runtime.constants.PROTECTED_AUX_HEAD_NAMES`` and
``fast_runtime.precision`` head discovery so all decision, localization,
confidence, norm, embedding, GDN gate (``in_proj_a`` / ``in_proj_b``), and
vision ``merger`` modules are strictly excluded from quantization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..constants import PROTECTED_AUX_HEAD_NAMES

PROTECTED_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "wte",
        "norm",
        "norm1",
        "norm2",
        "final_norm",
        "layernorm",
        "input_layernorm",
        "post_attention_layernorm",
        "lm_head",
        "decision_head",
        "classifier",
        "confidence_head",
        *PROTECTED_AUX_HEAD_NAMES,
        "conv1d",
        "in_proj_a",
        "in_proj_b",
        "patch_embed",
        "pos_embed",
        "merger",
    }
)

_NORM_SUFFIXES: tuple[str, ...] = ("_norm", "layernorm", "rmsnorm")

ELIGIBLE_LLM_PROJ_NAMES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_qkvz",
        "out_proj",
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "down_proj",
    }
)

ELIGIBLE_VISION_PROJ_NAMES: frozenset[str] = frozenset(
    {
        "qkv",
        "proj",
        "linear_fc1",
        "linear_fc2",
    }
)

VALID_VISION_MODES: tuple[str, ...] = ("bf16", "fp8", "nvfp4")

_VISION_CONTAINER_SEGMENTS: frozenset[str] = frozenset(
    {"visual", "vision_tower", "vision_model"}
)
_QUANTIZED_BUFFER_NAMES: frozenset[str] = frozenset(
    {"weight_fp4", "weight_scales", "weight_fp8", "weight_scale"}
)


@dataclass(frozen=True)
class QuantizationPolicy:
    """Immutable module-level quantization scope and alignment policy."""

    vision_mode: str = "bf16"
    min_features: int = 128
    k_alignment: int = 128
    n_alignment: int = 64
    allow_llm_bias: bool = False
    allow_vision_bias: bool = True
    skip_layer_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.vision_mode not in VALID_VISION_MODES:
            raise ValueError(
                f"Invalid vision_mode={self.vision_mode!r}; expected one of {VALID_VISION_MODES}"
            )
        if self.min_features <= 0 or self.k_alignment <= 0 or self.n_alignment <= 0:
            raise ValueError("min_features, k_alignment, and n_alignment must be positive")


@dataclass(frozen=True)
class QuantizationReport:
    """Immutable runtime status report produced by ``apply_quantization``."""

    requested_mode: str
    active_mode: str
    enabled: bool
    reason: str
    vision_mode: str = "bf16"
    quantized_llm_layers: int = 0
    quantized_vision_layers: int = 0
    skipped_layers: int = 0
    quantize_time_s: float = 0.0
    fusion: Mapping[str, int] = field(default_factory=dict)
    head_audit: Mapping[str, Any] = field(default_factory=dict)
    skipped_reasons: Mapping[str, int] = field(default_factory=dict)
    capabilities: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "active_mode": self.active_mode,
            "enabled": self.enabled,
            "reason": self.reason,
            "vision_mode": self.vision_mode,
            "quantized_llm_layers": self.quantized_llm_layers,
            "quantized_vision_layers": self.quantized_vision_layers,
            "skipped_layers": self.skipped_layers,
            "quantize_time_s": round(float(self.quantize_time_s), 3),
            "fusion": dict(self.fusion),
            "head_audit": dict(self.head_audit),
            "skipped_reasons": dict(self.skipped_reasons),
            "capabilities": dict(self.capabilities),
        }


def _is_protected_segment(segment: str) -> bool:
    return segment in PROTECTED_PATH_SEGMENTS or segment.endswith(_NORM_SUFFIXES)


def _extract_decoder_layer_index(parts: list[str]) -> int | None:
    for idx, part in enumerate(parts):
        if part == "layers" and idx + 1 < len(parts) and parts[idx + 1].isdigit():
            return int(parts[idx + 1])
    return None


def is_quantizable_linear(
    qual_name: str,
    *,
    in_features: int,
    out_features: int,
    has_bias: bool = False,
    policy: QuantizationPolicy | None = None,
) -> tuple[bool, str, str]:
    """Classify a linear module path for quantization.

    Returns ``(eligible, domain, reason)`` with ``domain`` in ``{"llm", "vision", "skip"}``.
    """
    pol = policy or QuantizationPolicy()
    parts = [p for p in qual_name.lower().split(".") if p]
    leaf = parts[-1] if parts else ""

    for part in parts:
        if _is_protected_segment(part):
            return False, "skip", f"protected_segment:{part}"

    if any(part in _VISION_CONTAINER_SEGMENTS for part in parts):
        if pol.vision_mode == "bf16":
            return False, "skip", "vision_kept_bf16"
        if leaf not in ELIGIBLE_VISION_PROJ_NAMES:
            return False, "skip", f"ineligible_vision_leaf:{leaf}"
        if has_bias and not pol.allow_vision_bias:
            return False, "skip", "vision_has_bias"
        if in_features < pol.min_features or out_features < pol.min_features:
            return False, "skip", f"below_min_features:{in_features}x{out_features}"
        k_req = 64 if pol.vision_mode == "nvfp4" else 16
        if in_features % k_req != 0 or out_features % 16 != 0:
            return False, "skip", f"unaligned_vision:{in_features}x{out_features}_req_{k_req}x16"
        return True, "vision", f"ok_vision_{pol.vision_mode}"

    if "layers" not in parts:
        return False, "skip", "outside_decoder_layers"

    layer_idx = _extract_decoder_layer_index(parts)
    if layer_idx is not None and layer_idx in pol.skip_layer_indices:
        return False, "skip", f"skipped_layer:{layer_idx}"

    if leaf not in ELIGIBLE_LLM_PROJ_NAMES:
        return False, "skip", f"ineligible_llm_leaf:{leaf}"

    if has_bias and not pol.allow_llm_bias:
        return False, "skip", "llm_has_bias"

    if in_features < pol.min_features or out_features < pol.min_features:
        return False, "skip", f"below_min_features:{in_features}x{out_features}"

    if in_features % pol.k_alignment != 0 or out_features % pol.n_alignment != 0:
        return (
            False,
            "skip",
            f"unaligned:{in_features}x{out_features}_req_{pol.k_alignment}x{pol.n_alignment}",
        )

    return True, "llm", "ok_llm"


def audit_protected_heads(model: Any) -> dict[str, Any]:
    """Fail-closed audit verifying protected heads and ``final_norm`` remain FP32 and unquantized."""
    import torch

    from ..precision import _is_floating_tensor, _locate_final_norm, discover_auxiliary_heads

    targets: list[tuple[str, Any]] = list(discover_auxiliary_heads(model, include_lm_head=True))
    seen_ids = {id(mod) for _, mod in targets}

    decision_head = getattr(model, "decision_head", None)
    if decision_head is not None and id(decision_head) not in seen_ids:
        targets.append(("decision_head", decision_head))
        seen_ids.add(id(decision_head))

    backbone = getattr(model, "model", model)
    final_norm = _locate_final_norm(backbone)
    lm = getattr(backbone, "language_model", backbone)
    raw_norm = getattr(lm, "norm", None)

    found: dict[str, dict[str, Any]] = {}
    violations: list[str] = []

    if final_norm is not None and id(final_norm) not in seen_ids:
        targets.append(("final_norm", final_norm))
        seen_ids.add(id(final_norm))
    elif final_norm is None and raw_norm is not None:
        if id(raw_norm) not in seen_ids:
            targets.append(("final_norm", raw_norm))
            seen_ids.add(id(raw_norm))
        violations.append(
            f"final_norm: unexpected norm module type {type(raw_norm).__name__}"
        )

    quant_dtypes = tuple(
        dt
        for dt in (
            getattr(torch, "float4_e2m1fn_x2", None),
            getattr(torch, "float8_e4m3fn", None),
        )
        if dt is not None
    )

    for qual_name, mod in targets:
        params = list(mod.parameters()) if hasattr(mod, "parameters") else []
        named_buffers = list(mod.named_buffers()) if hasattr(mod, "named_buffers") else []

        param_dtypes = sorted({str(p.dtype) for p in params})
        buffer_dtypes = sorted({str(b.dtype) for _, b in named_buffers})
        float_params = [p for p in params if _is_floating_tensor(p)]
        float_buffers = [b for _, b in named_buffers if _is_floating_tensor(b)]

        quant_submods = [
            sub_name or qual_name
            for sub_name, sub_mod in (mod.named_modules() if hasattr(mod, "named_modules") else [("", mod)])
            if getattr(sub_mod, "_is_quantized_linear", False)
        ]
        quant_bufs = [
            b_name
            for b_name, buf in named_buffers
            if b_name.rsplit(".", 1)[-1] in _QUANTIZED_BUFFER_NAMES or buf.dtype in quant_dtypes
        ]

        params_fp32 = all(p.dtype == torch.float32 for p in float_params)
        buffers_fp32 = all(b.dtype == torch.float32 for b in float_buffers)
        is_clean = params_fp32 and buffers_fp32 and not quant_submods and not quant_bufs

        found[qual_name] = {
            "class": type(mod).__name__,
            "param_dtypes": param_dtypes,
            "buffer_dtypes": buffer_dtypes,
            "params": sum(p.numel() for p in params),
            "all_fp32": is_clean,
        }
        if not params_fp32:
            violations.append(f"{qual_name}: expected float32 parameters, got {param_dtypes}")
        if not buffers_fp32:
            violations.append(f"{qual_name}: expected float32 buffers, got {buffer_dtypes}")
        if quant_submods:
            violations.append(f"{qual_name}: quantized submodule detected ({quant_submods})")
        if quant_bufs:
            violations.append(f"{qual_name}: quantized buffer detected ({quant_bufs})")

    if not found:
        violations.append("no_protected_heads_found")

    return {
        "passed": len(violations) == 0,
        "heads": found,
        "violations": violations,
    }
