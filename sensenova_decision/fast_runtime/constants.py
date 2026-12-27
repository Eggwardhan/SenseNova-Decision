"""Pure-Python constants and bucket helpers for the optional fast runtime."""

from __future__ import annotations

from bisect import bisect_left
import operator
import os
from typing import Any, Mapping, Sequence

from .. import InputValidationError

DEFAULT_GRAPH_BUCKETS: tuple[int, ...] = (192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)
WARMUP_GRAPH_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096)
DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS: tuple[int, ...] = (
    128,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
)
DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS: tuple[int, ...] = (4, 8, 16, 32)
DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS: tuple[int, ...] = (
    16,
    32,
    48,
    64,
    72,
    80,
    96,
    128,
    192,
    256,
    384,
    512,
)
DEFAULT_BLOCK_BIDIR_MAX_CACHED_GRAPHS: int = 8
DEFAULT_BLOCK_BIDIR_MAX_EAGER_SUFFIX_TOKENS: int = 16384
DEFAULT_BLOCK_BIDIR_MAX_EAGER_MASK_BYTES: int = 64 * 1024 * 1024
DEFAULT_BLOCK_BIDIR_MAX_EAGER_KV_BYTES: int = 1024 * 1024 * 1024
DEFAULT_BLOCK_BIDIR_MAX_EAGER_PAD_RATIO: float = 4.0
CUDA_GRAPH_MODES: tuple[str, ...] = ("off", "lazy", "auto")
BLOCK_BIDIRECTIONAL_MODES: tuple[str, ...] = ("off", "auto", "on")
MAX_FUSED_SWIGLU_TOKENS: int = 32768

PROTECTED_AUX_HEAD_NAMES: tuple[str, ...] = (
    "bbox_head",
    "bbox_confidence_head",
    "temporal_head",
    "temporal_confidence_head",
)

HIGH_SMEM_MIN_BYTES: int = 200 * 1024


def resolve_cuda_graph_mode(
    mode: str | None = "lazy",
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``cuda_graph`` mode (``'off'``, ``'lazy'``, ``'auto'``), honoring ``SENSENOVA_CUDA_GRAPH``."""
    environ = os.environ if env is None else env
    raw_override = environ.get("SENSENOVA_CUDA_GRAPH", "").strip()
    selected = raw_override if raw_override else ("lazy" if mode is None else str(mode).strip())
    lowered = selected.lower()
    if lowered not in CUDA_GRAPH_MODES:
        raise ValueError(
            f"Invalid cuda_graph mode {selected!r}; expected one of: {', '.join(CUDA_GRAPH_MODES)}"
        )
    return lowered


def resolve_block_bidirectional_mode(
    mode: str | None = "auto",
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``block_bidirectional`` mode (``'off'``, ``'auto'``, ``'on'``), honoring ``SENSENOVA_BLOCK_BIDIRECTIONAL``."""
    environ = os.environ if env is None else env
    raw_override = environ.get("SENSENOVA_BLOCK_BIDIRECTIONAL")
    if raw_override is not None and raw_override.strip():
        selected: Any = raw_override.strip()
    elif mode is None:
        selected = "auto"
    elif isinstance(mode, bool) or not isinstance(mode, str):
        raise InputValidationError(
            f"Invalid block_bidirectional mode {mode!r}; expected one of: {', '.join(BLOCK_BIDIRECTIONAL_MODES)}"
        )
    else:
        selected = mode.strip()
    lowered = selected.lower()
    if lowered not in BLOCK_BIDIRECTIONAL_MODES:
        raise InputValidationError(
            f"Invalid block_bidirectional mode {selected!r}; expected one of: {', '.join(BLOCK_BIDIRECTIONAL_MODES)}"
        )
    return lowered


def has_expandable_segments(env: Mapping[str, str] | None = None) -> bool:
    """Detect ``expandable_segments:True`` in PyTorch CUDA allocator environment variables."""
    environ = os.environ if env is None else env
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        conf = environ.get(key, "").lower().replace(" ", "")
        if "expandable_segments:true" in conf:
            return True
    return False


def parse_strict_bool(value: Any, field_name: str, *, default: bool = False) -> bool:
    """Validate an optional strict boolean value, rejecting strings and integers."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise InputValidationError(f"{field_name} must be a boolean, got {value!r}")


def extract_attention_config_dict(cfg: Any) -> dict[str, Any]:
    """Extract explicitly declared attention config fields from a dict or config object."""
    if cfg is None:
        return {}
    keys = ("is_causal", "block_bidirectional_prefix", "attention_mode")
    if isinstance(cfg, Mapping):
        return {k: cfg[k] for k in keys if k in cfg}
    raw_dict = getattr(cfg, "__dict__", None)
    out: dict[str, Any] = {}
    for key in keys:
        if isinstance(raw_dict, Mapping) and key in raw_dict:
            out[key] = raw_dict[key]
        elif hasattr(cfg, key):
            val = getattr(cfg, key)
            if val is not None:
                out[key] = val
    return out


def resolve_attention_config_flags(
    root_cfg: Mapping[str, Any] | None,
    text_cfg: Mapping[str, Any] | None,
    *,
    prefix: str = "",
) -> dict[str, Any]:
    """Validate and merge root/text_config attention flags, rejecting explicit nulls and conflicts."""
    root_map = root_cfg if isinstance(root_cfg, Mapping) else {}
    text_map = text_cfg if isinstance(text_cfg, Mapping) else {}
    pfx = f"{prefix}." if prefix else ""

    def _read_bool(src: Mapping[str, Any], key: str, label: str) -> tuple[bool, bool]:
        if key not in src:
            return False, False
        val = src[key]
        if not isinstance(val, bool):
            raise InputValidationError(f"{label} must be a boolean, got {val!r}")
        return True, val

    def _read_mode(src: Mapping[str, Any], key: str, label: str) -> tuple[bool, str | None]:
        if key not in src:
            return False, None
        val = src[key]
        if not isinstance(val, str) or not val.strip():
            raise InputValidationError(f"{label} must be a nonempty string, got {val!r}")
        return True, val.strip()

    root_has_causal, root_causal = _read_bool(root_map, "is_causal", f"{pfx}is_causal")
    text_has_causal, text_causal = _read_bool(text_map, "is_causal", f"{pfx}text_config.is_causal")
    root_has_bb, root_bb = _read_bool(
        root_map, "block_bidirectional_prefix", f"{pfx}block_bidirectional_prefix"
    )
    text_has_bb, text_bb = _read_bool(
        text_map, "block_bidirectional_prefix", f"{pfx}text_config.block_bidirectional_prefix"
    )
    root_has_mode, root_mode = _read_mode(root_map, "attention_mode", f"{pfx}attention_mode")
    text_has_mode, text_mode = _read_mode(
        text_map, "attention_mode", f"{pfx}text_config.attention_mode"
    )

    if root_has_causal and text_has_causal and root_causal != text_causal:
        raise ValueError(
            "Conflicting attention configuration: root and text_config disagree on is_causal"
        )
    has_causal = root_has_causal or text_has_causal
    is_causal = text_causal if text_has_causal else (root_causal if root_has_causal else False)

    root_mode_bb = (root_mode.lower() == "block_bidirectional") if root_has_mode and root_mode else None
    text_mode_bb = (text_mode.lower() == "block_bidirectional") if text_has_mode and text_mode else None
    if root_has_bb and root_mode_bb is not None and root_bb != root_mode_bb:
        raise ValueError(
            "Conflicting attention configuration: root block_bidirectional_prefix "
            "disagrees with root attention_mode"
        )
    if text_has_bb and text_mode_bb is not None and text_bb != text_mode_bb:
        raise ValueError(
            "Conflicting attention configuration: text_config.block_bidirectional_prefix "
            "disagrees with text_config.attention_mode"
        )
    root_bb_state = root_bb if root_has_bb else root_mode_bb
    text_bb_state = text_bb if text_has_bb else text_mode_bb
    if root_bb_state is not None and text_bb_state is not None and root_bb_state != text_bb_state:
        raise ValueError(
            "Conflicting attention configuration: root and text_config disagree on "
            "block_bidirectional setting"
        )
    declares_bb = bool(text_bb_state if text_bb_state is not None else root_bb_state)
    if is_causal and declares_bb:
        raise ValueError(
            "Conflicting attention configuration: is_causal=True cannot be combined with "
            "block_bidirectional_prefix or attention_mode='block_bidirectional'"
        )

    return {
        "has_causal": has_causal,
        "root_has_causal": root_has_causal,
        "is_causal": is_causal,
        "declares_bb": declares_bb,
        "declares_block_bidirectional": declares_bb,
        "root_has_bb": root_has_bb,
        "root_bb": root_bb,
        "text_has_bb": text_has_bb,
        "text_bb": text_bb,
        "root_mode": root_mode,
        "text_mode": text_mode,
        "found_any": any(
            (root_has_causal, text_has_causal, root_has_bb, text_has_bb, root_has_mode, text_has_mode)
        ),
    }


def _strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}") from exc


def select_bucket(seq_len: int, buckets: Sequence[int] = DEFAULT_GRAPH_BUCKETS) -> int | None:
    """Return the smallest configured bucket ``B >= seq_len``, or ``None`` when ``seq_len`` exceeds all buckets."""
    seq_i = _strict_int(seq_len, "seq_len")
    if seq_i <= 0:
        raise ValueError(f"seq_len must be >= 1, got {seq_i}")
    ordered = tuple(sorted(_strict_int(b, "bucket") for b in buckets))
    if not ordered:
        return None
    idx = bisect_left(ordered, seq_i)
    return ordered[idx] if idx < len(ordered) else None


def select_block_bidir_bucket(
    prefix_len: int,
    num_questions: int,
    suffix_len: int,
    *,
    prefix_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_PREFIX_BUCKETS,
    question_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_QUESTION_BUCKETS,
    suffix_buckets: Sequence[int] = DEFAULT_BLOCK_BIDIR_SUFFIX_BUCKETS,
) -> tuple[int, int, int] | None:
    """Select the smallest ``(P_bucket, M_bucket, S_bucket)`` covering a shared-state batch."""
    p_b = select_bucket(prefix_len, prefix_buckets)
    m_b = select_bucket(num_questions, question_buckets)
    s_b = select_bucket(suffix_len, suffix_buckets)
    if p_b is None or m_b is None or s_b is None:
        return None
    return (p_b, m_b, s_b)


def build_bucket_mask_and_readout(
    seq_len: int,
    bucket_len: int,
    readout_positions: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Validate sequence/readout bounds and compute right-padded mask plus 4-slot readout indices."""
    seq_i = _strict_int(seq_len, "seq_len")
    bucket_i = _strict_int(bucket_len, "bucket_len")
    if seq_i <= 0:
        raise ValueError(f"seq_len must be >= 1, got {seq_i}")
    if bucket_i < seq_i:
        raise ValueError(f"bucket_len ({bucket_i}) must be >= seq_len ({seq_i})")

    if readout_positions is None or len(readout_positions) == 0:
        slots = [seq_i - 1, seq_i - 1, seq_i - 1, seq_i - 1]
        out_count = 1
    else:
        raw = [_strict_int(p, "readout_position") for p in readout_positions]
        for pos in raw:
            if pos < 0 or pos >= seq_i:
                raise ValueError(
                    f"Readout position {pos} out of valid sequence range [0, {seq_i - 1}]"
                )
        out_count = len(raw)
        if out_count == 1:
            slots = [raw[0]] * 4
        elif out_count == 2:
            slots = [raw[0], raw[1], raw[1], raw[1]]
        elif out_count == 4:
            slots = list(raw)
        else:
            raise ValueError(f"Unsupported readout_positions length {out_count}; expected 1, 2, or 4")

    return {
        "seq_len": seq_i,
        "bucket_len": bucket_i,
        "pad_len": bucket_i - seq_i,
        "valid_mask": [i < seq_i for i in range(bucket_i)],
        "readout_slots": slots,
        "out_count": out_count,
    }
