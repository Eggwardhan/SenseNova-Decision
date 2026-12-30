"""Pure-Python constants and bucket helpers for the optional fast runtime."""

from __future__ import annotations

from bisect import bisect_left
import operator
import os
from typing import Any, Mapping, Sequence
import weakref

DEFAULT_GRAPH_BUCKETS: tuple[int, ...] = (192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)
WARMUP_GRAPH_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096)
CUDA_GRAPH_MODES: tuple[str, ...] = ("off", "lazy", "auto")
QUANTIZATION_MODES: tuple[str, ...] = ("none", "auto", "nvfp4_fp8down", "nvfp4", "fp8")
DEFAULT_QUANTIZATION_MODE: str = "none"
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


def resolve_quantization_mode(
    mode: str | None = DEFAULT_QUANTIZATION_MODE,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve optional quantization mode, honoring ``SENSENOVA_QUANTIZATION``."""
    environ = os.environ if env is None else env
    raw_override = environ.get("SENSENOVA_QUANTIZATION", "").strip()
    selected = (
        raw_override
        if raw_override
        else (DEFAULT_QUANTIZATION_MODE if mode is None else str(mode).strip())
    )
    lowered = selected.lower()
    if lowered not in QUANTIZATION_MODES:
        raise ValueError(
            f"Invalid quantization mode {selected!r}; expected one of: {', '.join(QUANTIZATION_MODES)}"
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


def tag_module_tree_owner(root: Any, attr_name: str, owner: Any) -> None:
    """Attach a weak reference to ``owner`` across ``root`` and all descendant modules."""
    try:
        ref = weakref.ref(owner)
    except TypeError:
        return
    modules = root.modules() if hasattr(root, "modules") else (root,)
    for mod in modules:
        existing = getattr(mod, attr_name, None)
        live_refs: list[weakref.ReferenceType[Any]] = []
        already_present = False
        if isinstance(existing, list):
            for item in existing:
                target = item() if isinstance(item, weakref.ReferenceType) else None
                if target is None:
                    continue
                if target is owner:
                    already_present = True
                live_refs.append(item)
        elif isinstance(existing, weakref.ReferenceType):
            target = existing()
            if target is not None:
                if target is owner:
                    already_present = True
                live_refs.append(existing)
        if not already_present:
            live_refs.append(ref)
        setattr(mod, attr_name, live_refs)


def clear_module_tree_owner(root: Any, attr_name: str, owner: Any) -> None:
    """Remove ``owner`` weak reference from ``root`` and descendants, deleting ``attr_name`` when empty."""
    modules = root.modules() if hasattr(root, "modules") else (root,)
    for mod in modules:
        existing = getattr(mod, attr_name, None)
        if existing is None:
            continue
        if isinstance(existing, list):
            remaining: list[weakref.ReferenceType[Any]] = []
            for item in existing:
                target = item() if isinstance(item, weakref.ReferenceType) else None
                if target is not None and target is not owner:
                    remaining.append(item)
            if remaining:
                setattr(mod, attr_name, remaining)
            else:
                try:
                    delattr(mod, attr_name)
                except AttributeError:
                    pass
        else:
            target = existing() if callable(existing) else existing
            if target is None or target is owner:
                try:
                    delattr(mod, attr_name)
                except AttributeError:
                    pass
