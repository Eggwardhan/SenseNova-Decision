"""Opt-in Coarse-to-Fine (C2F) localization and adaptive viewport tiling.

Pure-Python / Pillow-compatible geometry and two-stage inference orchestration
with zero PyTorch or accelerator imports at module load time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from . import ContextLengthError, InputValidationError

DEFAULT_IMAGE_MAX_PIXELS = 1_638_400
HIGHRES_IMAGE_MAX_PIXELS = 3_276_800
MIN_IMAGE_MAX_PIXELS = 65_536
MAX_IMAGE_MAX_PIXELS = HIGHRES_IMAGE_MAX_PIXELS
MAX_VIEWPORT_TILES = 32
DEFAULT_MAX_EXTRA_FORWARD_PASSES = 16
DEFAULT_PATCH_STRIDE = 32

ViewportMode = Literal["off", "guided", "scan"]
ScanOverflowPolicy = Literal["top_contiguous", "uniform_native"]

_TRIGGER_CONF_BELOW = 0.65
_HIGH_COARSE_CONF_KEEP = 0.50
_FALLBACK_CONF_MARGIN = 0.25
_GUIDED_MAX_TILES = 2
_TILE_ASPECT_RATIO = 1.25
_VIEWPORT_MIN_AR = 2.2
_VIEWPORT_MIN_HEIGHT = 2000
_SMALL_PROCESSED_AREA_PX = 160_000
_SMALL_PROCESSED_SIDE_PX = 192
_CROP_MARGIN_RATIO = 0.20
_MIN_CROP_MARGIN_PX = 32
_BOUNDARY_TOUCH_TOL = 0.01


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_image_max_pixels(
    value: Any, *, allow_none: bool = False, min_pixels: int = MIN_IMAGE_MAX_PIXELS,
    max_pixels: int = MAX_IMAGE_MAX_PIXELS, name: str = "image_max_pixels",
) -> int | None:
    """Validate an image pixel budget within ``[min_pixels, max_pixels]``."""
    if value is None and allow_none:
        return None
    if not _is_int(value) or not (min_pixels <= value <= max_pixels):
        raise InputValidationError(f"{name} must be an integer in [{min_pixels}, {max_pixels}], got {value!r}")
    return int(value)


def validate_max_forward_passes(value: Any, *, allow_none: bool = False) -> int | None:
    """Validate a positive server-controlled forward-pass budget."""
    if value is None and allow_none:
        return None
    if not _is_int(value) or value < 1:
        raise InputValidationError(f"max_forward_passes must be an integer >= 1, got {value!r}")
    return int(value)


def compute_image_grid_size(
    size: tuple[int, int], stride: int, minimum: int, maximum: int,
) -> tuple[int, int]:
    """Snap ``(width, height)`` to ``stride`` multiples and strictly enforce ``w * h <= maximum``."""
    w0, h0 = int(size[0]), int(size[1])
    if w0 <= 0 or h0 <= 0 or stride <= 0:
        raise InputValidationError(f"Invalid image or patch dimensions: size={size!r}, stride={stride!r}")
    if maximum < stride * stride:
        raise InputValidationError(f"image_max_pixels ({maximum}) is smaller than one patch cell ({stride * stride})")

    def snap(scale: float, quantize: Callable[[float], int]) -> tuple[int, int]:
        return (
            stride * max(1, quantize(w0 * scale / stride)),
            stride * max(1, quantize(h0 * scale / stride)),
        )

    nearest = snap(1.0, round)
    pixels = nearest[0] * nearest[1]
    if minimum <= pixels <= maximum:
        return nearest

    # Scale original dimensions to avoid reciprocal float drift across patch boundaries.
    target, quantize = (maximum, math.floor) if pixels > maximum else (minimum, math.ceil)
    w, h = snap(math.sqrt(target / (w0 * h0)), quantize)
    if w * h > maximum:
        # Clamping a narrow side to ``stride`` or rounding up can exceed ``maximum``; cap grid cells.
        max_cells = max(1, maximum // (stride * stride))
        gw, gh = w // stride, h // stride
        if gw >= gh:
            gw = max(1, min(gw, max_cells // gh))
            gh = max(1, min(gh, max_cells // gw))
        else:
            gh = max(1, min(gh, max_cells // gw))
            gw = max(1, min(gw, max_cells // gh))
        w, h = gw * stride, gh * stride
    return w, h


class ForwardPassBudget:
    """Request forward-pass budget across base question passes and optional refinement work.

    When ``limit`` is ``None`` (default), every question retains one base pass and only
    optional refinement/viewport passes are capped at ``extra_limit``. When ``limit`` is
    set explicitly, it enforces a hard cap on total passes across the entire request.
    """

    def __init__(
        self,
        limit: int | None = None,
        *,
        total_questions: int = 1,
        extra_limit: int = DEFAULT_MAX_EXTRA_FORWARD_PASSES,
    ) -> None:
        resolved = validate_max_forward_passes(limit, allow_none=True)
        if not _is_int(total_questions) or total_questions < 0:
            raise InputValidationError(f"total_questions must be >= 0, got {total_questions!r}")
        if not _is_int(extra_limit) or extra_limit < 0:
            raise InputValidationError(f"extra_limit must be >= 0, got {extra_limit!r}")
        if resolved is not None and total_questions > resolved:
            raise InputValidationError(
                f"Request has {total_questions} questions, exceeding max_forward_passes ({resolved})"
            )
        self.limit = resolved
        self._effective_limit = resolved if resolved is not None else int(total_questions) + int(extra_limit)
        self.used = 0
        self.input_tokens = 0
        self._reserved_questions = int(total_questions)

    @property
    def extra_remaining(self) -> int:
        return max(0, self._effective_limit - self.used - self._reserved_questions)

    def consume(self, *, is_question_base: bool = False) -> bool:
        if is_question_base:
            if self.used >= self._effective_limit:
                return False
            self.used += 1
            self._reserved_questions = max(0, self._reserved_questions - 1)
            return True
        if self.extra_remaining <= 0:
            return False
        self.used += 1
        return True

    def release_question_reservation(self) -> None:
        if self._reserved_questions > 0:
            self._reserved_questions -= 1

    def record_tokens(self, tokens: int) -> None:
        self.input_tokens += int(tokens)


def load_checkpoint_image_max_pixels(checkpoint_dir: Path, bundled_config: Path) -> int | None:
    """Read an optional validated ``image_max_pixels`` override from a checkpoint's ``config.json``."""
    candidate = checkpoint_dir / "config.json"
    try:
        if not candidate.is_file() or candidate.resolve() == bundled_config.resolve():
            return None
        raw = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputValidationError(f"Invalid checkpoint config.json at {candidate}: {exc}") from exc
    if not isinstance(raw, dict):
        return None
    head = raw.get("head")
    if isinstance(head, dict) and "image_max_pixels" in head:
        return validate_image_max_pixels(head["image_max_pixels"], name="config.json head.image_max_pixels")
    if "image_max_pixels" in raw:
        return validate_image_max_pixels(raw["image_max_pixels"], name="config.json image_max_pixels")
    return None


def _extract_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    if isinstance(bbox, Mapping):
        if not all(k in bbox for k in ("x1", "y1", "x2", "y2")):
            return None
        raw = (bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"])
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        raw = tuple(bbox)
    else:
        return None
    return tuple(float(v) for v in raw) if all(_is_finite(v) for v in raw) else None


def canonicalize_bbox(bbox: Sequence[float] | Mapping[str, float], *, clamp: bool = True) -> tuple[float, float, float, float]:
    """Validate and canonicalize ``(x1, y1, x2, y2)`` so ``x1 <= x2`` and ``y1 <= y2``."""
    vals = _extract_bbox(bbox)
    if vals is None:
        raise InputValidationError(f"Invalid bbox coordinates: {bbox!r}")
    x1, y1, x2, y2 = vals
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if clamp:
        return (min(1.0, max(0.0, x1)), min(1.0, max(0.0, y1)), min(1.0, max(0.0, x2)), min(1.0, max(0.0, y2)))
    return (x1, y1, x2, y2)


@dataclass(frozen=True)
class CropWindow:
    """Pixel-space crop window inside an original ``(orig_w, orig_h)`` image."""

    x1_px: int
    y1_px: int
    x2_px: int
    y2_px: int
    orig_w: int
    orig_h: int

    def __post_init__(self) -> None:
        vals = (self.x1_px, self.y1_px, self.x2_px, self.y2_px, self.orig_w, self.orig_h)
        if not all(_is_int(v) for v in vals) or self.orig_w <= 0 or self.orig_h <= 0:
            raise InputValidationError(f"Invalid CropWindow dimensions: {vals!r}")
        if not (0 <= self.x1_px < self.x2_px <= self.orig_w and 0 <= self.y1_px < self.y2_px <= self.orig_h):
            raise InputValidationError(f"Crop bounds out of range for {self.orig_w}x{self.orig_h}: {vals[:4]!r}")

    @property
    def width_px(self) -> int:
        return self.x2_px - self.x1_px

    @property
    def height_px(self) -> int:
        return self.y2_px - self.y1_px

    @property
    def area_px(self) -> int:
        return self.width_px * self.height_px

    @property
    def is_full_image(self) -> bool:
        return self.x1_px == 0 and self.y1_px == 0 and self.x2_px == self.orig_w and self.y2_px == self.orig_h

    def crop_image(self, image: Any) -> Any:
        if tuple(image.size) != (self.orig_w, self.orig_h):
            raise InputValidationError(f"Image size {image.size} != expected ({self.orig_w}, {self.orig_h})")
        return image.crop((self.x1_px, self.y1_px, self.x2_px, self.y2_px))


def map_bbox_to_crop(bbox_norm: Sequence[float] | Mapping[str, float], crop: CropWindow, *, clamp: bool = True) -> tuple[float, float, float, float]:
    """Map full-image normalized bbox into crop-local normalized ``(x1, y1, x2, y2)``."""
    x1, y1, x2, y2 = canonicalize_bbox(bbox_norm, clamp=False)
    mapped = (
        (x1 * crop.orig_w - crop.x1_px) / crop.width_px, (y1 * crop.orig_h - crop.y1_px) / crop.height_px,
        (x2 * crop.orig_w - crop.x1_px) / crop.width_px, (y2 * crop.orig_h - crop.y1_px) / crop.height_px,
    )
    return canonicalize_bbox(mapped, clamp=clamp)


def unmap_bbox_from_crop(local_bbox_norm: Sequence[float] | Mapping[str, float], crop: CropWindow, *, clamp: bool = True) -> tuple[float, float, float, float]:
    """Inverse-map crop-local normalized bbox back to full-image ``[0.0, 1.0]`` ``(x1, y1, x2, y2)``."""
    lx1, ly1, lx2, ly2 = canonicalize_bbox(local_bbox_norm, clamp=clamp)
    unmapped = (
        (crop.x1_px + lx1 * crop.width_px) / crop.orig_w, (crop.y1_px + ly1 * crop.height_px) / crop.orig_h,
        (crop.x1_px + lx2 * crop.width_px) / crop.orig_w, (crop.y1_px + ly2 * crop.height_px) / crop.orig_h,
    )
    return canonicalize_bbox(unmapped, clamp=clamp)


@dataclass(frozen=True)
class CoarseToFineConfig:
    """Validated opt-in configuration for Coarse-to-Fine localization and viewport tiling."""

    enabled: bool = False
    coarse_max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS
    refine_max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS
    trigger_area_ratio: float = 0.15
    trigger_min_image_pixels: int = DEFAULT_IMAGE_MAX_PIXELS
    crop_expand_ratio: float = 4.0
    min_crop_size: int = 1024
    viewport_mode: ViewportMode = "guided"
    max_tiles: int = 6
    tile_overlap: float = 0.25
    scan_overflow_policy: ScanOverflowPolicy = "top_contiguous"

    def __post_init__(self) -> None:
        validate_image_max_pixels(self.coarse_max_pixels, name="coarse_max_pixels")
        validate_image_max_pixels(self.refine_max_pixels, name="refine_max_pixels")
        checks = (
            (isinstance(self.enabled, bool), "enabled must be a boolean"),
            (_is_finite(self.trigger_area_ratio) and 0.0 <= float(self.trigger_area_ratio) <= 1.0, "trigger_area_ratio must be in [0.0, 1.0]"),
            (_is_int(self.trigger_min_image_pixels) and self.trigger_min_image_pixels >= 0, "trigger_min_image_pixels must be >= 0"),
            (_is_finite(self.crop_expand_ratio) and float(self.crop_expand_ratio) >= 1.0, "crop_expand_ratio must be >= 1.0"),
            (_is_int(self.min_crop_size) and self.min_crop_size > 0, "min_crop_size must be > 0"),
            (self.viewport_mode in ("off", "guided", "scan"), "viewport_mode must be 'off', 'guided', or 'scan'"),
            (_is_int(self.max_tiles) and 1 <= self.max_tiles <= MAX_VIEWPORT_TILES, f"max_tiles must be in [1, {MAX_VIEWPORT_TILES}]"),
            (_is_finite(self.tile_overlap) and 0.0 <= float(self.tile_overlap) < 0.9, "tile_overlap must be in [0.0, 0.9)"),
            (self.scan_overflow_policy in ("top_contiguous", "uniform_native"), "scan_overflow_policy must be 'top_contiguous' or 'uniform_native'"),
        )
        for ok, msg in checks:
            if not ok:
                raise InputValidationError(msg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CONFIG_FIELDS = frozenset(CoarseToFineConfig.__dataclass_fields__)


def parse_coarse_to_fine_config(
    value: Any, *, default_coarse_max_pixels: int | None = None, base_config: CoarseToFineConfig | None = None,
) -> CoarseToFineConfig:
    """Normalize ``None``, ``bool``, ``Mapping``, or ``CoarseToFineConfig`` into a validated config."""
    if isinstance(value, CoarseToFineConfig):
        return value
    kwargs: dict[str, Any] = base_config.to_dict() if base_config is not None else {}
    if value is None or isinstance(value, bool):
        kwargs["enabled"] = bool(value)
        if default_coarse_max_pixels is not None:
            kwargs["coarse_max_pixels"] = default_coarse_max_pixels
        return CoarseToFineConfig(**kwargs)
    if isinstance(value, Mapping):
        unknown = sorted(str(k) for k in value if k not in _CONFIG_FIELDS)
        if unknown:
            raise InputValidationError(f"Unknown coarse_to_fine field(s): {', '.join(unknown)}")
        kwargs.update(value)
        if "enabled" not in value:
            kwargs["enabled"] = True
        if default_coarse_max_pixels is not None and "coarse_max_pixels" not in value:
            kwargs["coarse_max_pixels"] = default_coarse_max_pixels
        return CoarseToFineConfig(**kwargs)
    raise InputValidationError("coarse_to_fine must be a boolean, mapping, or CoarseToFineConfig")


def resolve_predictor_defaults(
    processor: Any, image_max_pixels: int | None, coarse_to_fine: Any, max_forward_passes: int | None = None,
) -> tuple[int, int | None, CoarseToFineConfig, int | None]:
    """Resolve Predictor-local pixel budget, encode override, C2F config, and pass budget without mutating ``processor``."""
    proc_head = getattr(processor, "head", None)
    if image_max_pixels is not None:
        resolved_px = validate_image_max_pixels(image_max_pixels)
        assert resolved_px is not None
        encode_px: int | None = resolved_px
    else:
        raw_px = proc_head.get("image_max_pixels") if isinstance(proc_head, dict) else None
        resolved_px = int(raw_px) if _is_int(raw_px) else DEFAULT_IMAGE_MAX_PIXELS
        encode_px = resolved_px if MIN_IMAGE_MAX_PIXELS <= resolved_px <= MAX_IMAGE_MAX_PIXELS else None
    coarse_px = resolved_px if resolved_px >= MIN_IMAGE_MAX_PIXELS else DEFAULT_IMAGE_MAX_PIXELS
    c2f_cfg = parse_coarse_to_fine_config(coarse_to_fine, default_coarse_max_pixels=coarse_px)
    fwd_limit = validate_max_forward_passes(max_forward_passes, allow_none=True)
    return resolved_px, encode_px, c2f_cfg, fwd_limit


def validate_c2f_compatibility(payload: Mapping[str, Any]) -> None:
    """Reject explicit per-request ``coarse_to_fine`` on video, multi-image, or non-bbox payloads."""
    if payload.get("videos"):
        raise InputValidationError("coarse_to_fine is only supported for single-image bbox/box requests, not videos")
    if isinstance(payload.get("images"), list) and len(payload["images"]) > 1:
        raise InputValidationError("coarse_to_fine requires a single image per localization request")
    questions = payload.get("questions")
    items = list(questions.values()) if isinstance(questions, Mapping) else (list(questions) if isinstance(questions, list) else [])
    if any(isinstance(q, Mapping) and q.get("type") == "temporal_grounding" for q in items):
        raise InputValidationError("coarse_to_fine is not supported for temporal_grounding questions")
    if not any(isinstance(q, Mapping) and q.get("type") in ("bbox", "box") for q in items):
        raise InputValidationError("coarse_to_fine requires at least one bbox or box localization question")


def resolve_request_options(
    payload: Mapping[str, Any], *, default_c2f: CoarseToFineConfig,
    image_max_pixels: int | None = None, coarse_to_fine: Any = None,
) -> tuple[dict[str, Any], int | None, CoarseToFineConfig, bool]:
    """Validate and resolve per-request ``image_max_pixels`` and ``coarse_to_fine`` without mutating ``payload``."""
    explicit_px = validate_image_max_pixels(image_max_pixels, allow_none=True)
    payload_px = validate_image_max_pixels(payload["image_max_pixels"]) if "image_max_pixels" in payload else None
    if explicit_px is not None and payload_px is not None and explicit_px != payload_px:
        raise InputValidationError("Conflicting explicit image_max_pixels and request image_max_pixels")
    req_px = explicit_px if explicit_px is not None else payload_px
    p_exp = (
        parse_coarse_to_fine_config(coarse_to_fine, default_coarse_max_pixels=req_px, base_config=default_c2f)
        if coarse_to_fine is not None
        else None
    )
    p_pay = (
        parse_coarse_to_fine_config(payload["coarse_to_fine"], default_coarse_max_pixels=req_px, base_config=default_c2f)
        if "coarse_to_fine" in payload
        else None
    )
    if p_exp is not None and p_pay is not None and p_exp != p_pay:
        raise InputValidationError("Conflicting explicit coarse_to_fine and request coarse_to_fine")
    explicit_c2f = p_exp is not None or p_pay is not None
    if explicit_c2f:
        eff_c2f = p_exp if p_exp is not None else p_pay  # type: ignore[assignment]
    elif default_c2f.enabled and req_px is not None:
        eff_c2f = CoarseToFineConfig(**{**default_c2f.to_dict(), "coarse_max_pixels": req_px})
    else:
        eff_c2f = default_c2f
    clean = {k: v for k, v in payload.items() if k not in ("image_max_pixels", "coarse_to_fine")}
    return clean, req_px, eff_c2f, explicit_c2f


def _coarse_pixel_bounds(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int]:
    bx1, by1 = max(0, min(w - 1, int(math.floor(x1 * w)))), max(0, min(h - 1, int(math.floor(y1 * h))))
    return bx1, by1, max(bx1 + 1, min(w, int(math.ceil(x2 * w)))), max(by1 + 1, min(h, int(math.ceil(y2 * h))))


def _required_margin_bounds(bx1: int, by1: int, bx2: int, by2: int, orig_w: int, orig_h: int) -> tuple[int, int, int, int]:
    mx = max(_MIN_CROP_MARGIN_PX, int(math.ceil((bx2 - bx1) * _CROP_MARGIN_RATIO)))
    my = max(_MIN_CROP_MARGIN_PX, int(math.ceil((by2 - by1) * _CROP_MARGIN_RATIO)))
    return max(0, bx1 - mx), max(0, by1 - my), min(orig_w, bx2 + mx), min(orig_h, by2 + my)


def _crop_contains_with_margin(
    win: CropWindow, coarse_box: tuple[float, float, float, float], orig_w: int, orig_h: int,
) -> bool:
    if win.is_full_image:
        return False
    bx1, by1, bx2, by2 = _coarse_pixel_bounds(*coarse_box, orig_w, orig_h)
    nx1, ny1, nx2, ny2 = _required_margin_bounds(bx1, by1, bx2, by2, orig_w, orig_h)
    return win.x1_px <= nx1 and win.y1_px <= ny1 and win.x2_px >= nx2 and win.y2_px >= ny2


def should_trigger_refinement(
    orig_w: int, orig_h: int, coarse_bbox_norm: Any, coarse_confidence: float | None, cfg: CoarseToFineConfig,
    *, patch_stride: int = DEFAULT_PATCH_STRIDE, min_image_pixels: int = MIN_IMAGE_MAX_PIXELS,
) -> bool:
    """Return True when the target is small at processed resolution and fits a crop with margin."""
    if not cfg.enabled or not (_is_int(orig_w) and _is_int(orig_h) and orig_w > 0 and orig_h > 0):
        return False
    if _extract_bbox(coarse_bbox_norm) is None or orig_w * orig_h <= cfg.trigger_min_image_pixels:
        return False
    x1, y1, x2, y2 = canonicalize_bbox(coarse_bbox_norm, clamp=True)
    bx1, by1, bx2, by2 = _coarse_pixel_bounds(x1, y1, x2, y2, orig_w, orig_h)
    nx1, ny1, nx2, ny2 = _required_margin_bounds(bx1, by1, bx2, by2, orig_w, orig_h)
    if (nx2 - nx1) * (ny2 - ny1) > cfg.refine_max_pixels:
        return False
    proc_w, proc_h = compute_image_grid_size(
        (orig_w, orig_h), patch_stride, min(min_image_pixels, cfg.coarse_max_pixels), cfg.coarse_max_pixels
    )
    proc_bw, proc_bh = (x2 - x1) * proc_w, (y2 - y1) * proc_h
    if proc_bw * proc_bh > _SMALL_PROCESSED_AREA_PX and min(proc_bw, proc_bh) > _SMALL_PROCESSED_SIDE_PX:
        return False
    return (x2 - x1) * (y2 - y1) <= float(cfg.trigger_area_ratio) or (
        _is_finite(coarse_confidence) and float(coarse_confidence) < _TRIGGER_CONF_BELOW
    )


def build_refinement_crop(coarse_bbox_norm: Sequence[float] | Mapping[str, float], orig_w: int, orig_h: int, cfg: CoarseToFineConfig) -> CropWindow:
    """Compute an adaptive native-resolution crop enclosing ``coarse_bbox_norm`` within ``cfg.refine_max_pixels``."""
    if not (_is_int(orig_w) and _is_int(orig_h) and orig_w > 0 and orig_h > 0):
        raise InputValidationError(f"Image dimensions must be positive, got ({orig_w}, {orig_h})")
    x1, y1, x2, y2 = canonicalize_bbox(coarse_bbox_norm, clamp=True)
    bx1, by1, bx2, by2 = _coarse_pixel_bounds(x1, y1, x2, y2, orig_w, orig_h)
    nx1, ny1, nx2, ny2 = _required_margin_bounds(bx1, by1, bx2, by2, orig_w, orig_h)
    budget = cfg.refine_max_pixels
    ex1, ey1, ex2, ey2 = (nx1, ny1, nx2, ny2) if (nx2 - nx1) * (ny2 - ny1) <= budget else (bx1, by1, bx2, by2)
    min_w, min_h = ex2 - ex1, ey2 - ey1
    win_w = min(orig_w, max(min_w, cfg.min_crop_size, int(round(cfg.crop_expand_ratio * (x2 - x1) * orig_w))))
    win_h = min(orig_h, max(min_h, cfg.min_crop_size, int(round(cfg.crop_expand_ratio * (y2 - y1) * orig_h))))

    if win_w * win_h > budget:
        scale = math.sqrt(budget / (win_w * win_h))
        win_w, win_h = max(1, min(orig_w, int(math.floor(win_w * scale)))), max(1, min(orig_h, int(math.floor(win_h * scale))))
        if min_w * min_h <= budget:
            if win_w < min_w:
                win_w, win_h = min_w, min(orig_h, max(min_h, budget // min_w))
            if win_h < min_h:
                win_h, win_w = min_h, min(orig_w, max(min_w, budget // min_h))
        if win_w * win_h > budget:
            if win_w >= win_h:
                win_w = max(1, min(orig_w, budget // win_h))
            else:
                win_h = max(1, min(orig_h, budget // win_w))

    x1_lo, x1_hi = (max(0, ex2 - win_w), min(orig_w - win_w, ex1)) if win_w >= min_w else (0, orig_w - win_w)
    y1_lo, y1_hi = (max(0, ey2 - win_h), min(orig_h - win_h, ey1)) if win_h >= min_h else (0, orig_h - win_h)
    x1_px = max(x1_lo, min(x1_hi, int(round(0.5 * (x1 + x2) * orig_w - 0.5 * win_w))))
    y1_px = max(y1_lo, min(y1_hi, int(round(0.5 * (y1 + y2) * orig_h - 0.5 * win_h))))
    return CropWindow(x1_px, y1_px, x1_px + win_w, y1_px + win_h, orig_w, orig_h)


def should_trigger_viewport_tiling(orig_w: int, orig_h: int, cfg: CoarseToFineConfig) -> bool:
    """Return True when tall-image adaptive viewport tiling should run."""
    return (
        cfg.enabled and cfg.viewport_mode != "off" and _is_int(orig_w) and _is_int(orig_h)
        and 0 < orig_w <= cfg.refine_max_pixels and orig_h > _VIEWPORT_MIN_HEIGHT and (orig_h / orig_w) >= _VIEWPORT_MIN_AR
    )


def _tile_height(width: int, height: int, cfg: CoarseToFineConfig) -> int:
    if not (_is_int(width) and _is_int(height) and width > 0 and height > 0):
        raise InputValidationError(f"Image dimensions must be positive, got ({width}, {height})")
    if width > cfg.refine_max_pixels:
        raise InputValidationError(f"Image width {width} exceeds refine_max_pixels {cfg.refine_max_pixels}")
    return min(height, max(1, int(round(width * _TILE_ASPECT_RATIO))), max(1, cfg.refine_max_pixels // width))


def build_viewport_tiles(width: int, height: int, cfg: CoarseToFineConfig) -> list[CropWindow]:
    """Partition ``[0, height]`` into ``<= cfg.max_tiles`` native-resolution overlapping tiles."""
    tile_h = _tile_height(width, height, cfg)
    if tile_h >= height or cfg.max_tiles == 1:
        return [CropWindow(0, 0, width, min(height, tile_h), width, height)]
    stride, span = max(1, int(round(tile_h * (1.0 - cfg.tile_overlap)))), height - tile_h
    if 1 + math.ceil(span / stride) <= cfg.max_tiles:
        starts = list(range(0, span, stride)) + [span]
    elif cfg.scan_overflow_policy == "top_contiguous":
        starts = [min(span, i * stride) for i in range(cfg.max_tiles)]
    else:
        starts = [max(0, min(span, int(round(i * span / (cfg.max_tiles - 1))))) for i in range(cfg.max_tiles)]
    return [CropWindow(0, y1, width, min(height, y1 + tile_h), width, height) for y1 in dict.fromkeys(starts)]


def build_guided_viewport_tiles(width: int, height: int, coarse_bbox_norm: Sequence[float] | Mapping[str, float], cfg: CoarseToFineConfig) -> list[CropWindow]:
    """Generate ordered native-resolution tiles centered near ``coarse_bbox_norm``."""
    tile_h = _tile_height(width, height, cfg)
    if tile_h >= height:
        return [CropWindow(0, 0, width, height, width, height)]
    _, y1, _, y2 = canonicalize_bbox(coarse_bbox_norm, clamp=True)
    cy_px = 0.5 * (y1 + y2) * height
    primary_y1 = max(0, min(height - tile_h, int(round(cy_px - 0.5 * tile_h))))
    limit, starts = min(_GUIDED_MAX_TILES, cfg.max_tiles), [primary_y1]
    if limit > 1:
        stride = max(1, int(round(tile_h * (1.0 - cfg.tile_overlap))))
        prefer_up = primary_y1 + tile_h >= height or (primary_y1 > 0 and cy_px < primary_y1 + 0.5 * tile_h)
        for ring in range(1, limit):
            pair = (max(0, primary_y1 - ring * stride), min(height - tile_h, primary_y1 + ring * stride))
            for sy in (pair if prefer_up else pair[::-1]):
                if len(starts) < limit and sy not in starts:
                    starts.append(sy)
    return [CropWindow(0, sy, width, sy + tile_h, width, height) for sy in starts]


def _tiles_cover_image(tiles: Sequence[CropWindow], orig_w: int, orig_h: int) -> bool:
    if not tiles:
        return False
    ordered = sorted(tiles, key=lambda t: (t.y1_px, t.y2_px))
    if ordered[0].y1_px != 0 or any(t.x1_px != 0 or t.x2_px != orig_w for t in ordered):
        return False
    covered_y = ordered[0].y2_px
    for tile in ordered[1:]:
        if tile.y1_px > covered_y:
            return False
        covered_y = max(covered_y, tile.y2_px)
    return covered_y >= orig_h


def _touches_internal_boundary(local_box: tuple[float, float, float, float], win: CropWindow) -> bool:
    lx1, ly1, lx2, ly2 = local_box
    tol_x = max(_BOUNDARY_TOUCH_TOL, 2.0 / win.width_px)
    tol_y = max(_BOUNDARY_TOUCH_TOL, 2.0 / win.height_px)
    return (
        (win.x1_px > 0 and lx1 <= tol_x)
        or (win.y1_px > 0 and ly1 <= tol_y)
        or (win.x2_px < win.orig_w and lx2 >= 1.0 - tol_x)
        or (win.y2_px < win.orig_h and ly2 >= 1.0 - tol_y)
    )


def _is_degenerate_bbox(
    raw: tuple[float, float, float, float], local_box: tuple[float, float, float, float], win: CropWindow,
) -> bool:
    if any(v < -0.05 or v > 1.05 for v in raw):
        return True
    lw, lh = local_box[2] - local_box[0], local_box[3] - local_box[1]
    if lw <= 1e-4 or lh <= 1e-4 or lw * win.width_px < 1.0 or lh * win.height_px < 1.0:
        return True
    return not win.is_full_image and lw * lh > 0.95


def _accept_refinement(coarse_conf: float | None, fine_conf: float | None) -> bool:
    if not (_is_finite(coarse_conf) and _is_finite(fine_conf)):
        return True
    cc, fc = float(coarse_conf), float(fine_conf)  # type: ignore[arg-type]
    return not (cc >= _HIGH_COARSE_CONF_KEEP and (fc + _FALLBACK_CONF_MARGIN) < cc)


def _unmap_answer(ans: Mapping[str, Any], win: CropWindow) -> tuple[dict[str, Any], tuple[float, float, float, float], float | None] | None:
    raw = _extract_bbox(ans.get("bbox")) if isinstance(ans, Mapping) else None
    if raw is None:
        return None
    local_box = canonicalize_bbox(raw, clamp=True)
    if _is_degenerate_bbox(raw, local_box, win) or _touches_internal_boundary(local_box, win):
        return None
    conf = float(ans["confidence"]) if _is_finite(ans.get("confidence")) else None
    mapped = unmap_bbox_from_crop(local_box, win, clamp=True)
    out = {**ans, "bbox": {"x1": mapped[0], "y1": mapped[1], "x2": mapped[2], "y2": mapped[3]}}
    if conf is not None:
        out["confidence"] = conf
    return out, local_box, conf


def _eval_tiles(
    image: Any, tiles: Sequence[CropWindow], run_single_pass: Callable[[Any, int], tuple[dict[str, Any], int]],
    refine_max_pixels: int, *, budget: ForwardPassBudget | None = None,
) -> tuple[dict[str, Any] | None, float | None, int]:
    best_rank, best_ans, best_conf, total_tokens = None, None, None, 0
    for idx, win in enumerate(tiles):
        if budget is not None and not budget.consume(is_question_base=False):
            break
        try:
            ans, toks = run_single_pass(win.crop_image(image), refine_max_pixels)
        except ContextLengthError:
            continue
        except InputValidationError:
            raise
        except ValueError:
            continue
        total_tokens += int(toks)
        parsed = _unmap_answer(ans, win)
        if parsed is None:
            continue
        mapped_ans, _, conf = parsed
        rank = (round(conf if conf is not None else -1.0, 9), -idx)
        if best_rank is None or rank > best_rank:
            best_rank, best_ans, best_conf = rank, mapped_ans, conf
    return best_ans, best_conf, total_tokens


def run_coarse_to_fine_bbox(
    image: Any, run_single_pass: Callable[[Any, int], tuple[dict[str, Any], int]],
    cfg: CoarseToFineConfig, *, coarse_result: tuple[dict[str, Any], int] | None = None,
    budget: ForwardPassBudget | None = None, patch_stride: int = DEFAULT_PATCH_STRIDE,
    min_image_pixels: int = MIN_IMAGE_MAX_PIXELS,
) -> tuple[dict[str, Any], int]:
    """Run opt-in Coarse-to-Fine or adaptive viewport localization on one RGB image."""
    orig_w, orig_h = int(image.size[0]), int(image.size[1])

    def _run_whole_image() -> tuple[dict[str, Any], int]:
        if coarse_result is not None:
            return coarse_result[0], int(coarse_result[1])
        if budget is not None and not budget.consume(is_question_base=True):
            cap = budget.limit if budget.limit is not None else budget._effective_limit
            raise InputValidationError(f"Request exceeded max_forward_passes ({cap})")
        ans, toks = run_single_pass(image, cfg.coarse_max_pixels)
        return ans, int(toks)

    if not cfg.enabled:
        return _run_whole_image()

    vp_trig = should_trigger_viewport_tiling(orig_w, orig_h, cfg)
    if vp_trig and cfg.viewport_mode == "scan":
        tiles = build_viewport_tiles(orig_w, orig_h, cfg)
        if _tiles_cover_image(tiles, orig_w, orig_h) and (budget is None or budget.extra_remaining >= len(tiles)):
            best_ans, _, scan_toks = _eval_tiles(image, tiles, run_single_pass, cfg.refine_max_pixels, budget=budget)
            if best_ans is not None:
                if budget is not None and coarse_result is None:
                    budget.release_question_reservation()
                prior_toks = int(coarse_result[1]) if coarse_result is not None else 0
                return best_ans, prior_toks + scan_toks
            fb_ans, fb_toks = _run_whole_image()
            return fb_ans, scan_toks + fb_toks

    coarse_ans, coarse_toks = _run_whole_image()
    total_tokens = int(coarse_toks)
    raw_coarse = _extract_bbox(coarse_ans.get("bbox")) if isinstance(coarse_ans, Mapping) else None
    if raw_coarse is None:
        return coarse_ans, total_tokens
    coarse_box = canonicalize_bbox(raw_coarse, clamp=True)
    coarse_conf = float(coarse_ans["confidence"]) if _is_finite(coarse_ans.get("confidence")) else None

    if should_trigger_refinement(
        orig_w, orig_h, coarse_box, coarse_conf, cfg, patch_stride=patch_stride, min_image_pixels=min_image_pixels
    ):
        win: CropWindow | None = None
        if vp_trig and cfg.viewport_mode == "guided":
            cand = build_guided_viewport_tiles(orig_w, orig_h, coarse_box, cfg)[0]
            if _crop_contains_with_margin(cand, coarse_box, orig_w, orig_h):
                win = cand
        if win is None:
            cand = build_refinement_crop(coarse_box, orig_w, orig_h, cfg)
            if _crop_contains_with_margin(cand, coarse_box, orig_w, orig_h):
                win = cand
        if win is not None and (budget is None or budget.consume(is_question_base=False)):
            try:
                fine_ans, fine_toks = run_single_pass(win.crop_image(image), cfg.refine_max_pixels)
                total_tokens += int(fine_toks)
                parsed = _unmap_answer(fine_ans, win)
            except ContextLengthError:
                parsed = None
            except InputValidationError:
                raise
            except ValueError:
                parsed = None
            if parsed is not None and _accept_refinement(coarse_conf, parsed[2]):
                return parsed[0], total_tokens
    return coarse_ans, total_tokens


__all__ = [
    "CoarseToFineConfig", "CropWindow", "DEFAULT_IMAGE_MAX_PIXELS", "DEFAULT_MAX_EXTRA_FORWARD_PASSES",
    "DEFAULT_PATCH_STRIDE", "ForwardPassBudget", "HIGHRES_IMAGE_MAX_PIXELS",
    "MAX_IMAGE_MAX_PIXELS", "MAX_VIEWPORT_TILES", "MIN_IMAGE_MAX_PIXELS", "ScanOverflowPolicy",
    "ViewportMode", "build_guided_viewport_tiles", "build_refinement_crop", "build_viewport_tiles",
    "canonicalize_bbox", "compute_image_grid_size", "load_checkpoint_image_max_pixels", "map_bbox_to_crop",
    "parse_coarse_to_fine_config", "resolve_predictor_defaults", "resolve_request_options",
    "run_coarse_to_fine_bbox", "should_trigger_refinement", "should_trigger_viewport_tiling",
    "unmap_bbox_from_crop", "validate_c2f_compatibility", "validate_image_max_pixels",
    "validate_max_forward_passes",
]
