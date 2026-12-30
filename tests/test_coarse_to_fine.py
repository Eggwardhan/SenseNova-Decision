"""Pure-CPU tests for configurable 3.28M image_max_pixels and opt-in Coarse-to-Fine (C2F)."""

from __future__ import annotations

import base64
import importlib.util
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib import error as urlerror, request as urlrequest

import decision_openapi
from examples import locate as locate_example
import serve_sensenova_decision as server_mod
from sensenova_decision import (
    CoarseToFineConfig,
    ContextLengthError,
    CropWindow,
    DEFAULT_IMAGE_MAX_PIXELS,
    HIGHRES_IMAGE_MAX_PIXELS,
    InputValidationError,
)
from sensenova_decision.coarse_to_fine import (
    DEFAULT_MAX_EXTRA_FORWARD_PASSES,
    ForwardPassBudget,
    MIN_IMAGE_MAX_PIXELS,
    build_guided_viewport_tiles,
    build_refinement_crop,
    build_viewport_tiles,
    canonicalize_bbox,
    compute_image_grid_size,
    load_checkpoint_image_max_pixels,
    map_bbox_to_crop,
    parse_coarse_to_fine_config,
    run_coarse_to_fine_bbox,
    should_trigger_refinement,
    should_trigger_viewport_tiling,
    unmap_bbox_from_crop,
    validate_image_max_pixels,
    validate_max_forward_passes,
)

ROOT = Path(__file__).resolve().parents[1]
PYTORCH_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "transformers", "tokenizers", "PIL")
)
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHElEQVR4nGP4TyJgoKcGBgbs"
    "aFQDfTUQB4aDBgDAen2fpitsVAAAAABJRU5ErkJggg=="
)


class _StubImage:
    def __init__(self, width: int, height: int, origin: tuple[int, int] = (0, 0)):
        self.size, self.origin = (width, height), origin

    def crop(self, box: tuple[int, int, int, int]) -> "_StubImage":
        x1, y1, x2, y2 = box
        assert 0 <= x1 < x2 <= self.size[0] and 0 <= y1 < y2 <= self.size[1]
        return _StubImage(x2 - x1, y2 - y1, (self.origin[0] + x1, self.origin[1] + y1))


def _bbox_ans(box: tuple[float, float, float, float], conf: float = 0.85) -> dict:
    return {
        "type": "bbox",
        "image": 0,
        "coordinate_format": "normalized_xyxy",
        "bbox": {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]},
        "confidence": conf,
        "confidence_type": "predicted_iou",
    }


class CoarseToFineCoreTests(unittest.TestCase):
    def test_lazy_import_keeps_torch_and_triton_unloaded(self):
        code = (
            "import sys, sensenova_decision, sensenova_decision.coarse_to_fine as c2f, decision_openapi\n"
            "assert c2f.DEFAULT_IMAGE_MAX_PIXELS == 1638400 and sensenova_decision.HIGHRES_IMAGE_MAX_PIXELS == 3276800\n"
            "assert 'torch' not in sys.modules and 'triton' not in sys.modules\n"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_pixel_budget_and_config_validation(self):
        self.assertIsNone(validate_image_max_pixels(None, allow_none=True))
        for ok in (MIN_IMAGE_MAX_PIXELS, DEFAULT_IMAGE_MAX_PIXELS, HIGHRES_IMAGE_MAX_PIXELS):
            self.assertEqual(validate_image_max_pixels(ok), ok)
        for bad in (None, True, False, 0, -1, MIN_IMAGE_MAX_PIXELS - 1, HIGHRES_IMAGE_MAX_PIXELS + 1, 1.5, "1638400"):
            with self.subTest(bad=bad), self.assertRaises(InputValidationError):
                validate_image_max_pixels(bad)

        self.assertFalse(CoarseToFineConfig().enabled)
        cfg = parse_coarse_to_fine_config({"viewport_mode": "scan"}, default_coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        self.assertTrue(cfg.enabled)
        self.assertEqual((cfg.coarse_max_pixels, cfg.refine_max_pixels, cfg.viewport_mode), (HIGHRES_IMAGE_MAX_PIXELS, DEFAULT_IMAGE_MAX_PIXELS, "scan"))
        self.assertFalse(parse_coarse_to_fine_config({"enabled": False}).enabled)

        invalid_cfgs = [
            {"enabled": 1}, {"coarse_max_pixels": True}, {"refine_max_pixels": 100},
            {"trigger_area_ratio": float("nan")}, {"trigger_min_image_pixels": -1},
            {"crop_expand_ratio": 0.5}, {"min_crop_size": 0}, {"viewport_mode": "bad"},
            {"max_tiles": 0}, {"max_tiles": 99}, {"tile_overlap": 0.9}, {"scan_overflow_policy": "bad"},
        ]
        for kwargs in invalid_cfgs:
            with self.subTest(kwargs=kwargs), self.assertRaises(InputValidationError):
                CoarseToFineConfig(**kwargs)
        with self.assertRaises(InputValidationError):
            parse_coarse_to_fine_config({"unknown": 1})
        with self.assertRaises(InputValidationError):
            parse_coarse_to_fine_config("invalid")

    def test_crop_window_refinement_and_round_trip_precision(self):
        for bad_win in ((0, 0, 0, 10, 100, 100), (-1, 0, 10, 10, 100, 100), (0, 0, 101, 10, 100, 100), (False, 0, True, 10, 100, 100)):
            with self.subTest(bad_win=bad_win), self.assertRaises(InputValidationError):
                CropWindow(*bad_win)

        cfg = CoarseToFineConfig(enabled=True)
        geometries = ((1920, 1080), (3840, 2160), (1280, 40600), (64, 64), (6400, 64), (1, 5_000_000))
        boxes = ((0.0, 0.0, 0.01, 0.01), (0.99, 0.99, 1.0, 1.0), (0.49, 0.49, 0.51, 0.51), (0.5, 0.5, 0.5, 0.5), (0.4, 0.6, 0.2, 0.3), (-0.1, -0.1, 0.05, 0.05))
        for w, h in geometries:
            for box in boxes:
                with self.subTest(size=(w, h), box=box):
                    crop = build_refinement_crop(box, w, h, cfg)
                    self.assertTrue(0 <= crop.x1_px < crop.x2_px <= w and 0 <= crop.y1_px < crop.y2_px <= h)
                    self.assertLessEqual(crop.area_px, cfg.refine_max_pixels)

        # Sub-pixel enclosure guarantee (zero ~1px clipping)
        tight = CoarseToFineConfig(enabled=True, crop_expand_ratio=1.0, min_crop_size=1)
        subpx = (358.06 / 3840.0, 100.2 / 2160.0, 3590.0 / 3840.0, 200.8 / 2160.0)
        c_sub = build_refinement_crop(subpx, 3840, 2160, tight)
        self.assertLessEqual(c_sub.x1_px, math.floor(subpx[0] * 3840))
        self.assertGreaterEqual(c_sub.x2_px, math.ceil(subpx[2] * 3840))

        # Exact map -> unmap round-trip (< 1e-6)
        for w, h, gt in (
            (1920, 1080, (0.12, 0.22, 0.19, 0.28)),
            (3840, 2160, (0.715, 0.333, 0.742, 0.369)),
            (3840, 2160, (0.005, 0.008, 0.025, 0.032)),
            (1280, 40600, (0.20, 0.4512, 0.42, 0.4535)),
        ):
            crop = build_refinement_crop(gt, w, h, cfg)
            rec = unmap_bbox_from_crop(map_bbox_to_crop(gt, crop), crop)
            for a, b in zip(gt, rec, strict=True):
                self.assertLess(abs(a - b), 1e-6)
        self.assertEqual(canonicalize_bbox({"x1": 0.6, "y1": 0.8, "x2": 0.2, "y2": 0.1}), (0.2, 0.1, 0.6, 0.8))

    def test_viewport_tiles_and_two_stage_runner(self):
        cfg_top = CoarseToFineConfig(enabled=True, viewport_mode="scan", scan_overflow_policy="top_contiguous")
        cfg_uni = CoarseToFineConfig(enabled=True, viewport_mode="scan", scan_overflow_policy="uniform_native")
        tiles_mod = build_viewport_tiles(1280, 5000, cfg_top)
        self.assertEqual((tiles_mod[0].y1_px, tiles_mod[-1].y2_px), (0, 5000))
        tiles_top = build_viewport_tiles(1280, 40600, cfg_top)
        tiles_uni = build_viewport_tiles(1280, 40600, cfg_uni)
        for group in (tiles_mod, tiles_top, tiles_uni):
            self.assertTrue(1 <= len(group) <= cfg_top.max_tiles)
            for i, tile in enumerate(group):
                self.assertLessEqual(tile.area_px, cfg_top.refine_max_pixels)
                if i > 0:
                    self.assertGreater(tile.y1_px, group[i - 1].y1_px)
        self.assertEqual(tiles_uni[-1].y2_px, 40600)
        self.assertLess(tiles_top[-1].y2_px, 40600)
        self.assertFalse(should_trigger_viewport_tiling(DEFAULT_IMAGE_MAX_PIXELS + 1, 100, cfg_top))
        self.assertEqual(len(build_guided_viewport_tiles(1280, 8000, (0.2, 0.5, 0.4, 0.52), cfg_top)), 2)

        # Trigger table (processed-resolution smallness + crop-with-margin enclosure)
        cfg = CoarseToFineConfig(enabled=True)
        self.assertFalse(should_trigger_refinement(3840, 2160, (0.1, 0.1, 0.12, 0.12), 0.2, CoarseToFineConfig(enabled=False)))
        self.assertFalse(should_trigger_refinement(1280, 720, (0.1, 0.1, 0.12, 0.12), 0.2, cfg))
        self.assertTrue(should_trigger_refinement(3840, 2160, (0.1, 0.1, 0.14, 0.14), 0.9, cfg))
        self.assertFalse(should_trigger_refinement(1920, 1080, (0.05, 0.05, 0.85, 0.85), 0.9, cfg))
        self.assertFalse(should_trigger_refinement(1920, 1080, (0.1, 0.1, 0.7, 0.7), 0.3, cfg))  # Large at processed res
        self.assertTrue(should_trigger_refinement(3840, 2160, (0.1, 0.1, 0.25, 0.22), 0.3, cfg))  # Small at processed res
        self.assertFalse(should_trigger_refinement(1280, 4000, (0.1, 0.15, 0.9, 0.55), 0.3, cfg))  # Tall target cannot fit with margin

        # Disabled zero-drift passthrough vs two-stage 4K crop-refine-unmap
        gt = (0.712, 0.341, 0.738, 0.372)
        coarse = (0.700, 0.330, 0.750, 0.385)
        img_4k = _StubImage(3840, 2160)
        calls = []

        def two_stage_runner(im: _StubImage, px: int):
            calls.append((im.size, px))
            if len(calls) == 1:
                return _bbox_ans(coarse, 0.62), 3200
            win = CropWindow(im.origin[0], im.origin[1], im.origin[0] + im.size[0], im.origin[1] + im.size[1], 3840, 2160)
            return _bbox_ans(map_bbox_to_crop(gt, win), 0.91), 1500

        ans_off, tok_off = run_coarse_to_fine_bbox(img_4k, two_stage_runner, CoarseToFineConfig(enabled=False))
        self.assertEqual((len(calls), tok_off, ans_off["bbox"]["x1"]), (1, 3200, coarse[0]))

        calls.clear()
        cfg_hr = CoarseToFineConfig(enabled=True, coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        ans, tok = run_coarse_to_fine_bbox(img_4k, two_stage_runner, cfg_hr)
        self.assertEqual((len(calls), calls[0][1], calls[1][1], tok), (2, HIGHRES_IMAGE_MAX_PIXELS, DEFAULT_IMAGE_MAX_PIXELS, 4700))
        for k, exp in zip(("x1", "y1", "x2", "y2"), gt, strict=True):
            self.assertLess(abs(ans["bbox"][k] - exp), 1e-6)

        # Confidence drop & ValueError fallback; InputValidationError fails fast on tile 0
        def _raise_nan(*_):
            raise ValueError("nan")

        for bad_stage2 in (lambda *_: (_bbox_ans((0.1, 0.1, 0.9, 0.9), 0.2), 1200), _raise_nan):
            step = [0]
            def fb_runner(im, px, fn=bad_stage2, st=step):
                st[0] += 1
                return (_bbox_ans(coarse, 0.85), 1600) if st[0] == 1 else fn(im, px)
            out, _ = run_coarse_to_fine_bbox(img_4k, fb_runner, cfg)
            self.assertEqual(out["bbox"]["x1"], coarse[0])

        val_calls = [0]
        def val_err_runner(_im, _px):
            val_calls[0] += 1
            raise InputValidationError("too long")
        with self.assertRaises(InputValidationError):
            run_coarse_to_fine_bbox(_StubImage(1280, 6000), val_err_runner, cfg_top)
        self.assertEqual(val_calls[0], 1)

        # Guided & scan modes on tall image (small target inside viewport)
        tall_gt = (0.30, 0.62, 0.55, 0.65)
        tall_img = _StubImage(1280, 6000)
        for mode in ("guided", "scan"):
            c_mode = CoarseToFineConfig(enabled=True, viewport_mode=mode, max_tiles=6)
            mode_calls = [0]

            def tall_runner(im: _StubImage, _px: int, mc=mode_calls):
                mc[0] += 1
                if im.size == (1280, 6000):
                    return _bbox_ans((0.28, 0.61, 0.56, 0.66), 0.45), 1600
                win = CropWindow(im.origin[0], im.origin[1], im.origin[0] + im.size[0], im.origin[1] + im.size[1], 1280, 6000)
                if win.y1_px + 50 <= 0.5 * (tall_gt[1] + tall_gt[3]) * 6000 <= win.y2_px - 50:
                    return _bbox_ans(map_bbox_to_crop(tall_gt, win), 0.90), 1400
                return _bbox_ans((0.1, 0.1, 0.2, 0.2), 0.15), 1400

            out, _ = run_coarse_to_fine_bbox(tall_img, tall_runner, c_mode)
            if mode == "guided":
                self.assertEqual(mode_calls[0], 2)  # Whole image + single refinement pass
            for k, exp in zip(("x1", "y1", "x2", "y2"), tall_gt, strict=True):
                self.assertLess(abs(out["bbox"][k] - exp), 1e-6)

    def test_boundary_clipping_degeneracy_and_scan_fallback_regressions(self):
        # Controlled tall-image counterexample: target taller than viewport must keep IoU=1.0 coarse box
        tall = _StubImage(1280, 4000)
        large_gt = (0.10, 0.15, 0.90, 0.55)  # 1024x1600px (> 1280px tile height)

        def clipped_runner(im: _StubImage, _px: int):
            if im.size == (1280, 4000):
                return _bbox_ans(large_gt, 0.88), 1600
            win = CropWindow(im.origin[0], im.origin[1], im.origin[0] + im.size[0], im.origin[1] + im.size[1], 1280, 4000)
            # Clipped intersection of large_gt with the tile touches tile's internal crop edge
            return _bbox_ans(map_bbox_to_crop(large_gt, win, clamp=True), 0.92), 1400

        for mode in ("guided", "scan"):
            c_mode = CoarseToFineConfig(enabled=True, viewport_mode=mode, max_tiles=5)
            out, toks = run_coarse_to_fine_bbox(tall, clipped_runner, c_mode)
            self.assertEqual(tuple(out["bbox"].values()), large_gt)
            if mode == "scan":
                # 4 covering tiles (4 * 1400) + full-image fallback (1600) = 7200
                self.assertEqual(toks, 4 * 1400 + 1600)
            else:
                # Guided skips refinement immediately since large target does not fit with margin
                self.assertEqual(toks, 1600)

        # Uncoverable tall scan falls back directly to full image without scanning partial tiles
        huge = _StubImage(1280, 40600)
        for policy in ("top_contiguous", "uniform_native"):
            seen = []
            def uncoverable_runner(im: _StubImage, _px: int, s=seen):
                s.append(im.size)
                return _bbox_ans((0.1, 0.7, 0.9, 0.95), 0.85), 1600
            out, toks = run_coarse_to_fine_bbox(
                huge, uncoverable_runner, CoarseToFineConfig(enabled=True, viewport_mode="scan", max_tiles=6, scan_overflow_policy=policy)
            )
            self.assertEqual((seen, toks, out["bbox"]["y1"]), ([(1280, 40600)], 1600, 0.7))

        # Internal crop boundary touch & degenerate boxes keep coarse; true outer image edge is accepted
        img_4k = _StubImage(3840, 2160)
        cfg = CoarseToFineConfig(enabled=True)
        coarse_mid = (0.45, 0.45, 0.49, 0.49)
        for bad_local in (
            (0.0, 0.3, 0.4, 0.6), (0.3, 0.005, 0.5, 0.5), (0.5, 0.3, 0.995, 0.6), (0.3, 0.5, 0.5, 1.0),  # internal edges
            (0.4, 0.4, 0.4, 0.5), (0.01, 0.01, 0.99, 0.99), (-0.2, 0.2, 0.4, 0.5),  # degenerate
        ):
            with self.subTest(bad_local=bad_local):
                calls = [0]
                def guard_runner(_im, _px, bl=bad_local, c=calls):
                    c[0] += 1
                    return (_bbox_ans(coarse_mid, 0.75), 1600) if c[0] == 1 else (_bbox_ans(bl, 0.95), 1200)
                out, toks = run_coarse_to_fine_bbox(img_4k, guard_runner, cfg)
                self.assertEqual((tuple(out["bbox"].values()), toks), (coarse_mid, 2800))

        # True outer image corner (x1=0, y1=0) is NOT an internal crop boundary and IS accepted
        edge_gt = (0.0, 0.0, 0.03, 0.04)
        edge_coarse = (0.0, 0.0, 0.04, 0.05)
        edge_calls = [0]
        def outer_edge_runner(im: _StubImage, _px: int):
            edge_calls[0] += 1
            if edge_calls[0] == 1:
                return _bbox_ans(edge_coarse, 0.60), 1600
            win = CropWindow(im.origin[0], im.origin[1], im.origin[0] + im.size[0], im.origin[1] + im.size[1], 3840, 2160)
            return _bbox_ans(map_bbox_to_crop(edge_gt, win), 0.92), 1200
        edge_out, edge_toks = run_coarse_to_fine_bbox(img_4k, outer_edge_runner, cfg)
        self.assertEqual(edge_toks, 2800)
        for k, exp in zip(("x1", "y1", "x2", "y2"), edge_gt, strict=True):
            self.assertLess(abs(edge_out["bbox"][k] - exp), 1e-6)

    def test_grid_pixel_cap_and_forward_pass_budget(self):
        # Actual patch grid must NEVER exceed maximum even on extreme aspect ratios
        for size in ((50, 200_000), (128, 30_000), (200_000, 40), (3840, 2160), (1280, 4000), (1, 10), (77, 19_999)):
            for maximum in (MIN_IMAGE_MAX_PIXELS, MIN_IMAGE_MAX_PIXELS + 1, DEFAULT_IMAGE_MAX_PIXELS, HIGHRES_IMAGE_MAX_PIXELS):
                with self.subTest(size=size, maximum=maximum):
                    w, h = compute_image_grid_size(size, 32, MIN_IMAGE_MAX_PIXELS, maximum)
                    self.assertEqual((w % 32, h % 32), (0, 0))
                    self.assertGreaterEqual(min(w, h), 32)
                    self.assertLessEqual(w * h, maximum)

        # ForwardPassBudget validation, default base-pass preservation, and explicit hard cap
        for bad in (0, -1, True, "4"):
            with self.subTest(bad=bad), self.assertRaises(InputValidationError):
                validate_max_forward_passes(bad)
        b_default = ForwardPassBudget(None, total_questions=17)
        self.assertIsNone(b_default.limit)
        self.assertEqual(b_default.extra_remaining, DEFAULT_MAX_EXTRA_FORWARD_PASSES)
        for _ in range(17):
            self.assertTrue(b_default.consume(is_question_base=True))
        for _ in range(DEFAULT_MAX_EXTRA_FORWARD_PASSES):
            self.assertTrue(b_default.consume(is_question_base=False))
        self.assertFalse(b_default.consume(is_question_base=False))

        with self.assertRaises(InputValidationError):
            ForwardPassBudget(2, total_questions=3)
        b = ForwardPassBudget(3, total_questions=2)
        self.assertEqual(b.extra_remaining, 1)
        self.assertTrue(b.consume(is_question_base=True))
        self.assertTrue(b.consume(is_question_base=False))
        self.assertFalse(b.consume(is_question_base=False))  # 1 pass stays reserved for Q2
        self.assertTrue(b.consume(is_question_base=True))
        self.assertEqual(b.used, 3)


class CLIAndOpenAPITests(unittest.TestCase):
    def test_locate_cli_openapi_and_server_validation(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "img.png"
            p.write_bytes(base64.b64decode(TINY_PNG_B64))
            self.assertNotIn("image_max_pixels", locate_example.make_request(p, "button"))
            req = locate_example.make_request(p, "button", image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS, coarse_to_fine=True)
            self.assertEqual((req["image_max_pixels"], req["coarse_to_fine"]), (HIGHRES_IMAGE_MAX_PIXELS, {"enabled": True}))
            with self.assertRaises(ValueError):
                locate_example.make_request(p, "event", video=True, coarse_to_fine=True)

        schemas = server_mod.openapi()["components"]["schemas"]
        self.assertIn("CoarseToFineConfig", schemas)
        for name in ("DecisionRequest", "StructuredRequest"):
            self.assertEqual(schemas[name]["properties"]["image_max_pixels"]["maximum"], HIGHRES_IMAGE_MAX_PIXELS)
            self.assertIn("coarse_to_fine", schemas[name]["properties"])
        self.assertNotIn("coarse_to_fine", schemas["ChoiceRequest"]["properties"])
        self.assertIn("coarse_to_fine", schemas["HealthStatus"]["properties"])
        self.assertIn("max_forward_passes", schemas["HealthStatus"]["properties"])
        self.assertNotIn("max_forward_passes", schemas["CoarseToFineConfig"]["properties"])

        for bad_argv in (
            ["--image-max-pixels", "3276800"],
            ["--coarse-to-fine"],
            ["--max-forward-passes", "8"],
            ["--safetensors", "/tmp/m.safetensors", "--image-max-pixels", "9999999"],
            ["--safetensors", "/tmp/m.safetensors", "--max-forward-passes", "0"],
        ):
            with self.subTest(bad_argv=bad_argv), self.assertRaises(SystemExit), patch("sys.stderr"):
                server_mod.parse_args(bad_argv)

        png_url = f"data:image/png;base64,{TINY_PNG_B64}"
        bbox_payload = {"state": "Find.", "images": [png_url], "questions": {"obj": {"type": "bbox", "image": 0, "instructions": "Find"}}, "coarse_to_fine": {"viewport_mode": "guided"}}
        norm, _, _ = server_mod.normalize(bbox_payload, {})
        self.assertEqual(norm["coarse_to_fine"], {"viewport_mode": "guided"})  # Preserves partial dict without baking 1.64M
        with self.assertRaises(ValueError):
            server_mod.normalize({"state": "Text", "questions": {"q": {"type": "noul", "instructions": "Ok?"}}, "coarse_to_fine": True}, {})
        with self.assertRaises(server_mod.RequestError) as ctx:
            server_mod.Backend(server_mod.parse_args([])).predict_with_headers(bbox_payload, {})
        self.assertEqual(ctx.exception.status, 400)


@unittest.skipUnless(PYTORCH_AVAILABLE, "Requires Safetensors inference dependencies")
class EndToEndProcessorAndHTTPTests(unittest.TestCase):
    def _build_processor(self, *, max_ctx: int = 16384):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLVideoProcessor
        from sensenova_decision.processing import DecisionProcessor

        codes = list("ABCDEF")
        tokens = ["[UNK]", *codes, "<|fim_suffix|>", "<|image_pad|>", "<|video_pad|>"]
        backend = Tokenizer(models.WordLevel(vocab={t: i for i, t in enumerate(tokens)}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", extra_special_tokens=tokens[-3:])
        proc = SimpleNamespace(tokenizer=tok, image_processor=Qwen2VLImageProcessor(patch_size=16), video_processor=Qwen3VLVideoProcessor(patch_size=16))
        cfg = {"image_token_id": 8, "video_token_id": 9, "text_config": {"vocab_size": 16, "max_position_embeddings": max_ctx}}
        head = {
            "num_classes": 6, "source_choice_ids": list(range(1, 7)), "image_max_pixels": DEFAULT_IMAGE_MAX_PIXELS,
            "bbox": {"markers": ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"], "marker_token_ids": [10, 11, 12, 13]},
            "temporal": {"markers": ["<|time_start|>", "<|time_end|>"], "marker_token_ids": [14, 15], "video_config": {"video_max_frames": 4, "video_frame_max_pixels": 4096, "video_max_tokens": 64, "video_max_duration_seconds": 3600}},
        }
        return DecisionProcessor(proc, cfg, codes, {"text_max_tokens": 1000, "image_min_tokens": 64}, head)

    def test_highres_tokens_checkpoint_config_and_predictor_flows(self):
        from PIL import Image
        import torch
        from sensenova_decision.inference import Predictor

        encoder = self._build_processor()
        img_4k = Image.new("RGB", (3840, 2160), (20, 40, 60))
        base_payload = {"state": "Locate.", "images": [img_4k], "questions": {"target": {"type": "bbox", "image": 0, "instructions": "Locate"}}}
        _, q_def = next(encoder.encode(base_payload))
        _, q_hr = next(encoder.encode(base_payload, image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS))
        self.assertGreater(int(q_hr.inputs["mm_token_type_ids"].sum()), int(q_def.inputs["mm_token_type_ids"].sum()))

        # Checkpoint config.json helper
        bundled = ROOT / "sensenova_decision" / "config.json"
        with TemporaryDirectory() as folder:
            ckpt = Path(folder)
            self.assertIsNone(load_checkpoint_image_max_pixels(ckpt, bundled))
            (ckpt / "config.json").write_text(json.dumps({"head": {"image_max_pixels": HIGHRES_IMAGE_MAX_PIXELS}}), encoding="utf-8")
            self.assertEqual(load_checkpoint_image_max_pixels(ckpt, bundled), HIGHRES_IMAGE_MAX_PIXELS)

        # Predictor: mixed native (3.28M + C2F + decisive), structured box, multi-image scan-default guard, 3.28M inheritance
        gt, coarse = (0.71, 0.34, 0.74, 0.37), (0.70, 0.33, 0.75, 0.38)
        crop_4k = build_refinement_crop(coarse, 3840, 2160, CoarseToFineConfig(enabled=True, coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS))
        local_4k = map_bbox_to_crop(gt, crop_4k)

        class _FakeModel(torch.nn.Module):
            def __init__(self, local_box):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.local_box, self.img_tokens = local_box, []

            def forward(self, question, criteria=None):
                if question.kind == "choice":
                    keys = list(criteria)
                    return {"type": "choice", "choice": keys[0], "probabilities": {k: (0.8 if i == 0 else 0.2) for i, k in enumerate(keys)}, "confidence": 0.6}
                self.img_tokens.append(int(question.inputs["mm_token_type_ids"].sum()))
                return _bbox_ans(coarse, 0.60) if len(self.img_tokens) == 1 else _bbox_ans(self.local_box, 0.90)

        model = _FakeModel(local_4k)
        pred = Predictor(model, encoder, fast_kernels=False, cuda_graph="off", image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        mixed = {
            "state": "Inspect.",
            "images": [img_4k],
            "questions": {"side": {"type": "choice", "criteria": {"left": "L", "right": "R"}}, "target": {"type": "bbox", "image": 0, "instructions": "Icon"}},
            "coarse_to_fine": True,
        }
        res = pred.predict(mixed, profile="decisive")
        self.assertEqual((len(model.img_tokens), res["answers"]["side"]["choice"]), (2, "left"))
        self.assertGreater(model.img_tokens[0], DEFAULT_IMAGE_MAX_PIXELS // 1024)  # Inherited 3.28M Stage-1
        for k, exp in zip(("x1", "y1", "x2", "y2"), gt, strict=True):
            self.assertLess(abs(res["answers"]["target"]["bbox"][k] - exp), 1e-6)
        self.assertEqual(res["answers"]["target"]["confidence_type"], "logit_scaled_iou")

        # Structured box + C2F
        s_cfg = CoarseToFineConfig(enabled=True, trigger_min_image_pixels=0, min_crop_size=512)
        s_local = map_bbox_to_crop(gt, build_refinement_crop(coarse, 1200, 900, s_cfg))
        buf = BytesIO()
        Image.new("RGB", (1200, 900), (90, 20, 20)).save(buf, format="PNG")
        s_res = Predictor(_FakeModel(s_local), self._build_processor(), fast_kernels=False, cuda_graph="off").predict(
            {"state": "Find in s1.", "questions": {"btn": {"type": "box", "instructions": "Button"}}, "assets": {"s1": {"format": "png", "data_base64": base64.b64encode(buf.getvalue()).decode()}}},
            coarse_to_fine=s_cfg,
        )
        self.assertEqual(set(s_res), {"model", "answers", "usage"})
        self.assertLess(abs(s_res["answers"]["btn"]["box"]["left"] - gt[0]), 1e-6)

        # Incompatibility, conflict, and scan-default multi-image InputValidationError (not UnboundLocalError)
        with self.assertRaises(InputValidationError):
            pred.predict({"state": "Text", "questions": {"q": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}}, coarse_to_fine=True)
        with self.assertRaises(InputValidationError):
            pred.predict({**base_payload, "image_max_pixels": DEFAULT_IMAGE_MAX_PIXELS}, image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        scan_pred = Predictor(model, encoder, fast_kernels=False, cuda_graph="off", coarse_to_fine=CoarseToFineConfig(enabled=True, viewport_mode="scan"))
        with self.assertRaises(InputValidationError):
            scan_pred.predict({"state": "Two", "images": [img_4k, img_4k], "questions": {"t": {"type": "bbox", "image": 0, "instructions": "Find"}}})
        self.assertEqual(scan_pred.predict({"state": "Warmup", "questions": {"r": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}})["answers"]["r"]["choice"], "a")

    def test_mixed_task_isolation_shared_processor_and_request_budget(self):
        from PIL import Image
        import torch
        from sensenova_decision.inference import Predictor
        from sensenova_decision.media import prepare_images

        encoder = self._build_processor()
        # 1) Actual processed patch grid strictly <= image_max_pixels on extreme tall image (within 200:1 media limit)
        extreme = Image.new("RGB", (128, 25_000), (10, 20, 30))
        feats = prepare_images(
            encoder.processor.image_processor, [extreme], encoder.settings, encoder.head, encoder.max_ctx,
            image_max_pixels=MIN_IMAGE_MAX_PIXELS,
        )
        thw = feats["image_grid_thw"][0].tolist()
        self.assertLessEqual(int(thw[1]) * int(thw[2]) * 16**2, MIN_IMAGE_MAX_PIXELS)

        # 2) Shared processor is NEVER mutated across Predictor instances
        img_4k = Image.new("RGB", (3840, 2160), (20, 40, 60))
        class _RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.calls = []  # (kind, img_tokens, total_input_tokens)

            def forward(self, question, criteria=None):
                img_toks = int(question.inputs["mm_token_type_ids"].sum())
                tot_toks = int(question.inputs["input_ids"].numel())
                self.calls.append((question.kind, img_toks, tot_toks))
                if question.kind == "choice":
                    keys = list(criteria)
                    return {"type": "choice", "choice": keys[0], "probabilities": {k: 1.0 / len(keys) for k in keys}, "confidence": 0.7}
                return _bbox_ans((0.45, 0.45, 0.48, 0.48), 0.70)

        rec = _RecordingModel()
        p_low = Predictor(rec, encoder, fast_kernels=False, cuda_graph="off", image_max_pixels=1_000_000)
        p_hi = Predictor(rec, encoder, fast_kernels=False, cuda_graph="off", image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        p_def = Predictor(rec, encoder, fast_kernels=False, cuda_graph="off")
        self.assertEqual(encoder.head["image_max_pixels"], DEFAULT_IMAGE_MAX_PIXELS)

        choice_req = {"state": "Inspect.", "images": [img_4k], "questions": {"c": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}}
        for pred, expected_band in ((p_low, (900, 1000)), (p_hi, (3000, 3200)), (p_def, (1500, 1600)), (p_low, (900, 1000))):
            rec.calls.clear()
            pred.predict(choice_req)
            self.assertTrue(expected_band[0] <= rec.calls[0][1] <= expected_band[1], rec.calls)

        # 3) Mixed native & structured requests: coarse_max_pixels affects ONLY eligible bbox/box, NOT choice
        rec.calls.clear()
        mixed_native = {
            "state": "Inspect.",
            "images": [img_4k],
            "questions": {
                "q_choice": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
                "q_bbox": {"type": "bbox", "image": 0, "instructions": "Button"},
            },
            "coarse_to_fine": {"enabled": True, "coarse_max_pixels": 1_000_000},
        }
        out_mix = p_hi.predict(mixed_native)
        self.assertEqual(len(rec.calls), 3)  # choice @ 3.28M, bbox coarse @ 1M, bbox refine
        self.assertGreater(rec.calls[0][1], 3000)  # Choice stayed at 3.28M!
        self.assertLessEqual(rec.calls[1][1], 1000)  # BBox coarse used 1.0M!
        self.assertEqual(out_mix["usage"]["input_tokens"], sum(c[2] for c in rec.calls))

        buf = BytesIO()
        Image.new("RGB", (1568, 1568), (20, 40, 60)).save(buf, format="PNG")
        b64_struct = base64.b64encode(buf.getvalue()).decode()
        rec.calls.clear()
        mixed_struct = {
            "state": "Inspect s1.",
            "assets": {"s1": {"format": "png", "data_base64": b64_struct}},
            "questions": {
                "q_box": {"type": "box", "instructions": "Button"},
                "q_choice": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
            },
            "coarse_to_fine": {"enabled": True, "coarse_max_pixels": 1_000_000},
        }
        out_smix = p_hi.predict(mixed_struct)
        self.assertEqual(len(rec.calls), 3)
        self.assertLessEqual(rec.calls[0][1], 1000)  # Box coarse used 1.0M
        self.assertGreater(rec.calls[2][1], 2200)  # Choice stayed at 3.28M (~2401 tokens on 1568x1568)!
        self.assertEqual(out_smix["usage"]["input_tokens"], sum(c[2] for c in rec.calls))

        # 4) Server-controlled max_forward_passes caps multi-question C2F & counts all tokens accurately
        rec.calls.clear()
        p_cap = Predictor(rec, encoder, fast_kernels=False, cuda_graph="off", max_forward_passes=4)
        multi_bbox = {
            "state": "Find all.",
            "images": [img_4k],
            "questions": {f"q{i}": {"type": "bbox", "image": 0, "instructions": f"Item {i}"} for i in range(3)},
            "coarse_to_fine": True,
        }
        out_cap = p_cap.predict(multi_bbox)
        self.assertEqual(len(rec.calls), 4)  # 3 base + 1 extra refine = 4 strictly capped
        self.assertEqual(set(out_cap["answers"]), {"q0", "q1", "q2"})
        self.assertEqual(out_cap["usage"]["input_tokens"], sum(c[2] for c in rec.calls))

        # Questions > max_forward_passes rejected before any forward pass runs
        rec.calls.clear()
        too_many = {
            "state": "Too many.",
            "images": [img_4k],
            "questions": {f"q{i}": {"type": "bbox", "image": 0, "instructions": f"Item {i}"} for i in range(5)},
        }
        with self.assertRaises(InputValidationError):
            p_cap.predict(too_many)
        self.assertEqual(len(rec.calls), 0)

    def test_default_17_questions_failed_forward_tokens_and_refine_ctx_fallback(self):
        import torch
        from PIL import Image
        from sensenova_decision.inference import Predictor

        encoder = self._build_processor()
        img_4k = Image.new("RGB", (3840, 2160), (15, 30, 45))
        img_tall = Image.new("RGB", (1080, 3600), (20, 40, 60))

        class _ScenarioModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.calls = []  # (kind, total_input_tokens)
                self.fail_on_calls = {}  # 1-based call index -> Exception

            def forward(self, question, criteria=None):
                tot_toks = int(question.inputs["input_ids"].numel())
                self.calls.append((question.kind, tot_toks))
                err = self.fail_on_calls.get(len(self.calls))
                if err is not None:
                    raise err
                if question.kind == "choice":
                    keys = list(criteria)
                    return {"type": "choice", "choice": keys[0], "probabilities": {k: 1.0 / len(keys) for k in keys}, "confidence": 0.7}
                return _bbox_ans((0.45, 0.45, 0.48, 0.48), 0.70)

        model = _ScenarioModel()
        p_def = Predictor(model, encoder, fast_kernels=False, cuda_graph="off")
        p_def_c2f = Predictor(model, encoder, fast_kernels=False, cuda_graph="off", coarse_to_fine=True)
        self.assertIsNone(p_def.max_forward_passes)

        # 1) Default mode preserves 1 base pass per question for 17 plain-text questions
        plain_17 = {
            "state": "Evaluate 17 plain-text items.",
            "questions": {f"q{i}": {"type": "choice", "criteria": {"a": "A", "b": "B"}} for i in range(17)},
        }
        for pred in (p_def, p_def_c2f):
            model.calls.clear()
            out = pred.predict(plain_17)
            self.assertEqual(len(out["answers"]), 17)
            self.assertEqual(len(model.calls), 17)
            self.assertEqual(out["usage"]["input_tokens"], sum(c[1] for c in model.calls))

        # 2) Default mode caps optional refinement at DEFAULT_MAX_EXTRA_FORWARD_PASSES without dropping base passes
        model.calls.clear()
        bbox_20 = {
            "state": "Find all 20 small targets.",
            "images": [img_4k],
            "questions": {f"q{i}": {"type": "bbox", "image": 0, "instructions": f"Target {i}"} for i in range(20)},
            "coarse_to_fine": True,
        }
        out_20 = p_def.predict(bbox_20)
        self.assertEqual(len(out_20["answers"]), 20)
        self.assertEqual(len(model.calls), 20 + DEFAULT_MAX_EXTRA_FORWARD_PASSES)
        self.assertEqual(out_20["usage"]["input_tokens"], sum(c[1] for c in model.calls))

        # 3) Explicit server hard cap rejects 17 questions with zero model calls
        p_cap16 = Predictor(model, encoder, fast_kernels=False, cuda_graph="off", max_forward_passes=16)
        model.calls.clear()
        with self.assertRaises(InputValidationError):
            p_cap16.predict(plain_17)
        self.assertEqual(len(model.calls), 0)

        # 4) Failed forwards are accounted immediately before model(...) executes
        # 4a) 4 non-finite scan tiles + 1 successful full-image fallback = all 5 forwards counted
        model.calls.clear()
        model.fail_on_calls = {i: ValueError("Non-finite localization prediction") for i in (1, 2, 3, 4)}
        scan_req = {
            "state": "Find on tall page.",
            "images": [img_tall],
            "questions": {"q": {"type": "bbox", "image": 0, "instructions": "Item"}},
            "coarse_to_fine": {"enabled": True, "viewport_mode": "scan", "max_tiles": 4, "tile_overlap": 0.2},
        }
        out_scan = p_def.predict(scan_req)
        self.assertEqual(len(model.calls), 5)
        self.assertEqual(out_scan["usage"]["input_tokens"], sum(c[1] for c in model.calls))

        # 4b) Non-finite stage-2 refinement keeps coarse result AND counts failed refinement tokens
        model.calls.clear()
        model.fail_on_calls = {2: ValueError("Non-finite localization prediction")}
        refine_req = {
            "state": "Find small target.",
            "images": [img_4k],
            "questions": {"q": {"type": "bbox", "image": 0, "instructions": "Target"}},
            "coarse_to_fine": True,
        }
        out_ref_fail = p_def.predict(refine_req)
        self.assertEqual(len(model.calls), 2)
        self.assertAlmostEqual(out_ref_fail["answers"]["q"]["bbox"]["x1"], 0.45, places=6)
        self.assertEqual(out_ref_fail["usage"]["input_tokens"], sum(c[1] for c in model.calls))

        # 4c) Raising model call inside _invoke_model still records its tokens before propagating
        model.calls.clear()
        model.fail_on_calls = {1: RuntimeError("unexpected model failure")}
        q_enc = next(iter(encoder.encode(plain_17)))[1]
        b_err = ForwardPassBudget(None, total_questions=1)
        with self.assertRaises(RuntimeError):
            p_def._invoke_model(q_enc, {"a": "A", "b": "B"}, b_err)
        self.assertEqual(b_err.input_tokens, int(q_enc.inputs["input_ids"].numel()))
        model.fail_on_calls.clear()

        # 5) Optional refinement crop exceeding context keeps coarse result & subsequent questions run
        # 5a) Overflow in prepare_images (1.0M coarse & q_after fit; 3.28M guided tile overflows prepare_images)
        # 5b) Overflow in _check_length (tile image tokens <= max_ctx < prompt + tile image tokens)
        img_wide_tall = Image.new("RGB", (1600, 4800), (20, 40, 60))
        ctx_preview = {}
        next(encoder.encode(
            {"state": "Inspect.", "images": [img_wide_tall], "questions": {"q_bbox": {"type": "bbox", "image": 0, "instructions": "Small icon"}}},
            _bbox_contexts=ctx_preview,
            _defer_bbox=True,
        ))
        guided_win = build_guided_viewport_tiles(
            1600,
            4800,
            (0.45, 0.45, 0.48, 0.48),
            CoarseToFineConfig(enabled=True, viewport_mode="guided", coarse_max_pixels=1_000_000, refine_max_pixels=HIGHRES_IMAGE_MAX_PIXELS),
        )[0]
        crop_preview = encoder.encode_bbox_for_image(
            ctx_preview["q_bbox"][0], guided_win.crop_image(img_wide_tall), image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS
        )
        crop_img_toks = int(crop_preview.inputs["mm_token_type_ids"].sum())
        crop_tot_toks = int(crop_preview.inputs["input_ids"].numel())
        self.assertGreater(crop_img_toks, 1500)
        self.assertGreater(crop_tot_toks, crop_img_toks + 1)
        for max_ctx, expected_msg in ((1500, "Images alone exceed"), (crop_img_toks + 1, "Input has")):
            with self.subTest(max_ctx=max_ctx):
                enc_tight = self._build_processor(max_ctx=max_ctx)
                with self.assertRaisesRegex(ContextLengthError, expected_msg):
                    enc_tight.encode_bbox_for_image(
                        ctx_preview["q_bbox"][0], guided_win.crop_image(img_wide_tall), image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS
                    )
                p_tight = Predictor(model, enc_tight, fast_kernels=False, cuda_graph="off", image_max_pixels=1_000_000)
                model.calls.clear()
                mixed_overflow = {
                    "state": "Inspect.",
                    "images": [img_wide_tall],
                    "questions": {
                        "q_bbox": {"type": "bbox", "image": 0, "instructions": "Small icon"},
                        "q_after": {"type": "choice", "criteria": {"yes": "Yes", "no": "No"}},
                    },
                    "coarse_to_fine": {
                        "enabled": True,
                        "viewport_mode": "guided",
                        "coarse_max_pixels": 1_000_000,
                        "refine_max_pixels": HIGHRES_IMAGE_MAX_PIXELS,
                    },
                }
                out_ov = p_tight.predict(mixed_overflow)
                self.assertEqual(set(out_ov["answers"]), {"q_bbox", "q_after"})
                self.assertAlmostEqual(out_ov["answers"]["q_bbox"]["bbox"]["x1"], 0.45, places=6)
                self.assertEqual(out_ov["answers"]["q_after"]["choice"], "yes")
                self.assertEqual(len(model.calls), 2)  # coarse bbox + q_after; overflowed crop never hit model
                self.assertEqual(out_ov["usage"]["input_tokens"], sum(c[1] for c in model.calls))

        # 5c) Scan tile context overflow falls back cleanly to whole image at coarse_max_pixels
        enc_scan_tight = self._build_processor(max_ctx=1500)
        p_scan_tight = Predictor(model, enc_scan_tight, fast_kernels=False, cuda_graph="off", image_max_pixels=1_000_000)
        model.calls.clear()
        out_scan_ov = p_scan_tight.predict(
            {
                "state": "Find on tall page.",
                "images": [img_wide_tall],
                "questions": {"q": {"type": "bbox", "image": 0, "instructions": "Item"}},
                "coarse_to_fine": {
                    "enabled": True,
                    "viewport_mode": "scan",
                    "coarse_max_pixels": 1_000_000,
                    "refine_max_pixels": HIGHRES_IMAGE_MAX_PIXELS,
                    "max_tiles": 4,
                    "tile_overlap": 0.2,
                },
            }
        )
        self.assertAlmostEqual(out_scan_ov["answers"]["q"]["bbox"]["x1"], 0.45, places=6)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(out_scan_ov["usage"]["input_tokens"], model.calls[0][1])

    def test_cli_and_http_loopback_200_and_400(self):
        import inference as cli_mod
        from tests.test_http_profiles import _running_safetensors_http_server

        args = cli_mod.build_parser().parse_args(
            ["--image-max-pixels", str(HIGHRES_IMAGE_MAX_PIXELS), "--coarse-to-fine", "--max-forward-passes", "12"]
        )
        self.assertEqual((args.image_max_pixels, args.coarse_to_fine, args.max_forward_passes), (HIGHRES_IMAGE_MAX_PIXELS, True, 12))

        plain_17 = {
            "state": "Check 17 questions.",
            "questions": {f"q{i}": {"type": "choice", "criteria": {"a": "A", "b": "B"}} for i in range(17)},
        }
        with _running_safetensors_http_server([]) as (url_def, _, _):
            health_def = json.loads(urlrequest.urlopen(f"{url_def}/health").read())
            self.assertIsNone(health_def["max_forward_passes"])
            req17 = urlrequest.Request(f"{url_def}/v1/decisions", data=json.dumps(plain_17).encode(), headers={"Content-Type": "application/json"})
            resp17 = json.loads(urlrequest.urlopen(req17).read())
            self.assertEqual(len(resp17["answers"]), 17)

        png_url = f"data:image/png;base64,{TINY_PNG_B64}"
        with _running_safetensors_http_server(
            ["--image-max-pixels", str(HIGHRES_IMAGE_MAX_PIXELS), "--coarse-to-fine", "--max-forward-passes", "12"]
        ) as (url, _, _):
            health = json.loads(urlrequest.urlopen(f"{url}/health").read())
            self.assertEqual(
                (health["image_max_pixels"], health["coarse_to_fine"]["enabled"], health["coarse_to_fine"]["coarse_max_pixels"], health["max_forward_passes"]),
                (HIGHRES_IMAGE_MAX_PIXELS, True, HIGHRES_IMAGE_MAX_PIXELS, 12),
            )

            for body, hdrs, expected_type in (
                ({"state": "Find.", "images": [png_url], "questions": {"o": {"type": "bbox", "image": 0, "instructions": "Find"}}, "coarse_to_fine": True}, {}, "bbox"),
                ({"state": "Find i1.", "questions": {"o": {"type": "box", "instructions": "Find"}}, "assets": {"i1": {"format": "png", "data_base64": TINY_PNG_B64}}, "coarse_to_fine": True}, {decision_openapi.IMAGE_HEADER: "true"}, "box"),
            ):
                req = urlrequest.Request(f"{url}/v1/decisions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **hdrs})
                resp = json.loads(urlrequest.urlopen(req).read())
                self.assertEqual(resp["answers"]["o"]["type"], expected_type)

            # Explicit server hard cap rejects 17 questions with HTTP 400
            over_cap = urlrequest.Request(f"{url}/v1/decisions", data=json.dumps(plain_17).encode(), headers={"Content-Type": "application/json"})
            with self.assertRaises(urlerror.HTTPError) as cap_err:
                urlrequest.urlopen(over_cap)
            self.assertEqual(cap_err.exception.code, 400)

            bad = urlrequest.Request(f"{url}/v1/decisions", data=json.dumps({"state": "x", "questions": {"q": {"type": "noul", "instructions": "y"}}, "image_max_pixels": 99_999_999}).encode(), headers={"Content-Type": "application/json"})
            with self.assertRaises(urlerror.HTTPError) as err:
                urlrequest.urlopen(bad)
            self.assertEqual(err.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
