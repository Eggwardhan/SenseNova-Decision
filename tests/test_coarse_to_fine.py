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
    coarse_to_fine as c2f,
)

ROOT = Path(__file__).resolve().parents[1]
PYTORCH_AVAILABLE = all(
    importlib.util.find_spec(n) is not None for n in ("torch", "torchvision", "transformers", "tokenizers", "PIL")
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

    def window(self, orig_w: int, orig_h: int) -> CropWindow:
        ox, oy = self.origin
        return CropWindow(ox, oy, ox + self.size[0], oy + self.size[1], orig_w, orig_h)


def _bbox_ans(box: tuple[float, float, float, float], conf: float = 0.85) -> dict:
    return {
        "type": "bbox", "image": 0, "coordinate_format": "normalized_xyxy",
        "bbox": dict(zip(("x1", "y1", "x2", "y2"), box)), "confidence": conf, "confidence_type": "predicted_iou",
    }


def _choice_q(criteria: dict | None = None) -> dict:
    return {"type": "choice", "criteria": criteria or {"a": "A", "b": "B"}}


def _bbox_q(instr: str = "Item") -> dict:
    return {"type": "bbox", "image": 0, "instructions": instr}


def _text_req(count: int) -> dict:
    return {"state": f"Evaluate {count} items.", "questions": {f"q{i}": _choice_q() for i in range(count)}}


def _bbox_req(img, *, count: int = 1, c2f_opt=None, extra_qs: dict | None = None) -> dict:
    qs = {f"q{i}": _bbox_q(f"Item {i}") for i in range(count)} if count > 1 else {"q": _bbox_q("Target")}
    if extra_qs:
        qs.update(extra_qs)
    req = {"state": "Find.", "images": [img], "questions": qs}
    if c2f_opt is not None:
        req["coarse_to_fine"] = c2f_opt
    return req


def _png_b64(width: int, height: int, color: tuple[int, int, int] = (20, 40, 60)) -> str:
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _http_json(url: str, body: dict | None = None, headers: dict | None = None) -> dict:
    if body is None:
        return json.loads(urlrequest.urlopen(url).read())
    req = urlrequest.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **(headers or {})})
    return json.loads(urlrequest.urlopen(req).read())


class CoarseToFineCoreTests(unittest.TestCase):
    def _assert_box_close(self, bbox_dict: dict, expected: tuple[float, float, float, float], tol: float = 1e-6):
        for k, exp in zip(("x1", "y1", "x2", "y2"), expected, strict=True):
            self.assertLess(abs(bbox_dict[k] - exp), tol)

    def test_lazy_import_keeps_torch_and_triton_unloaded(self):
        code = (
            "import sys, sensenova_decision, sensenova_decision.coarse_to_fine as c2f, decision_openapi\n"
            "assert c2f.DEFAULT_IMAGE_MAX_PIXELS == 1638400 and sensenova_decision.HIGHRES_IMAGE_MAX_PIXELS == 3276800\n"
            "assert 'torch' not in sys.modules and 'triton' not in sys.modules\n"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_pixel_budget_config_and_crop_geometry(self):
        self.assertIsNone(c2f.validate_image_max_pixels(None, allow_none=True))
        for ok in (c2f.MIN_IMAGE_MAX_PIXELS, DEFAULT_IMAGE_MAX_PIXELS, HIGHRES_IMAGE_MAX_PIXELS):
            self.assertEqual(c2f.validate_image_max_pixels(ok), ok)
        for bad in (None, True, False, 0, -1, c2f.MIN_IMAGE_MAX_PIXELS - 1, HIGHRES_IMAGE_MAX_PIXELS + 1, 1.5, "1638400"):
            with self.subTest(bad=bad), self.assertRaises(InputValidationError):
                c2f.validate_image_max_pixels(bad)

        self.assertTrue(CoarseToFineConfig().enabled)
        self.assertTrue(CoarseToFineConfig(crop_expand_ratio=3.0).enabled)
        self.assertFalse(CoarseToFineConfig(enabled=False, crop_expand_ratio=3.0).enabled)
        base_off = CoarseToFineConfig(enabled=False, coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        base_on = CoarseToFineConfig(enabled=True, coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        for base in (None, base_off, base_on):
            for raw, exp_en in (
                (None, False), (False, False), (True, True), ({}, True),
                ({"refine_max_pixels": 2_000_000}, True),
                ({"enabled": True, "refine_max_pixels": 2_000_000}, True),
                ({"enabled": False, "refine_max_pixels": 2_000_000}, False),
                (CoarseToFineConfig(), True),
                (CoarseToFineConfig(refine_max_pixels=2_000_000), True),
                (CoarseToFineConfig(enabled=False, refine_max_pixels=2_000_000), False),
            ):
                with self.subTest(base=None if base is None else base.enabled, raw=raw):
                    parsed = c2f.parse_coarse_to_fine_config(raw, base_config=base)
                    self.assertEqual(parsed.enabled, exp_en)
        cfg = c2f.parse_coarse_to_fine_config({"refine_max_pixels": 2_000_000}, default_coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        self.assertEqual((cfg.enabled, cfg.coarse_max_pixels, cfg.refine_max_pixels), (True, HIGHRES_IMAGE_MAX_PIXELS, 2_000_000))
        cfg_dc = c2f.parse_coarse_to_fine_config(CoarseToFineConfig(refine_max_pixels=2_000_000), default_coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        self.assertEqual(cfg_dc, cfg)
        cfg_exp = c2f.parse_coarse_to_fine_config(CoarseToFineConfig(coarse_max_pixels=DEFAULT_IMAGE_MAX_PIXELS, refine_max_pixels=2_000_000), default_coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        self.assertEqual(cfg_exp.coarse_max_pixels, DEFAULT_IMAGE_MAX_PIXELS)
        self.assertEqual(c2f.parse_coarse_to_fine_config({"refine_max_pixels": 2_000_000}, base_config=base_off).coarse_max_pixels, HIGHRES_IMAGE_MAX_PIXELS)
        self.assertEqual(c2f.parse_coarse_to_fine_config(CoarseToFineConfig(crop_expand_ratio=3.0), base_config=base_off).coarse_max_pixels, HIGHRES_IMAGE_MAX_PIXELS)
        self.assertEqual(set(CoarseToFineConfig().to_dict()), {"enabled", "coarse_max_pixels", "refine_max_pixels", "trigger_area_ratio", "trigger_min_image_pixels", "crop_expand_ratio", "min_crop_size"})
        with self.assertRaises(InputValidationError):
            c2f.parse_coarse_to_fine_config(None, allow_none=False)
        for default_cfg in (base_off, base_on):
            _, _, eff_omit, exp_omit = c2f.resolve_request_options({"state": "s"}, default_c2f=default_cfg)
            self.assertEqual((eff_omit.enabled, exp_omit), (default_cfg.enabled, False))
            with self.assertRaises(InputValidationError):
                c2f.resolve_request_options({"state": "s", "coarse_to_fine": None}, default_c2f=default_cfg)
            for val, exp_en in (
                ({}, True), ({"crop_expand_ratio": 3.0}, True), (True, True), (CoarseToFineConfig(crop_expand_ratio=3.0), True),
                (False, False), ({"enabled": False, "crop_expand_ratio": 3.0}, False), (CoarseToFineConfig(enabled=False, crop_expand_ratio=3.0), False),
            ):
                _, _, eff_pay, _ = c2f.resolve_request_options({"state": "s", "coarse_to_fine": val}, default_c2f=default_cfg)
                _, _, eff_kw, _ = c2f.resolve_request_options({"state": "s"}, default_c2f=default_cfg, coarse_to_fine=val)
                self.assertEqual((eff_pay.enabled, eff_kw.enabled), (exp_en, exp_en))
                self.assertEqual((eff_pay.coarse_max_pixels, eff_kw.coarse_max_pixels), (HIGHRES_IMAGE_MAX_PIXELS, HIGHRES_IMAGE_MAX_PIXELS))
            # Equivalent dict in payload + CoarseToFineConfig kwarg must not falsely conflict
            _, _, eff_both, _ = c2f.resolve_request_options(
                {"state": "s", "coarse_to_fine": {"crop_expand_ratio": 3.0}},
                default_c2f=default_cfg,
                coarse_to_fine=CoarseToFineConfig(crop_expand_ratio=3.0),
            )
            self.assertEqual((eff_both.enabled, eff_both.coarse_max_pixels, eff_both.crop_expand_ratio), (True, HIGHRES_IMAGE_MAX_PIXELS, 3.0))
        for kwargs in (
            {"enabled": 1}, {"coarse_max_pixels": True}, {"refine_max_pixels": 100},
            {"trigger_area_ratio": float("nan")}, {"trigger_min_image_pixels": -1}, {"crop_expand_ratio": 0.5}, {"min_crop_size": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(InputValidationError):
                CoarseToFineConfig(**kwargs)
        for bad_raw in ({"unknown": 1}, "invalid"):
            with self.subTest(bad_raw=bad_raw), self.assertRaises(InputValidationError):
                c2f.parse_coarse_to_fine_config(bad_raw)
        for bad_win in ((0, 0, 0, 10, 100, 100), (-1, 0, 10, 10, 100, 100), (0, 0, 101, 10, 100, 100), (False, 0, True, 10, 100, 100)):
            with self.subTest(bad_win=bad_win), self.assertRaises(InputValidationError):
                CropWindow(*bad_win)

        cfg_on = CoarseToFineConfig(enabled=True)
        for w, h in ((1920, 1080), (3840, 2160), (1280, 40600), (64, 64), (6400, 64), (1, 5_000_000)):
            for box in ((0.0, 0.0, 0.01, 0.01), (0.99, 0.99, 1.0, 1.0), (0.49, 0.49, 0.51, 0.51), (0.5, 0.5, 0.5, 0.5), (0.4, 0.6, 0.2, 0.3), (-0.1, -0.1, 0.05, 0.05)):
                crop = c2f.build_refinement_crop(box, w, h, cfg_on)
                self.assertTrue(0 <= crop.x1_px < crop.x2_px <= w and 0 <= crop.y1_px < crop.y2_px <= h)
                self.assertLessEqual(crop.area_px, cfg_on.refine_max_pixels)

        # Sub-pixel enclosure & exact map -> unmap round-trip (< 1e-6)
        subpx = (358.06 / 3840.0, 100.2 / 2160.0, 3590.0 / 3840.0, 200.8 / 2160.0)
        c_sub = c2f.build_refinement_crop(subpx, 3840, 2160, CoarseToFineConfig(enabled=True, crop_expand_ratio=1.0, min_crop_size=1))
        self.assertTrue(c_sub.x1_px <= math.floor(subpx[0] * 3840) and c_sub.x2_px >= math.ceil(subpx[2] * 3840))
        for w, h, gt in (
            (1920, 1080, (0.12, 0.22, 0.19, 0.28)), (3840, 2160, (0.715, 0.333, 0.742, 0.369)),
            (3840, 2160, (0.005, 0.008, 0.025, 0.032)), (1280, 40600, (0.20, 0.4512, 0.42, 0.4535)),
        ):
            crop = c2f.build_refinement_crop(gt, w, h, cfg_on)
            self._assert_box_close(dict(zip(("x1", "y1", "x2", "y2"), c2f.unmap_bbox_from_crop(c2f.map_bbox_to_crop(gt, crop), crop))), gt)
        self.assertEqual(c2f.canonicalize_bbox({"x1": 0.6, "y1": 0.8, "x2": 0.2, "y2": 0.1}), (0.2, 0.1, 0.6, 0.8))

    def test_refinement_triggers_and_boundary_degeneracy_guards(self):
        cfg = CoarseToFineConfig(enabled=True)
        for w, h, box, conf, c_in, expected in (
            (3840, 2160, (0.1, 0.1, 0.12, 0.12), 0.2, CoarseToFineConfig(enabled=False), False),
            (1280, 720, (0.1, 0.1, 0.12, 0.12), 0.2, cfg, False),
            (3840, 2160, (0.1, 0.1, 0.14, 0.14), 0.9, cfg, True),
            (1920, 1080, (0.05, 0.05, 0.85, 0.85), 0.9, cfg, False),
            (1920, 1080, (0.1, 0.1, 0.7, 0.7), 0.3, cfg, False),  # Large at processed res
            (3840, 2160, (0.1, 0.1, 0.25, 0.22), 0.3, cfg, True),  # Small at processed res
            (1280, 4000, (0.1, 0.15, 0.9, 0.55), 0.3, cfg, False),  # Cannot fit with margin
        ):
            with self.subTest(size=(w, h), box=box, conf=conf):
                self.assertEqual(c2f.should_trigger_refinement(w, h, box, conf, c_in), expected)

        # Disabled passthrough vs two-stage 4K crop-refine-unmap
        gt, coarse, img_4k, calls = (0.712, 0.341, 0.738, 0.372), (0.700, 0.330, 0.750, 0.385), _StubImage(3840, 2160), []
        def two_stage(im: _StubImage, px: int):
            calls.append((im.size, px))
            return (_bbox_ans(coarse, 0.62), 3200) if len(calls) == 1 else (_bbox_ans(c2f.map_bbox_to_crop(gt, im.window(3840, 2160)), 0.91), 1500)
        ans_off, tok_off = c2f.run_coarse_to_fine_bbox(img_4k, two_stage, CoarseToFineConfig(enabled=False))
        self.assertEqual((len(calls), tok_off, ans_off["bbox"]["x1"]), (1, 3200, coarse[0]))
        calls.clear()
        ans, tok = c2f.run_coarse_to_fine_bbox(img_4k, two_stage, CoarseToFineConfig(enabled=True, coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS))
        self.assertEqual((len(calls), calls[0][1], calls[1][1], tok), (2, HIGHRES_IMAGE_MAX_PIXELS, DEFAULT_IMAGE_MAX_PIXELS, 4700))
        self._assert_box_close(ans["bbox"], gt)

        # Confidence drop & ValueError fallback; non-context InputValidationError propagates
        def _raise(exc):
            def _fn(*_):
                raise exc
            return _fn

        for bad_s2 in (lambda *_: (_bbox_ans((0.1, 0.1, 0.9, 0.9), 0.2), 1200), _raise(ValueError("nan"))):
            step = [0]
            out, _ = c2f.run_coarse_to_fine_bbox(img_4k, lambda im, px, fn=bad_s2, s=step: (_bbox_ans(coarse, 0.85), 1600) if (s.__setitem__(0, s[0] + 1) or s[0] == 1) else fn(im, px), cfg)
            self.assertEqual(out["bbox"]["x1"], coarse[0])
        with self.assertRaises(InputValidationError):
            c2f.run_coarse_to_fine_bbox(
                img_4k, _raise(InputValidationError("bad input")), cfg, coarse_result=(_bbox_ans(coarse, 0.85), 1600)
            )

        # Controlled tall-image counterexample keeps IoU=1.0 coarse box; tall small target refines in 2 passes
        large_gt = (0.10, 0.15, 0.90, 0.55)
        out_lg, toks_lg = c2f.run_coarse_to_fine_bbox(_StubImage(1280, 4000), lambda _im, _px: (_bbox_ans(large_gt, 0.88), 1600), cfg)
        self.assertEqual((tuple(out_lg["bbox"].values()), toks_lg), (large_gt, 1600))
        tall_gt, tc = (0.30, 0.62, 0.55, 0.65), [0]
        out_ts, _ = c2f.run_coarse_to_fine_bbox(
            _StubImage(1280, 6000),
            lambda im, _px: (_bbox_ans((0.28, 0.61, 0.56, 0.66), 0.45), 1600) if (tc.__setitem__(0, tc[0] + 1) or tc[0] == 1) else (_bbox_ans(c2f.map_bbox_to_crop(tall_gt, im.window(1280, 6000)), 0.90), 1400),
            cfg,
        )
        self.assertEqual(tc[0], 2)
        self._assert_box_close(out_ts["bbox"], tall_gt)

        # Internal crop boundary touch & degenerate boxes keep coarse; true outer image corner IS accepted
        coarse_mid = (0.45, 0.45, 0.49, 0.49)
        for bad_local in (
            (0.0, 0.3, 0.4, 0.6), (0.3, 0.005, 0.5, 0.5), (0.5, 0.3, 0.995, 0.6), (0.3, 0.5, 0.5, 1.0),
            (0.4, 0.4, 0.4, 0.5), (0.01, 0.01, 0.99, 0.99), (-0.2, 0.2, 0.4, 0.5),
        ):
            with self.subTest(bad_local=bad_local):
                c = [0]
                out, toks = c2f.run_coarse_to_fine_bbox(img_4k, lambda _im, _px, bl=bad_local, st=c: (_bbox_ans(coarse_mid, 0.75), 1600) if (st.__setitem__(0, st[0] + 1) or st[0] == 1) else (_bbox_ans(bl, 0.95), 1200), cfg)
                self.assertEqual((tuple(out["bbox"].values()), toks), (coarse_mid, 2800))

        edge_gt, edge_c, ec = (0.0, 0.0, 0.03, 0.04), (0.0, 0.0, 0.04, 0.05), [0]
        edge_out, edge_toks = c2f.run_coarse_to_fine_bbox(
            img_4k,
            lambda im, _px: (_bbox_ans(edge_c, 0.60), 1600) if (ec.__setitem__(0, ec[0] + 1) or ec[0] == 1) else (_bbox_ans(c2f.map_bbox_to_crop(edge_gt, im.window(3840, 2160)), 0.92), 1200),
            cfg,
        )
        self.assertEqual(edge_toks, 2800)
        self._assert_box_close(edge_out["bbox"], edge_gt)

    def test_grid_pixel_cap_and_forward_pass_budget(self):
        for size in ((50, 200_000), (128, 30_000), (200_000, 40), (3840, 2160), (1280, 4000), (1, 10), (77, 19_999)):
            for maximum in (c2f.MIN_IMAGE_MAX_PIXELS, c2f.MIN_IMAGE_MAX_PIXELS + 1, DEFAULT_IMAGE_MAX_PIXELS, HIGHRES_IMAGE_MAX_PIXELS):
                w, h = c2f.compute_image_grid_size(size, 32, c2f.MIN_IMAGE_MAX_PIXELS, maximum)
                self.assertEqual((w % 32, h % 32), (0, 0))
                self.assertTrue(min(w, h) >= 32 and w * h <= maximum)

        for bad in (0, -1, True, "4"):
            with self.subTest(bad=bad), self.assertRaises(InputValidationError):
                c2f.validate_max_forward_passes(bad)
        b_def = c2f.ForwardPassBudget(None, total_questions=17)
        self.assertEqual((b_def.limit, b_def.extra_remaining), (None, c2f.DEFAULT_MAX_EXTRA_FORWARD_PASSES))
        self.assertTrue(all(b_def.consume(is_question_base=True) for _ in range(17)))
        self.assertTrue(all(b_def.consume(is_question_base=False) for _ in range(c2f.DEFAULT_MAX_EXTRA_FORWARD_PASSES)))
        self.assertFalse(b_def.consume(is_question_base=False))

        with self.assertRaises(InputValidationError):
            c2f.ForwardPassBudget(2, total_questions=3)
        b = c2f.ForwardPassBudget(3, total_questions=2)
        self.assertEqual(
            [b.extra_remaining, b.consume(is_question_base=True), b.consume(is_question_base=False), b.consume(is_question_base=False), b.consume(is_question_base=True), b.used],
            [1, True, True, False, True, 3],
        )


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
        self.assertEqual(
            set(schemas["CoarseToFineConfig"]["properties"]),
            {"enabled", "coarse_max_pixels", "refine_max_pixels", "trigger_area_ratio", "trigger_min_image_pixels", "crop_expand_ratio", "min_crop_size"},
        )
        for name in ("DecisionRequest", "StructuredRequest"):
            self.assertEqual(schemas[name]["properties"]["image_max_pixels"]["maximum"], HIGHRES_IMAGE_MAX_PIXELS)
            self.assertIn("coarse_to_fine", schemas[name]["properties"])
        self.assertNotIn("coarse_to_fine", schemas["ChoiceRequest"]["properties"])
        self.assertTrue({"coarse_to_fine", "max_forward_passes"} <= set(schemas["HealthStatus"]["properties"]))

        for bad_argv in (
            ["--image-max-pixels", "3276800"], ["--coarse-to-fine"], ["--max-forward-passes", "8"],
            ["--safetensors", "/tmp/m.safetensors", "--image-max-pixels", "9999999"],
            ["--safetensors", "/tmp/m.safetensors", "--max-forward-passes", "0"],
        ):
            with self.subTest(bad_argv=bad_argv), self.assertRaises(SystemExit), patch("sys.stderr"):
                server_mod.parse_args(bad_argv)

        bbox_payload = _bbox_req(f"data:image/png;base64,{TINY_PNG_B64}", c2f_opt={"refine_max_pixels": 2_000_000})
        self.assertEqual(server_mod.normalize(bbox_payload, {})[0]["coarse_to_fine"], {"refine_max_pixels": 2_000_000})
        for bad_req in (
            {"state": "Text", "questions": {"q": {"type": "noul", "instructions": "Ok?"}}, "coarse_to_fine": True},
            _bbox_req(f"data:image/png;base64,{TINY_PNG_B64}", c2f_opt={"unknown_option": 1}),
            {**_bbox_req(f"data:image/png;base64,{TINY_PNG_B64}"), "coarse_to_fine": None},
        ):
            with self.subTest(bad_req=bad_req), self.assertRaises(ValueError):
                server_mod.normalize(bad_req, {})
        with self.assertRaises(ValueError):
            server_mod.structured_request({"state": "s", "questions": {"q": {"type": "box"}}, "coarse_to_fine": None}, {})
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

    def _make_model(self, *, bbox_fn=None, fail_on=None):
        import torch

        class _MockModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.bbox_fn = bbox_fn or (lambda _i, _q: _bbox_ans((0.45, 0.45, 0.48, 0.48), 0.70))
                self.fail_on = dict(fail_on or {})
                self.calls = []

            def reset(self, *, bbox_fn=None, fail_on=None):
                self.calls.clear()
                if bbox_fn is not None:
                    self.bbox_fn = bbox_fn
                self.fail_on = dict(fail_on or {})
                return self

            def forward(self, question, criteria=None):
                img_t = int(question.inputs["mm_token_type_ids"].sum()) if "mm_token_type_ids" in question.inputs else 0
                tot_t = int(question.inputs["input_ids"].numel())
                self.calls.append((question.kind, img_t, tot_t))
                if len(self.calls) in self.fail_on:
                    raise self.fail_on[len(self.calls)]
                if question.kind == "choice":
                    keys = list(criteria)
                    return {"type": "choice", "choice": keys[0], "probabilities": {k: (0.8 if i == 0 else 0.2) for i, k in enumerate(keys)}, "confidence": 0.6}
                return self.bbox_fn(len(self.calls), question)

        return _MockModel()

    def _make_predictor(self, model, encoder=None, **kwargs):
        from sensenova_decision.inference import Predictor

        return Predictor(model, encoder or self._build_processor(), fast_kernels=False, cuda_graph="off", **kwargs)

    def test_highres_checkpoint_isolation_budget_tokens_and_ctx_overflow(self):
        from PIL import Image
        from sensenova_decision.media import prepare_images

        encoder, img_4k, img_sq = self._build_processor(), Image.new("RGB", (3840, 2160)), Image.new("RGB", (4000, 4000))
        base_payload = _bbox_req(img_4k)
        _, q_def = next(encoder.encode(base_payload))
        _, q_hr = next(encoder.encode(base_payload, image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS))
        self.assertGreater(int(q_hr.inputs["mm_token_type_ids"].sum()), int(q_def.inputs["mm_token_type_ids"].sum()))

        # Checkpoint config.json override & actual processed patch grid cap on extreme 128x25_000 image
        bundled = ROOT / "sensenova_decision" / "config.json"
        with TemporaryDirectory() as folder:
            ckpt = Path(folder)
            self.assertIsNone(c2f.load_checkpoint_image_max_pixels(ckpt, bundled))
            (ckpt / "config.json").write_text(json.dumps({"head": {"image_max_pixels": HIGHRES_IMAGE_MAX_PIXELS}}), encoding="utf-8")
            self.assertEqual(c2f.load_checkpoint_image_max_pixels(ckpt, bundled), HIGHRES_IMAGE_MAX_PIXELS)
        feats = prepare_images(encoder.processor.image_processor, [Image.new("RGB", (128, 25_000))], encoder.settings, encoder.head, encoder.max_ctx, image_max_pixels=c2f.MIN_IMAGE_MAX_PIXELS)
        thw = feats["image_grid_thw"][0].tolist()
        self.assertLessEqual(int(thw[1]) * int(thw[2]) * 16**2, c2f.MIN_IMAGE_MAX_PIXELS)

        # Mixed native (3.28M + C2F + decisive), structured box + C2F, and incompatibility/conflict/multi-image guards
        gt, coarse = (0.71, 0.34, 0.74, 0.37), (0.70, 0.33, 0.75, 0.38)
        local_4k = c2f.map_bbox_to_crop(gt, c2f.build_refinement_crop(coarse, 3840, 2160, CoarseToFineConfig(enabled=True, coarse_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)))
        bidx = [0]
        model = self._make_model(bbox_fn=lambda _i, _q: _bbox_ans(coarse, 0.60) if (bidx.__setitem__(0, bidx[0] + 1) or bidx[0] == 1) else _bbox_ans(local_4k, 0.90))
        p_hi = self._make_predictor(model, encoder, image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        res = p_hi.predict({"state": "Inspect.", "images": [img_4k], "questions": {"side": _choice_q({"left": "L", "right": "R"}), "target": _bbox_q("Icon")}, "coarse_to_fine": True}, profile="decisive")
        bbox_calls = [c for c in model.calls if c[0] == "bbox"]
        self.assertEqual((len(bbox_calls), res["answers"]["side"]["choice"], res["answers"]["target"]["confidence_type"]), (2, "left", "logit_scaled_iou"))
        self.assertGreater(bbox_calls[0][1], DEFAULT_IMAGE_MAX_PIXELS // 1024)
        for k, exp in zip(("x1", "y1", "x2", "y2"), gt, strict=True):
            self.assertLess(abs(res["answers"]["target"]["bbox"][k] - exp), 1e-6)

        s_cfg = CoarseToFineConfig(enabled=True, trigger_min_image_pixels=0, min_crop_size=512)
        s_local = c2f.map_bbox_to_crop(gt, c2f.build_refinement_crop(coarse, 1200, 900, s_cfg))
        s_res = self._make_predictor(self._make_model(bbox_fn=lambda i, _q: _bbox_ans(coarse, 0.60) if i == 1 else _bbox_ans(s_local, 0.90))).predict(
            {"state": "Find in s1.", "questions": {"btn": {"type": "box", "instructions": "Button"}}, "assets": {"s1": {"format": "png", "data_base64": _png_b64(1200, 900)}}},
            coarse_to_fine=s_cfg,
        )
        self.assertTrue(set(s_res) == {"model", "answers", "usage"} and abs(s_res["answers"]["btn"]["box"]["left"] - gt[0]) < 1e-6)

        for bad_call in (
            lambda: p_hi.predict(_text_req(1), coarse_to_fine=True),
            lambda: p_hi.predict({**base_payload, "image_max_pixels": DEFAULT_IMAGE_MAX_PIXELS}, image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS),
            lambda: self._make_predictor(self._make_model(), encoder, coarse_to_fine=True).predict({"state": "Two", "images": [img_4k, img_4k], "questions": {"t": _bbox_q()}}),
        ):
            with self.assertRaises(InputValidationError):
                bad_call()

        # Shared processor isolation across Predictor instances + mixed native/structured Choice isolation
        model.reset(bbox_fn=lambda _i, _q: _bbox_ans((0.45, 0.45, 0.48, 0.48), 0.70))
        p_low = self._make_predictor(self._make_model(), encoder, image_max_pixels=1_000_000)
        p_def = self._make_predictor(self._make_model(), encoder)
        p_def_c2f = self._make_predictor(self._make_model(), encoder, coarse_to_fine=True)
        self.assertEqual((p_def.max_forward_passes, encoder.head["image_max_pixels"]), (None, DEFAULT_IMAGE_MAX_PIXELS))
        choice_req = {"state": "Inspect.", "images": [img_4k], "questions": {"c": _choice_q()}}
        for pred, band in ((p_low, (900, 1000)), (p_hi, (3000, 3200)), (p_def, (1500, 1600)), (p_low, (900, 1000))):
            pred.model.reset()
            pred.predict(choice_req)
            self.assertTrue(band[0] <= pred.model.calls[0][1] <= band[1], pred.model.calls)

        for req, c_idx, b_idx, c_min in (
            ({"state": "Inspect.", "images": [img_4k], "questions": {"q_c": _choice_q(), "q_b": _bbox_q("Btn")}, "coarse_to_fine": {"enabled": True, "coarse_max_pixels": 1_000_000}}, 0, 1, 3000),
            ({"state": "Inspect s1.", "assets": {"s1": {"format": "png", "data_base64": _png_b64(1568, 1568)}}, "questions": {"q_b": {"type": "box", "instructions": "Btn"}, "q_c": _choice_q()}, "coarse_to_fine": {"enabled": True, "coarse_max_pixels": 1_000_000}}, 2, 0, 2200),
        ):
            model.reset()
            out = p_hi.predict(req)
            self.assertEqual((len(model.calls), out["usage"]["input_tokens"]), (3, sum(c[2] for c in model.calls)))
            self.assertTrue(model.calls[c_idx][1] > c_min and model.calls[b_idx][1] <= 1000)

        # Default 17-question plain-text (c2f=False & True), 20-bbox extra cap (36 calls), and explicit hard caps
        plain_17 = _text_req(17)
        for pred in (p_def, p_def_c2f):
            model = pred.model.reset()
            out = pred.predict(plain_17)
            self.assertEqual((len(out["answers"]), len(model.calls), out["usage"]["input_tokens"]), (17, 17, sum(c[2] for c in model.calls)))
        model = p_def.model.reset()
        out_20 = p_def.predict(_bbox_req(img_4k, count=20, c2f_opt=True))
        self.assertEqual((len(out_20["answers"]), len(model.calls), out_20["usage"]["input_tokens"]), (20, 20 + c2f.DEFAULT_MAX_EXTRA_FORWARD_PASSES, sum(c[2] for c in model.calls)))

        model = self._make_model()
        p_cap4 = self._make_predictor(model, encoder, max_forward_passes=4)
        out_cap = p_cap4.predict(_bbox_req(img_4k, count=3, c2f_opt=True))
        self.assertEqual((len(model.calls), set(out_cap["answers"]), out_cap["usage"]["input_tokens"]), (4, {"q0", "q1", "q2"}, sum(c[2] for c in model.calls)))
        for cap, req in ((4, _bbox_req(img_4k, count=5)), (16, plain_17)):
            model = self._make_model()
            with self.assertRaises(InputValidationError):
                self._make_predictor(model, encoder, max_forward_passes=cap).predict(req)
            self.assertEqual(len(model.calls), 0)

        # Failed-forward input_tokens exact accounting (non-finite Stage-2 passes + raising _invoke_model)
        nan_err = ValueError("Non-finite localization prediction")
        model = p_def.model.reset(fail_on={2: nan_err, 4: nan_err, 6: nan_err, 8: nan_err})
        out_fail = p_def.predict(_bbox_req(img_4k, count=4, c2f_opt=True, extra_qs={"q_tail": _choice_q()}))
        self.assertEqual((len(model.calls), out_fail["usage"]["input_tokens"], out_fail["answers"]["q_tail"]["choice"]), (9, sum(c[2] for c in model.calls), "a"))
        for i in range(4):
            self.assertAlmostEqual(out_fail["answers"][f"q{i}"]["bbox"]["x1"], 0.45, places=6)

        model.reset(fail_on={1: RuntimeError("unexpected model failure")})
        q_enc = next(iter(encoder.encode(plain_17)))[1]
        b_err = c2f.ForwardPassBudget(None, total_questions=1)
        with self.assertRaises(RuntimeError):
            p_def._invoke_model(q_enc, {"a": "A", "b": "B"}, b_err)
        self.assertEqual(b_err.input_tokens, int(q_enc.inputs["input_ids"].numel()))

        # Optional refinement crop ContextLengthError (prepare_images & _check_length) keeps coarse & runs q_after
        ov_box = (0.40, 0.40, 0.56, 0.56)
        ov_cfg = CoarseToFineConfig(enabled=True, coarse_max_pixels=1_000_000, refine_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        ctx_preview = {}
        next(encoder.encode(_bbox_req(img_sq), _bbox_contexts=ctx_preview, _defer_bbox=True))
        crop_win = c2f.build_refinement_crop(ov_box, 4000, 4000, ov_cfg)
        crop_preview = encoder.encode_bbox_for_image(ctx_preview["q"][0], crop_win.crop_image(img_sq), image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
        crop_img_toks, crop_tot_toks = int(crop_preview.inputs["mm_token_type_ids"].sum()), int(crop_preview.inputs["input_ids"].numel())
        self.assertTrue(crop_tot_toks > crop_img_toks + 1 > 1500)
        for max_ctx, expected_msg in ((1500, "Images alone exceed"), (crop_img_toks + 1, "Input has")):
            with self.subTest(max_ctx=max_ctx):
                enc_tight = self._build_processor(max_ctx=max_ctx)
                with self.assertRaisesRegex(ContextLengthError, expected_msg):
                    enc_tight.encode_bbox_for_image(ctx_preview["q"][0], crop_win.crop_image(img_sq), image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS)
                model = self._make_model(bbox_fn=lambda _i, _q: _bbox_ans(ov_box, 0.70))
                out_ov = self._make_predictor(model, enc_tight, image_max_pixels=1_000_000).predict(
                    _bbox_req(img_sq, c2f_opt={"enabled": True, "coarse_max_pixels": 1_000_000, "refine_max_pixels": HIGHRES_IMAGE_MAX_PIXELS}, extra_qs={"q_after": _choice_q({"yes": "Yes", "no": "No"})})
                )
                self.assertEqual((set(out_ov["answers"]), out_ov["answers"]["q_after"]["choice"], len(model.calls), out_ov["usage"]["input_tokens"]), ({"q", "q_after"}, "yes", 2, sum(c[2] for c in model.calls)))
                self.assertAlmostEqual(out_ov["answers"]["q"]["bbox"]["x1"], ov_box[0], places=6)

    def test_coarse_to_fine_implicit_enable_across_python_cli_and_http(self):
        import inference as cli_mod
        from PIL import Image
        from tests.test_http_profiles import _running_safetensors_http_server

        encoder, img_4k = self._build_processor(), Image.new("RGB", (3840, 2160))
        model = self._make_model()
        # Predictor init defaults & explicit configs (with/without enabled) + image_max_pixels parity
        for init_c2f, exp_calls in (
            (None, 1), (False, 1), (True, 2), ({}, 2), ({"crop_expand_ratio": 3.0}, 2),
            ({"enabled": False, "crop_expand_ratio": 3.0}, 1),
            (CoarseToFineConfig(), 2), (CoarseToFineConfig(crop_expand_ratio=3.0), 2),
            (CoarseToFineConfig(enabled=False, crop_expand_ratio=3.0), 1),
        ):
            with self.subTest(init_c2f=init_c2f):
                model.reset()
                self._make_predictor(model, encoder, coarse_to_fine=init_c2f).predict(_bbox_req(img_4k))
                self.assertEqual(len(model.calls), exp_calls)

        p_hr_dc = self._make_predictor(model, encoder, image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS, coarse_to_fine=CoarseToFineConfig(refine_max_pixels=2_000_000))
        self.assertEqual((p_hr_dc.coarse_to_fine.enabled, p_hr_dc.coarse_to_fine.coarse_max_pixels, p_hr_dc.coarse_to_fine.refine_max_pixels), (True, HIGHRES_IMAGE_MAX_PIXELS, 2_000_000))
        model.reset()
        p_hr_dc.predict(_bbox_req(img_4k))
        self.assertTrue(len(model.calls) == 2 and model.calls[0][1] > 3000)

        # Per-request overrides on both default (off) and C2F-enabled (on) Predictors + base_config inheritance
        for srv_c2f, omit_calls in ((None, 1), (True, 2)):
            model = self._make_model()
            pred = self._make_predictor(model, encoder, coarse_to_fine=srv_c2f)
            pred.predict(_bbox_req(img_4k))
            self.assertEqual(len(model.calls), omit_calls)
            model.reset()
            pred.predict(_bbox_req(img_4k), coarse_to_fine=None)
            self.assertEqual(len(model.calls), omit_calls)
            for req_c2f, exp_calls in (
                ({}, 2), ({"crop_expand_ratio": 3.0}, 2), (True, 2), (CoarseToFineConfig(), 2),
                (CoarseToFineConfig(crop_expand_ratio=3.0), 2), (False, 1),
                ({"enabled": False, "crop_expand_ratio": 3.0}, 1),
                (CoarseToFineConfig(enabled=False, crop_expand_ratio=3.0), 1),
            ):
                with self.subTest(srv_c2f=srv_c2f, req_c2f=req_c2f):
                    model.reset()
                    pred.predict(_bbox_req(img_4k, c2f_opt=req_c2f))
                    self.assertEqual(len(model.calls), exp_calls)
                    model.reset()
                    pred.predict(_bbox_req(img_4k), coarse_to_fine=req_c2f)
                    self.assertEqual(len(model.calls), exp_calls)
        model = p_hr_dc.model.reset()
        p_hr_dc.predict({"state": "Inspect.", "images": [img_4k], "questions": {"q_c": _choice_q(), "q_b": _bbox_q()}}, image_max_pixels=HIGHRES_IMAGE_MAX_PIXELS, coarse_to_fine=CoarseToFineConfig(crop_expand_ratio=3.0))
        self.assertTrue(len(model.calls) == 3 and model.calls[0][1] > 3000 and model.calls[1][1] > 3000)
        p_hr_dc.close()

        # CLI main() end-to-end with omitted / partial-dict / empty-dict / disabled-dict / --coarse-to-fine / null rejection
        png_4k_url = f"data:image/png;base64,{_png_b64(3840, 2160)}"
        with TemporaryDirectory() as folder:
            def _real_load(_p, _d, _pp=None, **_kw):
                return self._make_predictor(model, encoder, image_max_pixels=_kw.get("image_max_pixels"), coarse_to_fine=_kw.get("coarse_to_fine"), max_forward_passes=_kw.get("max_forward_passes"))

            for cli_flags, req_c2f, exp_calls in (
                ([], None, 1), ([], {}, 2), ([], {"crop_expand_ratio": 3.0}, 2),
                ([], {"enabled": False, "crop_expand_ratio": 3.0}, 1),
                (["--coarse-to-fine"], None, 2), (["--coarse-to-fine"], {"enabled": False}, 1),
            ):
                with self.subTest(cli_flags=cli_flags, req_c2f=req_c2f):
                    in_f, out_f = Path(folder) / "in.json", Path(folder) / "out.json"
                    in_f.write_text(json.dumps(_bbox_req(png_4k_url, c2f_opt=req_c2f)), encoding="utf-8")
                    model.reset()
                    with patch.object(cli_mod, "load_model", side_effect=_real_load):
                        cli_mod.main(["--model", "/tmp/m.safetensors", "--input", str(in_f), "--output", str(out_f), *cli_flags])
                    self.assertEqual(json.loads(out_f.read_text(encoding="utf-8"))["answers"]["q"]["type"], "bbox")
                    self.assertEqual(len(model.calls), exp_calls)

            null_in = Path(folder) / "null.json"
            null_in.write_text(json.dumps({**_bbox_req(png_4k_url), "coarse_to_fine": None}), encoding="utf-8")
            with self.assertRaises(SystemExit), patch("sys.stderr"), patch.object(cli_mod, "load_model") as mock_load:
                cli_mod.main(["--model", "/tmp/m.safetensors", "--input", str(null_in)])
            mock_load.assert_not_called()

        # Real-Predictor HTTP loopback (default server vs --coarse-to-fine server + per-request overrides)
        for srv_argv, exp_health_en, cases in (
            ([], False, [(None, 1), ({}, 2), ({"crop_expand_ratio": 3.0}, 2), ({"enabled": False, "crop_expand_ratio": 3.0}, 1), (True, 2), (False, 1)]),
            (["--coarse-to-fine"], True, [(None, 2), ({}, 2), ({"crop_expand_ratio": 3.0}, 2), ({"enabled": False}, 1), (False, 1)]),
        ):
            with _running_safetensors_http_server(srv_argv, load_model_fn=_real_load) as (url, _, _):
                self.assertEqual(_http_json(f"{url}/health")["coarse_to_fine"]["enabled"], exp_health_en)
                for req_c2f, exp_calls in cases:
                    with self.subTest(srv_argv=srv_argv, req_c2f=req_c2f):
                        model.reset()
                        _http_json(f"{url}/v1/decisions", _bbox_req(png_4k_url, c2f_opt=req_c2f))
                        self.assertEqual(len(model.calls), exp_calls)
                for bad_body in ({**_text_req(1), "coarse_to_fine": {}}, {**_bbox_req(png_4k_url), "coarse_to_fine": None}):
                    with self.assertRaises(urlerror.HTTPError) as err:
                        _http_json(f"{url}/v1/decisions", bad_body)
                    self.assertEqual(err.exception.code, 400)
                self.assertIn("q0", _http_json(f"{url}/v1/decisions", {**_text_req(1), "coarse_to_fine": {"enabled": False}})["answers"])

    def test_cli_and_http_loopback_200_and_400(self):
        import inference as cli_mod
        from tests.test_http_profiles import _running_safetensors_http_server

        args = cli_mod.build_parser().parse_args(["--image-max-pixels", str(HIGHRES_IMAGE_MAX_PIXELS), "--coarse-to-fine", "--max-forward-passes", "12"])
        self.assertEqual((args.image_max_pixels, args.coarse_to_fine, args.max_forward_passes), (HIGHRES_IMAGE_MAX_PIXELS, True, 12))

        plain_17 = _text_req(17)
        with _running_safetensors_http_server([]) as (url_def, _, _):
            self.assertIsNone(_http_json(f"{url_def}/health")["max_forward_passes"])
            self.assertEqual(len(_http_json(f"{url_def}/v1/decisions", plain_17)["answers"]), 17)

        png_url = f"data:image/png;base64,{TINY_PNG_B64}"
        with _running_safetensors_http_server(["--image-max-pixels", str(HIGHRES_IMAGE_MAX_PIXELS), "--coarse-to-fine", "--max-forward-passes", "12"]) as (url, _, _):
            health = _http_json(f"{url}/health")
            self.assertEqual(
                (health["image_max_pixels"], health["coarse_to_fine"]["enabled"], health["coarse_to_fine"]["coarse_max_pixels"], health["max_forward_passes"]),
                (HIGHRES_IMAGE_MAX_PIXELS, True, HIGHRES_IMAGE_MAX_PIXELS, 12),
            )
            for body, hdrs, expected_type in (
                (_bbox_req(png_url, c2f_opt=True), {}, "bbox"),
                ({"state": "Find i1.", "questions": {"q": {"type": "box", "instructions": "Find"}}, "assets": {"i1": {"format": "png", "data_base64": TINY_PNG_B64}}, "coarse_to_fine": True}, {decision_openapi.IMAGE_HEADER: "true"}, "box"),
            ):
                self.assertEqual(_http_json(f"{url}/v1/decisions", body, hdrs)["answers"]["q"]["type"], expected_type)
            for bad_body in (plain_17, {"state": "x", "questions": {"q": {"type": "noul", "instructions": "y"}}, "image_max_pixels": 99_999_999}):
                with self.assertRaises(urlerror.HTTPError) as err:
                    _http_json(f"{url}/v1/decisions", bad_body)
                self.assertEqual(err.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
