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
    CropWindow,
    DEFAULT_IMAGE_MAX_PIXELS,
    HIGHRES_IMAGE_MAX_PIXELS,
    InputValidationError,
)
from sensenova_decision.coarse_to_fine import (
    MIN_IMAGE_MAX_PIXELS,
    build_guided_viewport_tiles,
    build_refinement_crop,
    build_viewport_tiles,
    canonicalize_bbox,
    load_checkpoint_image_max_pixels,
    map_bbox_to_crop,
    parse_coarse_to_fine_config,
    run_coarse_to_fine_bbox,
    should_trigger_refinement,
    should_trigger_viewport_tiling,
    unmap_bbox_from_crop,
    validate_image_max_pixels,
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

        # Trigger table
        cfg = CoarseToFineConfig(enabled=True)
        self.assertFalse(should_trigger_refinement(3840, 2160, (0.1, 0.1, 0.12, 0.12), 0.2, CoarseToFineConfig(enabled=False)))
        self.assertFalse(should_trigger_refinement(1280, 720, (0.1, 0.1, 0.12, 0.12), 0.2, cfg))
        self.assertTrue(should_trigger_refinement(3840, 2160, (0.1, 0.1, 0.14, 0.14), 0.9, cfg))
        self.assertFalse(should_trigger_refinement(1920, 1080, (0.05, 0.05, 0.85, 0.85), 0.9, cfg))
        self.assertTrue(should_trigger_refinement(1920, 1080, (0.1, 0.1, 0.7, 0.7), 0.3, cfg))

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

        # Guided & scan modes on tall image
        tall_gt = (0.30, 0.62, 0.55, 0.65)
        tall_img = _StubImage(1280, 6000)
        for mode in ("guided", "scan"):
            c_mode = CoarseToFineConfig(enabled=True, viewport_mode=mode, max_tiles=5)
            def tall_runner(im: _StubImage, _px: int):
                if im.size == (1280, 6000):
                    return _bbox_ans((0.28, 0.61, 0.56, 0.66), 0.45), 1600
                win = CropWindow(im.origin[0], im.origin[1], im.origin[0] + im.size[0], im.origin[1] + im.size[1], 1280, 6000)
                if win.y1_px <= 0.5 * (tall_gt[1] + tall_gt[3]) * 6000 <= win.y2_px:
                    return _bbox_ans(map_bbox_to_crop(tall_gt, win), 0.90), 1400
                return _bbox_ans((0.1, 0.1, 0.2, 0.2), 0.15), 1400
            out, _ = run_coarse_to_fine_bbox(tall_img, tall_runner, c_mode)
            for k, exp in zip(("x1", "y1", "x2", "y2"), tall_gt, strict=True):
                self.assertLess(abs(out["bbox"][k] - exp), 1e-6)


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

        for bad_argv in (["--image-max-pixels", "3276800"], ["--coarse-to-fine"], ["--safetensors", "/tmp/m.safetensors", "--image-max-pixels", "9999999"]):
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
    def _build_processor(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLVideoProcessor
        from sensenova_decision.processing import DecisionProcessor

        codes = list("ABCDEF")
        tokens = ["[UNK]", *codes, "<|fim_suffix|>", "<|image_pad|>", "<|video_pad|>"]
        backend = Tokenizer(models.WordLevel(vocab={t: i for i, t in enumerate(tokens)}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", extra_special_tokens=tokens[-3:])
        proc = SimpleNamespace(tokenizer=tok, image_processor=Qwen2VLImageProcessor(patch_size=16), video_processor=Qwen3VLVideoProcessor(patch_size=16))
        cfg = {"image_token_id": 8, "video_token_id": 9, "text_config": {"vocab_size": 16, "max_position_embeddings": 16384}}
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

    def test_cli_and_http_loopback_200_and_400(self):
        import inference as cli_mod
        from tests.test_http_profiles import _running_safetensors_http_server

        args = cli_mod.build_parser().parse_args(["--image-max-pixels", str(HIGHRES_IMAGE_MAX_PIXELS), "--coarse-to-fine"])
        self.assertEqual((args.image_max_pixels, args.coarse_to_fine), (HIGHRES_IMAGE_MAX_PIXELS, True))

        png_url = f"data:image/png;base64,{TINY_PNG_B64}"
        with _running_safetensors_http_server(["--image-max-pixels", str(HIGHRES_IMAGE_MAX_PIXELS), "--coarse-to-fine"]) as (url, _, _):
            health = json.loads(urlrequest.urlopen(f"{url}/health").read())
            self.assertEqual((health["image_max_pixels"], health["coarse_to_fine"]["enabled"], health["coarse_to_fine"]["coarse_max_pixels"]), (HIGHRES_IMAGE_MAX_PIXELS, True, HIGHRES_IMAGE_MAX_PIXELS))

            for body, hdrs, expected_type in (
                ({"state": "Find.", "images": [png_url], "questions": {"o": {"type": "bbox", "image": 0, "instructions": "Find"}}, "coarse_to_fine": True}, {}, "bbox"),
                ({"state": "Find i1.", "questions": {"o": {"type": "box", "instructions": "Find"}}, "assets": {"i1": {"format": "png", "data_base64": TINY_PNG_B64}}, "coarse_to_fine": True}, {decision_openapi.IMAGE_HEADER: "true"}, "box"),
            ):
                req = urlrequest.Request(f"{url}/v1/decisions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **hdrs})
                resp = json.loads(urlrequest.urlopen(req).read())
                self.assertEqual(resp["answers"]["o"]["type"], expected_type)

            bad = urlrequest.Request(f"{url}/v1/decisions", data=json.dumps({"state": "x", "questions": {"q": {"type": "noul", "instructions": "y"}}, "image_max_pixels": 99_999_999}).encode(), headers={"Content-Type": "application/json"})
            with self.assertRaises(urlerror.HTTPError) as err:
                urlrequest.urlopen(bad)
            self.assertEqual(err.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
