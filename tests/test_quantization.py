"""Pure-CPU unit and integration tests for optional fast_runtime quantization."""

from __future__ import annotations

import gc
import importlib.util
import subprocess
import sys
import unittest
from unittest.mock import patch

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None

if HAS_TORCH:
    import torch
    from torch import nn
else:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from sensenova_decision.fast_runtime import (
    DEFAULT_QUANTIZATION_MODE,
    QUANTIZATION_MODES,
    resolve_quantization_mode,
)
from sensenova_decision.fast_runtime.quantization import (
    BlackwellNVFP4Linear,
    DirectFP8Linear,
    NVFP4BackendSpec,
    QuantizationCapabilityError,
    QuantizationPolicy,
    apply_quantization,
    audit_protected_heads,
    clear_fusion_caches,
    fuse_decision_model_projections,
    is_quantizable_linear,
    is_quantized_linear,
    list_registered_nvfp4_backends,
    probe_quantization_capabilities,
    register_nvfp4_backend,
    resolve_effective_quantization_mode,
    resolve_nvfp4_backend,
    triton_fused_swiglu_to_nvfp4_cuda,
    triton_quantize_nvfp4_cuda,
)


def _build_aligned_decision_model(layer_types=("linear_attention", "full_attention")):
    from sensenova_decision.model import DecisionModel

    backbone = {
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": len(layer_types),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "layer_types": list(layer_types),
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 32,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [4, 6, 6],
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "model_type": "qwen3_5_vision",
            "depth": 1,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_heads": 4,
            "out_hidden_size": 128,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 16,
        },
    }
    head = {
        "num_classes": 8,
        "bbox": {"intermediate_size": 32, "confidence_size": 32},
        "temporal": {"intermediate_size": 32, "confidence_size": 32},
    }
    model = DecisionModel(backbone, head)
    model.eval()
    return model


class QuantizationPolicyTests(unittest.TestCase):
    def test_protected_heads_norms_embeddings_gdn_and_merger_excluded(self):
        protected_paths = (
            "lm_head",
            "decision_head",
            "bbox_head.in_proj",
            "bbox_confidence_head.out_proj",
            "temporal_head.in_proj",
            "temporal_confidence_head.out_proj",
            "model.language_model.embed_tokens",
            "model.language_model.norm",
            "model.language_model.final_norm",
            "model.language_model.layers.0.input_layernorm",
            "model.language_model.layers.0.post_attention_layernorm",
            "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.language_model.layers.0.linear_attn.in_proj_b",
            "model.language_model.layers.0.linear_attn.conv1d",
            "model.visual.patch_embed.proj",
            "model.visual.merger.linear_fc1",
        )
        pol = QuantizationPolicy(vision_mode="fp8", allow_llm_bias=True, allow_vision_bias=True)
        for path in protected_paths:
            eligible, domain, reason = is_quantizable_linear(
                path, in_features=256, out_features=256, has_bias=False, policy=pol
            )
            self.assertFalse(eligible, f"Expected {path} to be protected, got {(eligible, domain, reason)}")
            self.assertEqual(domain, "skip")
            self.assertTrue(reason.startswith("protected_segment:"), reason)

    def test_llm_and_vision_bias_policies_are_independent(self):
        # Regression test: enabling vision quantization must NEVER relax LLM bias protection.
        pol = QuantizationPolicy(vision_mode="fp8")
        vis_ok, vis_domain, _ = is_quantizable_linear(
            "model.visual.blocks.0.attn.qkv",
            in_features=256,
            out_features=768,
            has_bias=True,
            policy=pol,
        )
        self.assertTrue(vis_ok)
        self.assertEqual(vis_domain, "vision")

        llm_ok, llm_domain, llm_reason = is_quantizable_linear(
            "model.language_model.layers.0.self_attn.q_proj",
            in_features=256,
            out_features=256,
            has_bias=True,
            policy=pol,
        )
        self.assertFalse(llm_ok)
        self.assertEqual(llm_domain, "skip")
        self.assertEqual(llm_reason, "llm_has_bias")

        pol_no_vis_bias = QuantizationPolicy(vision_mode="fp8", allow_vision_bias=False)
        vis_ok2, _, vis_reason2 = is_quantizable_linear(
            "model.visual.blocks.0.attn.qkv",
            in_features=256,
            out_features=768,
            has_bias=True,
            policy=pol_no_vis_bias,
        )
        self.assertFalse(vis_ok2)
        self.assertEqual(vis_reason2, "vision_has_bias")

    def test_segment_matching_and_alignment_rules(self):
        pol = QuantizationPolicy(skip_layer_indices=(1,))
        ok, domain, _ = is_quantizable_linear(
            "model.language_model.layers.0.mlp.gate_up_proj",
            in_features=256,
            out_features=512,
            has_bias=False,
            policy=pol,
        )
        self.assertTrue(ok)
        self.assertEqual(domain, "llm")

        skipped_layer, _, reason = is_quantizable_linear(
            "model.language_model.layers.1.mlp.down_proj",
            in_features=256,
            out_features=256,
            has_bias=False,
            policy=pol,
        )
        self.assertFalse(skipped_layer)
        self.assertEqual(reason, "skipped_layer:1")

        unaligned, _, reason2 = is_quantizable_linear(
            "model.language_model.layers.0.mlp.down_proj",
            in_features=160,
            out_features=256,
            has_bias=False,
            policy=pol,
        )
        self.assertFalse(unaligned)
        self.assertTrue(reason2.startswith("unaligned:"))

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_audit_protected_heads_checks_params_buffers_and_final_norm(self):
        model = _build_aligned_decision_model()
        clean = audit_protected_heads(model)
        self.assertTrue(clean["passed"], clean)
        self.assertIn("final_norm", clean["heads"])
        for head_name in (
            "lm_head",
            "bbox_head",
            "bbox_confidence_head",
            "temporal_head",
            "temporal_confidence_head",
        ):
            self.assertIn(head_name, clean["heads"])

        # Violate via non-FP32 buffer on a protected head
        model.bbox_head.register_buffer("aux_scale", torch.ones(4, dtype=torch.bfloat16))
        bad_buf = audit_protected_heads(model)
        self.assertFalse(bad_buf["passed"])
        self.assertTrue(any("buffers" in v for v in bad_buf["violations"]), bad_buf["violations"])
        del model.bbox_head._buffers["aux_scale"]

        # Violate via final_norm parameter cast
        model.model.language_model.norm.weight.data = model.model.language_model.norm.weight.data.bfloat16()
        bad_norm = audit_protected_heads(model)
        self.assertFalse(bad_norm["passed"])
        self.assertTrue(any("final_norm" in v for v in bad_norm["violations"]), bad_norm["violations"])

        # Violate via abnormally replaced final_norm (unexpected module type)
        model2 = _build_aligned_decision_model()
        model2.model.language_model.norm = nn.Linear(128, 128, bias=False)
        bad_replaced = audit_protected_heads(model2)
        self.assertFalse(bad_replaced["passed"])
        self.assertTrue(
            any("unexpected norm module type" in v for v in bad_replaced["violations"]),
            bad_replaced["violations"],
        )

        # Fail closed when model has no protected heads
        empty_audit = audit_protected_heads(nn.Sequential(nn.Linear(16, 16)))
        self.assertFalse(empty_audit["passed"])
        self.assertIn("no_protected_heads_found", empty_audit["violations"])


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
class QuantizedModuleApplyProtectionTests(unittest.TestCase):
    def test_apply_preserves_nvfp4_and_fp8_buffer_dtypes_and_values(self):
        lin_fp4 = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
        lin_fp8 = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
        nv_mod = BlackwellNVFP4Linear.from_linear(lin_fp4)
        fp8_mod = DirectFP8Linear.from_linear(lin_fp8)

        self.assertTrue(is_quantized_linear(nv_mod))
        self.assertTrue(is_quantized_linear(fp8_mod))

        nv_fp4_orig = nv_mod.weight_fp4.view(torch.uint8).clone()
        nv_sc_orig = nv_mod.weight_scales.clone()
        fp8_w_orig = fp8_mod.weight_fp8.clone()
        fp8_sc_orig = fp8_mod.weight_scale.clone()

        for op in (
            lambda m: m.bfloat16(),
            lambda m: m.half(),
            lambda m: m.float(),
            lambda m: m.to(dtype=torch.float16),
            lambda m: m.to(dtype=torch.bfloat16),
            lambda m: m.to(dtype=torch.float32),
            lambda m: m.type(torch.FloatTensor),
        ):
            op(nv_mod)
            op(fp8_mod)
            self.assertEqual(nv_mod.weight_fp4.dtype, torch.float4_e2m1fn_x2)
            self.assertEqual(nv_mod.weight_scales.dtype, torch.float8_e4m3fn)
            self.assertEqual(fp8_mod.weight_fp8.dtype, torch.float8_e4m3fn)
            self.assertEqual(fp8_mod.weight_scale.dtype, torch.float32)
            self.assertTrue(torch.equal(nv_mod.weight_fp4.view(torch.uint8), nv_fp4_orig))
            self.assertTrue(torch.equal(nv_mod.weight_scales, nv_sc_orig))
            self.assertTrue(torch.equal(fp8_mod.weight_fp8, fp8_w_orig))
            self.assertTrue(torch.equal(fp8_mod.weight_scale, fp8_sc_orig))

        # Device move to 'meta' preserves exact quantized dtypes
        nv_mod.to(device="meta")
        fp8_mod.to(device="meta")
        self.assertEqual(nv_mod.weight_fp4.device.type, "meta")
        self.assertEqual(nv_mod.weight_fp4.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(nv_mod.weight_scales.device.type, "meta")
        self.assertEqual(nv_mod.weight_scales.dtype, torch.float8_e4m3fn)
        self.assertEqual(fp8_mod.weight_fp8.device.type, "meta")
        self.assertEqual(fp8_mod.weight_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(fp8_mod.weight_scale.device.type, "meta")
        self.assertEqual(fp8_mod.weight_scale.dtype, torch.float32)

    def test_decision_model_casts_preserve_quantized_buffers_and_fp32_heads(self):
        model = _build_aligned_decision_model()
        fake_caps = {
            "torch_version": torch.__version__,
            "cuda_version": None,
            "triton_available": True,
            "cuda_available": True,
            "device": "cpu",
            "sm": [12, 0],
            "has_float4_e2m1fn_x2": True,
            "has_float8_e4m3fn": True,
            "nvfp4_supported": True,
            "fp8_supported": True,
            "details": {},
        }
        with patch(
            "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
            return_value=fake_caps,
        ):
            report = apply_quantization(model, mode="nvfp4_fp8down", device="cpu")

        self.assertTrue(report.enabled)
        self.assertEqual(report.active_mode, "nvfp4_fp8down")
        self.assertGreater(report.quantized_llm_layers, 0)
        self.assertTrue(report.head_audit["passed"])

        nv_mods = [m for m in model.modules() if isinstance(m, BlackwellNVFP4Linear)]
        fp8_mods = [m for m in model.modules() if isinstance(m, DirectFP8Linear)]
        self.assertGreater(len(nv_mods), 0)
        self.assertGreater(len(fp8_mods), 0)

        # Stress test all DecisionModel dtype cast paths after quantization
        for cast_fn in (
            lambda m: m.bfloat16(),
            lambda m: m.half(),
            lambda m: m.to(torch.bfloat16),
            lambda m: m.to(torch.float16),
            lambda m: m.type(torch.bfloat16),
            lambda m: m.float(),
        ):
            cast_fn(model)
            for nv in nv_mods:
                self.assertEqual(nv.weight_fp4.dtype, torch.float4_e2m1fn_x2)
                self.assertEqual(nv.weight_scales.dtype, torch.float8_e4m3fn)
            for fp8 in fp8_mods:
                self.assertEqual(fp8.weight_fp8.dtype, torch.float8_e4m3fn)
                self.assertEqual(fp8.weight_scale.dtype, torch.float32)
            self.assertTrue(audit_protected_heads(model)["passed"])


class CapabilityProbeAndFallbackTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch is required")
    def test_probe_succeeds_without_torchao_installed(self):
        # Regression test for early-return bug when torchao is absent.
        with (
            patch.dict(sys.modules, {"torchao": None}),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch("sensenova_decision.fast_runtime.quantization.nvfp4.triton", object()),
            patch("sensenova_decision.fast_runtime.quantization.nvfp4._DEVICE_CAPABILITY_CACHE", {}),
        ):
            caps_5090 = probe_quantization_capabilities("cuda:0", run_kernel_probe=False)
            self.assertTrue(caps_5090["nvfp4_supported"])
            self.assertTrue(caps_5090["fp8_supported"])
            self.assertEqual(caps_5090["sm"], [12, 0])

        with (
            patch.dict(sys.modules, {"torchao": None}),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            patch("sensenova_decision.fast_runtime.quantization.nvfp4.triton", object()),
            patch("sensenova_decision.fast_runtime.quantization.nvfp4._DEVICE_CAPABILITY_CACHE", {}),
        ):
            caps_h100 = probe_quantization_capabilities("cuda:0", run_kernel_probe=False)
            self.assertFalse(caps_h100["nvfp4_supported"])
            self.assertTrue(caps_h100["fp8_supported"])

        with (
            patch.dict(sys.modules, {"torchao": None}),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_capability", return_value=(8, 0)),
            patch("sensenova_decision.fast_runtime.quantization.nvfp4.triton", object()),
            patch("sensenova_decision.fast_runtime.quantization.nvfp4._DEVICE_CAPABILITY_CACHE", {}),
        ):
            caps_a100 = probe_quantization_capabilities("cuda:0", run_kernel_probe=False)
            self.assertFalse(caps_a100["nvfp4_supported"])
            self.assertFalse(caps_a100["fp8_supported"])

    def test_mode_resolution_and_env_parsing(self):
        self.assertEqual(DEFAULT_QUANTIZATION_MODE, "none")
        self.assertEqual(resolve_quantization_mode(None, env={}), "none")
        self.assertEqual(resolve_quantization_mode("none", env={"SENSENOVA_QUANTIZATION": "NVFP4_FP8DOWN"}), "nvfp4_fp8down")
        with self.assertRaises(ValueError):
            resolve_quantization_mode("invalid_mode", env={})

        sm120 = {"nvfp4_supported": True, "fp8_supported": True, "sm": [12, 0], "details": {}}
        sm90 = {"nvfp4_supported": False, "fp8_supported": True, "sm": [9, 0], "details": {}}
        cpu = {"nvfp4_supported": False, "fp8_supported": False, "sm": None, "device": "cpu", "details": {"reason": "device_cpu"}}

        self.assertEqual(resolve_effective_quantization_mode("none", sm120), ("none", "disabled"))
        self.assertEqual(resolve_effective_quantization_mode("auto", sm120)[0], "nvfp4_fp8down")
        self.assertEqual(resolve_effective_quantization_mode("auto", sm90)[0], "fp8")
        mode_cpu, reason_cpu = resolve_effective_quantization_mode("auto", cpu)
        self.assertEqual(mode_cpu, "none")
        self.assertIn("fallback_bf16", reason_cpu)

        # Fail-closed when explicit unsupported mode requested without allow_fallback
        with self.assertRaises(RuntimeError):
            resolve_effective_quantization_mode("nvfp4_fp8down", sm90)
        with self.assertRaises(RuntimeError):
            resolve_effective_quantization_mode("fp8", cpu)

        # Soft fallback when allow_fallback=True
        fb_mode, fb_reason = resolve_effective_quantization_mode("nvfp4", sm90, allow_fallback=True)
        self.assertEqual(fb_mode, "none")
        self.assertIn("fallback_bf16", fb_reason)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required")
    def test_triton_runtime_guards_reject_cpu_and_wrong_dtype(self):
        x_cpu = torch.randn(16, 128, dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError):
            triton_quantize_nvfp4_cuda(x_cpu)
        with self.assertRaises(RuntimeError):
            triton_fused_swiglu_to_nvfp4_cuda(torch.randn(16, 256, dtype=torch.bfloat16), 128)

        fp8 = DirectFP8Linear.from_linear(nn.Linear(128, 64, bias=False, dtype=torch.bfloat16))
        with self.assertRaises(RuntimeError):
            fp8(x_cpu)


class FusionAndPredictorIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_projection_fusion_equivalence_and_partial_slice_cache_cleanup(self):
        model = _build_aligned_decision_model()
        torch.manual_seed(0)
        x = torch.randn(1, 5, 128)

        sa = model.model.language_model.layers[1].self_attn
        la = model.model.language_model.layers[0].linear_attn
        mlp = model.model.language_model.layers[0].mlp

        q_ref, k_ref, v_ref = sa.q_proj(x), sa.k_proj(x), sa.v_proj(x)
        qkv_ref, z_ref = la.in_proj_qkv(x), la.in_proj_z(x)
        mlp_ref = mlp(x)

        summary = fuse_decision_model_projections(model)
        self.assertEqual(summary.mlp_fused, 2)
        self.assertEqual(summary.full_attn_qkv_fused, 1)
        self.assertEqual(summary.gdn_qkvz_fused, 1)
        self.assertEqual(summary.total_launches_saved, 5)

        # Standard order (q, k, v) and reversed order (k, v, q) both match and clear cache
        self.assertTrue(torch.allclose(sa.q_proj(x), q_ref, atol=1e-5))
        self.assertTrue(torch.allclose(sa.k_proj(x), k_ref, atol=1e-5))
        self.assertTrue(torch.allclose(sa.v_proj(x), v_ref, atol=1e-5))
        self.assertIsNone(sa.q_proj._cache.fused_out)

        self.assertTrue(torch.allclose(sa.k_proj(x), k_ref, atol=1e-5))
        self.assertTrue(torch.allclose(sa.v_proj(x), v_ref, atol=1e-5))
        self.assertTrue(torch.allclose(sa.q_proj(x), q_ref, atol=1e-5))
        self.assertIsNone(sa.q_proj._cache.fused_out)

        self.assertTrue(torch.allclose(la.in_proj_qkv(x), qkv_ref, atol=1e-5))
        self.assertTrue(torch.allclose(la.in_proj_z(x), z_ref, atol=1e-5))
        self.assertTrue(torch.allclose(mlp(x), mlp_ref, atol=1e-5))

        # Partial slice execution (e.g., skipping q_proj): weakref finalizer frees cached fused_out
        def _partial_call():
            with torch.no_grad():
                local_x = torch.randn(1, 3, 128)
                _ = sa.k_proj(local_x)
                _ = sa.v_proj(local_x)
                self.assertIsNotNone(sa.q_proj._cache.fused_out)

        _partial_call()
        gc.collect()
        self.assertIsNone(sa.q_proj._cache.fused_out)

        # Explicit clear_fusion_caches works immediately
        _ = sa.k_proj(x)
        self.assertIsNotNone(sa.q_proj._cache.fused_out)
        cleared = clear_fusion_caches(model)
        self.assertGreaterEqual(cleared, 2)
        self.assertIsNone(sa.q_proj._cache.fused_out)

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_predictor_cpu_auto_fallback_and_explicit_fail_closed(self):
        from sensenova_decision.inference import Predictor

        class _DummyProc:
            pass

        model_none = _build_aligned_decision_model()
        pred_none = Predictor(model_none, _DummyProc(), fast_kernels=True, cuda_graph="off", quantization="none")
        try:
            st = pred_none.runtime_status()
            self.assertEqual(st["quantization"]["active_mode"], "none")
            self.assertFalse(st["quantization"]["enabled"])
            self.assertEqual(st["quantization"]["reason"], "disabled")
        finally:
            pred_none.close()

        model_auto = _build_aligned_decision_model()
        pred_auto = Predictor(model_auto, _DummyProc(), fast_kernels=True, cuda_graph="off", quantization="auto")
        try:
            st = pred_auto.runtime_status()
            self.assertEqual(st["quantization"]["requested_mode"], "auto")
            self.assertEqual(st["quantization"]["active_mode"], "none")
            self.assertFalse(st["quantization"]["enabled"])
            self.assertIn("fallback_bf16", st["quantization"]["reason"])
        finally:
            pred_auto.close()

        model_fail = _build_aligned_decision_model()
        with self.assertRaises(RuntimeError):
            Predictor(model_fail, _DummyProc(), fast_kernels=True, cuda_graph="off", quantization="nvfp4_fp8down")

    def test_lazy_imports_and_cli_quantization_flags(self):
        # Verify fast_runtime top-level import keeps torch and triton unloaded.
        code = (
            "import sys, sensenova_decision.fast_runtime as fr; "
            "assert fr.DEFAULT_QUANTIZATION_MODE == 'none'; "
            "assert 'nvfp4_fp8down' in fr.QUANTIZATION_MODES; "
            "assert 'torch' not in sys.modules; "
            "assert 'triton' not in sys.modules"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

        import inference as cli_mod
        import serve_sensenova_decision as srv_mod

        parsed_cli = cli_mod.build_parser().parse_args(["--quantization", "nvfp4_fp8down"])
        self.assertEqual(parsed_cli.quantization, "nvfp4_fp8down")
        self.assertEqual(set(QUANTIZATION_MODES), {"none", "auto", "nvfp4_fp8down", "nvfp4", "fp8"})

        parsed_srv = srv_mod.parse_args(["--safetensors", "/tmp/fake.safetensors", "--quantization", "auto"])
        self.assertEqual(parsed_srv.quantization, "auto")
        with self.assertRaises(SystemExit):
            srv_mod.parse_args(["--model-dir", "/tmp/gguf", "--quantization", "auto"])


class OfflineNumericalFidelityAndBenchmarkHarnessTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch is required")
    def test_nvfp4_and_fp8_weight_roundtrip_fidelity_bounds_cpu(self):
        from sensenova_decision.fast_runtime.quantization.nvfp4 import _quantize_nvfp4_weight_torch

        torch.manual_seed(42)
        w = torch.randn(128, 256, dtype=torch.bfloat16) * 0.05

        # 1. FP8 per-channel weight roundtrip fidelity
        lin = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
        lin.weight.data.copy_(w)
        fp8_mod = DirectFP8Linear.from_linear(lin)
        w_fp8_deq = fp8_mod.weight_fp8.float() * fp8_mod.weight_scale.t().float()
        w_ref = w.float()
        fp8_cos = torch.nn.functional.cosine_similarity(w_ref.flatten(), w_fp8_deq.flatten(), dim=0).item()
        fp8_rel_mae = (w_ref - w_fp8_deq).abs().mean().item() / w_ref.abs().mean().item()
        self.assertGreater(fp8_cos, 0.9985, f"FP8 cosine too low: {fp8_cos}")
        self.assertLess(fp8_rel_mae, 0.04, f"FP8 relative MAE too high: {fp8_rel_mae}")

        # 2. NVFP4 E2M1 + 128x4 swizzled FP8 scale roundtrip fidelity
        w_fp4, swizzled_sc = _quantize_nvfp4_weight_torch(w, prescale=4.0)
        raw_u8 = w_fp4.view(torch.uint8)
        lo = raw_u8 & 0x0F
        hi = (raw_u8 >> 4) & 0x0F
        nibbles = torch.stack((lo, hi), dim=-1).view(128, 256)
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
        vals = lut[(nibbles & 0x07).long()] * torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
        # Unswizzle 128x4 blocked scales back to [128, 256 // 16]
        c_blocks = 256 // 16
        sc_unswizzled = (
            swizzled_sc.view(1, c_blocks // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .view(128, c_blocks)
            .float()
        )
        w_nv_deq = (vals.view(128, c_blocks, 16) * sc_unswizzled.unsqueeze(-1)).view(128, 256) / 4.0
        nv_cos = torch.nn.functional.cosine_similarity(w_ref.flatten(), w_nv_deq.flatten(), dim=0).item()
        nv_rel_mae = (w_ref - w_nv_deq).abs().mean().item() / w_ref.abs().mean().item()
        self.assertGreater(nv_cos, 0.990, f"NVFP4 cosine too low: {nv_cos}")
        self.assertLess(nv_rel_mae, 0.14, f"NVFP4 relative MAE too high: {nv_rel_mae}")

    @unittest.skipUnless(HAS_PIL, "Pillow is required for synthetic benchmark image")
    def test_benchmark_quantization_builtin_suite_and_alignment_math(self):
        import tempfile
        from pathlib import Path
        import tests.benchmark_quantization as bq

        suite = bq.build_builtin_suite()
        categories = {item["category"] for item in suite}
        self.assertEqual(
            categories,
            {"binary", "multiple_choice", "multi_label", "ranking", "scoring", "bounding_box"},
        )

        # Verify custom JSONL loader supports both wrapped and direct payload forms
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "custom.jsonl"
            ds.write_text(
                "\n".join(
                    [
                        '{"id":"row1","payload":{"state":"ok","questions":{"q":{"type":"noul","instructions":"ok?"}}}}',
                        '{"state":"ok","questions":{"q":{"type":"noul","instructions":"ok?"}}}',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            loaded = bq.load_jsonl_dataset(ds)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["id"], "row1")

        # Verify alignment & KL divergence metrics on synthetic outputs
        ref = {
            "s1": {
                "q1": {"type": "choice", "probabilities": {"a": 0.8, "b": 0.2}},
                "q2": {"type": "noul", "noul": 0.9},
                "q3": {"type": "bbox", "bbox": {"x1": 0.1, "y1": 0.2, "x2": 0.5, "y2": 0.6}, "confidence": 0.8},
            }
        }
        cand = {
            "s1": {
                "q1": {"type": "choice", "probabilities": {"a": 0.75, "b": 0.25}},
                "q2": {"type": "noul", "noul": 0.85},
                "q3": {"type": "bbox", "bbox": {"x1": 0.11, "y1": 0.2, "x2": 0.49, "y2": 0.6}, "confidence": 0.78},
            }
        }
        align = bq.compute_suite_alignment(cand, ref)
        self.assertEqual(align["top1_agreement"], 1.0)
        self.assertEqual(align["flips"], 0)
        self.assertAlmostEqual(align["prob_mae"], 0.05, places=5)
        self.assertGreater(align["kl_mean"], 0.0)
        self.assertAlmostEqual(align["bbox_coord_l1"], 0.005, places=5)

        parsed = bq.build_parser().parse_args(["--model", "/tmp/m", "--modes", "bf16_eager,fp8,nvfp4"])
        self.assertEqual(parsed.modes, "bf16_eager,fp8,nvfp4")

        # Non-object JSONL line must raise ValueError
        with tempfile.TemporaryDirectory() as tmp:
            bad_ds = Path(tmp) / "bad.jsonl"
            bad_ds.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                bq.load_jsonl_dataset(bad_ds)


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
class SMBackendRegistryAndR1RegressionTests(unittest.TestCase):
    def test_sm_backend_registry_default_custom_and_fallback(self):
        import sensenova_decision.fast_runtime.quantization.nvfp4 as nv_mod

        self.assertIn((12, 0), list_registered_nvfp4_backends())
        sm120_spec = resolve_nvfp4_backend((12, 0))
        self.assertIsNotNone(sm120_spec)
        self.assertEqual(sm120_spec.linear_cls, BlackwellNVFP4Linear)
        self.assertIsNone(resolve_nvfp4_backend((9, 0)))

        class _MockSM100NVFP4Linear(BlackwellNVFP4Linear):
            pass

        custom_spec = NVFP4BackendSpec(
            sm_arch=(10, 0),
            name="mock_sm100_nvfp4",
            linear_cls=_MockSM100NVFP4Linear,
            quantize_fn=triton_quantize_nvfp4_cuda,
            probe_fn=lambda _dev: (True, "ok:mock_sm100"),
        )
        try:
            register_nvfp4_backend(custom_spec)
            self.assertIn((10, 0), list_registered_nvfp4_backends())
            self.assertIs(resolve_nvfp4_backend((10, 0)), custom_spec)
            with self.assertRaises(ValueError):
                register_nvfp4_backend(custom_spec)

            # Registered custom SM routes probe & apply_quantization to its linear_cls
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.get_device_capability", return_value=(10, 0)),
                patch("sensenova_decision.fast_runtime.quantization.nvfp4.triton", object()),
                patch("sensenova_decision.fast_runtime.quantization.nvfp4._DEVICE_CAPABILITY_CACHE", {}),
            ):
                caps_100 = probe_quantization_capabilities("cuda:0", run_kernel_probe=False)
                self.assertTrue(caps_100["nvfp4_supported"])
                self.assertEqual(caps_100["nvfp4_backend"], "mock_sm100_nvfp4")

            model = _build_aligned_decision_model()
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=caps_100,
            ):
                rep = apply_quantization(model, mode="nvfp4", device="cpu")
            self.assertTrue(rep.enabled)
            self.assertTrue(any(isinstance(m, _MockSM100NVFP4Linear) for m in model.modules()))

            # Unregistered SM with FP8 support (e.g. sm_101) safely falls back to fp8 under auto
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.get_device_capability", return_value=(10, 1)),
                patch("sensenova_decision.fast_runtime.quantization.nvfp4.triton", object()),
                patch("sensenova_decision.fast_runtime.quantization.nvfp4._DEVICE_CAPABILITY_CACHE", {}),
            ):
                caps_101 = probe_quantization_capabilities("cuda:0", run_kernel_probe=False)
                self.assertFalse(caps_101["nvfp4_supported"])
                self.assertTrue(caps_101["fp8_supported"])
                eff_mode, _ = resolve_effective_quantization_mode("auto", caps_101)
                self.assertEqual(eff_mode, "fp8")
        finally:
            nv_mod._NVFP4_BACKENDS.pop((10, 0), None)

    def test_public_triton_wrappers_and_linear_dimension_validation(self):
        from sensenova_decision.fast_runtime.quantization.nvfp4 import _quantize_nvfp4_weight_torch

        # Triton wrapper ndim / alignment / width checks
        with self.assertRaises(ValueError):
            triton_quantize_nvfp4_cuda(torch.randn(128, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            triton_quantize_nvfp4_cuda(torch.randn(2, 16, 128, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            triton_quantize_nvfp4_cuda(torch.randn(16, 80, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            triton_fused_swiglu_to_nvfp4_cuda(torch.randn(16, 256, dtype=torch.bfloat16), 64)
        with self.assertRaises(ValueError):
            triton_fused_swiglu_to_nvfp4_cuda(torch.randn(16, 160, dtype=torch.bfloat16), 80)

        # Upfront NVFP4 & FP8 module dimension and alignment validation
        for bad_in, bad_out in ((0, 64), (128, 0), (80, 64), (128, 10)):
            with self.assertRaises(ValueError):
                BlackwellNVFP4Linear(bad_in, bad_out)
        with self.assertRaises(ValueError):
            _quantize_nvfp4_weight_torch(torch.randn(64, 80, dtype=torch.bfloat16))

        nv = BlackwellNVFP4Linear(128, 64)
        with self.assertRaises(ValueError):
            nv(torch.randn(4, 64, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            nv.forward_from_gate_up(torch.randn(4, 256, dtype=torch.bfloat16), width=64)
        with self.assertRaises(ValueError):
            nv.forward_from_gate_up(torch.randn(4, 128, dtype=torch.bfloat16), width=128)

        for bad_in, bad_out in ((0, 64), (64, 0), (10, 64), (64, 10)):
            with self.assertRaises(ValueError):
                DirectFP8Linear(bad_in, bad_out)
        fp8 = DirectFP8Linear(64, 64)
        with self.assertRaises(ValueError):
            fp8(torch.randn(4, 32, dtype=torch.bfloat16))

    def test_split_slice_cache_inplace_mutation_multithreading_and_direct_api_lifecycle(self):
        from concurrent.futures import ThreadPoolExecutor

        model = _build_aligned_decision_model()
        torch.manual_seed(7)
        sa = model.model.language_model.layers[1].self_attn
        fuse_decision_model_projections(model)
        self.assertTrue(getattr(model, "_quantization_active", False))

        # 1. Partial slice (skipping q_proj) + in-place x.copy_(new_x) must NOT return stale cache
        with torch.no_grad():
            x_buf = torch.randn(1, 4, 128)
            k1 = sa.k_proj(x_buf).clone()
            v1 = sa.v_proj(x_buf).clone()
            self.assertIsNotNone(sa.q_proj._cache.fused_out)

            x_new = torch.randn(1, 4, 128) * 3.0 + 1.5
            x_buf.copy_(x_new)
            k2 = sa.k_proj(x_buf).clone()
            v2 = sa.v_proj(x_buf).clone()

            fused_expected = sa.qkv_proj(x_new)
            k_out = sa.k_proj.out_features
            q_out = sa.q_proj.out_features
            v_out = sa.v_proj.out_features
            self.assertFalse(torch.allclose(k1, k2))
            self.assertTrue(torch.allclose(k2, fused_expected[..., q_out : q_out + k_out], atol=1e-5))
            self.assertTrue(torch.allclose(v2, fused_expected[..., q_out + k_out : q_out + k_out + v_out], atol=1e-5))

        # 1b. Also verify under torch.inference_mode() (inference tensors have no _version counter)
        with torch.inference_mode():
            xi = torch.randn(1, 4, 128)
            exp_i = sa.qkv_proj(xi)
            qi, ki, vi = sa.q_proj(xi), sa.k_proj(xi), sa.v_proj(xi)
            self.assertTrue(torch.allclose(torch.cat((qi, ki, vi), dim=-1), exp_i, atol=1e-5))
            self.assertIsNone(sa.q_proj._cache.fused_out)

            # Partial slice + in-place reuse under inference_mode() must still recompute on seen_mask
            k_a = sa.k_proj(xi).clone()
            xi.copy_(torch.randn(1, 4, 128) * 2.5 - 1.0)
            k_b = sa.k_proj(xi).clone()
            exp_i2 = sa.qkv_proj(xi)
            self.assertFalse(torch.allclose(k_a, k_b))
            self.assertTrue(torch.allclose(k_b, exp_i2[..., q_out : q_out + k_out], atol=1e-5))
            clear_fusion_caches(model)

        # 2. Direct apply_quantization() lifecycle hooks (.bfloat16() / .to() / load_state_dict()) clear cache
        with torch.no_grad():
            _ = sa.k_proj(x_buf)
            self.assertIsNotNone(sa.q_proj._cache.fused_out)
            model.bfloat16()
            self.assertIsNone(sa.q_proj._cache.fused_out)

            x_bf = torch.randn(1, 4, 128, dtype=torch.bfloat16)
            _ = sa.k_proj(x_bf)
            self.assertIsNotNone(sa.q_proj._cache.fused_out)
            model.to(torch.float32)
            self.assertIsNone(sa.q_proj._cache.fused_out)

            sd = {k: v.clone() for k, v in model.state_dict().items()}
            _ = sa.k_proj(x_buf)
            self.assertIsNotNone(sa.q_proj._cache.fused_out)
            model.load_state_dict(sd, strict=True)
            self.assertIsNone(sa.q_proj._cache.fused_out)

        # 3. Multithreaded concurrent access to _SplitSliceCache stays isolated per thread
        def _worker(seed: int) -> bool:
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for _ in range(8):
                    tx = torch.randn(1, 3, 128, generator=g)
                    expected = sa.qkv_proj(tx)
                    q = sa.q_proj(tx)
                    k = sa.k_proj(tx)
                    v = sa.v_proj(tx)
                    cat = torch.cat((q, k, v), dim=-1)
                    if not torch.allclose(cat, expected, atol=1e-5):
                        return False
            return True

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, [101, 202, 303, 404]))
        self.assertTrue(all(results))


class ReviewSafetyGuardsTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_predictor_rejects_prequantized_layers_before_initialization(self):
        import sensenova_decision.inference as inference
        from sensenova_decision.fast_runtime.constants import iter_module_tree_owners

        def weight_state(model):
            return {k: (v.data_ptr(), v.dtype, v._version) for k, v in model.state_dict().items()}

        def assert_rejected(model):
            self.assertTrue(any(is_quantized_linear(m) for m in model.modules()))
            modules = dict(model.named_modules())
            weights = weight_state(model)
            quant_owners = iter_module_tree_owners(model, "_sensenova_quant_owner_ref")
            with (
                patch.object(inference, "_infer_model_device", wraps=inference._infer_model_device) as infer_device,
                self.assertRaisesRegex(RuntimeError, "already quantized.*[Rr]eload.*quantization="),
            ):
                inference.Predictor(model, object())
            infer_device.assert_not_called()
            self.assertEqual(dict(model.named_modules()), modules)
            self.assertEqual(weight_state(model), weights)
            self.assertIsNone(model._graph_runner)
            self.assertFalse(iter_module_tree_owners(model, "_sensenova_predictor_ref"))
            self.assertFalse(iter_module_tree_owners(model, "_sensenova_graph_runner_ref"))
            self.assertEqual(iter_module_tree_owners(model, "_sensenova_quant_owner_ref"), quant_owners)

        caps = {"sm": [12, 0], "fp8_supported": True, "nvfp4_supported": True}
        with patch(
            "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
            return_value=caps,
        ):
            for mode in ("fp8", "nvfp4", "nvfp4_fp8down"):
                for fused in (False, True):
                    with self.subTest(mode=mode, fused=fused):
                        model = _build_aligned_decision_model().bfloat16()
                        apply_quantization(model, mode=mode, fuse_projections=fused)
                        assert_rejected(model)

            model = _build_aligned_decision_model().bfloat16()
            with inference.Predictor(model, object(), quantization="fp8") as pred:
                self.assertTrue(pred.quantization["enabled"])
            assert_rejected(model)

            sibling = _build_aligned_decision_model().bfloat16()
            shared = model.model.language_model.layers[0].mlp.down_proj
            sibling.model.language_model.layers[0].mlp.down_proj = shared
            self.assertFalse(getattr(sibling, "_quantization_active", False))
            assert_rejected(sibling)

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_predictor_accepts_reused_bf16_models_with_or_without_projection_fusion(self):
        from sensenova_decision.inference import Predictor

        for fused in (False, True):
            with self.subTest(fused=fused):
                model = _build_aligned_decision_model().bfloat16()
                if fused:
                    fuse_decision_model_projections(model)
                    self.assertTrue(model._quantization_active)
                self.assertFalse(any(is_quantized_linear(m) for m in model.modules()))
                for _ in range(2):
                    with Predictor(model, object()) as pred:
                        self.assertEqual(pred.quantization["active_mode"], "none")
                        self.assertIs(model._graph_runner, pred.graph_runner)
                    self.assertIsNone(model._graph_runner)

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_init_only_guards_reject_prefill_captured_graphs_and_duplicate_quantization_losslessly(self):
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.fused_ops import install_fast_prefill
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import EncodedQuestion

        class _StubProcessor:
            def encode(self, payload):
                input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                attention_mask = torch.ones_like(input_ids)
                for qid in payload["questions"]:
                    yield (
                        qid,
                        EncodedQuestion(
                            kind="choice",
                            keys=("a", "b"),
                            inputs={"input_ids": input_ids, "attention_mask": attention_mask},
                            positions=None,
                            duration=None,
                        ),
                    )

        payload = {
            "state": "init-only guard verification",
            "questions": {
                "q1": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"a": "Option A", "b": "Option B"},
                }
            },
        }
        fake_fp8_caps = {
            "cuda_available": True,
            "triton_available": True,
            "sm": [12, 0],
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {},
        }

        # Case A: Fast prefill already installed -> rejected with zero mutation, Predictor stays healthy
        model_prefill = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_prefill.eval()
        prefill_info = install_fast_prefill(model_prefill, allow_cpu_for_testing=True)
        self.assertTrue(prefill_info["installed"])
        pred_prefill = Predictor(
            model_prefill,
            _StubProcessor(),
            fast_kernels=False,
            cuda_graph="off",
            quantization="none",
        )
        try:
            baseline_out = pred_prefill.predict(payload)

            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                with self.assertRaisesRegex(RuntimeError, "fast prefill"):
                    apply_quantization(model_prefill, mode="fp8", device="cpu")
                with self.assertRaisesRegex(RuntimeError, "fast prefill"):
                    apply_quantization(model_prefill, mode="auto", device="cpu")
            with self.assertRaisesRegex(RuntimeError, "fast prefill"):
                fuse_decision_model_projections(model_prefill)

            self.assertFalse(getattr(model_prefill, "_quantization_active", False))
            self.assertFalse(any(is_quantized_linear(m) for m in model_prefill.modules()))
            self.assertTrue(hasattr(model_prefill.model.language_model.layers[0].mlp, "packed_gate_up"))

            after_out = pred_prefill.predict(payload)
            self.assertEqual(after_out, baseline_out)
            # Lifecycle cast must also remain healthy (no missing .weight error)
            model_prefill.bfloat16()
            model_prefill.to(torch.float32)
            post_cast_out = pred_prefill.predict(payload)
            self.assertAlmostEqual(
                post_cast_out["answers"]["q1"]["probabilities"]["a"],
                baseline_out["answers"]["q1"]["probabilities"]["a"],
                places=2,
            )
        finally:
            pred_prefill.close()

        # Case B: Captured CUDA Graph slots -> rejected with zero mutation, Predictor stays healthy
        model_graph = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_graph.eval()
        pred_graph = Predictor(
            model_graph,
            _StubProcessor(),
            fast_kernels=False,
            cuda_graph="off",
            quantization="none",
        )
        try:
            runner = BucketedCUDAGraphRunner(
                model_graph.model,
                mode="lazy",
                buckets=(16, 32),
                allow_cpu_simulation=True,
                _owner_predictor=pred_graph,
            )
            pred_graph.graph_runner = runner
            model_graph._graph_runner = runner
            baseline_graph_out = pred_graph.predict(payload)
            self.assertGreater(len(runner._slots), 0)
            self.assertGreater(len(runner.stats.captured_buckets), 0)
            hits_before = runner.stats.graph_hits

            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                    apply_quantization(model_graph, mode="fp8", device="cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                fuse_decision_model_projections(model_graph)

            self.assertFalse(getattr(model_graph, "_quantization_active", False))
            self.assertFalse(any(is_quantized_linear(m) for m in model_graph.modules()))
            after_graph_out = pred_graph.predict(payload)
            self.assertEqual(after_graph_out, baseline_graph_out)
            self.assertGreater(runner.stats.graph_hits, hits_before)
        finally:
            pred_graph.close()

        # Case C: Duplicate quantization -> rejected with zero mutation, module identities unchanged
        model_dup = _build_aligned_decision_model()
        model_dup.eval()
        with patch(
            "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
            return_value=fake_fp8_caps,
        ):
            first_rep = apply_quantization(model_dup, mode="fp8", device="cpu")
            self.assertTrue(first_rep.enabled)
            before_ids = {name: id(mod) for name, mod in model_dup.named_modules()}
            with self.assertRaisesRegex(RuntimeError, "already been quantized"):
                apply_quantization(model_dup, mode="fp8", device="cpu")
            with self.assertRaisesRegex(RuntimeError, "already been quantized"):
                apply_quantization(model_dup, mode="nvfp4", device="cpu")
        with self.assertRaisesRegex(RuntimeError, "already been quantized"):
            fuse_decision_model_projections(model_dup)
        after_ids = {name: id(mod) for name, mod in model_dup.named_modules()}
        self.assertEqual(after_ids, before_ids)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required")
    def test_cuda_device_binding_targets_model_device_and_restores_current_device(self):
        import sensenova_decision.fast_runtime.quantization.fusion as fusion_mod
        import sensenova_decision.fast_runtime.quantization.nvfp4 as nv_mod

        current_dev = [0]
        entered_devices: list[int] = []
        observed_probe_devices: list[tuple[str, int, Any]] = []

        class _FakeCudaDeviceCtx:
            def __init__(self, dev):
                d = torch.device(dev)
                self._target = current_dev[0] if d.index is None else int(d.index)
                self._prev = None

            def __enter__(self):
                self._prev = current_dev[0]
                current_dev[0] = self._target
                entered_devices.append(self._target)
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                current_dev[0] = self._prev
                return False

        def _fake_capability(idx):
            # Device 0 is sm_80 (unsupported), Device 1 is sm_120 (supported)
            return (12, 0) if int(idx) == 1 else (8, 0)

        def _fake_sync(dev=None):
            d = torch.device(dev) if dev is not None else torch.device("cuda", current_dev[0])
            observed_probe_devices.append(("sync", current_dev[0], d))
            self.assertEqual(current_dev[0], 1)
            self.assertEqual(d, torch.device("cuda:1"))

        def _fake_empty_cache():
            observed_probe_devices.append(("empty_cache", current_dev[0], None))
            self.assertEqual(current_dev[0], 1)

        def _fake_nvfp4_probe(dev):
            observed_probe_devices.append(("nvfp4_probe", current_dev[0], torch.device(dev)))
            self.assertEqual(current_dev[0], 1)
            self.assertEqual(torch.device(dev), torch.device("cuda:1"))
            return True, "ok:mock_sm120_dev1"

        class _FakeCudaTensor:
            def __init__(self, t: torch.Tensor, dev_idx: int = 1):
                self._t = t
                self.device = torch.device(f"cuda:{dev_idx}")
                self.is_cuda = True
                self.dtype = t.dtype
                self.ndim = t.ndim
                self.shape = t.shape

            def stride(self, dim):
                return self._t.stride(dim)

            def numel(self):
                return self._t.numel()

            def is_contiguous(self):
                return True

            def contiguous(self):
                return self

            def reshape(self, *shape):
                return _FakeCudaTensor(self._t.reshape(*shape), self.device.index)

        orig_spec = resolve_nvfp4_backend((12, 0))
        patched_spec = NVFP4BackendSpec(
            sm_arch=(12, 0),
            name=orig_spec.name,
            linear_cls=orig_spec.linear_cls,
            quantize_fn=orig_spec.quantize_fn,
            fused_swiglu_quantize_fn=orig_spec.fused_swiglu_quantize_fn,
            probe_fn=_fake_nvfp4_probe,
        )

        # 1. probe_quantization_capabilities("cuda:1") binds to device 1 and restores current_device == 0
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", side_effect=lambda: current_dev[0]),
            patch("torch.cuda.get_device_capability", side_effect=_fake_capability),
            patch("torch.cuda.device", side_effect=_FakeCudaDeviceCtx),
            patch("torch.cuda.synchronize", side_effect=_fake_sync),
            patch.object(nv_mod, "triton", object()),
            patch.object(nv_mod, "_DEVICE_CAPABILITY_CACHE", {}),
            patch.dict(nv_mod._NVFP4_BACKENDS, {(12, 0): patched_spec}),
            patch.object(
                nv_mod,
                "nn",
                type(
                    "_StubNN",
                    (),
                    {
                        "Linear": staticmethod(
                            lambda i, o, bias=False, device=None, dtype=None: (
                                observed_probe_devices.append(
                                    ("fp8_probe_linear", current_dev[0], torch.device(device))
                                )
                                or nn.Linear(i, o, bias=bias, dtype=dtype)
                            )
                        )
                    },
                ),
            ),
            patch.object(
                DirectFP8Linear,
                "from_linear",
                classmethod(
                    lambda cls, lin: (
                        observed_probe_devices.append(("fp8_from_linear", current_dev[0], None))
                        or (lambda x: torch.ones(32, 256, dtype=torch.bfloat16))
                    )
                ),
            ),
            patch("torch.randn", side_effect=lambda *a, device=None, dtype=None: torch.ones(*a, dtype=dtype or torch.float32)),
        ):
            caps = probe_quantization_capabilities("cuda:1", run_kernel_probe=True)
            self.assertEqual(current_dev[0], 0)
            self.assertEqual(caps["device"], "cuda:1")
            self.assertEqual(caps["sm"], [12, 0])
            self.assertTrue(caps["nvfp4_supported"])
            self.assertTrue(caps["fp8_supported"])
            self.assertTrue(any(tag == "nvfp4_probe" and idx == 1 for tag, idx, _ in observed_probe_devices))
            self.assertTrue(any(tag == "fp8_probe_linear" and idx == 1 for tag, idx, _ in observed_probe_devices))
            self.assertTrue(any(tag == "sync" and idx == 1 for tag, idx, _ in observed_probe_devices))

        # 2. Triton quant wrappers and apply_fused_swiglu bind to input tensor's cuda:1 and restore 0
        kernel_launch_devices: list[tuple[str, int]] = []

        class _FakeTriton:
            @staticmethod
            def cdiv(a, b):
                return (a + b - 1) // b

            @staticmethod
            def next_power_of_2(x):
                return 1 << (x - 1).bit_length()

        class _FakeKernel:
            def __init__(self, tag):
                self._tag = tag

            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    kernel_launch_devices.append((self._tag, current_dev[0]))
                    self.assert_eq_1()

                return _launch

            def assert_eq_1(self):
                if current_dev[0] != 1:
                    raise AssertionError(f"Expected current_device==1 during {self._tag}, got {current_dev[0]}")

        fake_x = _FakeCudaTensor(torch.ones(16, 128, dtype=torch.bfloat16), dev_idx=1)
        fake_gu = _FakeCudaTensor(torch.ones(16, 256, dtype=torch.bfloat16), dev_idx=1)

        orig_zeros = torch.zeros
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", side_effect=lambda: current_dev[0]),
            patch("torch.cuda.get_device_capability", side_effect=_fake_capability),
            patch("torch.cuda.device", side_effect=_FakeCudaDeviceCtx),
            patch.object(nv_mod, "triton", _FakeTriton),
            patch.object(fusion_mod, "triton", _FakeTriton),
            patch.object(nv_mod, "_DEVICE_CAPABILITY_CACHE", {}),
            patch.object(nv_mod, "_nvfp4_quant_swizzle_kernel", _FakeKernel("nvfp4_quant")),
            patch.object(nv_mod, "_fused_swiglu_to_nvfp4_kernel", _FakeKernel("swiglu_nvfp4")),
            patch.object(fusion_mod, "_fused_swiglu_kernel", _FakeKernel("fused_swiglu")),
            patch("torch.empty", side_effect=lambda shape, device=None, dtype=None: orig_zeros(shape, dtype=dtype)),
            patch("torch.zeros", side_effect=lambda shape, device=None, dtype=None: orig_zeros(shape, dtype=dtype)),
        ):
            triton_quantize_nvfp4_cuda(fake_x)
            self.assertEqual(current_dev[0], 0)
            triton_fused_swiglu_to_nvfp4_cuda(fake_gu, 128)
            self.assertEqual(current_dev[0], 0)
            fusion_mod.apply_fused_swiglu(fake_gu, 128)
            self.assertEqual(current_dev[0], 0)

        self.assertEqual(
            kernel_launch_devices,
            [("nvfp4_quant", 1), ("swiglu_nvfp4", 1), ("fused_swiglu", 1)],
        )

        # 2b. DirectFP8Linear.forward and BlackwellNVFP4Linear.forward bind _scaled_mm & kernels to cuda:1
        linear_exec_devices: list[tuple[str, int]] = []

        def _fake_scaled_mm(*args, **kwargs):
            linear_exec_devices.append(("scaled_mm", current_dev[0]))
            self.assertEqual(current_dev[0], 1)
            return torch.ones((16, 64), dtype=torch.bfloat16)

        fp8_mod = DirectFP8Linear.from_linear(nn.Linear(128, 64, bias=False, dtype=torch.bfloat16))
        nv_mod_inst = BlackwellNVFP4Linear.from_linear(nn.Linear(128, 64, bias=False, dtype=torch.bfloat16))
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", side_effect=lambda: current_dev[0]),
            patch("torch.cuda.get_device_capability", side_effect=_fake_capability),
            patch("torch.cuda.device", side_effect=_FakeCudaDeviceCtx),
            patch.object(nv_mod, "triton", _FakeTriton),
            patch.object(nv_mod, "_DEVICE_CAPABILITY_CACHE", {}),
            patch.object(nv_mod, "_fp8_rowwise_quant_kernel", _FakeKernel("fp8_quant")),
            patch.object(nv_mod, "_nvfp4_quant_swizzle_kernel", _FakeKernel("nvfp4_linear_quant")),
            patch("torch._scaled_mm", side_effect=_fake_scaled_mm),
            patch("torch.empty", side_effect=lambda shape, device=None, dtype=None: orig_zeros(shape, dtype=dtype)),
            patch("torch.zeros", side_effect=lambda shape, device=None, dtype=None: orig_zeros(shape, dtype=dtype)),
        ):
            out_fp8 = fp8_mod(fake_x)
            self.assertEqual(current_dev[0], 0)
            self.assertEqual(tuple(out_fp8.shape), (16, 64))
            out_nv = nv_mod_inst(fake_x)
            self.assertEqual(current_dev[0], 0)
            self.assertEqual(tuple(out_nv.shape), (16, 64))

        self.assertEqual(linear_exec_devices, [("scaled_mm", 1), ("scaled_mm", 1)])
        self.assertEqual(
            kernel_launch_devices[-2:],
            [("fp8_quant", 1), ("nvfp4_linear_quant", 1)],
        )

        # 3. Current device is still strictly restored to 0 even when a kernel raises
        class _FailingKernel:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    assert current_dev[0] == 1
                    raise RuntimeError("CUDA error: an illegal memory access was encountered")

                return _launch

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", side_effect=lambda: current_dev[0]),
            patch("torch.cuda.get_device_capability", side_effect=_fake_capability),
            patch("torch.cuda.device", side_effect=_FakeCudaDeviceCtx),
            patch.object(nv_mod, "triton", _FakeTriton),
            patch.object(nv_mod, "_DEVICE_CAPABILITY_CACHE", {}),
            patch.object(nv_mod, "_nvfp4_quant_swizzle_kernel", _FailingKernel()),
            patch("torch.empty", side_effect=lambda shape, device=None, dtype=None: orig_zeros(shape, dtype=dtype)),
            patch("torch.zeros", side_effect=lambda shape, device=None, dtype=None: orig_zeros(shape, dtype=dtype)),
        ):
            with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                triton_quantize_nvfp4_cuda(fake_x)
            self.assertEqual(current_dev[0], 0)

        # 4. fused_ops prefill kernels bind output allocation & launch to x.device (cuda:1) and restore 0
        import sensenova_decision.fast_runtime.fused_ops as fused_ops_mod

        fused_alloc_devices: list[tuple[str, int]] = []

        def _fake_empty_like(t, *args, **kwargs):
            fused_alloc_devices.append(("empty_like", current_dev[0]))
            self.assertEqual(current_dev[0], 1)
            return orig_zeros(t.shape, dtype=t.dtype)

        def _fake_fused_empty(shape, device=None, dtype=None):
            fused_alloc_devices.append(("empty", current_dev[0]))
            self.assertEqual(current_dev[0], 1)
            return orig_zeros(shape, dtype=dtype)

        def _fake_f_linear(inp, weight):
            fused_alloc_devices.append(("f_linear", current_dev[0]))
            self.assertEqual(current_dev[0], 1)
            return _FakeCudaTensor(orig_zeros((16, 256), dtype=torch.bfloat16), dev_idx=1)

        fake_norm = type(
            "_FakeNorm",
            (),
            {
                "weight": _FakeCudaTensor(torch.ones(128, dtype=torch.bfloat16), dev_idx=1),
                "eps": 1e-6,
            },
        )()
        fake_mlp = type(
            "_FakeMLP",
            (),
            {
                "packed_gate_up": _FakeCudaTensor(torch.ones(256, 128, dtype=torch.bfloat16), dev_idx=1),
                "down_proj": staticmethod(lambda h: h),
            },
        )()
        with (
            torch.no_grad(),
            patch("torch.cuda.device", side_effect=_FakeCudaDeviceCtx),
            patch("torch.empty_like", side_effect=_fake_empty_like),
            patch("torch.empty", side_effect=_fake_fused_empty),
            patch.object(fused_ops_mod, "triton", _FakeTriton),
            patch.object(fused_ops_mod, "_qwen35_rmsnorm_1pw_kernel", _FakeKernel("rmsnorm_1pw")),
            patch.object(fused_ops_mod, "_packed_swiglu_kernel", _FakeKernel("packed_swiglu")),
            patch.object(fused_ops_mod, "_packed_views_in_sync", return_value=True),
            patch.object(fused_ops_mod.F, "linear", side_effect=_fake_f_linear),
        ):
            rmsnorm_out = fused_ops_mod._fused_decoder_rmsnorm_forward(fake_norm, fake_x)
            self.assertEqual(current_dev[0], 0)
            self.assertEqual(tuple(rmsnorm_out.shape), (16, 128))
            ffn_out = fused_ops_mod._packed_swiglu_ffn_forward(fake_mlp, fake_x)
            self.assertEqual(current_dev[0], 0)
            self.assertEqual(tuple(ffn_out.shape), (16, 128))

        self.assertEqual(
            fused_alloc_devices,
            [("empty_like", 1), ("f_linear", 1), ("empty", 1)],
        )
        self.assertEqual(
            kernel_launch_devices[-2:],
            [("rmsnorm_1pw", 1), ("packed_swiglu", 1)],
        )

        # 5. apply_quantization(..., device="cuda:1") triggers empty_cache on device 1 and restores 0
        if HAS_TRANSFORMERS:
            from types import SimpleNamespace
            import sensenova_decision.inference as inference_mod
            from sensenova_decision.inference import Predictor

            model_dev1 = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
            model_dev1.eval()
            fake_caps_dev1 = {
                "device": "cuda:1",
                "cuda_available": True,
                "sm": [12, 0],
                "triton_available": True,
                "fp4_dtype_available": True,
                "fp8_dtype_available": True,
                "nvfp4_supported": True,
                "nvfp4_reason": "ok:mock_sm120_dev1",
                "fp8_supported": True,
                "fp8_reason": "ok:mock_fp8_dev1",
                "registered_nvfp4_backends": ["sm_120"],
            }
            observed_probe_devices.clear()
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.current_device", side_effect=lambda: current_dev[0]),
                patch("torch.cuda.device", side_effect=_FakeCudaDeviceCtx),
                patch("torch.cuda.empty_cache", side_effect=_fake_empty_cache),
                patch.object(
                    nv_mod,
                    "probe_quantization_capabilities",
                    side_effect=lambda dev, run_kernel_probe=True: (
                        observed_probe_devices.append(("apply_probe", current_dev[0], torch.device(dev)))
                        or fake_caps_dev1
                    ),
                ),
            ):
                rep_dev1 = apply_quantization(
                    model_dev1,
                    mode="fp8",
                    device="cuda:1",
                    fuse_projections=True,
                    run_kernel_probe=True,
                )
            self.assertEqual(current_dev[0], 0)
            self.assertTrue(rep_dev1.enabled)
            self.assertEqual(rep_dev1.active_mode, "fp8")
            self.assertTrue(
                any(tag == "apply_probe" and idx == 1 and dev == torch.device("cuda:1") for tag, idx, dev in observed_probe_devices)
            )
            self.assertTrue(
                any(tag == "empty_cache" and idx == 1 for tag, idx, _ in observed_probe_devices)
            )

            # 6. Predictor.predict(...) binds forward to model's cuda:1 and restores 0 on normal & error exit
            pred_forward_devices: list[int] = []
            should_fail = [False]

            class _FakeCudaModel(nn.Module):
                def forward(self, question, criteria=None):
                    pred_forward_devices.append(current_dev[0])
                    self.assert_eq_1()
                    if should_fail[0]:
                        raise RuntimeError("simulated forward error on cuda:1")
                    return {
                        "type": "choice",
                        "choice": "a",
                        "probabilities": {"a": 0.75, "b": 0.25},
                        "confidence": 0.75,
                    }

                @staticmethod
                def assert_eq_1():
                    if current_dev[0] != 1:
                        raise AssertionError(f"Expected current_device==1 during Predictor forward, got {current_dev[0]}")

            class _MiniProcessor:
                def encode(self, payload):
                    q = SimpleNamespace(
                        inputs={"input_ids": torch.ones((1, 8), dtype=torch.long)},
                        kind="choice",
                        options=["a", "b"],
                    )
                    return [("q1", q)]

            payload = {
                "state": "dev1 binding test",
                "questions": {"q1": {"type": "choice", "question": "Pick", "options": ["a", "b"]}},
            }
            predictor = Predictor(
                _FakeCudaModel(),
                _MiniProcessor(),
                fast_kernels=False,
                cuda_graph="off",
                quantization="none",
            )
            try:
                with (
                    patch("torch.cuda.current_device", side_effect=lambda: current_dev[0]),
                    patch("torch.cuda.device", side_effect=_FakeCudaDeviceCtx),
                    patch.object(inference_mod, "_infer_model_device", return_value=torch.device("cuda:1")),
                ):
                    res = predictor.predict(payload)
                    self.assertEqual(current_dev[0], 0)
                    self.assertEqual(res["answers"]["q1"]["choice"], "a")

                    should_fail[0] = True
                    with self.assertRaisesRegex(RuntimeError, "simulated forward error on cuda:1"):
                        predictor.predict(payload)
                    self.assertEqual(current_dev[0], 0)
            finally:
                predictor.close()
            self.assertEqual(pred_forward_devices, [1, 1])

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_auto_mode_never_swallows_cuda_execution_failures(self):
        import sensenova_decision.fast_runtime.quantization.nvfp4 as nv_mod

        class _NoOpDeviceCtx:
            def __init__(self, dev):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

        # Fatal CUDA runtime failures MUST propagate out of probe and apply_quantization(mode="auto")
        class _MockAcceleratorError(RuntimeError):
            pass

        accel_cls = getattr(torch, "AcceleratorError", _MockAcceleratorError)

        fatal_errors: list[BaseException] = [
            RuntimeError("CUDA error: an illegal memory access was encountered"),
            RuntimeError("CUDA error: device-side assert triggered"),
            RuntimeError("CUDA error: unspecified launch failure"),
            RuntimeError("CUDA error: uncorrectable ECC error encountered"),
            RuntimeError("CUDA error: unknown runtime failure"),
            RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED"),
            MemoryError("CUDA out of memory"),
            accel_cls("CUDA error: an illegal memory access was encountered"),
            accel_cls("CUDA error: unknown accelerator failure"),
        ]
        if hasattr(torch.cuda, "OutOfMemoryError"):
            fatal_errors.append(torch.cuda.OutOfMemoryError("CUDA out of memory"))

        for err in fatal_errors:
            with self.subTest(fatal_error=f"{type(err).__name__}:{err}"):
                model = _build_aligned_decision_model()
                with (
                    patch("torch.cuda.is_available", return_value=True),
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.get_device_capability", return_value=(12, 0)),
                    patch("torch.cuda.device", side_effect=_NoOpDeviceCtx),
                    patch.object(torch, "AcceleratorError", accel_cls, create=True),
                    patch.object(nv_mod, "triton", object()),
                    patch.object(nv_mod, "_DEVICE_CAPABILITY_CACHE", {}),
                    patch.object(
                        nv_mod,
                        "nn",
                        type(
                            "_BoomNN",
                            (),
                            {"Linear": staticmethod(lambda *a, **kw: (_ for _ in ()).throw(err))},
                        ),
                    ),
                ):
                    with self.assertRaises(type(err)):
                        probe_quantization_capabilities("cuda:0", run_kernel_probe=True)
                    with self.assertRaises(type(err)):
                        apply_quantization(model, mode="auto", device="cuda:0", run_kernel_probe=True)

        # Controlled unsupported-hardware/feature errors MUST safely degrade under mode="auto"
        capability_errors: list[BaseException] = [
            QuantizationCapabilityError("unsupported feature on device"),
            NotImplementedError("_scaled_mm not implemented for float4"),
            ImportError("triton compiler backend unavailable"),
            RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED"),
            RuntimeError(
                "CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling `cublasLtMatmulAlgoGetHeuristic(...)`"
            ),
            RuntimeError(
                "CUDA error: CUBLAS_STATUS_ARCH_MISMATCH when calling `cublasGemmEx(...)`"
            ),
            RuntimeError("CUDA error: operation not supported"),
            RuntimeError("CUDA error: invalid device function"),
            RuntimeError("CUDA error: no kernel image is available for execution on the device"),
            accel_cls("CUDA error: no kernel image is available for execution on the device"),
        ]
        for err in capability_errors:
            with self.subTest(capability_error=f"{type(err).__name__}:{err}"):
                model = _build_aligned_decision_model()
                with (
                    patch("torch.cuda.is_available", return_value=True),
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.get_device_capability", return_value=(12, 0)),
                    patch("torch.cuda.device", side_effect=_NoOpDeviceCtx),
                    patch.object(torch, "AcceleratorError", accel_cls, create=True),
                    patch.object(nv_mod, "triton", object()),
                    patch.object(nv_mod, "_DEVICE_CAPABILITY_CACHE", {}),
                    patch.object(
                        nv_mod,
                        "nn",
                        type(
                            "_CapNN",
                            (),
                            {"Linear": staticmethod(lambda *a, **kw: (_ for _ in ()).throw(err))},
                        ),
                    ),
                ):
                    caps = probe_quantization_capabilities("cuda:0", run_kernel_probe=True)
                    self.assertFalse(caps["nvfp4_supported"])
                    self.assertFalse(caps["fp8_supported"])
                    rep = apply_quantization(model, mode="auto", device="cuda:0", run_kernel_probe=True)
                    self.assertFalse(rep.enabled)
                    self.assertEqual(rep.active_mode, "none")
                    self.assertIn("fallback_bf16", rep.reason)

    def test_unittest_discover_succeeds_without_torch(self):
        import os

        if os.environ.get("SENSENOVA_IN_NO_TORCH_SUBPROC") == "1":
            self.skipTest("Already running inside no-torch subprocess")
        # Verify test discovery and pure-Python quantization tests succeed when torch is absent.
        code = (
            "import importlib.util, sys, unittest\n"
            "orig_find_spec = importlib.util.find_spec\n"
            "def _hide_torch(name, package=None):\n"
            "    if name in ('torch', 'transformers') or name.startswith(('torch.', 'transformers.')):\n"
            "        return None\n"
            "    return orig_find_spec(name, package)\n"
            "importlib.util.find_spec = _hide_torch\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['transformers'] = None\n"
            "suite = unittest.defaultTestLoader.discover('tests', pattern='test_quantization.py')\n"
            "res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
            "assert res.wasSuccessful(), (res.errors, res.failures)\n"
            "assert res.testsRun >= 5, res.testsRun\n"
        )
        env = dict(os.environ, SENSENOVA_IN_NO_TORCH_SUBPROC="1")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_inner_submodule_bypass_blocked_for_predictor_prefill_and_captured_graph(self):
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.fused_ops import (
            install_fast_prefill,
            uninstall_fast_prefill,
        )
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import EncodedQuestion

        class _StubProcessor:
            def encode(self, payload):
                input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
                attention_mask = torch.ones_like(input_ids)
                for qid in payload["questions"]:
                    yield (
                        qid,
                        EncodedQuestion(
                            kind="choice",
                            keys=("a", "b"),
                            inputs={"input_ids": input_ids, "attention_mask": attention_mask},
                            positions=None,
                            duration=None,
                        ),
                    )

        payload = {
            "state": "inner bypass test",
            "questions": {
                "q1": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"a": "Option A", "b": "Option B"},
                }
            },
        }
        fake_fp8_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": [8, 9],
            "triton_available": True,
            "has_float4_e2m1fn_x2": False,
            "has_float8_e4m3fn": True,
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {"fp8": "ok:mock"},
        }

        # Case 1: Active Predictor + simulated captured CUDA Graph; attack inner submodules
        model_graph = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_graph.eval()
        pred_graph = Predictor(
            model_graph,
            _StubProcessor(),
            fast_kernels=False,
            cuda_graph="off",
            quantization="none",
        )
        try:
            runner = BucketedCUDAGraphRunner(
                model_graph.model,
                mode="lazy",
                buckets=(16, 32),
                allow_cpu_simulation=True,
                _owner_predictor=pred_graph,
            )
            pred_graph.graph_runner = runner
            model_graph._graph_runner = runner
            baseline_out = pred_graph.predict(payload)
            self.assertGreater(len(runner._slots), 0)
            hits_before = runner.stats.graph_hits
            slot_ids_before = {k: id(v) for k, v in runner._slots.items()}
            mod_ids_before = {name: id(mod) for name, mod in model_graph.named_modules()}

            inner_targets = [
                model_graph.model,
                model_graph.model.language_model,
                model_graph.model.language_model.layers[0],
                model_graph.model.language_model.layers[0].self_attn,
                model_graph.model.language_model.layers[0].mlp,
            ]
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                for target in inner_targets:
                    with self.subTest(target=type(target).__name__):
                        with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                            fuse_decision_model_projections(target)
                        with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                            apply_quantization(target, mode="fp8", device="cpu")

            self.assertEqual(
                {name: id(mod) for name, mod in model_graph.named_modules()},
                mod_ids_before,
            )
            self.assertEqual({k: id(v) for k, v in runner._slots.items()}, slot_ids_before)
            self.assertFalse(any(is_quantized_linear(m) for m in model_graph.modules()))
            after_out = pred_graph.predict(payload)
            self.assertEqual(after_out, baseline_out)
            self.assertGreater(runner.stats.graph_hits, hits_before)
        finally:
            pred_graph.close()

        # Case 2: Active Predictor with prefill/graph off still owns inner submodules until closed
        model_owned = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_owned.eval()
        pred_owned = Predictor(
            model_owned,
            _StubProcessor(),
            fast_kernels=False,
            cuda_graph="off",
            quantization="none",
        )
        try:
            baseline_owned = pred_owned.predict(payload)
            mod_ids_before = {name: id(mod) for name, mod in model_owned.named_modules()}
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                for target in (
                    model_owned,
                    model_owned.model,
                    model_owned.model.language_model.layers[0],
                ):
                    with self.assertRaisesRegex(RuntimeError, "active Predictor"):
                        fuse_decision_model_projections(target)
                    with self.assertRaisesRegex(RuntimeError, "active Predictor"):
                        apply_quantization(target, mode="fp8", device="cpu")
            self.assertEqual(
                {name: id(mod) for name, mod in model_owned.named_modules()},
                mod_ids_before,
            )
            self.assertEqual(pred_owned.predict(payload), baseline_owned)
        finally:
            pred_owned.close()

        # Case 3: Standalone fast prefill blocks sibling submodule; clean uninstall re-enables quantization
        model_prefill = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_prefill.eval()
        install_fast_prefill(model_prefill, allow_cpu_for_testing=True)
        sibling_attn = model_prefill.model.language_model.layers[0].self_attn
        with patch(
            "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
            return_value=fake_fp8_caps,
        ):
            with self.assertRaisesRegex(RuntimeError, "fast prefill"):
                fuse_decision_model_projections(sibling_attn)
            with self.assertRaisesRegex(RuntimeError, "fast prefill"):
                apply_quantization(sibling_attn, mode="fp8", device="cpu")
            uninstall_fast_prefill(model_prefill)
            rep = apply_quantization(model_prefill, mode="fp8", device="cpu")
            self.assertTrue(rep.enabled)
            # Duplicate quantization via inner layer submodule is also rejected
            with self.assertRaisesRegex(RuntimeError, "already been quantized"):
                apply_quantization(model_prefill.model.language_model.layers[0], mode="fp8", device="cpu")

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_low_level_apply_quantization_no_cuda_fallback_never_enters_cuda_device_context(self):
        model = _build_aligned_decision_model()
        model.eval()
        cuda_ctx_calls: list[Any] = []

        def _forbidden_cuda_device(dev):
            cuda_ctx_calls.append(dev)
            raise AssertionError(f"torch.cuda.device({dev!r}) must not be called when CUDA is unavailable")

        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.device", side_effect=_forbidden_cuda_device),
        ):
            rep = apply_quantization(model, mode="auto", device="cuda:0")
            self.assertFalse(rep.enabled)
            self.assertEqual(rep.requested_mode, "auto")
            self.assertEqual(rep.active_mode, "none")
            self.assertEqual(rep.reason, "fallback_bf16:cuda_unavailable")
            self.assertEqual(cuda_ctx_calls, [])

            with self.assertRaises(QuantizationCapabilityError):
                apply_quantization(model, mode="fp8", device="cuda:0")
            self.assertEqual(cuda_ctx_calls, [])

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_quantization_default_eager_policy_and_explicit_cuda_graph_override(self):
        import os
        from types import SimpleNamespace
        import serve_sensenova_decision as server_mod
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import EncodedQuestion

        class _DummyProc:
            def encode(self, payload):
                input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                attention_mask = torch.ones_like(input_ids)
                for qid, q in payload["questions"].items():
                    criteria = q.get("criteria") or {"a": "A", "b": "B"}
                    keys = tuple(criteria.keys()) if isinstance(criteria, dict) else ("a", "b")
                    yield (
                        qid,
                        EncodedQuestion(
                            kind="choice",
                            keys=keys,
                            inputs={"input_ids": input_ids, "attention_mask": attention_mask},
                            positions=None,
                            duration=None,
                        ),
                    )

        fake_fp8_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": [8, 9],
            "triton_available": True,
            "has_float4_e2m1fn_x2": False,
            "has_float8_e4m3fn": True,
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {"fp8": "ok:mock"},
        }
        fake_no_quant_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": None,
            "triton_available": False,
            "has_float4_e2m1fn_x2": False,
            "has_float8_e4m3fn": False,
            "nvfp4_supported": False,
            "fp8_supported": False,
            "details": {"reason": "device_cpu"},
        }

        clean_env = {k: v for k, v in os.environ.items() if k not in ("SENSENOVA_CUDA_GRAPH", "SENSENOVA_QUANTIZATION")}

        with patch.dict(os.environ, clean_env, clear=True):
            # (a) quantization="none" keeps default cuda_graph="lazy"
            m_bf16 = _build_aligned_decision_model()
            p_bf16 = Predictor(m_bf16, _DummyProc(), fast_kernels=False)
            try:
                self.assertEqual(p_bf16.cuda_graph_mode, "lazy")
                self.assertEqual(p_bf16.configured_cuda_graph_mode, "lazy")
                self.assertEqual(p_bf16.runtime_status()["cuda_graph"]["mode"], "lazy")
            finally:
                p_bf16.close()

            # (b) quantization="auto" falling back to BF16 keeps default cuda_graph="lazy"
            m_auto_fb = _build_aligned_decision_model()
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_no_quant_caps,
            ):
                p_auto_fb = Predictor(m_auto_fb, _DummyProc(), fast_kernels=False, quantization="auto")
            try:
                self.assertFalse(p_auto_fb.quantization["enabled"])
                self.assertEqual(p_auto_fb.quantization["active_mode"], "none")
                self.assertEqual(p_auto_fb.cuda_graph_mode, "lazy")
                self.assertEqual(p_auto_fb.configured_cuda_graph_mode, "lazy")
                self.assertEqual(p_auto_fb.runtime_status()["cuda_graph"]["mode"], "lazy")
            finally:
                p_auto_fb.close()

            # (c) active quantization with omitted cuda_graph defaults to eager ("off")
            m_q_default = _build_aligned_decision_model()
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                p_q_default = Predictor(m_q_default, _DummyProc(), fast_kernels=False, quantization="fp8")
            try:
                self.assertTrue(p_q_default.quantization["enabled"])
                self.assertEqual(p_q_default.quantization["active_mode"], "fp8")
                self.assertEqual(p_q_default.cuda_graph_mode, "off")
                self.assertEqual(p_q_default.configured_cuda_graph_mode, "off")
                self.assertEqual(p_q_default.runtime_status()["cuda_graph"]["mode"], "off")
                self.assertFalse(p_q_default.runtime_status()["cuda_graph"]["enabled"])
            finally:
                p_q_default.close()

            # (d1) active quantization with explicit cuda_graph="lazy" / "auto" enables CUDA Graph
            for explicit_mode in ("lazy", "auto"):
                m_q_exp = _build_aligned_decision_model()
                with patch(
                    "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                    return_value=fake_fp8_caps,
                ):
                    p_q_exp = Predictor(
                        m_q_exp,
                        _DummyProc(),
                        fast_kernels=False,
                        quantization="fp8",
                        cuda_graph=explicit_mode,
                        defer_warmup=True,
                    )
                try:
                    self.assertTrue(p_q_exp.quantization["enabled"])
                    self.assertEqual(p_q_exp.cuda_graph_mode, explicit_mode)
                    self.assertEqual(p_q_exp.configured_cuda_graph_mode, explicit_mode)
                    self.assertEqual(p_q_exp.runtime_status()["cuda_graph"]["mode"], explicit_mode)
                finally:
                    p_q_exp.close()

            # (d2) active quantization with explicit SENSENOVA_CUDA_GRAPH env var enables CUDA Graph
            m_q_env = _build_aligned_decision_model()
            with (
                patch.dict(os.environ, {"SENSENOVA_CUDA_GRAPH": "lazy"}),
                patch(
                    "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                    return_value=fake_fp8_caps,
                ),
            ):
                p_q_env = Predictor(m_q_env, _DummyProc(), fast_kernels=False, quantization="fp8")
            try:
                self.assertTrue(p_q_env.quantization["enabled"])
                self.assertEqual(p_q_env.cuda_graph_mode, "lazy")
                self.assertEqual(p_q_env.runtime_status()["cuda_graph"]["mode"], "lazy")
            finally:
                p_q_env.close()

            # HTTP SafetensorsWorker integration for all 4 cases (default auto vs quantized eager vs explicit CLI/env)
            def _run_worker_case(argv, caps, extra_env=None):
                warmup_calls: list[Any] = []
                env_map = dict(clean_env)
                if extra_env:
                    env_map.update(extra_env)

                def _fake_load(
                    _model_path,
                    _device,
                    _processor_path,
                    *,
                    profile="raw",
                    fast_kernels=True,
                    cuda_graph=None,
                    configured_cuda_graph=None,
                    quantization="none",
                    configured_quantization=None,
                    defer_warmup=False,
                    **_kw,
                ):
                    pred = Predictor(
                        _build_aligned_decision_model(layer_types=("full_attention", "full_attention")),
                        _DummyProc(),
                        profile=profile,
                        fast_kernels=False,
                        cuda_graph=cuda_graph,
                        configured_cuda_graph=configured_cuda_graph,
                        quantization=quantization,
                        configured_quantization=configured_quantization,
                        defer_warmup=defer_warmup,
                    )
                    orig_warm = pred.warmup_cuda_graphs

                    def _spy_warm(*a, **kw):
                        warmup_calls.append(a)
                        return orig_warm(*a, **kw)

                    pred.warmup_cuda_graphs = _spy_warm  # type: ignore[method-assign]
                    pred.predict_with_meta = lambda *_a, **_kw: (  # type: ignore[method-assign]
                        {"model": "SenseNova-Decision", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}},
                        pred.calibrator.describe_profile(profile),
                    )
                    return pred

                args = server_mod.parse_args(["--safetensors", "/tmp/fake.safetensors", "--device", "cpu", *argv])
                with (
                    patch.dict(os.environ, env_map, clear=True),
                    patch("sensenova_decision.load_model", side_effect=_fake_load),
                    patch(
                        "sensenova_decision.fast_runtime.executor.resolve_target_device",
                        return_value=SimpleNamespace(type="cpu", index=None),
                    ),
                    patch(
                        "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                        return_value=caps,
                    ),
                ):
                    worker = server_mod.SafetensorsWorker(args)
                    try:
                        worker.warmup()
                        return worker.health_payload(), len(warmup_calls)
                    finally:
                        worker.close()

            h_bf16, w_bf16 = _run_worker_case([], fake_no_quant_caps)
            self.assertEqual(h_bf16["cuda_graph"]["mode"], "auto")
            self.assertEqual(h_bf16["cuda_graph"]["configured_mode"], "auto")
            self.assertEqual(w_bf16, 1)

            h_auto_fb, w_auto_fb = _run_worker_case(["--quantization", "auto"], fake_no_quant_caps)
            self.assertFalse(h_auto_fb["quantization"]["enabled"])
            self.assertEqual(h_auto_fb["cuda_graph"]["mode"], "auto")
            self.assertEqual(h_auto_fb["cuda_graph"]["configured_mode"], "auto")
            self.assertEqual(w_auto_fb, 1)

            h_q_default, w_q_default = _run_worker_case(["--quantization", "fp8"], fake_fp8_caps)
            self.assertTrue(h_q_default["quantization"]["enabled"])
            self.assertEqual(h_q_default["cuda_graph"]["mode"], "off")
            self.assertEqual(h_q_default["cuda_graph"]["configured_mode"], "off")
            self.assertEqual(w_q_default, 0)

            h_q_cli, w_q_cli = _run_worker_case(
                ["--quantization", "fp8", "--cuda-graph", "auto"], fake_fp8_caps
            )
            self.assertTrue(h_q_cli["quantization"]["enabled"])
            self.assertEqual(h_q_cli["cuda_graph"]["mode"], "auto")
            self.assertEqual(h_q_cli["cuda_graph"]["configured_mode"], "auto")
            self.assertEqual(w_q_cli, 1)

            h_q_env, w_q_env = _run_worker_case(
                ["--quantization", "fp8"],
                fake_fp8_caps,
                extra_env={"SENSENOVA_CUDA_GRAPH": "lazy"},
            )
            self.assertTrue(h_q_env["quantization"]["enabled"])
            self.assertEqual(h_q_env["cuda_graph"]["mode"], "lazy")
            self.assertEqual(h_q_env["cuda_graph"]["configured_mode"], "off")
            self.assertEqual(w_q_env, 0)

            h_q_env_auto, w_q_env_auto = _run_worker_case(
                ["--quantization", "fp8"],
                fake_fp8_caps,
                extra_env={"SENSENOVA_CUDA_GRAPH": "auto"},
            )
            self.assertTrue(h_q_env_auto["quantization"]["enabled"])
            self.assertEqual(h_q_env_auto["cuda_graph"]["mode"], "auto")
            self.assertEqual(h_q_env_auto["cuda_graph"]["configured_mode"], "off")
            self.assertEqual(w_q_env_auto, 1)

            # Programmatic Namespace without _explicit_cuda_graph preserves non-default cuda_graph="lazy"
            def _run_worker_namespace(ns, caps, extra_env=None):
                warmup_calls: list[Any] = []
                env_map = dict(clean_env)
                if extra_env:
                    env_map.update(extra_env)

                def _fake_load(
                    _model_path,
                    _device,
                    _processor_path,
                    *,
                    profile="raw",
                    fast_kernels=True,
                    cuda_graph=None,
                    configured_cuda_graph=None,
                    quantization="none",
                    configured_quantization=None,
                    defer_warmup=False,
                    **_kw,
                ):
                    pred = Predictor(
                        _build_aligned_decision_model(layer_types=("full_attention", "full_attention")),
                        _DummyProc(),
                        profile=profile,
                        fast_kernels=False,
                        cuda_graph=cuda_graph,
                        configured_cuda_graph=configured_cuda_graph,
                        quantization=quantization,
                        configured_quantization=configured_quantization,
                        defer_warmup=defer_warmup,
                    )
                    orig_warm = pred.warmup_cuda_graphs

                    def _spy_warm(*a, **kw):
                        warmup_calls.append(a)
                        return orig_warm(*a, **kw)

                    pred.warmup_cuda_graphs = _spy_warm  # type: ignore[method-assign]
                    pred.predict_with_meta = lambda *_a, **_kw: (  # type: ignore[method-assign]
                        {"model": "SenseNova-Decision", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}},
                        pred.calibrator.describe_profile(profile),
                    )
                    return pred

                with (
                    patch.dict(os.environ, env_map, clear=True),
                    patch("sensenova_decision.load_model", side_effect=_fake_load),
                    patch(
                        "sensenova_decision.fast_runtime.executor.resolve_target_device",
                        return_value=SimpleNamespace(type="cpu", index=None),
                    ),
                    patch(
                        "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                        return_value=caps,
                    ),
                ):
                    worker = server_mod.SafetensorsWorker(ns)
                    try:
                        worker.warmup()
                        return worker.health_payload(), len(warmup_calls)
                    finally:
                        worker.close()

            ns_explicit_lazy = SimpleNamespace(
                safetensors="/tmp/fake.safetensors",
                device="cpu",
                processor_path=None,
                profile="raw",
                cuda_graph="lazy",
                quantization="fp8",
                no_fast_kernels=True,
                enable_profile_routes=False,
                allow_request_profile=False,
                model_name="SenseNova-Decision",
                max_request_mib=256,
                media_root=None,
            )
            h_ns_lazy, w_ns_lazy = _run_worker_namespace(ns_explicit_lazy, fake_fp8_caps)
            self.assertTrue(h_ns_lazy["quantization"]["enabled"])
            self.assertEqual(h_ns_lazy["cuda_graph"]["mode"], "lazy")
            self.assertEqual(h_ns_lazy["cuda_graph"]["configured_mode"], "lazy")
            self.assertEqual(w_ns_lazy, 0)

            ns_default_auto = SimpleNamespace(**{**ns_explicit_lazy.__dict__, "cuda_graph": "auto"})
            h_ns_auto, w_ns_auto = _run_worker_namespace(ns_default_auto, fake_fp8_caps)
            self.assertTrue(h_ns_auto["quantization"]["enabled"])
            self.assertEqual(h_ns_auto["cuda_graph"]["mode"], "off")
            self.assertEqual(h_ns_auto["cuda_graph"]["configured_mode"], "off")
            self.assertEqual(w_ns_auto, 0)

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_root_inference_load_model_quantization_cuda_graph_defaults(self):
        import os
        import inference as root_inference
        from sensenova_decision.inference import Predictor

        class _DummyProc:
            def encode(self, _payload):
                return iter(())

        fake_fp8_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": [8, 9],
            "triton_available": True,
            "has_float4_e2m1fn_x2": False,
            "has_float8_e4m3fn": True,
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {"fp8": "ok:mock"},
        }
        fake_no_quant_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": None,
            "triton_available": False,
            "has_float4_e2m1fn_x2": False,
            "has_float8_e4m3fn": False,
            "nvfp4_supported": False,
            "fp8_supported": False,
            "details": {"reason": "device_cpu"},
        }

        def _fake_pkg_load_model(
            _model_path,
            _device="auto",
            _processor_path=None,
            *,
            profile="raw",
            fast_kernels=True,
            cuda_graph=None,
            configured_cuda_graph=None,
            quantization="none",
            configured_quantization=None,
            defer_warmup=False,
            **_kw,
        ):
            return Predictor(
                _build_aligned_decision_model(layer_types=("full_attention", "full_attention")),
                _DummyProc(),
                profile=profile,
                fast_kernels=False,
                cuda_graph=cuda_graph,
                configured_cuda_graph=configured_cuda_graph,
                quantization=quantization,
                configured_quantization=configured_quantization,
                defer_warmup=defer_warmup,
            )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("SENSENOVA_CUDA_GRAPH", "SENSENOVA_QUANTIZATION")
        }

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch("inference._load_model", side_effect=_fake_pkg_load_model),
        ):
            # 1. Explicit quantization="fp8" with omitted cuda_graph defaults to eager ("off")
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                m_fp8 = root_inference.load_model("/tmp/fake_model", quantization="fp8")
            try:
                st = m_fp8.native.runtime_status()
                self.assertTrue(st["quantization"]["enabled"])
                self.assertEqual(st["cuda_graph"]["mode"], "off")
                self.assertEqual(st["cuda_graph"]["configured_mode"], "off")
            finally:
                m_fp8.native.close()

            # 2. quantization="auto" under BF16 fallback keeps default cuda_graph="lazy"
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_no_quant_caps,
            ):
                m_fb = root_inference.load_model("/tmp/fake_model", quantization="auto")
            try:
                st = m_fb.native.runtime_status()
                self.assertFalse(st["quantization"]["enabled"])
                self.assertEqual(st["cuda_graph"]["mode"], "lazy")
                self.assertEqual(st["cuda_graph"]["configured_mode"], "lazy")
            finally:
                m_fb.native.close()

            # 3. Explicit quantization="fp8" + explicit cuda_graph="lazy" enables CUDA Graph
            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                m_exp = root_inference.load_model(
                    "/tmp/fake_model", quantization="fp8", cuda_graph="lazy"
                )
            try:
                st = m_exp.native.runtime_status()
                self.assertTrue(st["quantization"]["enabled"])
                self.assertEqual(st["cuda_graph"]["mode"], "lazy")
                self.assertEqual(st["cuda_graph"]["configured_mode"], "lazy")
            finally:
                m_exp.native.close()

            # 4. SENSENOVA_QUANTIZATION=fp8 behaves identically on BOTH fast-path and profile="decisive"
            with (
                patch.dict(os.environ, {"SENSENOVA_QUANTIZATION": "fp8"}),
                patch(
                    "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                    return_value=fake_fp8_caps,
                ),
            ):
                m_env_fast = root_inference.load_model("/tmp/fake_model")
                m_env_decisive = root_inference.load_model("/tmp/fake_model", profile="decisive")
            try:
                for inst in (m_env_fast, m_env_decisive):
                    st = inst.native.runtime_status()
                    self.assertTrue(st["quantization"]["enabled"])
                    self.assertEqual(st["cuda_graph"]["mode"], "off")
                    self.assertEqual(st["cuda_graph"]["configured_mode"], "off")
            finally:
                m_env_fast.native.close()
                m_env_decisive.native.close()

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_multi_predictor_close_and_failed_init_preserve_active_owner_protection(self):
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.quantization.fusion import (
            assert_model_ready_for_quantization,
            fuse_decision_model_projections,
        )
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import EncodedQuestion

        class _StubProc:
            def encode(self, payload):
                input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                attention_mask = torch.ones_like(input_ids)
                for qid in payload["questions"]:
                    yield (
                        qid,
                        EncodedQuestion(
                            kind="choice",
                            keys=("a", "b"),
                            inputs={"input_ids": input_ids, "attention_mask": attention_mask},
                            positions=None,
                            duration=None,
                        ),
                    )

        payload = {
            "state": "multi predictor test",
            "questions": {
                "q1": {
                    "type": "choice",
                    "instructions": "Pick",
                    "criteria": {"a": "A", "b": "B"},
                }
            },
        }

        # Case A: Duplicate Predictor wrapping of the same model fails closed with zero mutation
        from types import SimpleNamespace
        from sensenova_decision.fast_runtime.constants import (
            clear_module_tree_owner,
            iter_module_tree_owners,
            tag_module_tree_owner,
        )

        model = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model.eval()
        leaf = model.model.language_model.layers[0].self_attn
        pred1 = Predictor(model, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="none")
        try:
            runner1 = BucketedCUDAGraphRunner(
                model.model,
                mode="lazy",
                buckets=(16, 32),
                allow_cpu_simulation=True,
                _owner_predictor=pred1,
            )
            pred1.graph_runner = runner1
            model._graph_runner = runner1
            baseline_graphed = pred1.predict(payload)
            hits_before = runner1.stats.graph_hits
            slot_ids_before = {k: id(v) for k, v in runner1._slots.items()}
            self.assertGreater(len(slot_ids_before), 0)

            for dup_kwargs in (
                {"fast_kernels": False, "cuda_graph": "off", "quantization": "none"},
                {"fast_kernels": False, "cuda_graph": "lazy", "quantization": "none"},
                {"fast_kernels": True, "cuda_graph": "off", "quantization": "fp8"},
            ):
                with self.subTest(duplicate_same_model=dup_kwargs):
                    with self.assertRaisesRegex(RuntimeError, "already owned by an active Predictor"):
                        Predictor(model, _StubProc(), **dup_kwargs)

            # Case B: Overlapping second model sharing a decoder layer or backbone also fails closed
            model_overlap = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
            model_overlap.eval()
            model_overlap.model.language_model.layers[0] = model.model.language_model.layers[0]
            with self.assertRaisesRegex(RuntimeError, "already owned by an active Predictor"):
                Predictor(model_overlap, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="none")
            with self.assertRaisesRegex(RuntimeError, "already owned by an active Predictor"):
                Predictor(model_overlap, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="fp8")

            # Active Predictor, graph runner, captured slots, and predictions remain 100% intact
            self.assertIs(model._graph_runner, runner1)
            self.assertIs(pred1.graph_runner, runner1)
            self.assertEqual({k: id(v) for k, v in runner1._slots.items()}, slot_ids_before)
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph|active Predictor"):
                assert_model_ready_for_quantization(leaf)
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph|active Predictor"):
                fuse_decision_model_projections(leaf)
            self.assertEqual(pred1.predict(payload), baseline_graphed)
            self.assertGreater(runner1.stats.graph_hits, hits_before)
        finally:
            pred1.close()

        # After closing pred1, all owned runners (both init and swapped) and tags are cleanly cleared
        self.assertIsNone(model._graph_runner)
        self.assertFalse(runner1.stats.enabled)
        self.assertFalse(hasattr(leaf, "_sensenova_predictor_ref"))
        self.assertFalse(hasattr(leaf, "_sensenova_graph_runner_ref"))
        assert_model_ready_for_quantization(model)

        # Case C: Standalone active CUDA Graph runner blocks Predictor wrapping until runner.close()
        standalone_runner = BucketedCUDAGraphRunner(
            model.model,
            mode="lazy",
            buckets=(16, 32),
            allow_cpu_simulation=True,
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph runner"):
                Predictor(model, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="none")
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph runner"):
                Predictor(model_overlap, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="none")
        finally:
            standalone_runner.close()
        self.assertFalse(standalone_runner.stats.enabled)

        # Case D: Failed mid-init rolls back ownership cleanly so subsequent Predictor succeeds
        with patch(
            "sensenova_decision.inference.BucketedCUDAGraphRunner",
            side_effect=RuntimeError("simulated runner init failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated runner init failure"):
                Predictor(model, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="none")
        self.assertIsNone(model._graph_runner)
        self.assertFalse(hasattr(leaf, "_sensenova_predictor_ref"))

        pred_reused = Predictor(model, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="none")
        try:
            out_reused = pred_reused.predict(payload)
            self.assertIn("q1", out_reused["answers"])
        finally:
            pred_reused.close()

        # Case E: Multi-owner weakref tracking preserves remaining owners on arbitrary clear order
        class _Owner:
            pass

        o1, o2 = _Owner(), _Owner()
        tag_module_tree_owner(model, "_test_multi_owner_ref", o1)
        tag_module_tree_owner(model, "_test_multi_owner_ref", o2)
        clear_module_tree_owner(model, "_test_multi_owner_ref", o2)
        self.assertEqual(iter_module_tree_owners(leaf, "_test_multi_owner_ref"), [o1])
        clear_module_tree_owner(model, "_test_multi_owner_ref", o1)
        self.assertFalse(hasattr(leaf, "_test_multi_owner_ref"))

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_shared_layer_fusion_and_prefill_blocked_by_active_cuda_graph(self):
        from types import SimpleNamespace
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.fused_ops import (
            install_fast_prefill,
            uninstall_fast_prefill,
        )
        from sensenova_decision.fast_runtime.quantization.fusion import (
            fuse_decision_model_projections,
        )

        class _ModuleListWrapper(nn.Module):
            def __init__(self, layers):
                super().__init__()
                self.layers = nn.ModuleList(layers)

        class _PlainListModuleWrapper(nn.Module):
            """nn.Module holding layers in a plain Python list (invisible to .modules())."""

            def __init__(self, layers):
                super().__init__()
                self.layers = list(layers)

        fake_fp8_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": [8, 9],
            "triton_available": True,
            "has_float4_e2m1fn_x2": False,
            "has_float8_e4m3fn": True,
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {"fp8": "ok:mock"},
        }

        model_a = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_a.eval()
        runner_a = BucketedCUDAGraphRunner(
            model_a.model,
            mode="lazy",
            buckets=(16, 32),
            allow_cpu_simulation=True,
        )
        try:
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            baseline_readout = runner_a.forward_readout(
                {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                None,
            )
            self.assertGreater(len(runner_a._slots), 0)
            hits_before = runner_a.stats.graph_hits
            slot_ids_before = {k: id(v) for k, v in runner_a._slots.items()}

            shared_layer = model_a.model.language_model.layers[0]
            shared_gate_ptr = shared_layer.mlp.gate_proj.weight.data_ptr()
            shared_mod_ids = {name: id(m) for name, m in shared_layer.named_modules()}

            model_fresh = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
            model_fresh.eval()
            fresh_layer = model_fresh.model.language_model.layers[0]
            fresh_mod_ids = {name: id(m) for name, m in fresh_layer.named_modules()}

            # Model sharing only a leaf linear projection (gate_proj) inside an otherwise fresh model
            model_shared_leaf = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
            model_shared_leaf.eval()
            model_shared_leaf.model.language_model.layers[0].mlp.gate_proj = shared_layer.mlp.gate_proj

            targets = [
                ("module_list_wrapper", _ModuleListWrapper([fresh_layer, shared_layer])),
                ("plain_list_nn_module", _PlainListModuleWrapper([fresh_layer, shared_layer])),
                ("plain_namespace_layers", SimpleNamespace(layers=[fresh_layer, shared_layer])),
                ("plain_namespace_model", SimpleNamespace(model=model_a.model)),
                ("shared_leaf_linear_model", model_shared_leaf),
                ("shared_layer_direct", shared_layer),
                ("shared_mlp_direct", shared_layer.mlp),
            ]

            with patch(
                "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
                return_value=fake_fp8_caps,
            ):
                for label, target in targets:
                    with self.subTest(target=label):
                        with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                            fuse_decision_model_projections(target)
                        with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                            apply_quantization(target, mode="fp8", device="cpu")
                        with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                            install_fast_prefill(target, allow_cpu_for_testing=True)
                        with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                            uninstall_fast_prefill(target)

            # Verify ZERO partial mutation on both fresh_layer (placed before shared_layer) and shared_layer
            for layer_name, layer_obj, expected_ids in (
                ("fresh_layer", fresh_layer, fresh_mod_ids),
                ("shared_layer", shared_layer, shared_mod_ids),
            ):
                self.assertEqual(
                    {name: id(m) for name, m in layer_obj.named_modules()},
                    expected_ids,
                    f"{layer_name} was partially mutated",
                )
                self.assertFalse(hasattr(layer_obj.mlp, "gate_up_proj"))
                self.assertFalse(hasattr(layer_obj.mlp, "packed_gate_up"))
                self.assertFalse(hasattr(layer_obj.mlp, "_sensenova_orig_mlp_forward"))
                self.assertFalse(hasattr(layer_obj.self_attn, "qkv_proj"))
                self.assertFalse(hasattr(layer_obj.input_layernorm, "_sensenova_orig_rmsnorm_forward"))

            self.assertEqual(shared_layer.mlp.gate_proj.weight.data_ptr(), shared_gate_ptr)
            self.assertEqual({k: id(v) for k, v in runner_a._slots.items()}, slot_ids_before)
            after_readout = runner_a.forward_readout(
                {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                None,
            )
            self.assertTrue(torch.equal(after_readout, baseline_readout))
            self.assertGreater(runner_a.stats.graph_hits, hits_before)

            # Standalone runner attached via _sensenova_graph_runner_ref is also reset on lifecycle cast
            model_a.bfloat16()
            self.assertEqual(len(runner_a._slots), 0)
        finally:
            runner_a.close()

        # Fast prefill FFN packing must also reject already quantized/projection-fused shared layers,
        # while fuse_ffn=False (RMSNorm-only) remains allowed before graph capture.
        model_q = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_q.eval()
        summary = fuse_decision_model_projections(model_q)
        self.assertGreater(summary.mlp_fused, 0)
        ns_q = SimpleNamespace(layers=[model_q.model.language_model.layers[0]])
        with self.assertRaisesRegex(RuntimeError, "quantized or projection-fused"):
            install_fast_prefill(model_q, fuse_ffn=True, allow_cpu_for_testing=True)
        with self.assertRaisesRegex(RuntimeError, "quantized or projection-fused"):
            install_fast_prefill(ns_q, fuse_ffn=True, allow_cpu_for_testing=True)
        norm_only = install_fast_prefill(model_q, fuse_ffn=False, allow_cpu_for_testing=True)
        self.assertTrue(norm_only["installed"])
        self.assertEqual(norm_only["ffn_layers"], 0)
        self.assertGreater(norm_only["norm_modules"], 0)
        uninstall_fast_prefill(model_q)

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_exotic_containers_iterator_safety_and_direct_owner_refs(self):
        from types import SimpleNamespace
        from sensenova_decision.fast_runtime.constants import (
            clear_module_tree_owner,
            iter_module_tree,
            iter_module_tree_owners,
        )
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.fused_ops import (
            install_fast_prefill,
            uninstall_fast_prefill,
        )
        from sensenova_decision.fast_runtime.quantization.fusion import (
            assert_model_ready_for_quantization,
            fuse_decision_model_projections,
        )

        class _AttrDict(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

        class _NdimWrapper:
            ndim = 1

            def __init__(self, layers):
                self.layers = layers

        model_a = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_a.eval()
        runner_a = BucketedCUDAGraphRunner(
            model_a.model,
            mode="lazy",
            buckets=(16, 32),
            allow_cpu_simulation=True,
        )
        try:
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            _ = runner_a.forward_readout(
                {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                None,
            )
            shared_layer = model_a.model.language_model.layers[0]
            shared_vis_block = model_a.model.visual.blocks[0]
            shared_mod_ids = {name: id(m) for name, m in shared_layer.named_modules()}

            # 1. Dict-keyed, dict-valued, AttrDict, .ndim wrapper, nested list, and visual.blocks
            exotic_targets = [
                ("dict_keyed_layers", SimpleNamespace(layers={shared_layer: 1})),
                ("dict_valued_layers", SimpleNamespace(layers={"0": shared_layer})),
                ("attr_dict_wrapper", _AttrDict(layers=[shared_layer])),
                ("ndim_wrapper", _NdimWrapper([shared_layer])),
                ("nested_list_layers", SimpleNamespace(layers=[[shared_layer]])),
                ("visual_blocks_wrapper", SimpleNamespace(visual=SimpleNamespace(blocks=[shared_vis_block]))),
            ]
            for label, target in exotic_targets:
                with self.subTest(exotic=label):
                    tree_ids = {id(n) for n in iter_module_tree(target)}
                    expected_node = shared_vis_block if label == "visual_blocks_wrapper" else shared_layer
                    self.assertIn(id(expected_node), tree_ids)
                    with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                        assert_model_ready_for_quantization(target)
                    with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                        fuse_decision_model_projections(target)
                    with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                        install_fast_prefill(target, allow_cpu_for_testing=True)
                    with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                        uninstall_fast_prefill(target)

            self.assertEqual(
                {name: id(m) for name, m in shared_layer.named_modules()},
                shared_mod_ids,
            )
        finally:
            runner_a.close()

        # 2. Single-pass iterators / generators are rejected cleanly without exhaustion
        fresh_model = _build_aligned_decision_model(layer_types=("full_attention",))
        fresh_model.eval()
        fresh_layer = fresh_model.model.language_model.layers[0]
        for label, make_iter in (
            ("list_iterator", lambda: iter([fresh_layer])),
            ("generator", lambda: (x for x in (fresh_layer,))),
        ):
            with self.subTest(iterator=label):
                w = SimpleNamespace(layers=make_iter())
                _ = iter_module_tree(w)  # must not exhaust w.layers
                with self.assertRaises(TypeError):
                    assert_model_ready_for_quantization(w)
                with self.assertRaises(TypeError):
                    fuse_decision_model_projections(w)
                with self.assertRaises(TypeError):
                    install_fast_prefill(w, allow_cpu_for_testing=True)
                with self.assertRaises(TypeError):
                    uninstall_fast_prefill(w)
                self.assertEqual(list(w.layers), [fresh_layer])

        # 3. Direct strong nn.Module reference in owner tags never triggers forward()
        forward_called = [False]

        class _StrictOwnerModule(nn.Module):
            def forward(self, x):
                forward_called[0] = True
                return x

        owner_mod = _StrictOwnerModule()
        leaf = fresh_layer.self_attn
        leaf._test_direct_owner_ref = owner_mod
        self.assertEqual(iter_module_tree_owners(leaf, "_test_direct_owner_ref"), [owner_mod])
        clear_module_tree_owner(leaf, "_test_direct_owner_ref", owner_mod)
        self.assertFalse(hasattr(leaf, "_test_direct_owner_ref"))
        self.assertFalse(forward_called[0])

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_runner_ownership_symmetry_dormant_cpu_and_use_after_close(self):
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.fused_ops import (
            install_fast_prefill,
            uninstall_fast_prefill,
        )
        from sensenova_decision.fast_runtime.quantization.fusion import (
            fuse_decision_model_projections,
        )
        from sensenova_decision.inference import Predictor
        from sensenova_decision.processing import EncodedQuestion

        class _StubProc:
            def encode(self, payload):
                input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                attention_mask = torch.ones_like(input_ids)
                for qid in payload["questions"]:
                    yield (
                        qid,
                        EncodedQuestion(
                            kind="choice",
                            keys=("a", "b"),
                            inputs={"input_ids": input_ids, "attention_mask": attention_mask},
                            positions=None,
                            duration=None,
                        ),
                    )

        payload = {
            "state": "symmetry test",
            "questions": {
                "q1": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}
            },
        }
        fake_fp8_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": [8, 9],
            "triton_available": True,
            "fp4_dtype_available": False,
            "fp8_dtype_available": True,
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {"fp8": "ok:mock"},
        }

        # 1. Standalone BucketedCUDAGraphRunner cannot attach onto an active Predictor's model
        model = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model.eval()
        with Predictor(
            model,
            _StubProc(),
            fast_kernels=False,
            cuda_graph="off",
            quantization="none",
        ) as pred1:
            with self.assertRaisesRegex(RuntimeError, "active Predictor"):
                BucketedCUDAGraphRunner(model.model, mode="lazy", allow_cpu_simulation=True)
            with self.assertRaisesRegex(RuntimeError, "active Predictor"):
                BucketedCUDAGraphRunner(model.model, mode="off")
            # Active Predictor with cuda_graph="off" also blocks external prefill install/uninstall on root
            with self.assertRaisesRegex(RuntimeError, "active Predictor"):
                install_fast_prefill(model, allow_cpu_for_testing=True)
            with self.assertRaisesRegex(RuntimeError, "active Predictor"):
                uninstall_fast_prefill(model)
            out1 = pred1.predict(payload)
            self.assertIn("q1", out1["answers"])

        # 2. Predictor use-after-close raises RuntimeError and cannot race a new Predictor
        pred2 = Predictor(
            model,
            _StubProc(),
            fast_kernels=False,
            cuda_graph="off",
            quantization="none",
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "Predictor is closed"):
                pred1.predict(payload)
            with self.assertRaisesRegex(RuntimeError, "Predictor is closed"):
                pred1.predict_with_meta(payload)
            with self.assertRaisesRegex(RuntimeError, "Predictor is closed"):
                pred1.warmup_cuda_graphs()
            with self.assertRaisesRegex(RuntimeError, "Predictor is closed"):
                pred1.__enter__()
            self.assertIn("q1", pred2.predict(payload)["answers"])
        finally:
            pred2.close()

        # 3. Dormant CPU runner (mode="lazy", enabled=False) blocks Predictor & 2nd runner until closed
        dormant = BucketedCUDAGraphRunner(model.model, mode="lazy", buckets=(16, 32))
        self.assertFalse(dormant.stats.enabled)
        self.assertEqual(dormant.stats.disabled_reason, "device_cpu")
        try:
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph runner"):
                Predictor(model, _StubProc(), fast_kernels=False, cuda_graph="off", quantization="none")
            with self.assertRaisesRegex(RuntimeError, "unclosed BucketedCUDAGraphRunner"):
                BucketedCUDAGraphRunner(model.model, mode="lazy", buckets=(16, 32))
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                fuse_decision_model_projections(model)
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                install_fast_prefill(model, allow_cpu_for_testing=True)
        finally:
            dormant.close()

        # Closed runner stays closed on reset() and rejects warmup()/forward_readout()
        dormant.reset()
        self.assertFalse(dormant.stats.enabled)
        self.assertEqual(dormant.stats.disabled_reason, "closed")
        with self.assertRaisesRegex(RuntimeError, "BucketedCUDAGraphRunner is closed"):
            dormant.warmup((16,))
        with self.assertRaisesRegex(RuntimeError, "BucketedCUDAGraphRunner is closed"):
            dormant.forward_readout({"input_ids": torch.tensor([[1, 2]])}, None)

        # 4. Cross-level uninstall_fast_prefill clears owner tags in both directions
        model_x = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_x.eval()
        self.assertTrue(install_fast_prefill(model_x, allow_cpu_for_testing=True)["installed"])
        uninstall_fast_prefill(model_x.model)
        self.assertFalse(getattr(model_x, "_fast_prefill_installed", False))
        self.assertTrue(install_fast_prefill(model_x.model.language_model, allow_cpu_for_testing=True)["installed"])
        uninstall_fast_prefill(model_x)
        self.assertFalse(getattr(model_x.model.language_model, "_fast_prefill_installed", False))
        with patch(
            "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
            return_value=fake_fp8_caps,
        ):
            rep_x = apply_quantization(model_x, mode="fp8", device="cpu")
        self.assertTrue(rep_x.enabled)

        # 5. Predictor.close() uninstalls prefill installed during Predictor.__init__, enabling re-wrap with quant
        model_rewrap = _build_aligned_decision_model(layer_types=("full_attention", "full_attention"))
        model_rewrap.eval()
        import sensenova_decision.inference as inf_mod

        def _fake_install_on_cuda(root_model, **kwargs):
            return install_fast_prefill(root_model, allow_cpu_for_testing=True, **kwargs)

        with (
            patch.object(inf_mod, "_infer_model_device", return_value=torch.device("cuda:0")),
            patch.object(
                inf_mod,
                "probe_linear_attention_fast_path",
                return_value={"fast_path_ready": False, "reason": "mock"},
            ),
            patch.object(
                inf_mod,
                "configure_fla_kernels",
                return_value={"reason": "mock", "lease_id": None, "selected_entries": 0, "pinned_entries": 0, "pinned_kernels": []},
            ),
            patch.object(inf_mod, "install_fast_prefill", side_effect=_fake_install_on_cuda),
        ):
            pred_pf = Predictor(
                model_rewrap,
                _StubProc(),
                fast_kernels=True,
                cuda_graph="off",
                quantization="none",
            )
            self.assertTrue(pred_pf.prefill_fusion["installed"])
            pred_pf.close()
        self.assertFalse(getattr(model_rewrap, "_fast_prefill_installed", False))
        with patch(
            "sensenova_decision.fast_runtime.quantization.nvfp4.probe_quantization_capabilities",
            return_value=fake_fp8_caps,
        ):
            pred_q = Predictor(
                model_rewrap,
                _StubProc(),
                fast_kernels=False,
                cuda_graph="off",
                quantization="fp8",
            )
            try:
                self.assertTrue(pred_q.quantization["enabled"])
            finally:
                pred_q.close()

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_apply_quantization_atomicity_and_model_train_lifecycle(self):
        from types import SimpleNamespace
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.quantization import nvfp4 as nv_mod
        from sensenova_decision.fast_runtime.quantization.fusion import (
            fuse_decision_model_projections,
        )

        fake_fp8_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": [8, 9],
            "triton_available": True,
            "fp4_dtype_available": False,
            "fp8_dtype_available": True,
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {"fp8": "ok:mock"},
        }

        # 1. Plain wrapper without named_modules raises TypeError BEFORE projection fusion
        m_wrap = _build_aligned_decision_model(layer_types=("full_attention",))
        m_wrap.eval()
        fresh_layer = m_wrap.model.language_model.layers[0]
        ns = SimpleNamespace(layers=[fresh_layer])
        with patch.object(nv_mod, "probe_quantization_capabilities", return_value=fake_fp8_caps):
            with self.assertRaises(TypeError):
                apply_quantization(ns, mode="fp8", device="cpu")
        self.assertTrue(hasattr(fresh_layer.mlp, "gate_proj"))
        self.assertFalse(hasattr(fresh_layer.mlp, "gate_up_proj"))
        self.assertFalse(getattr(ns, "_quantization_active", False))

        # 2. Bare submodule (no protected heads) fails pre-flight audit BEFORE fusion or linear swaps
        mod_ids_before = {name: id(m) for name, m in fresh_layer.named_modules()}
        with patch.object(nv_mod, "probe_quantization_capabilities", return_value=fake_fp8_caps):
            with self.assertRaisesRegex(RuntimeError, "pre-flight audit failed"):
                apply_quantization(fresh_layer, mode="fp8", device="cpu")
        self.assertEqual({name: id(m) for name, m in fresh_layer.named_modules()}, mod_ids_before)
        self.assertTrue(hasattr(fresh_layer.mlp, "gate_proj"))
        self.assertFalse(hasattr(fresh_layer.mlp, "gate_up_proj"))

        # 3. Model with non-FP32 lm_head fails pre-flight audit BEFORE fusion or linear swaps
        m_bad_head = _build_aligned_decision_model(layer_types=("full_attention",))
        m_bad_head.eval()
        m_bad_head.lm_head.weight.data = m_bad_head.lm_head.weight.data.to(torch.bfloat16)
        bad_ids_before = {name: id(m) for name, m in m_bad_head.named_modules()}
        with patch.object(nv_mod, "probe_quantization_capabilities", return_value=fake_fp8_caps):
            with self.assertRaisesRegex(RuntimeError, "pre-flight audit failed"):
                apply_quantization(m_bad_head, mode="fp8", device="cpu")
        self.assertEqual({name: id(m) for name, m in m_bad_head.named_modules()}, bad_ids_before)
        self.assertFalse(hasattr(m_bad_head.model.language_model.layers[0].mlp, "gate_up_proj"))

        # 4. Mid-build failure during staging leaves ZERO quantized linears swapped into the model
        m_stage = _build_aligned_decision_model(layer_types=("full_attention",))
        m_stage.eval()
        orig_build = nv_mod._build_quantized_linear
        build_calls = [0]

        def _fail_second_build(*args, **kwargs):
            build_calls[0] += 1
            if build_calls[0] == 2:
                raise RuntimeError("simulated mid-quantization build failure")
            return orig_build(*args, **kwargs)

        with (
            patch.object(nv_mod, "probe_quantization_capabilities", return_value=fake_fp8_caps),
            patch.object(nv_mod, "_build_quantized_linear", side_effect=_fail_second_build),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated mid-quantization build failure"):
                apply_quantization(m_stage, mode="fp8", device="cpu", fuse_projections=False)
        self.assertFalse(any(is_quantized_linear(m) for m in m_stage.modules()))
        self.assertFalse(getattr(m_stage, "_quantization_active", False))

        # 5. DecisionModel.train() / .eval() resets & disables graph runner and clears submodule fusion cache
        m_life = _build_aligned_decision_model(layer_types=("full_attention",))
        m_life.eval()
        layer0 = m_life.model.language_model.layers[0]
        summary = fuse_decision_model_projections(m_life.model.language_model)
        self.assertGreater(summary.full_attn_qkv_fused, 0)
        self.assertFalse(getattr(m_life, "_quantization_active", False))
        self.assertFalse(getattr(m_life.model, "_quantization_active", False))

        # Populate partial-slice _SplitSliceCache on submodule-fused q_proj
        x = torch.randn(1, 2, layer0.self_attn.qkv_proj.in_features)
        _ = layer0.self_attn.q_proj(x)
        cache = layer0.self_attn.q_proj._cache
        gen_before_cast = cache._generation
        m_life.bfloat16()
        self.assertGreater(cache._generation, gen_before_cast)
        m_life.to(torch.float32)

        runner_life = BucketedCUDAGraphRunner(
            m_life.model,
            mode="lazy",
            buckets=(16, 32),
            allow_cpu_simulation=True,
        )
        try:
            m_life._graph_runner = runner_life
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            _ = runner_life.forward_readout(
                {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                None,
            )
            self.assertGreater(len(runner_life._slots), 0)
            self.assertTrue(runner_life.stats.enabled)

            _ = layer0.self_attn.q_proj(x)
            gen_before_train = cache._generation
            m_life.train(True)
            self.assertEqual(len(runner_life._slots), 0)
            self.assertFalse(runner_life.stats.enabled)
            self.assertEqual(runner_life.stats.disabled_reason, "training_mode")
            self.assertGreater(cache._generation, gen_before_train)

            m_life.eval()
            self.assertTrue(runner_life.stats.enabled)
            self.assertIsNone(runner_life.stats.disabled_reason)
        finally:
            runner_life.close()

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "PyTorch and transformers are required")
    def test_r7_mapping_layers_training_recovery_autograd_strong_tag_and_full_rollback(self):
        from collections import OrderedDict
        from types import SimpleNamespace
        from sensenova_decision.fast_runtime.constants import (
            clear_module_tree_owner,
            iter_module_tree_owners,
            materialize_layers,
            tag_module_tree_owner,
        )
        from sensenova_decision.fast_runtime.cuda_graph import BucketedCUDAGraphRunner
        from sensenova_decision.fast_runtime.fused_ops import (
            install_fast_prefill,
            sync_fast_prefill,
            uninstall_fast_prefill,
        )
        from sensenova_decision.fast_runtime.quantization import nvfp4 as nv_mod
        from sensenova_decision.fast_runtime.quantization.fusion import (
            _has_existing_quantization_or_fusion,
            assert_model_ready_for_quantization,
            fuse_decision_model_projections,
        )

        # 1. Mapping (dict / OrderedDict) and nn.ModuleDict .layers work across prefill & fusion
        for kind in ("dict", "ordered_dict", "module_dict"):
            with self.subTest(layers_kind=kind):
                m_map = _build_aligned_decision_model(layer_types=("full_attention",))
                m_map.eval()
                l0 = m_map.model.language_model.layers[0]
                if kind == "dict":
                    container = SimpleNamespace(layers={"0": l0})
                elif kind == "ordered_dict":
                    container = SimpleNamespace(layers=OrderedDict([("0", l0)]))
                else:
                    container = SimpleNamespace(layers=nn.ModuleDict({"0": l0}))

                self.assertEqual(materialize_layers(container.layers), [l0])
                info = install_fast_prefill(container, allow_cpu_for_testing=True)
                self.assertTrue(info["installed"])
                self.assertEqual(info["ffn_layers"], 1)
                self.assertEqual(info["norm_modules"], 2)
                self.assertTrue(hasattr(l0.mlp, "packed_gate_up"))

                # Detach gate_proj storage and verify sync_fast_prefill resyncs the real layer module
                l0.mlp.gate_proj.weight.data = l0.mlp.gate_proj.weight.detach().clone()
                sync_res = sync_fast_prefill(container)
                self.assertEqual(sync_res["resynced"], 1)

                un_res = uninstall_fast_prefill(container)
                self.assertEqual(un_res["ffn_restored"], 1)
                self.assertEqual(un_res["norm_restored"], 2)
                self.assertFalse(hasattr(l0.mlp, "packed_gate_up"))

                f_sum = fuse_decision_model_projections(container)
                self.assertEqual(f_sum.mlp_fused, 1)
                self.assertEqual(f_sum.full_attn_qkv_fused, 1)
                self.assertTrue(_has_existing_quantization_or_fusion(container))

        # Set-like {layer: 1} still materializes the layer module and blocks when owned
        m_owned = _build_aligned_decision_model(layer_types=("full_attention",))
        m_owned.eval()
        r_own = BucketedCUDAGraphRunner(
            m_owned.model, mode="lazy", buckets=(16, 32), allow_cpu_simulation=True
        )
        try:
            shared_l = m_owned.model.language_model.layers[0]
            set_like = SimpleNamespace(layers={shared_l: 1})
            self.assertEqual(materialize_layers(set_like.layers), [shared_l])
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph"):
                fuse_decision_model_projections(set_like)
            # Standalone mode="off" runner is also blocked when a reserved runner owns the tree
            with self.assertRaisesRegex(RuntimeError, "unclosed BucketedCUDAGraphRunner"):
                BucketedCUDAGraphRunner(m_owned.model, mode="off", buckets=(16, 32))
        finally:
            r_own.close()

        # 2. Standalone BucketedCUDAGraphRunner recovers from training_mode on .eval() + warmup()/forward()
        m_tr = _build_aligned_decision_model(layer_types=("full_attention",))
        m_tr.train(True)
        r_tr = BucketedCUDAGraphRunner(
            m_tr.model, mode="auto", buckets=(16, 32), allow_cpu_simulation=True
        )
        try:
            self.assertFalse(r_tr.stats.enabled)
            self.assertEqual(r_tr.stats.disabled_reason, "training_mode")
            m_tr.model.eval()  # directly toggle inner qwen_model without DecisionModel.train()
            warm_stats = r_tr.warmup((16,))
            self.assertTrue(warm_stats["enabled"])
            self.assertIn(16, warm_stats["captured_buckets"])

            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            with torch.inference_mode():
                _ = r_tr.forward_readout({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, None)
            hits_1 = r_tr.stats.graph_hits
            self.assertGreater(hits_1, 0)

            # Toggle inner qwen_model to train(True) -> forward disables -> eval() -> forward re-enables!
            m_tr.model.train(True)
            with torch.inference_mode():
                _ = r_tr.forward_readout({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, None)
            self.assertFalse(r_tr.stats.enabled)
            self.assertEqual(r_tr.stats.disabled_reason, "training_mode")

            m_tr.model.eval()
            with torch.inference_mode():
                _ = r_tr.forward_readout({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, None)
            self.assertTrue(r_tr.stats.enabled)
            self.assertIsNone(r_tr.stats.disabled_reason)
            self.assertGreater(r_tr.stats.graph_hits, hits_1)
        finally:
            r_tr.close()

        # 3. fast_prefill preserves autograd in train(True), refreshes eval weights, and checks inner training
        m_pf = _build_aligned_decision_model(layer_types=("full_attention",))
        m_pf.eval()
        # Inner text_model.training=True on a wrapper blocks install_fast_prefill
        m_pf.model.language_model.train(True)
        res_tr = install_fast_prefill(SimpleNamespace(model=m_pf.model), allow_cpu_for_testing=True)
        self.assertFalse(res_tr["installed"])
        self.assertEqual(res_tr["reason"], "training_mode")
        m_pf.eval()

        pf_info = install_fast_prefill(m_pf, allow_cpu_for_testing=True)
        self.assertTrue(pf_info["installed"])
        layer0 = m_pf.model.language_model.layers[0]
        mlp0 = layer0.mlp

        m_pf.train(True)
        opt = torch.optim.SGD(m_pf.parameters(), lr=0.1)
        opt.zero_grad()
        x_in = torch.randn(1, 3, mlp0.gate_proj.in_features, requires_grad=True)
        norm_out = layer0.input_layernorm(x_in)
        mlp_out = mlp0(norm_out)
        loss = mlp_out.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(mlp0.gate_proj.weight.grad)
        self.assertIsNotNone(mlp0.up_proj.weight.grad)
        self.assertIsNotNone(mlp0.down_proj.weight.grad)
        self.assertIsNotNone(layer0.input_layernorm.weight.grad)
        self.assertGreater(float(mlp0.gate_proj.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(mlp0.up_proj.weight.grad.abs().sum()), 0.0)
        opt.step()

        # Also test out-of-place parameter storage replacement before switching back to .eval()
        with torch.no_grad():
            mlp0.up_proj.weight.data = (mlp0.up_proj.weight.detach() + 0.05).clone()

        m_pf.eval()
        with torch.no_grad():
            eval_x = torch.randn(1, 3, mlp0.gate_proj.in_features)
            fast_eval_out = mlp0(eval_x)
            ref_eval_out = mlp0._sensenova_orig_mlp_forward(eval_x)
        self.assertTrue(torch.allclose(fast_eval_out, ref_eval_out, atol=1e-5))
        uninstall_fast_prefill(m_pf)

        # 4. tag_module_tree_owner preserves pre-existing direct strong nn.Module owner refs
        fwd_called = [False]

        class _StrictOwner(nn.Module):
            def forward(self, x):
                fwd_called[0] = True
                return x

        strong_owner = _StrictOwner()
        second_owner = _StrictOwner()
        target_leaf = m_pf.model.language_model.layers[0].self_attn
        target_leaf._test_strong_tag = strong_owner
        tag_module_tree_owner(target_leaf, "_test_strong_tag", second_owner)
        owners = iter_module_tree_owners(target_leaf, "_test_strong_tag", recurse=False)
        self.assertEqual(len(owners), 2)
        self.assertIn(strong_owner, owners)
        self.assertIn(second_owner, owners)
        self.assertFalse(fwd_called[0])
        clear_module_tree_owner(target_leaf, "_test_strong_tag", strong_owner)
        clear_module_tree_owner(target_leaf, "_test_strong_tag", second_owner)
        self.assertFalse(hasattr(target_leaf, "_test_strong_tag"))

        # 5. apply_quantization(..., fuse_projections=True) rolls back fusion + tags cleanly on failure
        fake_fp8_caps = {
            "device": "cpu",
            "cuda_available": False,
            "sm": [8, 9],
            "triton_available": True,
            "fp4_dtype_available": False,
            "fp8_dtype_available": True,
            "nvfp4_supported": False,
            "fp8_supported": True,
            "details": {"fp8": "ok:mock"},
        }
        m_atom = _build_aligned_decision_model(layer_types=("full_attention", "linear_attention"))
        m_atom.eval()
        orig_mod_ids = {name: id(m) for name, m in m_atom.named_modules()}
        orig_build = nv_mod._build_quantized_linear
        calls = [0]

        def _fail_on_third(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 3:
                raise RuntimeError("simulated mid-staging OOM")
            return orig_build(*args, **kwargs)

        with (
            patch.object(nv_mod, "probe_quantization_capabilities", return_value=fake_fp8_caps),
            patch.object(nv_mod, "_build_quantized_linear", side_effect=_fail_on_third),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated mid-staging OOM"):
                apply_quantization(m_atom, mode="fp8", device="cpu", fuse_projections=True)

        # Exact module graph, original projections, and clean readiness are restored
        self.assertEqual({name: id(m) for name, m in m_atom.named_modules()}, orig_mod_ids)
        self.assertFalse(getattr(m_atom, "_quantization_active", False))
        self.assertEqual(iter_module_tree_owners(m_atom, "_sensenova_quant_owner_ref"), [])
        self.assertTrue(hasattr(m_atom.model.language_model.layers[0].mlp, "gate_proj"))
        self.assertFalse(hasattr(m_atom.model.language_model.layers[0].mlp, "gate_up_proj"))
        self.assertTrue(hasattr(m_atom.model.language_model.layers[0].self_attn, "q_proj"))
        self.assertFalse(hasattr(m_atom.model.language_model.layers[0].self_attn, "qkv_proj"))
        self.assertTrue(hasattr(m_atom.model.language_model.layers[1].linear_attn, "in_proj_qkv"))
        self.assertFalse(hasattr(m_atom.model.language_model.layers[1].linear_attn, "in_proj_qkvz"))
        assert_model_ready_for_quantization(m_atom)

        # Post-swap audit failure also rolls back committed linears + fusion cleanly
        audit_calls = [0]
        orig_audit = nv_mod.audit_protected_heads

        def _fail_post_audit(model_arg):
            audit_calls[0] += 1
            if audit_calls[0] == 2:
                return {"passed": False, "violations": ["simulated_post_audit_fail"], "heads": {}}
            return orig_audit(model_arg)

        with (
            patch.object(nv_mod, "probe_quantization_capabilities", return_value=fake_fp8_caps),
            patch.object(nv_mod, "audit_protected_heads", side_effect=_fail_post_audit),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated_post_audit_fail"):
                apply_quantization(m_atom, mode="fp8", device="cpu", fuse_projections=True)
        self.assertEqual({name: id(m) for name, m in m_atom.named_modules()}, orig_mod_ids)
        self.assertFalse(getattr(m_atom, "_quantization_active", False))

        # Immediate retry with fuse_projections=True succeeds cleanly after rollback!
        with patch.object(nv_mod, "probe_quantization_capabilities", return_value=fake_fp8_caps):
            rep_retry = apply_quantization(m_atom, mode="fp8", device="cpu", fuse_projections=True)
        self.assertTrue(rep_retry.enabled)
        self.assertGreater(rep_retry.quantized_llm_layers, 0)


if __name__ == "__main__":
    unittest.main()
