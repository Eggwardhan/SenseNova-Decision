#!/usr/bin/env python3
"""Reproducible accuracy, calibration, and latency benchmark for optional GPU quantization.

Compares BF16 eager/fast baselines against optional FP8 and Blackwell (sm_120) NVFP4
modes using either a built-in self-contained multi-task validation suite (covering binary,
multiple-choice, multi-label, ranking, ordinal scoring, and synthetic bounding-box
grounding) or a user-supplied JSONL dataset via ``--dataset``.

Example:
    python tests/benchmark_quantization.py \\
        --model ./models/SenseNova-Decision-4B \\
        --modes bf16_eager,bf16_fast,fp8,nvfp4_fp8down,nvfp4 \\
        --output quantization_benchmark.json
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensenova_decision.fast_runtime.constants import QUANTIZATION_MODES


MODE_PRESETS: dict[str, dict[str, Any]] = {
    "bf16_eager": {"fast_kernels": False, "cuda_graph": "off", "quantization": "none"},
    "bf16_fast": {"fast_kernels": True, "cuda_graph": "lazy", "quantization": "none"},
    "auto": {"fast_kernels": True, "cuda_graph": "lazy", "quantization": "auto"},
    "fp8": {"fast_kernels": True, "cuda_graph": "lazy", "quantization": "fp8"},
    "nvfp4_fp8down": {"fast_kernels": True, "cuda_graph": "lazy", "quantization": "nvfp4_fp8down"},
    "nvfp4": {"fast_kernels": True, "cuda_graph": "lazy", "quantization": "nvfp4"},
}


def _make_synthetic_parcel_image_data_url() -> str:
    """Render a deterministic 384x256 RGB scene with three distinct colored parcels."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (384, 256), color=(235, 238, 242))
    draw = ImageDraw.Draw(img)
    # Conveyor belt background
    draw.rectangle((16, 150, 368, 224), fill=(95, 102, 112), outline=(60, 65, 72), width=2)
    # Left blue parcel, middle red parcel, right green parcel
    draw.rectangle((42, 86, 122, 166), fill=(48, 108, 208), outline=(25, 55, 120), width=3)
    draw.rectangle((156, 78, 236, 166), fill=(214, 54, 54), outline=(120, 24, 24), width=3)
    draw.rectangle((268, 92, 344, 166), fill=(52, 168, 83), outline=(24, 96, 44), width=3)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_builtin_suite() -> list[dict[str, Any]]:
    """Build a self-contained open validation suite covering all SenseNova-Decision heads."""
    img_url = _make_synthetic_parcel_image_data_url()
    return [
        {
            "id": "binary_shipping_loaded",
            "category": "binary",
            "payload": {
                "state": (
                    "The order listed Hangzhou, but the shipping label said Suzhou. "
                    "A worker checked the order and printed a new label. A second scan "
                    "confirmed Hangzhou and a readable barcode. There is no record of loading the parcel."
                ),
                "questions": {
                    "loaded": {
                        "type": "noul",
                        "instructions": "The record confirms that the parcel was loaded.",
                    }
                },
            },
        },
        {
            "id": "binary_backup_verified",
            "category": "binary",
            "payload": {
                "state": (
                    "Nightly database backup completed at 02:14 UTC with checksum SHA-256 verified "
                    "on replica storage. Restore drill succeeded in 42 seconds with zero row mismatch."
                ),
                "questions": {
                    "verified": {
                        "type": "noul",
                        "instructions": "Was the backup integrity verified?",
                    }
                },
            },
        },
        {
            "id": "multichoice_sorting_issue",
            "category": "multiple_choice",
            "payload": {
                "state": (
                    "The order listed Hangzhou, but the shipping label said Suzhou. "
                    "The barcode scanned cleanly and the box arrived undamaged."
                ),
                "questions": {
                    "issue": {
                        "type": "choice",
                        "instructions": "What was wrong at the first sorting check?",
                        "criteria": {
                            "barcode": "The barcode was unreadable",
                            "address": "The city on the label differed from the order",
                            "damage": "The parcel was damaged",
                        },
                    }
                },
            },
        },
        {
            "id": "multichoice_incident_severity",
            "category": "multiple_choice",
            "payload": {
                "state": (
                    "Region eu-west experienced 1.8% elevated p99 latency on the checkout cache "
                    "for 4 minutes. Automatic read-through failover kept 100% of orders succeeding."
                ),
                "questions": {
                    "severity": {
                        "type": "choice",
                        "instructions": "Classify the operational severity of this incident.",
                        "criteria": {
                            "none": "Normal operation with no anomalies",
                            "minor": "Minor degradation with automatic failover and zero failed orders",
                            "major": "Partial outage with widespread customer failures",
                            "critical": "Complete global service outage",
                        },
                    }
                },
            },
        },
        {
            "id": "multilabel_release_checklist",
            "category": "multi_label",
            "payload": {
                "state": (
                    "Release v2.4.1 passed all unit tests and security scans. "
                    "Canary rollout to 5% traffic is green, but the changelog has not been published yet."
                ),
                "questions": {
                    "tests_passed": {
                        "type": "noul",
                        "instructions": "Did the automated unit tests pass?",
                    },
                    "security_scanned": {
                        "type": "noul",
                        "instructions": "Was a security scan completed?",
                    },
                    "changelog_published": {
                        "type": "noul",
                        "instructions": "Has the changelog already been published?",
                    },
                },
            },
        },
        {
            "id": "ranking_candidate_action",
            "category": "ranking",
            "payload": {
                "state": (
                    "A production worker pod is leaking 40 MiB/min after deploying commit a1b2c3. "
                    "Traffic is steady and an identical previous image v2.4.0 is cached on all nodes."
                ),
                "questions": {
                    "best_action": {
                        "type": "choice",
                        "instructions": "Rank and select the safest immediate mitigation action.",
                        "criteria": {
                            "rollback": "Roll back immediately to cached image v2.4.0 and capture heap profile",
                            "ignore": "Ignore the leak until weekly maintenance",
                            "reboot_db": "Restart the primary database cluster",
                        },
                    }
                },
            },
        },
        {
            "id": "scoring_remediation_progress",
            "category": "scoring",
            "payload": {
                "state": (
                    "The order listed Hangzhou, but the shipping label said Suzhou. "
                    "A worker checked the order, printed a new label, and scanned it to confirm Hangzhou."
                ),
                "questions": {
                    "progress": {
                        "type": "score",
                        "instructions": "How far did the team get in correcting the destination?",
                        "criteria": [
                            "Identified the mismatch",
                            "Printed a new label but did not check it",
                            "Scanned the new label and confirmed the city matches the order",
                        ],
                    }
                },
            },
        },
        {
            "id": "scoring_code_review_quality",
            "category": "scoring",
            "payload": {
                "state": (
                    "The pull request fixes the off-by-one bug, adds unit tests covering the edge case, "
                    "and documents the invariant, though one helper function remains slightly verbose."
                ),
                "questions": {
                    "quality": {
                        "type": "score",
                        "instructions": "Rate the engineering completeness of this pull request.",
                        "criteria": [
                            "Broken or untested",
                            "Fixes bug without tests",
                            "Fixes bug with tests and minor style polish remaining",
                            "Flawless implementation and documentation",
                        ],
                    }
                },
            },
        },
        {
            "id": "vision_bbox_red_parcel",
            "category": "bounding_box",
            "payload": {
                "state": "Look at the three colored parcels on the sorting belt.",
                "images": [img_url],
                "questions": {
                    "position": {
                        "type": "choice",
                        "instructions": "Where is the red parcel?",
                        "criteria": {"left": "Left", "middle": "Middle", "right": "Right"},
                    },
                    "red_box": {
                        "type": "bbox",
                        "instructions": "The red parcel in the middle",
                        "image": 0,
                    },
                },
            },
        },
    ]


def load_jsonl_dataset(path: Path) -> list[dict[str, Any]]:
    """Load custom JSONL evaluation items.

    Accepts either ``{"id": "...", "payload": {...}}`` records or direct SenseNova-Decision
    request JSON objects (``{"state": ..., "questions": ...}``).
    """
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Line {idx + 1} in {path} must be a JSON object, got {type(obj).__name__}"
                )
            if "payload" in obj and isinstance(obj["payload"], dict):
                item_id = str(obj.get("id", f"item_{idx:04d}"))
                category = str(obj.get("category", "custom"))
                payload = obj["payload"]
            elif "questions" in obj and isinstance(obj["questions"], dict):
                item_id = str(obj.get("id", f"item_{idx:04d}"))
                category = str(obj.get("category", "custom"))
                payload = {k: v for k, v in obj.items() if k not in ("id", "category")}
            else:
                raise ValueError(f"Line {idx + 1} in {path} must contain 'payload' or 'questions'")
            items.append({"id": item_id, "category": category, "payload": payload})
    if not items:
        raise ValueError(f"Dataset {path} contains no records")
    return items


def _build_latency_probes(img_url: str) -> dict[str, dict[str, Any]]:
    unit = (
        "Telemetry digest: queue latency remained within target bounds across worker pools "
        "during checkpoint verification with automatic failover enabled and zero dropped events. "
    )

    def _txt(repeats: int) -> dict[str, Any]:
        return {
            "state": "\n".join(f"[{i:03d}] {unit}" for i in range(repeats)),
            "questions": {
                "status": {
                    "type": "choice",
                    "instructions": "Select the operational status described in the telemetry digest.",
                    "criteria": {
                        "healthy": "Within target bounds",
                        "degraded": "Elevated latency with failover",
                        "outage": "Service unavailable",
                    },
                }
            },
        }

    return {
        "short_300": _txt(7),
        "med_1500": _txt(40),
        "long_4000": _txt(110),
        "img_1": {
            "state": "Inspect the sorting belt image.",
            "images": [img_url],
            "questions": {
                "position": {
                    "type": "choice",
                    "instructions": "Where is the red parcel?",
                    "criteria": {"left": "Left", "middle": "Middle", "right": "Right"},
                }
            },
        },
    }


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _kl_divergence(p_ref: Mapping[str, float], p_cand: Mapping[str, float], eps: float = 1e-7) -> float:
    keys = list(p_ref.keys())
    r_vals = [max(eps, float(p_ref[k])) for k in keys]
    c_vals = [max(eps, float(p_cand[k])) for k in keys]
    r_sum = sum(r_vals)
    c_sum = sum(c_vals)
    return float(sum((r / r_sum) * math.log((r / r_sum) / (c / c_sum)) for r, c in zip(r_vals, c_vals)))


def _extract_answer_distribution(ans: Mapping[str, Any]) -> tuple[str, dict[str, float] | None]:
    qtype = str(ans.get("type", ""))
    if qtype == "noul":
        p_true = max(0.0, min(1.0, float(ans["noul"])))
        return "noul", {"yes": p_true, "no": 1.0 - p_true}
    if qtype in ("choice", "score"):
        probs = ans.get("probabilities", {})
        if isinstance(probs, Mapping) and probs:
            return qtype, {str(k): float(v) for k, v in probs.items()}
    return qtype, None


def compute_suite_alignment(
    cur_outputs: Mapping[str, Mapping[str, Any]],
    ref_outputs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare probability distributions and bounding boxes against a reference mode."""
    prob_diffs: list[float] = []
    kls: list[float] = []
    top1_hits = 0
    dist_questions = 0
    by_head: dict[str, dict[str, Any]] = {}
    bbox_l1s: list[float] = []
    bbox_conf_diffs: list[float] = []

    for item_id, ref_ans_map in ref_outputs.items():
        cur_ans_map = cur_outputs[item_id]
        for qid, ref_ans in ref_ans_map.items():
            cur_ans = cur_ans_map[qid]
            qtype, r_dist = _extract_answer_distribution(ref_ans)
            _, c_dist = _extract_answer_distribution(cur_ans)
            if r_dist is not None and c_dist is not None:
                dist_questions += 1
                r_top = max(r_dist.items(), key=lambda kv: kv[1])[0]
                c_top = max(c_dist.items(), key=lambda kv: kv[1])[0]
                hit = int(r_top == c_top)
                top1_hits += hit
                q_diffs = [abs(c_dist[k] - r_dist[k]) for k in r_dist]
                q_kl = _kl_divergence(r_dist, c_dist)
                prob_diffs.extend(q_diffs)
                kls.append(q_kl)
                hb = by_head.setdefault(qtype, {"hits": 0, "n": 0, "diffs": [], "kls": []})
                hb["hits"] += hit
                hb["n"] += 1
                hb["diffs"].extend(q_diffs)
                hb["kls"].append(q_kl)
            elif qtype == "bbox":
                rb = ref_ans.get("bbox") or ref_ans.get("box") or {}
                cb = cur_ans.get("bbox") or cur_ans.get("box") or {}
                for coord in ("x1", "y1", "x2", "y2"):
                    if coord in rb and coord in cb:
                        bbox_l1s.append(abs(float(cb[coord]) - float(rb[coord])))
                if "confidence" in ref_ans and "confidence" in cur_ans:
                    bbox_conf_diffs.append(abs(float(cur_ans["confidence"]) - float(ref_ans["confidence"])))

    head_summary = {
        h: {
            "n": d["n"],
            "top1_agreement": round(d["hits"] / max(1, d["n"]), 6),
            "prob_mae": round(sum(d["diffs"]) / max(1, len(d["diffs"])), 6),
            "prob_p95": round(_percentile(d["diffs"], 0.95), 6),
            "prob_max": round(max(d["diffs"]) if d["diffs"] else 0.0, 6),
            "kl_mean": round(sum(d["kls"]) / max(1, len(d["kls"])), 6),
        }
        for h, d in sorted(by_head.items())
    }

    return {
        "n_prob_questions": dist_questions,
        "top1_agreement": round(top1_hits / max(1, dist_questions), 6),
        "flips": dist_questions - top1_hits,
        "prob_mae": round(sum(prob_diffs) / max(1, len(prob_diffs)), 6),
        "prob_p95": round(_percentile(prob_diffs, 0.95), 6),
        "prob_max": round(max(prob_diffs) if prob_diffs else 0.0, 6),
        "kl_mean": round(sum(kls) / max(1, len(kls)), 6),
        "kl_p95": round(_percentile(kls, 0.95), 6),
        "bbox_coord_l1": round(sum(bbox_l1s) / max(1, len(bbox_l1s)), 6) if bbox_l1s else None,
        "bbox_conf_mae": round(sum(bbox_conf_diffs) / max(1, len(bbox_conf_diffs)), 6) if bbox_conf_diffs else None,
        "by_head": head_summary,
    }


def _run_cast_stress_test(predictor: Any, sample_payload: dict[str, Any]) -> dict[str, Any]:
    import torch
    from sensenova_decision.fast_runtime.quantization import (
        BlackwellNVFP4Linear,
        DirectFP8Linear,
        audit_protected_heads,
    )

    before = predictor.predict(sample_payload)["answers"]
    nv_mods = [m for m in predictor.model.modules() if isinstance(m, BlackwellNVFP4Linear)]
    fp8_mods = [m for m in predictor.model.modules() if isinstance(m, DirectFP8Linear)]

    predictor.model.bfloat16()
    predictor.model.to(torch.bfloat16)

    audit = audit_protected_heads(predictor.model)
    nv_ok = all(
        m.weight_fp4.dtype == torch.float4_e2m1fn_x2 and m.weight_scales.dtype == torch.float8_e4m3fn
        for m in nv_mods
    )
    fp8_ok = all(
        m.weight_fp8.dtype == torch.float8_e4m3fn and m.weight_scale.dtype == torch.float32
        for m in fp8_mods
    )

    after = predictor.predict(sample_payload)["answers"]
    align = compute_suite_alignment({"stress": after}, {"stress": before})
    passed = bool(audit["passed"] and nv_ok and fp8_ok and align["prob_max"] <= 1e-4)
    if not passed:
        raise RuntimeError(
            f"Post-quantization .bfloat16()/.to() stress test failed: "
            f"audit={audit['passed']}, nv_ok={nv_ok}, fp8_ok={fp8_ok}, prob_max={align['prob_max']}"
        )
    return {
        "passed": passed,
        "audit_passed": audit["passed"],
        "nvfp4_modules": len(nv_mods),
        "fp8_modules": len(fp8_mods),
        "post_cast_prob_max_diff": align["prob_max"],
    }


def _format_markdown_table(report: Mapping[str, Any]) -> str:
    ref_name = report["meta"]["reference_mode"]
    lines = [
        f"| Mode | Active Quant | Top-1 vs `{ref_name}` | Prob MAE | Prob P95 | KL Mean | BBox L1 | short_300 P50/P95 (ms) | Peak VRAM (MiB) | Graph Hits | Cast Stress |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode_name, rec in report["modes"].items():
        al = rec["alignment_vs_ref"]
        lat = rec["latency"]["short_300"]
        cg = rec["cuda_graph"]
        stress = rec["cast_stress_test"]
        stress_str = "PASS" if (stress and stress["passed"]) else ("N/A" if stress is None else "FAIL")
        bbox_str = f"{al['bbox_coord_l1']:.5f}" if al["bbox_coord_l1"] is not None else "N/A"
        lines.append(
            f"| `{mode_name}` | `{rec['quantization']['active_mode']}` | "
            f"{al['top1_agreement'] * 100:.2f}% | {al['prob_mae']:.5f} | {al['prob_p95']:.5f} | "
            f"{al['kl_mean']:.5f} | {bbox_str} | {lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} | "
            f"{rec['vram']['peak_allocated_mib']:.1f} | {cg['graph_hits']} | {stress_str} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Path to local SenseNova-Decision checkpoint directory or model.safetensors file",
    )
    parser.add_argument("--processor-path", type=Path, default=None, help="Optional local processor directory")
    parser.add_argument("--device", default="cuda:0", help="Target device (default: cuda:0)")
    parser.add_argument(
        "--modes",
        default="bf16_eager,bf16_fast,fp8,nvfp4_fp8down,nvfp4",
        help=(
            "Comma-separated mode presets to benchmark "
            f"(available: {', '.join(MODE_PRESETS)}; quantization modes: {', '.join(QUANTIZATION_MODES)})"
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional JSONL dataset of SenseNova-Decision requests (defaults to built-in multi-task suite)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write full JSON results")
    parser.add_argument("--warmup", type=int, default=2, help="Latency warmup iterations per probe (default: 2)")
    parser.add_argument("--runs", type=int, default=8, help="Timed latency iterations per probe (default: 8)")
    parser.add_argument(
        "--skip-cast-stress",
        action="store_true",
        help="Skip post-quantization .bfloat16()/.to() protection stress test",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    mode_names = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not mode_names:
        parser.error("--modes must contain at least one mode")
    for m in mode_names:
        if m not in MODE_PRESETS:
            parser.error(f"Unknown mode {m!r}; expected one of: {', '.join(MODE_PRESETS)}")

    import torch
    from sensenova_decision import load_model

    suite = load_jsonl_dataset(args.dataset) if args.dataset is not None else build_builtin_suite()
    img_url = _make_synthetic_parcel_image_data_url()
    latency_probes = _build_latency_probes(img_url)
    ref_mode = "bf16_eager" if "bf16_eager" in mode_names else mode_names[0]
    ordered_modes = [ref_mode] + [m for m in mode_names if m != ref_mode]

    is_cuda = torch.device(args.device).type == "cuda" and torch.cuda.is_available()
    report: dict[str, Any] = {
        "meta": {
            "model": str(args.model),
            "device": str(args.device),
            "gpu_name": torch.cuda.get_device_name(args.device) if is_cuda else "cpu",
            "sm": list(torch.cuda.get_device_capability(args.device)) if is_cuda else None,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "dataset": str(args.dataset) if args.dataset else "builtin_multitask_suite",
            "suite_items": len(suite),
            "reference_mode": ref_mode,
        },
        "modes": {},
    }

    ref_outputs: dict[str, dict[str, Any]] | None = None

    for mode_name in ordered_modes:
        preset = MODE_PRESETS[mode_name]
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(args.device)

        t0 = time.perf_counter()
        predictor = load_model(
            args.model,
            device=args.device,
            processor_path=args.processor_path,
            **preset,
        )
        load_s = time.perf_counter() - t0

        try:
            cur_outputs: dict[str, dict[str, Any]] = {}
            t_eval0 = time.perf_counter()
            for item in suite:
                res = predictor.predict(item["payload"])
                cur_outputs[item["id"]] = res["answers"]
            eval_s = time.perf_counter() - t_eval0

            lat_stats: dict[str, Any] = {}
            for probe_name, payload in latency_probes.items():
                for _ in range(max(0, args.warmup)):
                    predictor.predict(payload)
                if is_cuda:
                    torch.cuda.synchronize(args.device)
                samples_ms: list[float] = []
                for _ in range(max(1, args.runs)):
                    if is_cuda:
                        torch.cuda.synchronize(args.device)
                    ts = time.perf_counter()
                    predictor.predict(payload)
                    if is_cuda:
                        torch.cuda.synchronize(args.device)
                    samples_ms.append((time.perf_counter() - ts) * 1000.0)
                lat_stats[probe_name] = {
                    "p50_ms": round(statistics.median(samples_ms), 2),
                    "p95_ms": round(_percentile(samples_ms, 0.95), 2),
                    "mean_ms": round(statistics.mean(samples_ms), 2),
                }

            status = predictor.runtime_status()
            peak_mib = (
                round(torch.cuda.max_memory_allocated(args.device) / (1024 * 1024), 1) if is_cuda else 0.0
            )

            cast_stress = None
            if not args.skip_cast_stress and status["quantization"].get("enabled"):
                cast_stress = _run_cast_stress_test(predictor, latency_probes["short_300"])

            if mode_name == ref_mode:
                ref_outputs = cur_outputs
            assert ref_outputs is not None
            alignment = compute_suite_alignment(cur_outputs, ref_outputs)

            report["modes"][mode_name] = {
                "preset": preset,
                "load_time_s": round(load_s, 2),
                "eval_wall_s": round(eval_s, 2),
                "alignment_vs_ref": alignment,
                "latency": lat_stats,
                "vram": {"peak_allocated_mib": peak_mib},
                "cuda_graph": status["cuda_graph"],
                "prefill_fusion": status["prefill_fusion"],
                "quantization": status["quantization"],
                "fp32_heads": status["fp32_heads"],
                "cast_stress_test": cast_stress,
            }
        finally:
            predictor.close()
            del predictor
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

    table = _format_markdown_table(report)
    print(table)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
