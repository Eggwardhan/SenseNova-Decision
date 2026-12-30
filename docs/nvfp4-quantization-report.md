# Blackwell (sm_120) NVFP4 & FP8 Quantization Evaluation Report

<div align="center">
  <a href="nvfp4-quantization-report_CN.md">简体中文</a>　/　<strong>English</strong>
  <br>
  <a href="../README.md">Overview</a>　·　<a href="safetensors-quickstart.md">Safetensors Guide</a>　·　<a href="en/validation.md">Validation</a>
</div>

This report presents end-to-end accuracy, probability calibration, visual localization fidelity, latency, memory footprint, CUDA Graph compatibility, and post-quantization cast resilience measurements for the optional `sensenova_decision.fast_runtime.quantization` plugin on NVIDIA Blackwell (`sm_120`).

## 1. Hardware, Software & Evaluation Methodology

- **GPU & Driver**: NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB VRAM, NVIDIA Driver `595.58.03`, single-GPU isolated run)
- **Exact dependency versions**:
  - Python `3.12.3`, PyTorch `2.10.0+cu128`, CUDA `12.8`, cuDNN `91002` (`9.10.2`), Triton `3.6.0`
  - `transformers` `5.13.1`, `accelerate` `not installed`, `safetensors` `0.8.0`, `Pillow` `13.0.0`
  - `flash-linear-attention` (`fla`) `0.6.2`, `causal-conv1d` `1.6.2.post1`, zero `torchao` dependency
- **Checkpoint**: `SenseNova-Decision-4B` (`model.safetensors`, `profile="raw"`, unmodified weights and `config.json`)
- **Strict independent baseline**: `bf16_eager` (`fast_kernels=False, cuda_graph="off", quantization="none"`) is kept strictly independent and never overwritten. All optimized modes (`bf16_fast`, `fp8`, `nvfp4_fp8down`, `nvfp4`) are evaluated against both `bf16_eager` and `bf16_fast`.
- **Quantization scope**:
  - **Quantized (128 fused decoder linear modules)**: 32 MLP `gate_up_proj` + 32 MLP `down_proj` + 8 Full-Attention `qkv_proj` + 8 Full-Attention `o_proj` + 24 Gated DeltaNet `in_proj_qkvz` + 24 Gated DeltaNet `out_proj` (sibling projection fusion saves **72 GEMM launches** per forward pass: 200 -> 128).
  - **Strictly protected in BF16/FP32 (155 skipped modules)**: embeddings (`embed_tokens`), all decoder/vision norms including FP32 `final_norm`, Gated DeltaNet `in_proj_a`/`in_proj_b` and `conv1d`, vision tower (`bf16` by default) including `merger`, and all five FP32 readout heads (`lm_head`, `bbox_head`, `bbox_confidence_head`, `temporal_head`, `temporal_confidence_head`).
  - `nvfp4_fp8down` (selected by `quantization="auto"` on `sm_120`): 96 `BlackwellNVFP4Linear` + 32 `DirectFP8Linear` (`mlp.down_proj`).
  - **Extensible SM Backend Registry (`sensenova_decision/fast_runtime/quantization/nvfp4.py`)**: NVFP4 dispatch routes dynamically via `resolve_nvfp4_backend(cc)` (`sm_120` registered by default via `register_nvfp4_backend(NVFP4BackendSpec(...))`), enabling future SM backends to plug in without altering `Predictor`, CLI, HTTP, `policy.py`, or `fusion.py`. Unregistered SMs fall back cleanly to `fp8` (`sm >= 8.9`) or BF16 (`none`).

## 2. Accuracy, Probability Calibration & Visual Localization Fidelity

### 2.1 Multi-Task Decision Suite (231 Tasks: Choice n=139, Noul n=74, Score n=18)

| Mode | Correct / 231 (Acc) | Brier | ECE | Top-1 vs `bf16_eager` (Flips) | Prob MAE vs `bf16_eager` | Prob P95 | Prob Max | KL Mean | Top-1 vs `bf16_fast` | Prob MAE vs `bf16_fast` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` *(ref)* | 197/231 (85.28%) | 0.2267 | 0.0914 | 100.00% (0) | 0.00000 | 0.00000 | 0.00000 | 0.00000 | — | — |
| `bf16_fast` | 196/231 (84.85%) | 0.2264 | 0.1005 | 99.57% (1) | 0.00080 | 0.00479 | 0.03198 | 0.00005 | 100.00% | 0.00000 |
| `fp8` | 197/231 (85.28%) | 0.2311 | 0.0923 | 99.13% (2) | 0.00443 | 0.02886 | 0.17062 | 0.00173 | 98.70% | 0.00427 |
| `nvfp4_fp8down` | 199/231 (86.15%) | 0.2171 | 0.0764 | 96.10% (9) | 0.02274 | 0.10339 | 0.69715 | 0.04189 | 96.54% | 0.02269 |
| `nvfp4` | 196/231 (84.85%) | 0.2280 | 0.0946 | 95.67% (10) | 0.02524 | 0.13525 | 0.86519 | 0.05772 | 96.10% | 0.02518 |

> **Calibration note**: The +2/+3 task accuracy variance of `nvfp4_fp8down` on 231 tasks is small-sample variance rather than an accuracy improvement over BF16. Keeping `mlp.down_proj` in FP8 (`nvfp4_fp8down`) reduces worst-case probability tail drift (`Prob Max` `0.865 -> 0.697`, `Prob P95` `0.135 -> 0.103`, `KL Mean` `0.0577 -> 0.0419`) compared to all-NVFP4. For strictest probability fidelity, use `fp8` (`Prob MAE 0.00443`, `KL 0.00173`, `99.13%` Top-1 agreement vs `bf16_eager`).

### 2.2 Per-Head Breakdown vs Independent `bf16_eager`

| Mode | `choice` (n=139): Acc / Top-1 / Prob MAE / KL | `noul` (n=74): Acc / Top-1 / Prob MAE / KL | `score` (n=18): Acc / Top-1 / Prob MAE / KL |
| :--- | :---: | :---: | :---: |
| `bf16_eager` | 86.33% / 100.00% / 0.00000 / 0.00000 | 83.78% / 100.00% / 0.00000 / 0.00000 | 83.33% / 100.00% / 0.00000 / 0.00000 |
| `bf16_fast` | 86.33% / 100.00% / 0.00066 / 0.00006 | 82.43% / 98.65% / 0.00117 / 0.00003 | 83.33% / 100.00% / 0.00126 / 0.00009 |
| `fp8` | 86.33% / 98.56% / 0.00391 / 0.00224 | 83.78% / 100.00% / 0.00644 / 0.00089 | 83.33% / 100.00% / 0.00485 / 0.00131 |
| `nvfp4_fp8down` | 87.77% / 96.40% / 0.02052 / 0.05591 | 83.78% / 97.30% / 0.03070 / 0.01851 | 83.33% / 88.89% / 0.02564 / 0.02976 |
| `nvfp4` | 86.33% / 94.96% / 0.02518 / 0.08105 | 82.43% / 98.65% / 0.02526 / 0.01577 | 83.33% / 88.89% / 0.02571 / 0.05005 |

### 2.3 Visual Bounding-Box Grounding (50 Stratified Images) & Post-Cast Protection Stress Test

| Mode | BBox mIoU | IoU@0.5 | BBox Coord L1 vs `bf16_eager` | BBox Conf MAE vs `bf16_eager` | Post-`.bfloat16()`/`.to()` Audit & Output Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` | 0.7795 | 86.0% | 0.00000 | 0.00000 | N/A |
| `bf16_fast` | 0.7795 | 86.0% | 0.00020 | 0.00154 | N/A |
| `fp8` | 0.7791 | 84.0% | 0.00161 | 0.00878 | **PASS** (5/5 heads + `final_norm` FP32, `0.0` prob diff) |
| `nvfp4_fp8down` | 0.7662 | 84.0% | 0.00412 | 0.02936 | **PASS** (5/5 heads + `final_norm` FP32, `0.0` prob diff) |
| `nvfp4` | 0.7695 | 82.0% | 0.00610 | 0.03672 | **PASS** (5/5 heads + `final_norm` FP32, `0.0` prob diff) |

### 2.4 Same-Quantization-Mode Eager (`cuda_graph="off"`) vs CUDA Graph (`cuda_graph="lazy"`) Equivalence & Latency

To isolate CUDA Graph bucket padding and replay behavior from quantization itself, each mode was evaluated twice on the exact same inputs (231 decision tasks + 50 bounding-box images + 5 latency probes) with `fast_kernels=True` under `cuda_graph="off"` (eager) vs `cuda_graph="lazy"` (CUDA Graph active, `324` graph hits / `7` `seq_len_gt_max_bucket` fallbacks):

| Mode (`fast_kernels=True`) | 231-Task Acc (Eager -> Graph) | Top-1 Agreement (Flips) | Prob MAE | Prob P95 | Prob Max | KL Mean | 50-Task BBox mIoU (Eager -> Graph) | 50-Task BBox IoU@0.5 (Eager -> Graph) | Box L1 (Graph vs Eager) | Box Conf MAE (Graph vs Eager) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_fast` (`none`) | 85.28% -> 84.85% | 99.57% (1) | 0.00070 | 0.00426 | 0.01619 | 0.00003 | 0.7803 -> 0.7795 | 86.0% -> 86.0% | 0.00024 | 0.00159 |
| `fp8` | 84.85% -> 85.28% | 98.70% (3) | 0.00507 | 0.02904 | 0.37562 | 0.00299 | 0.7810 -> 0.7791 | 84.0% -> 84.0% | 0.00091 | 0.00443 |
| `nvfp4_fp8down` | 84.42% -> 86.15% | 97.84% (5) | 0.01374 | 0.08114 | 0.49117 | 0.01528 | 0.7629 -> 0.7662 | 80.0% -> 84.0% | 0.00407 | 0.01679 |
| `nvfp4` | 86.15% -> 84.85% | 96.54% (8) | 0.01670 | 0.10122 | 0.74970 | 0.02212 | 0.7326 -> 0.7695 | 80.0% -> 82.0% | 0.00545 | 0.02068 |

| Mode (`fast_kernels=True`) | `short_300` P50 Eager -> Graph (Speedup) | `med_1500` P50 Eager -> Graph (Speedup) | `long_4000` P50 Eager -> Graph (Speedup) | `img_1` P50 Eager -> Graph (Speedup) | `img_4` P50 Eager -> Graph (Speedup) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16_fast` (`none`) | 45.91 -> 25.27 ms (**1.82×**) | 82.24 -> 93.45 ms (0.88×) | 218.40 -> 220.82 ms (0.99×) | 64.17 -> 44.82 ms (**1.43×**) | 123.07 -> 135.46 ms (0.91×) |
| `fp8` | 59.67 -> 15.79 ms (**3.78×**) | 63.04 -> 57.95 ms (1.09×) | 138.84 -> 139.21 ms (1.00×) | 78.33 -> 35.58 ms (**2.20×**) | 116.29 -> 101.72 ms (1.14×) |
| `nvfp4_fp8down` | 63.31 -> 10.94 ms (**5.79×**) | 66.55 -> 40.28 ms (**1.65×**) | 100.38 -> 100.52 ms (1.00×) | 82.37 -> 29.98 ms (**2.75×**) | 120.41 -> 87.17 ms (**1.38×**) |
| `nvfp4` | 61.72 -> 10.11 ms (**6.11×**) | 64.63 -> 35.75 ms (**1.81×**) | 92.19 -> 91.74 ms (1.00×) | 80.08 -> 29.31 ms (**2.73×**) | 118.90 -> 82.38 ms (**1.44×**) |

> **Key takeaway**: Bucket-padded CUDA Graph execution eliminates Python/Triton launch overhead on short-to-medium workloads (**3.78×–6.11×** faster on `short_300` and **2.20×–2.75×** faster on `img_1` for quantized modes) while matching eager latency at `long_4000` (`1.00×`). On live CUDA hardware, calling `apply_quantization` or `fuse_decision_model_projections` after prefill/graph initialization (on either root or inner submodules) is verified fail-closed with `0.0` output drift and preserved CUDA Graph hits on the existing `Predictor`.

### 2.5 Root-Cause Isolation: Unpadded Eager vs Same-Bucket Padded Eager vs CUDA Graph Replay & Interleaved A/B/A

To verify whether any cross-request state leaks during CUDA Graph replay or whether the Eager-vs-Graph delta originates purely from bucket sequence-length padding, each quantized mode (`nvfp4`, `nvfp4_fp8down`, `fp8`) was evaluated on the **exact same quantized model instance** across all 231 decision tasks (all `231/231` bucketed across 9 buckets `[256..4096]`, `0` fallbacks) under three execution paths, followed by interleaved `A / B / A` replay checks (same-bucket pairs, cross-bucket pairs, and forward-vs-reverse ordering on the top-12 highest-delta/flipped tasks):

| Mode | Comparison (Exact Same Model Instance) | Flips (231) | Prob MAE | Prob P95 | Prob Max | KL Mean | Bit-Exact Tasks (`diff == 0`) | Interleaved `A/B/A` & Order `max_abs_diff` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nvfp4` | `padded_eager` vs `unpadded_eager` | 8 | 0.016701 | 0.101216 | 0.749701 | 0.022122 | 0 / 231 | — |
| `nvfp4` | **`graph_replay` vs `padded_eager`** | **0** | **0.000000** | **0.000000** | **0.000000** | **0.000000** | **231 / 231** | **0.00000000** (`14` same / `4` cross / `12` rev) |
| `nvfp4_fp8down` | `padded_eager` vs `unpadded_eager` | 5 | 0.013739 | 0.081140 | 0.491171 | 0.015283 | 0 / 231 | — |
| `nvfp4_fp8down` | **`graph_replay` vs `padded_eager`** | **0** | **0.000000** | **0.000000** | **0.000000** | **0.000000** | **231 / 231** | **0.00000000** (`13` same / `4` cross / `12` rev) |
| `fp8` | `padded_eager` vs `unpadded_eager` | 3 | 0.005072 | 0.029044 | 0.375619 | 0.002989 | 0 / 231 | — |
| `fp8` | **`graph_replay` vs `padded_eager`** | **0** | **0.000000** | **0.000000** | **0.000000** | **0.000000** | **231 / 231** | **0.00000000** (`14` same / `4` cross / `12` rev) |

- **Zero CUDA Graph replay drift or state leak**: Across all 3 quantized modes (`693/693` task evaluations), actual CUDA Graph replay is **bit-for-bit identical** to same-bucket padded eager execution (`0` flips, `0.000000` MAE/P95/Max/KL), and every interleaved `A / B / A` and forward-vs-reverse replay check reports `max_abs_diff = 0.00000000`.
- **100% bucket-padding attribution**: The entire numeric difference between unpadded eager and CUDA Graph replay arises from padding the sequence dimension `M` to the bucket length `B`, which changes cuBLASLt `_scaled_mm` GEMM tiling and accumulation order across 32 decoder layers.
- **Default execution policy**: Because bucket padding introduces larger per-sample tail deltas under low-bit activations than BF16, active quantization (`effective_mode != "none"`) defaults to **unpadded eager execution (`cuda_graph="off"`)** unless the caller explicitly enables CUDA Graphs (`cuda_graph="lazy"` / `"auto"`, `--cuda-graph`, or `SENSENOVA_CUDA_GRAPH`). BF16 runs (`quantization="none"`, or `quantization="auto"` falling back to BF16) retain their existing CUDA Graph defaults (`lazy` in Python, `auto` in HTTP server). Callers prioritizing minimum short-sequence latency (**3.78×–6.11×** faster on `short_300`) can opt into CUDA Graph explicitly with full awareness of this padding trade-off.

## 3. Inference Latency, Memory Footprint & CUDA Graph Statistics

### 3.1 Full Evaluation Run (P50 Latency, Steady-State / Peak VRAM & CUDA Graph Hits)

| Mode | `short_300` P50 (ms) | `med_1500` P50 (ms) | `long_4000` P50 (ms) | `img_1` P50 (ms) | `img_4` P50 (ms) | Speedup vs `bf16_fast` (`short_300` / `long_4000`) | Steady VRAM (MiB) | Load Peak VRAM (MiB) | Quant Time (s) | Graph Hits / Fallbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` | 48.77 | 90.29 | 228.88 | 68.42 | 132.41 | 0.51× / 0.96× | 8,794.2 | 9,401.1 | — | 0 / 0 |
| `bf16_fast` | 25.08 | 93.27 | 220.14 | 44.87 | 134.67 | 1.00× / 1.00× | 8,882.2 | 9,490.0 | — | 324 / 7 |
| `fp8` | 15.71 | 57.74 | 139.14 | 34.76 | 100.44 | **1.60× / 1.58×** | **5,571.7** | 12,791.2 | 0.20 | 324 / 7 |
| `nvfp4_fp8down` | 11.01 | 40.55 | 101.31 | 30.51 | 87.04 | **2.28× / 2.17×** | **4,477.1** | 11,392.1 | 0.23 | 324 / 7 |
| `nvfp4` | 10.19 | 36.02 | 92.33 | 29.07 | 82.48 | **2.46× / 2.38×** | **4,183.8** | 10,953.8 | 0.24 | 324 / 7 |

- **CUDA Graph compatibility**: All quantized modes capture all 10 sequence buckets (`[192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]`) with identical `324` graph hits and `7` `seq_len_gt_max_bucket` eager fallbacks as `bf16_fast` (zero graph breaks).
- **Steady-state VRAM savings**: `fp8` reduces steady-state allocated GPU memory by **37.3%**, `nvfp4_fp8down` by **49.6%**, and `nvfp4` by **52.9%** relative to `bf16_fast`. (Transient load-peak VRAM is higher by ~1.5–3.3 GiB while converting loaded BF16 tensors in-place prior to freeing them.)
- **Zero-dependency `auto` check**: With `torchao` explicitly blocked, `quantization="auto"` selects `nvfp4_fp8down` on `sm_120`, coordinates `install_fast_prefill(..., fuse_ffn=False)` (`ffn_layers=0`, `norm_modules=64`), and completes inference cleanly.

### 3.2 Built-In Reproducible Validation Suite (`tests/benchmark_quantization.py`)

Measured on the same RTX 5090 (`sm_120`) using the repository's self-contained 9-item multi-task suite (11 probability questions across binary, multiple-choice, multi-label, ranking, and ordinal scoring, plus 1 synthetic bounding-box task):

| Mode | Active Quant | Top-1 vs `bf16_eager` | Prob MAE | Prob P95 | KL Mean | BBox L1 | `short_300` P50 / P95 (ms) | `med_1500` P50 / P95 (ms) | `long_4000` P50 / P95 (ms) | `img_1` P50 / P95 (ms) | Graph Hits | Cast Stress |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` | `none` | 100.00% | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 48.50 / 48.77 | 78.61 / 78.97 | 175.46 / 176.67 | 64.02 / 66.19 | 0 | N/A |
| `bf16_fast` | `none` | 100.00% | 0.00006 | 0.00020 | 0.00000 | 0.00028 | 24.61 / 24.76 | 76.91 / 77.28 | 199.87 / 200.08 | 40.03 / 40.54 | 52 | N/A |
| `fp8` | `fp8` | 100.00% | 0.00123 | 0.00813 | 0.00058 | 0.00088 | 15.30 / 15.33 | 44.37 / 44.59 | 134.15 / 134.70 | 27.02 / 27.05 | 52 | **PASS** |
| `nvfp4_fp8down` | `nvfp4_fp8down` | 100.00% | 0.00335 | 0.02305 | 0.00505 | 0.00458 | 10.66 / 10.67 | 30.68 / 30.79 | 100.27 / 100.74 | 23.64 / 23.75 | 52 | **PASS** |
| `nvfp4` | `nvfp4` | 100.00% | 0.00386 | 0.02719 | 0.01153 | 0.01133 | 9.88 / 9.90 | 26.00 / 26.09 | 93.79 / 94.66 | 23.75 / 23.77 | 52 | **PASS** |

## 4. Reproducing These Results

```bash
# 1. Pure-CPU unit, policy, cast-protection, and round-trip fidelity tests
python -m pytest tests/test_quantization.py -v

# 2. One-command GPU accuracy, calibration, latency, and cast-stress verification (no external datasets needed)
python tests/benchmark_quantization.py \
  --model ./models/SenseNova-Decision-4B \
  --modes bf16_eager,bf16_fast,fp8,nvfp4_fp8down,nvfp4 \
  --output quantization_benchmark.json

# 3. Evaluate on your own JSONL decision dataset
python tests/benchmark_quantization.py \
  --model ./models/SenseNova-Decision-4B \
  --modes bf16_eager,fp8,nvfp4_fp8down \
  --dataset ./my_eval_tasks.jsonl \
  --output custom_quantization_benchmark.json
```
