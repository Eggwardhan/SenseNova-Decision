# Blackwell (`sm_120`) NVFP4 与 FP8 量化实测报告

<div align="center">
  <strong>简体中文</strong>　/　<a href="nvfp4-quantization-report.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="safetensors-quickstart_CN.md">Safetensors 指南</a>　·　<a href="validation.md">示例验证</a>
</div>

本文汇总可选量化插件 `sensenova_decision.fast_runtime.quantization` 在 NVIDIA Blackwell（`sm_120`）硬件上的端到端精度、概率校准、视觉定位保真度、推理延迟、显存占用、CUDA Graph 兼容性及 `.bfloat16()` / `.to()` 抗退化压力测试实测结果。

## 1. 软硬件环境与评测口径

- **测试显卡**：NVIDIA GeForce RTX 5090（`sm_120`，32 GiB 显存，单卡独占实测）
- **软件栈**：PyTorch `2.10.0+cu128`、CUDA `12.8`、Triton `3.6.0`、Python `3.12`，**零 `torchao` 外部依赖**
- **测试权重**：`SenseNova-Decision-4B`（原版 `model.safetensors`，`profile="raw"`，未修改任何权重与 `config.json`）
- **严格独立基准**：以未启用加速与量化的 `bf16_eager`（`fast_kernels=False, cuda_graph="off", quantization="none"`）作为独立参考基线，所有优化与量化方案（`bf16_fast`、`fp8`、`nvfp4_fp8down`、`nvfp4`）均同时与 `bf16_eager` 及 `bf16_fast` 逐题比对。
- **量化覆盖与保护范围**：
  - **已量化（128 个融合解码层线性模块）**：32 层 MLP `gate_up_proj` + 32 层 MLP `down_proj` + 8 层全注意力 `qkv_proj` + 8 层 `o_proj` + 24 层 Gated DeltaNet `in_proj_qkvz` + 24 层 `out_proj`（量化前同源投影融合每次前向减少 **72 次 GEMM kernel 启动**，从 200 降至 128）。
  - **严格保护豁免（155 个跳过模块）**：词嵌入 `embed_tokens`、所有归一化层（含 FP32 `final_norm`）、GDN 门控 `in_proj_a`/`in_proj_b` 与 `conv1d`、视觉塔（默认保持 `bf16`，含 `merger`）以及全部五个 FP32 读出头（`lm_head`、`bbox_head`、`bbox_confidence_head`、`temporal_head`、`temporal_confidence_head`）。
  - `nvfp4_fp8down`（`sm_120` 下 `quantization="auto"` 默认选中）：96 个 `BlackwellNVFP4Linear` + 32 个 `DirectFP8Linear`（`mlp.down_proj`）。
  - **可扩展 SM Backend 注册架构（`sensenova_decision/fast_runtime/quantization/nvfp4.py`）**：通过 `resolve_nvfp4_backend(cc)` 动态路由（默认首批注册 `sm_120` 后端），后续新增其他 SM 架构只需调用 `register_nvfp4_backend(NVFP4BackendSpec(...))`，上层 `Predictor`、CLI、HTTP、`policy.py` 与 `fusion.py` 零改动；未注册 SM 自动安全回退至 `fp8`（`sm >= 8.9`）或 BF16（`none`）。

## 2. 精度、概率校准与视觉定位保真度实测

### 2.1 多题型决策评测集（231 题：多选 Choice n=139，二元 Noul n=74，评分 Score n=18）

| 方案 | 正确题数 / 231（Acc） | Brier | ECE | 相对 `bf16_eager` Top-1 一致率（翻转） | Prob MAE（vs `bf16_eager`） | Prob P95 | Prob Max | KL 均值 | 相对 `bf16_fast` Top-1 一致率 | Prob MAE（vs `bf16_fast`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` *(基准)* | 197/231 (85.28%) | 0.2267 | 0.0914 | 100.00% (0) | 0.00000 | 0.00000 | 0.00000 | 0.00000 | — | — |
| `bf16_fast` | 196/231 (84.85%) | 0.2264 | 0.1005 | 99.57% (1) | 0.00080 | 0.00479 | 0.03198 | 0.00005 | 100.00% | 0.00000 |
| `fp8` | 197/231 (85.28%) | 0.2311 | 0.0923 | 99.13% (2) | 0.00443 | 0.02886 | 0.17062 | 0.00173 | 98.70% | 0.00427 |
| `nvfp4_fp8down` | 199/231 (86.15%) | 0.2171 | 0.0764 | 96.10% (9) | 0.02274 | 0.10339 | 0.69715 | 0.04189 | 96.54% | 0.02269 |
| `nvfp4` | 196/231 (84.85%) | 0.2280 | 0.0946 | 95.67% (10) | 0.02524 | 0.13525 | 0.86519 | 0.05772 | 96.10% | 0.02518 |

> **口径说明**：`nvfp4_fp8down` 在 231 题上多对 2–3 题属于小样本统计波动，而非量化精度反超 BF16。相比全 NVFP4，将 `mlp.down_proj` 保持在 FP8（`nvfp4_fp8down`）显著收敛了尾部概率漂移（`Prob Max` `0.865 -> 0.697`、`Prob P95` `0.135 -> 0.103`、`KL 均值` `0.0577 -> 0.0419`）。若业务要求极高概率一致性，推荐选用 `fp8`（相对 `bf16_eager` `Prob MAE 0.00443`、`KL 0.00173`、Top-1 一致率 `99.13%`）。

### 2.2 分题型拆解（相对独立 `bf16_eager`）

| 方案 | `choice`（n=139）：Acc / Top-1 / Prob MAE / KL | `noul`（n=74）：Acc / Top-1 / Prob MAE / KL | `score`（n=18）：Acc / Top-1 / Prob MAE / KL |
| :--- | :---: | :---: | :---: |
| `bf16_eager` | 86.33% / 100.00% / 0.00000 / 0.00000 | 83.78% / 100.00% / 0.00000 / 0.00000 | 83.33% / 100.00% / 0.00000 / 0.00000 |
| `bf16_fast` | 86.33% / 100.00% / 0.00066 / 0.00006 | 82.43% / 98.65% / 0.00117 / 0.00003 | 83.33% / 100.00% / 0.00126 / 0.00009 |
| `fp8` | 86.33% / 98.56% / 0.00391 / 0.00224 | 83.78% / 100.00% / 0.00644 / 0.00089 | 83.33% / 100.00% / 0.00485 / 0.00131 |
| `nvfp4_fp8down` | 87.77% / 96.40% / 0.02052 / 0.05591 | 83.78% / 97.30% / 0.03070 / 0.01851 | 83.33% / 88.89% / 0.02564 / 0.02976 |
| `nvfp4` | 86.33% / 94.96% / 0.02518 / 0.08105 | 82.43% / 98.65% / 0.02526 / 0.01577 | 83.33% / 88.89% / 0.02571 / 0.05005 |

### 2.3 视觉边界框定位评测（50 张分层图像）与量化后 `.bfloat16()` / `.to()` 抗退化压测

| 方案 | BBox mIoU | IoU@0.5 | 相对 `bf16_eager` 框坐标 L1 | 相对 `bf16_eager` 置信度 MAE | 量化后 `.bfloat16()` / `.to()` 保护压测 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` | 0.7795 | 86.0% | 0.00000 | 0.00000 | N/A |
| `bf16_fast` | 0.7795 | 86.0% | 0.00020 | 0.00154 | N/A |
| `fp8` | 0.7791 | 84.0% | 0.00161 | 0.00878 | **PASS**（5/5 读出头 + `final_norm` 保持 FP32，输出差 `0.0`） |
| `nvfp4_fp8down` | 0.7662 | 84.0% | 0.00412 | 0.02936 | **PASS**（5/5 读出头 + `final_norm` 保持 FP32，输出差 `0.0`） |
| `nvfp4` | 0.7695 | 82.0% | 0.00610 | 0.03672 | **PASS**（5/5 读出头 + `final_norm` 保持 FP32，输出差 `0.0`） |

## 3. 推理延迟、显存占用与 CUDA Graph 实测

### 3.1 完整评测链路（P50 延迟、稳态/峰值显存与 CUDA Graph 统计）

| 方案 | `short_300` P50 (ms) | `med_1500` P50 (ms) | `long_4000` P50 (ms) | `img_1` P50 (ms) | `img_4` P50 (ms) | 相对 `bf16_fast` 加速比（短 / 长） | 稳态显存 (MiB) | 加载峰值显存 (MiB) | 量化耗时 (s) | Graph 命中 / 回退 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` | 48.77 | 90.29 | 228.88 | 68.42 | 132.41 | 0.51× / 0.96× | 8,794.2 | 9,401.1 | — | 0 / 0 |
| `bf16_fast` | 25.08 | 93.27 | 220.14 | 44.87 | 134.67 | 1.00× / 1.00× | 8,882.2 | 9,490.0 | — | 324 / 7 |
| `fp8` | 15.71 | 57.74 | 139.14 | 34.76 | 100.44 | **1.60× / 1.58×** | **5,571.7** | 12,791.2 | 0.20 | 324 / 7 |
| `nvfp4_fp8down` | 11.01 | 40.55 | 101.31 | 30.51 | 87.04 | **2.28× / 2.17×** | **4,477.1** | 11,392.1 | 0.23 | 324 / 7 |
| `nvfp4` | 10.19 | 36.02 | 92.33 | 29.07 | 82.48 | **2.46× / 2.38×** | **4,183.8** | 10,953.8 | 0.24 | 324 / 7 |

- **CUDA Graph 零退化**：全部量化模式均成功捕获全部 10 个序列分桶（`[192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]`），`graph_hits=324` 与 `eager_fallbacks=7`（均为 `seq_len_gt_max_bucket`）与 `bf16_fast` 完全一致。
- **稳态显存收益**：相对 `bf16_fast`，稳态分配显存分别降低 **37.3%**（`fp8`）、**49.6%**（`nvfp4_fp8down`）与 **52.9%**（`nvfp4`）。初始化原地转换阶段会产生约 1.5–3.3 GiB 短暂峰值，转换完成后立即释放。
- **零 `torchao` 自动模式验证**：在显式屏蔽 `torchao` 导入的环境下，`quantization="auto"` 在 `sm_120` 上正确自动选中 `nvfp4_fp8down`，并向 `install_fast_prefill` 传递 `fuse_ffn=False`（`ffn_layers=0`, `norm_modules=64`）。

### 3.2 仓库内置可复现多题型验证套件实测（`tests/benchmark_quantization.py`）

在同一张 RTX 5090（`sm_120`）上直接运行仓库内置 9 题多任务套件（覆盖二元、多选、多标签、排序、量表评分共 11 个概率子问及 1 个内置合成图像边界框任务）：

| 方案 | 生效模式 | 相对 `bf16_eager` Top-1 | Prob MAE | Prob P95 | KL 均值 | BBox L1 | `short_300` P50 / P95 (ms) | `med_1500` P50 / P95 (ms) | `long_4000` P50 / P95 (ms) | `img_1` P50 / P95 (ms) | Graph 命中 | 抗退化压测 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_eager` | `none` | 100.00% | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 47.30 / 47.45 | 79.28 / 79.36 | 176.74 / 177.45 | 61.94 / 62.20 | 0 | N/A |
| `bf16_fast` | `none` | 100.00% | 0.00006 | 0.00020 | 0.00000 | 0.00028 | 24.81 / 25.02 | 77.74 / 78.17 | 200.26 / 200.96 | 38.14 / 38.20 | 52 | N/A |
| `fp8` | `fp8` | 100.00% | 0.00123 | 0.00813 | 0.00058 | 0.00088 | 15.47 / 15.52 | 44.68 / 44.88 | 134.74 / 135.24 | 28.00 / 28.03 | 52 | **PASS** |
| `nvfp4_fp8down` | `nvfp4_fp8down` | 100.00% | 0.00335 | 0.02305 | 0.00505 | 0.00458 | 10.77 / 10.78 | 31.29 / 32.63 | 101.27 / 101.45 | 23.76 / 24.18 | 52 | **PASS** |
| `nvfp4` | `nvfp4` | 100.00% | 0.00386 | 0.02719 | 0.01153 | 0.01133 | 9.95 / 9.97 | 26.25 / 26.38 | 94.45 / 94.65 | 23.53 / 23.56 | 52 | **PASS** |

## 4. 一键复现命令

```bash
# 1. 纯 CPU 单元测试（策略保护、_apply() 防误转、非 sm_120 降级与量化往返数值保真）
python -m pytest tests/test_quantization.py -v

# 2. 零外部数据集依赖的一键 GPU 精度、校准、延迟与抗退化压测
python tests/benchmark_quantization.py \
  --model ./models/SenseNova-Decision-4B \
  --modes bf16_eager,bf16_fast,fp8,nvfp4_fp8down,nvfp4 \
  --output quantization_benchmark.json

# 3. 接入自定义 JSONL 评测集运行量化对比
python tests/benchmark_quantization.py \
  --model ./models/SenseNova-Decision-4B \
  --modes bf16_eager,fp8,nvfp4_fp8down \
  --dataset ./my_eval_tasks.jsonl \
  --output custom_quantization_benchmark.json
```
