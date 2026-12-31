# Blackwell (`sm_120`) NVFP4 与 FP8 量化实测报告

<div align="center">
  <strong>简体中文</strong>　/　<a href="nvfp4-quantization-report.md">English</a>
  <br>
  <a href="../README_CN.md">项目首页</a>　·　<a href="safetensors-quickstart_CN.md">Safetensors 指南</a>　·　<a href="validation.md">示例验证</a>
</div>

本文汇总可选量化插件 `sensenova_decision.fast_runtime.quantization` 在 NVIDIA Blackwell（`sm_120`）硬件上的端到端精度、概率校准、视觉定位保真度、推理延迟、显存占用、CUDA Graph 兼容性及 `.bfloat16()` / `.to()` 抗退化压力测试实测结果。

## 1. 软硬件环境与评测口径

- **测试显卡与驱动**：NVIDIA GeForce RTX 5090（`sm_120`，32 GiB 显存，NVIDIA Driver `595.58.03`，单卡独占实测）
- **精确依赖版本清单**：
  - Python `3.12.3`、PyTorch `2.10.0+cu128`、CUDA `12.8`、cuDNN `91002`（`9.10.2`）、Triton `3.6.0`
  - `transformers` `5.13.1`、`accelerate` 未安装、`safetensors` `0.8.0`、`Pillow` `13.0.0`
  - `flash-linear-attention`（`fla`）`0.6.2`、`causal-conv1d` `1.6.2.post1`，**零 `torchao` 外部依赖**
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

### 2.4 同量化模式 Eager（`cuda_graph="off"`）vs CUDA Graph（`cuda_graph="lazy"`）输出一致性与延迟对照

为将 CUDA Graph 分桶填充与重放的影响从量化本身剥离，本节在**完全相同的输入**（231 题决策评测集 + 50 张边界框图像 + 5 项延迟基准）与**相同的量化模式**下，对比 `fast_kernels=True` 时 `cuda_graph="off"`（Eager）与 `cuda_graph="lazy"`（CUDA Graph 生效，`324` 次 Graph 命中 / `7` 次超长回退）：

| 方案（`fast_kernels=True`） | 231 题 Acc（Eager -> Graph） | Top-1 一致率（翻转） | Prob MAE | Prob P95 | Prob Max | KL 均值 | 50 题 BBox mIoU（Eager -> Graph） | 50 题 BBox IoU@0.5（Eager -> Graph） | 框坐标 L1（Graph vs Eager） | 置信度 MAE（Graph vs Eager） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_fast`（`none`） | 85.28% -> 84.85% | 99.57% (1) | 0.00070 | 0.00426 | 0.01619 | 0.00003 | 0.7803 -> 0.7795 | 86.0% -> 86.0% | 0.00024 | 0.00159 |
| `fp8` | 84.85% -> 85.28% | 98.70% (3) | 0.00507 | 0.02904 | 0.37562 | 0.00299 | 0.7810 -> 0.7791 | 84.0% -> 84.0% | 0.00091 | 0.00443 |
| `nvfp4_fp8down` | 84.42% -> 86.15% | 97.84% (5) | 0.01374 | 0.08114 | 0.49117 | 0.01528 | 0.7629 -> 0.7662 | 80.0% -> 84.0% | 0.00407 | 0.01679 |
| `nvfp4` | 86.15% -> 84.85% | 96.54% (8) | 0.01670 | 0.10122 | 0.74970 | 0.02212 | 0.7326 -> 0.7695 | 80.0% -> 82.0% | 0.00545 | 0.02068 |

| 方案（`fast_kernels=True`） | `short_300` P50 Eager -> Graph（加速比） | `med_1500` P50 Eager -> Graph（加速比） | `long_4000` P50 Eager -> Graph（加速比） | `img_1` P50 Eager -> Graph（加速比） | `img_4` P50 Eager -> Graph（加速比） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16_fast`（`none`） | 45.91 -> 25.27 ms（**1.82×**） | 82.24 -> 93.45 ms（0.88×） | 218.40 -> 220.82 ms（0.99×） | 64.17 -> 44.82 ms（**1.43×**） | 123.07 -> 135.46 ms（0.91×） |
| `fp8` | 59.67 -> 15.79 ms（**3.78×**） | 63.04 -> 57.95 ms（1.09×） | 138.84 -> 139.21 ms（1.00×） | 78.33 -> 35.58 ms（**2.20×**） | 116.29 -> 101.72 ms（1.14×） |
| `nvfp4_fp8down` | 63.31 -> 10.94 ms（**5.79×**） | 66.55 -> 40.28 ms（**1.65×**） | 100.38 -> 100.52 ms（1.00×） | 82.37 -> 29.98 ms（**2.75×**） | 120.41 -> 87.17 ms（**1.38×**） |
| `nvfp4` | 61.72 -> 10.11 ms（**6.11×**） | 64.63 -> 35.75 ms（**1.81×**） | 92.19 -> 91.74 ms（1.00×） | 80.08 -> 29.31 ms（**2.73×**） | 118.90 -> 82.38 ms（**1.44×**） |

> **关键结论**：在中短序列下，分桶 CUDA Graph 彻底消除了量化线性层的 Python/Triton 启动开销，相对同模式 Eager 带来 **3.78×–6.11×**（`short_300`）与 **2.20×–2.75×**（`img_1`）延迟加速；在计算受限的 `long_4000` 场景下与 Eager 持平（`1.00×`）。实机 CUDA 验证同时确认：在已启用 prefill 优化或 CUDA Graph 后（无论传入根模型还是内部子模块），调用 `apply_quantization` / `fuse_decision_model_projections` 均会立即 fail-closed 拒绝，且原 `Predictor` 保持零输出漂移（`0.0`）与正常 Graph 命中。

### 2.5 根因拆解：无填充 Eager vs 同桶填充 Eager vs CUDA Graph 重放与交替 A/B/A 诊断

为严格验证 CUDA Graph 重放是否存在跨请求状态泄漏，或 Eager 与 Graph 的差异是否完全源自序列分桶填充，在**同一个已量化模型实例**上对全部 231 题（`231/231` 全部落入 9 个分桶 `[256..4096]`，`0` 回退）依次执行三种路径，并在实机 CUDA Graph 重放下执行交替 `A / B / A`（同桶配对、跨桶配对以及 Top-12 最大漂移/翻转样本的正序 vs 逆序重放）：

| 方案 | 对比口径（同一量化模型实例） | 翻转数（231） | Prob MAE | Prob P95 | Prob Max | KL 均值 | 逐位零误差题数（`diff == 0`） | 交替 `A/B/A` 与乱序 `max_abs_diff` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nvfp4` | `padded_eager` vs `unpadded_eager` | 8 | 0.016701 | 0.101216 | 0.749701 | 0.022122 | 0 / 231 | — |
| `nvfp4` | **`graph_replay` vs `padded_eager`** | **0** | **0.000000** | **0.000000** | **0.000000** | **0.000000** | **231 / 231** | **0.00000000**（14 同桶 / 4 跨桶 / 12 逆序） |
| `nvfp4_fp8down` | `padded_eager` vs `unpadded_eager` | 5 | 0.013739 | 0.081140 | 0.491171 | 0.015283 | 0 / 231 | — |
| `nvfp4_fp8down` | **`graph_replay` vs `padded_eager`** | **0** | **0.000000** | **0.000000** | **0.000000** | **0.000000** | **231 / 231** | **0.00000000**（13 同桶 / 4 跨桶 / 12 逆序） |
| `fp8` | `padded_eager` vs `unpadded_eager` | 3 | 0.005072 | 0.029044 | 0.375619 | 0.002989 | 0 / 231 | — |
| `fp8` | **`graph_replay` vs `padded_eager`** | **0** | **0.000000** | **0.000000** | **0.000000** | **0.000000** | **231 / 231** | **0.00000000**（14 同桶 / 4 跨桶 / 12 逆序） |

- **CUDA Graph 重放零漂移、零状态泄漏**：在全部 3 档量化模式（共 `693/693` 次推理）下，真实 CUDA Graph 重放与同桶填充 Eager **逐位完全一致**（`0` 翻转、`0.000000` MAE/P95/Max/KL）；所有同桶、跨桶及正序/逆序交替 `A / B / A` 测试的 `max_abs_diff` 均为 `0.00000000`。
- **差异 100% 源自序列分桶填充**：无填充 Eager 与 CUDA Graph 之间的全部数值差异均来自序列长度 `M` 填充至桶长度 `B` 后改变了 cuBLASLt `_scaled_mm` 的 GEMM 分块与归约累加顺序。
- **首发默认执行策略**：考虑到低比特激活下分桶填充带来的单题尾部扰动大于 BF16，当量化实际生效（`effective_mode != "none"`）时，`Predictor`、`load_model` 与 `serve_sensenova_decision.py` **默认走无填充 Eager（`cuda_graph="off"`）**，仅在调用方显式指定（`cuda_graph="lazy"` / `"auto"`、`--cuda-graph` 或 `SENSENOVA_CUDA_GRAPH`）时启用 CUDA Graph；BF16 模式（`quantization="none"` 或 `quantization="auto"` 回退至 BF16）完全保留原有 CUDA Graph 默认行为（Python `lazy` / HTTP `auto`）。对短序列延迟极度敏感的场景（`short_300` 可获 **3.78×–6.11×** 加速）可在充分知悉分桶填充权衡的前提下显式开启 CUDA Graph。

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
| `bf16_eager` | `none` | 100.00% | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 48.50 / 48.77 | 78.61 / 78.97 | 175.46 / 176.67 | 64.02 / 66.19 | 0 | N/A |
| `bf16_fast` | `none` | 100.00% | 0.00006 | 0.00020 | 0.00000 | 0.00028 | 24.61 / 24.76 | 76.91 / 77.28 | 199.87 / 200.08 | 40.03 / 40.54 | 52 | N/A |
| `fp8` | `fp8` | 100.00% | 0.00123 | 0.00813 | 0.00058 | 0.00088 | 15.30 / 15.33 | 44.37 / 44.59 | 134.15 / 134.70 | 27.02 / 27.05 | 52 | **PASS** |
| `nvfp4_fp8down` | `nvfp4_fp8down` | 100.00% | 0.00335 | 0.02305 | 0.00505 | 0.00458 | 10.66 / 10.67 | 30.68 / 30.79 | 100.27 / 100.74 | 23.64 / 23.75 | 52 | **PASS** |
| `nvfp4` | `nvfp4` | 100.00% | 0.00386 | 0.02719 | 0.01153 | 0.01133 | 9.88 / 9.90 | 26.00 / 26.09 | 93.79 / 94.66 | 23.75 / 23.77 | 52 | **PASS** |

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
