# Cross-Video Pose Alignment

跨视频健身动作骨架**时间对齐**：MediaPipe 特征 → DTW 伪标签 → LSTM / TCN / Transformer（可选 Soft-DTW）对比，leave-one-subset-out 评测。

源自 VideoGYM（重新实现）。**分支与目录布局**见 [docs/REPO_LAYOUT.md](docs/REPO_LAYOUT.md)（GitHub `main` = 本目录，`legacy` = `../VideoGYM-legacy`）。

## Claims

| Claim | 复现命令 | 结果文件 |
|---|---|---|
| 缺失帧特征维为 32（非旧 bug 的 20） | `uv run pytest tests/test_features.py -q` | pytest |
| 设备选择支持 MPS | `uv run pytest tests/test_device.py -q` | pytest |
| 训练数据覆盖进度（7 子集 / 172 对） | `uv run python scripts/report_progress.py` | [`data/processed/global_index.json`](data/processed/global_index.json)、[`results/claims/data_prepare_status.json`](results/claims/data_prepare_status.json) |
| DTW 伪标签单调性抽检 | `uv run python scripts/audit_dtw_labels.py` | [`results/claims/dtw_label_audit.json`](results/claims/dtw_label_audit.json) |
| LOSO 对齐评测（帧 MAE / 单调性 / DTW） | `uv run python scripts/evaluate_loso.py --epochs 10` | [`results/claims/loso.json`](results/claims/loso.json) |
| 延迟真测（perf_counter，非论文旧数字） | `uv run python scripts/benchmark_latency.py --skip-mediapipe` | [`results/claims/latency_benchmark.json`](results/claims/latency_benchmark.json) |
| 动作分类器 94.48% | **不可复现**（队友数据路径 / 无 Fit3D） | [`docs/classifier_unreproducible.md`](docs/classifier_unreproducible.md) |
| 教练 VLM 反馈 | mockup 已剥离；真调用需 key | [`demos/mockup/`](demos/mockup/)、[`demos/vlm_coach.py`](demos/vlm_coach.py) |

### 已验证结果（落盘于 `results/claims/`）

**数据 prepare**：172/172 对，7 子集（[`data_prepare_status.json`](results/claims/data_prepare_status.json)）。

**LOSO**（device=mps，172 样本，7 folds，10 epochs；[`loso.json`](results/claims/loso.json)）：

| 模型 | mean_frame_mae | mean_monotonicity_violation_rate |
|---|---:|---:|
| LSTM | 9.623 | 0.0156 |
| TCN | 9.347 | 0.0158 |
| Transformer | **7.077** | **0.0058** |

**延迟**（MPS，`seq_len=120`；[`latency_benchmark.json`](results/claims/latency_benchmark.json)）：

| 方法 | mean_ms |
|---|---:|
| LSTM | 9.72 |
| TCN | 3.91 |
| Transformer | 7.78 |
| 经典 DTW | 5.43 |

> 旧论文中的 29.3 ms vs 724.6 ms、分类器 94.48%、硬编码 Qwen 文案**均不作为本仓库 claim**。

## 快速开始

```bash
cd cross-video-pose-alignment
# 确认 data/raw/data0 与 models/pose_landmarker.task 的 symlink（见 data/README.md）
uv sync --group dev
uv run ruff check cvpa scripts tests
uv run pytest
uv run python scripts/benchmark_latency.py
```

无本地视频时：

```bash
uv run python scripts/make_synthetic_processed.py
uv run python scripts/train_alignment.py --model tcn --epochs 5 --soft-dtw-weight 0.01
uv run python scripts/evaluate_loso.py --epochs 3
```

全量数据（可中断恢复，进度在 `data/processed/progress.json`）：

```bash
uv run python scripts/prepare_training_data.py
# 后台示例：
# nohup uv run python scripts/prepare_training_data.py > results/prepare.log 2>&1 &
```

## 相对旧 VideoGYM 的修复

1. **`zeros(20)` → `FEATURE_DIM=32`**：缺失姿态帧与有效帧维度一致。
2. **设备**：`cuda` → `mps` → `cpu`（M3 可用 MPS）。
3. **数据**：7 子集全量管线 + 进度恢复；视频 symlink 不翻倍磁盘。
4. **模型**：TCN / Transformer + 可选 Soft-DTW，对比双 LSTM。
5. **评测**：leave-one-subset-out。
6. **诚实**：延迟重测；VLM mockup 剥离；分类器标不可复现。

## 目录

```text
cvpa/                 # 特征、DTW、模型、指标
scripts/              # 数据 / 训练 / LOSO / benchmark
data/raw/data0        # symlink → 旧仓视频
data/processed/       # 特征与伪标签（可恢复）
demos/mockup/         # 硬编码 UI 文案（非主线）
demos/vlm_coach.py    # 可选真实 GLM-4V
docs/                 # REPO_LAYOUT、不可复现声明等
results/claims/       # claim 落盘
```

## 许可

代码以研究复现为目的开源；视频数据版权归原采集方，不随本仓分发。
