# 数据放置说明

## 视频（约 888MB，勿复制翻倍）

本仓库默认使用 symlink：

```text
data/raw/data0 -> ../../VideoGYM/data0
```

若 symlink 在你机器上不可用，请手动：

```bash
# 方案 A：重新建 symlink（推荐）
ln -sfn /绝对路径/VideoGYM/data0 data/raw/data0

# 方案 B：仅复制极小子集做冒烟（例如 2 个 mp4）到 data/raw/data0_mini/
```

**不要**把 `*.mp4` 提交进 git。`.gitignore` 已忽略 `data/raw/**` 下的大文件；`data/processed/` 中的特征可按体积选择是否跟踪（默认忽略 `*.npy`）。

## MediaPipe 模型

```text
models/pose_landmarker.task -> ../../VideoGYM/models/pose_landmarker.task
```

或自行从 MediaPipe 官方下载同名 `.task` 放到 `models/`。

- **MediaPipe**：锁定 `mediapipe==0.10.21`（1.x 在本机 M3 会 native abort；0.10.21 + CPU delegate 可跑）。

```bash
uv run python scripts/prepare_training_data.py
# 进度：data/processed/progress.json（可中断恢复）
# 索引：data/processed/global_index.json
```

无视频时可用合成数据跑通训练管线：

```bash
uv run python scripts/make_synthetic_processed.py
```
