# cross-video-pose-alignment 索引

## 项目概览

跨视频骨架时间对齐新仓库（Phase 2 VideoGYM 重做）。旧仓 `misc/VideoGYM` 只读；视频经 `data/raw/data0` symlink 引用。

## 文档登记

| 路径 | 说明 |
|---|---|
| [README.md](../README.md) | Claims + 复现命令 |
| [data/README.md](../data/README.md) | 数据 symlink / 放置方式 |
| [docs/classifier_unreproducible.md](../docs/classifier_unreproducible.md) | 分类器 94.48% 不可复现 |
| [docs/honesty.md](../docs/honesty.md) | 假数字处理清单 |
| `.agentdocs/backend/pipeline.md` | 数据与训练管线约定 |
| `.agentdocs/workflow/` | 进行中任务 |

## 关键约束

- **FEATURE_DIM = 32**（16 关节 × xy）；禁止再写 `zeros(20)`
- 设备：`cvpa.device.get_device()`，必须支持 MPS
- 不下载 Fit3D 全量；分类器不进主线 claim
- 不打印 API key；VLM 无 key 时失败，不回退硬编码假装成功
- 不修改计划文件与旧 VideoGYM 内容
- `data/processed/progress.json` 支持中断恢复
- 每条对外数字必须挂 `results/claims/*.json`
