# 动作分类器：不可复现声明

旧 VideoGYM 仓库中的 ResNet50 动作分类器声称准确率 **94.48%**。

## 为何不可复现

| 项 | 现状 |
|---|---|
| 训练数据 | `classifier/src/config.py` 指向 `<original team dataset path>`（Fit3D + Kaggle Workout） |
| 本机 | **无** Fit3D / Kaggle 全量数据 |
| 权重 | `best_model.pth` 约 96MB；全量 backbone 重训需 GPU |
| 磁盘 | 本机剩余空间不足以下载 Fit3D 全量（计划明确禁止） |

## 本仓库立场

- **不**将 94.48% 写入 README claim 表。
- 分类器代码**不迁入**本仓库主线；对齐模型是本仓库核心贡献。
- 标注为：**队友贡献 / 外部路径数据不可得 / 当前环境不可复现**。
- 若将来有 GPU + 合法 Fit3D 访问，可另开实验分支重训，并以新数字替换本声明。

## 复现命令（故意为空）

无。任何声称复现旧分类器数字的命令均属无效。
