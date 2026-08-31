# 数据与训练管线

## 子集（7）

bench_press1/2/3、shoulder_press、squat1/2/3。每子集第一个排序后的 mp4 为 reference，其余为 actual → 理论 172 对。

## 流程

1. `scripts/prepare_training_data.py`：MediaPipe → 32 维特征 → DTW 伪标签 → `data/processed/`
2. `scripts/audit_dtw_labels.py`：抽检单调性
3. `scripts/train_alignment.py --model {lstm,tcn,transformer}`
4. `scripts/evaluate_loso.py`：leave-one-subset-out
5. `scripts/benchmark_latency.py`：延迟落盘

## 可恢复

`data/processed/progress.json` 记录每子集已完成 `sample_id`；默认 `--skip` 已存在文件。
