"""评测指标：帧级 MAE、单调性违反率、相对 DTW。"""

from __future__ import annotations

import numpy as np

from cvpa.dtw import dtw_distance, monotonicity_violation_rate


def frame_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """帧索引平均绝对误差。"""
    n = min(len(pred), len(target))
    if n == 0:
        return float("nan")
    return float(np.mean(np.abs(pred[:n].astype(np.float64) - target[:n].astype(np.float64))))


def evaluate_alignment(
    pred_alignment: np.ndarray,
    target_alignment: np.ndarray,
    actual_features: np.ndarray | None = None,
    ref_features: np.ndarray | None = None,
) -> dict[str, float]:
    """汇总单样本指标。"""
    mae = frame_mae(pred_alignment, target_alignment)
    mono = monotonicity_violation_rate(pred_alignment)
    out: dict[str, float] = {
        "frame_mae": mae,
        "monotonicity_violation_rate": mono,
    }
    if actual_features is not None and ref_features is not None and len(pred_alignment) > 0:
        # 按预测对齐重排后的特征与 ref 路径代价的粗略代理：用 pred 索引取 ref
        ref_len = len(ref_features)
        idx = np.clip(pred_alignment.astype(np.int64), 0, max(ref_len - 1, 0))
        warped = ref_features[idx]
        n = min(len(warped), len(actual_features))
        out["warped_mse"] = float(np.mean((warped[:n] - actual_features[:n]) ** 2))
        dtw_d, _ = dtw_distance(actual_features[:n], ref_features)
        out["dtw_distance"] = dtw_d
    return out
