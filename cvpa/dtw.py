"""DTW 对齐与伪标签质检。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def dtw_distance(seq1: np.ndarray, seq2: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """欧氏距离下的全局 DTW，返回距离与路径 (i in seq1, j in seq2)。"""
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0:
        return float("inf"), []

    dist_matrix = cdist(seq1, seq2, metric="euclidean")
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = dist_matrix[i - 1, j - 1]
            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i - 1, j],
                dtw_matrix[i, j - 1],
                dtw_matrix[i - 1, j - 1],
            )

    path: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        if i == 1:
            j -= 1
        elif j == 1:
            i -= 1
        else:
            candidates = (
                (dtw_matrix[i - 1, j], i - 1, j),
                (dtw_matrix[i, j - 1], i, j - 1),
                (dtw_matrix[i - 1, j - 1], i - 1, j - 1),
            )
            _, i, j = min(candidates, key=lambda t: t[0])

    path.reverse()
    return float(dtw_matrix[n, m]), path


def path_to_alignment_vector(path: list[tuple[int, int]], actual_len: int) -> np.ndarray:
    """将 DTW 路径转为 actual 帧 → ref 帧索引向量。"""
    alignment = np.zeros(actual_len, dtype=np.int64)
    for actual_idx, ref_idx in path:
        if 0 <= actual_idx < actual_len:
            alignment[actual_idx] = ref_idx
    # 填补未覆盖帧（取前向最近）
    last = 0
    for i in range(actual_len):
        if any(p[0] == i for p in path):
            last = int(alignment[i])
        else:
            alignment[i] = last
    return alignment


def align_features(
    actual_features: np.ndarray, ref_features: np.ndarray
) -> tuple[float, np.ndarray]:
    """对 actual→ref 做 DTW，返回距离与对齐向量。"""
    distance, path = dtw_distance(actual_features, ref_features)
    alignment = path_to_alignment_vector(path, len(actual_features))
    return distance, alignment


def monotonicity_violation_rate(alignment: np.ndarray) -> float:
    """对齐向量非单调（后帧映射到更早 ref）的比例。"""
    if len(alignment) < 2:
        return 0.0
    diffs = np.diff(alignment.astype(np.int64))
    violations = int(np.sum(diffs < 0))
    return violations / max(len(diffs), 1)


def enforce_monotonic(alignment: np.ndarray) -> np.ndarray:
    """前向最大累积，强制非降单调。"""
    out = alignment.astype(np.int64).copy()
    for i in range(1, len(out)):
        if out[i] < out[i - 1]:
            out[i] = out[i - 1]
    return out
