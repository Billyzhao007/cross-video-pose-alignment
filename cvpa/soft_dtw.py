"""Soft-DTW（可微对齐代价）与相关损失。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pairwise_l2_sq(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x: (B, N, D), y: (B, M, D) → (B, N, M) 平方欧氏距离。"""
    x2 = (x**2).sum(-1, keepdim=True)  # (B, N, 1)
    y2 = (y**2).sum(-1).unsqueeze(1)  # (B, 1, M)
    xy = torch.bmm(x, y.transpose(1, 2))
    return torch.clamp(x2 + y2 - 2 * xy, min=0.0)


def softmin(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, gamma: float) -> torch.Tensor:
    """对三个值做 soft-min。"""
    stacked = torch.stack([a, b, c], dim=-1)
    return -gamma * torch.logsumexp(-stacked / gamma, dim=-1)


def soft_dtw(x: torch.Tensor, y: torch.Tensor, gamma: float = 0.1) -> torch.Tensor:
    """批处理 Soft-DTW。

    Args:
        x: (B, N, D)
        y: (B, M, D)
        gamma: 平滑温度

    Returns:
        (B,) Soft-DTW 代价
    """
    bsz, n, _ = x.shape
    m = y.shape[1]
    dist = pairwise_l2_sq(x, y)  # (B, N, M)

    # R[i,j] = d[i,j] + softmin(R[i-1,j], R[i,j-1], R[i-1,j-1])
    r = dist.new_full((bsz, n + 1, m + 1), float("inf"))
    r[:, 0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            r[:, i, j] = dist[:, i - 1, j - 1] + softmin(
                r[:, i - 1, j],
                r[:, i, j - 1],
                r[:, i - 1, j - 1],
                gamma,
            )

    return r[:, n, m]


def soft_dtw_loss(
    actual: torch.Tensor,
    ref: torch.Tensor,
    alignment_norm: torch.Tensor,
    actual_lens: torch.Tensor,
    ref_lens: torch.Tensor,
    gamma: float = 0.1,
) -> torch.Tensor:
    """用预测的归一化对齐位置对 ref 做可微采样，再与 actual 算 Soft-DTW。

    alignment_norm: (B, T) ∈ [0,1]，相对 ref 长度。
    """
    bsz, t_max, dim = actual.shape
    losses = []
    for i in range(bsz):
        a_len = int(actual_lens[i].item())
        r_len = int(ref_lens[i].item())
        if a_len < 2 or r_len < 2:
            continue
        a = actual[i : i + 1, :a_len]  # (1, a_len, D)
        r = ref[i : i + 1, :r_len]
        # 可微索引：grid_sample 式线性插值
        pos = alignment_norm[i, :a_len].clamp(0, 1)  # (a_len,)
        # 1D 线性插值采样 ref
        idx = pos * (r_len - 1)
        idx0 = idx.floor().long().clamp(0, r_len - 1)
        idx1 = (idx0 + 1).clamp(0, r_len - 1)
        w = (idx - idx0.float()).unsqueeze(-1)
        r_seq = r[0]  # (r_len, D)
        warped = (1 - w) * r_seq[idx0] + w * r_seq[idx1]  # (a_len, D)
        warped = warped.unsqueeze(0)
        losses.append(soft_dtw(a, warped, gamma=gamma).mean())

    if not losses:
        return actual.new_zeros(())
    return torch.stack(losses).mean()


def masked_mse(
    pred: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """仅对有效长度计算 MSE。"""
    loss = pred.new_zeros(())
    count = 0
    for i, length in enumerate(lengths):
        L = int(length.item())
        if L <= 0:
            continue
        loss = loss + F.mse_loss(pred[i, :L], target[i, :L])
        count += 1
    if count == 0:
        return pred.new_zeros(())
    return loss / count
