"""设备选择：优先 CUDA，其次 Apple MPS，否则 CPU。"""

from __future__ import annotations

import torch


def get_device(prefer: str | None = None) -> torch.device:
    """返回可用的 torch.device。

    prefer: 可选 'cuda' | 'mps' | 'cpu'，若不可用则回退。
    """
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
