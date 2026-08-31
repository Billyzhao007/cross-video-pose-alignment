"""设备选择。"""

from __future__ import annotations

import torch
from cvpa.device import get_device


def test_get_device_returns_torch_device():
    d = get_device()
    assert isinstance(d, torch.device)
    assert d.type in {"cpu", "cuda", "mps"}


def test_prefer_cpu():
    assert get_device("cpu").type == "cpu"
