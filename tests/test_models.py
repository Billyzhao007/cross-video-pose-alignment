"""模型前向与 Soft-DTW。"""

from __future__ import annotations

import torch
from cvpa import FEATURE_DIM
from cvpa.models import build_model
from cvpa.soft_dtw import masked_mse, soft_dtw


def test_models_forward_shape():
    b, t, d = 2, 16, FEATURE_DIM
    actual = torch.randn(b, t, d)
    ref = torch.randn(b, t, d)
    for name in ("lstm", "tcn", "transformer"):
        model = build_model(name, d, hidden_dim=32)
        if name == "transformer":
            model = build_model(name, d, hidden_dim=32, nhead=4, num_layers=1)
        out = model(actual, ref)
        assert out.shape == (b, t)
        assert torch.isfinite(out).all()


def test_soft_dtw_scalar():
    x = torch.randn(1, 8, 4)
    y = torch.randn(1, 10, 4)
    loss = soft_dtw(x, y, gamma=0.1)
    assert loss.shape == (1,)
    assert torch.isfinite(loss).all()


def test_masked_mse():
    pred = torch.zeros(2, 5)
    target = torch.ones(2, 5)
    lengths = torch.tensor([3, 2])
    loss = masked_mse(pred, target, lengths)
    assert abs(float(loss.item()) - 1.0) < 1e-5
