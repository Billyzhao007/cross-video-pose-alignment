"""DTW 与指标。"""

from __future__ import annotations

import numpy as np
from cvpa.dtw import align_features, enforce_monotonic, monotonicity_violation_rate
from cvpa.metrics import frame_mae


def test_identical_sequences_near_diagonal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 8))
    d, align = align_features(x, x)
    assert d >= 0
    assert len(align) == 20
    assert monotonicity_violation_rate(enforce_monotonic(align)) == 0.0


def test_mono_violation_detected():
    a = np.array([0, 1, 5, 2, 6])
    assert monotonicity_violation_rate(a) > 0


def test_frame_mae():
    assert frame_mae(np.array([1, 2, 3]), np.array([1, 2, 4])) == 1 / 3
