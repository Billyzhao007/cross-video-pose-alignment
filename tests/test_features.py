"""特征维与缺失帧填充。"""

from __future__ import annotations

import numpy as np
from cvpa import FEATURE_DIM, NUM_BODY_JOINTS
from cvpa.features import compute_skeleton_features


def test_feature_dim_constant():
    assert FEATURE_DIM == 32


def test_missing_frame_uses_feature_dim_zeros():
    sk = np.full((3, NUM_BODY_JOINTS, 3), np.nan)
    # 一帧有效
    sk[1] = 0.0
    sk[1, 12] = [0.4, 0.5, 0.0]
    sk[1, 13] = [0.6, 0.5, 0.0]
    for j in range(NUM_BODY_JOINTS):
        if j not in (12, 13):
            sk[1, j] = [0.5, 0.4, 0.0]
    feats = compute_skeleton_features(sk)
    assert feats.shape == (3, FEATURE_DIM)
    assert np.allclose(feats[0], 0.0)
    assert np.allclose(feats[2], 0.0)
    assert not np.allclose(feats[1], 0.0)
