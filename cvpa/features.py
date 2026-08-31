"""骨架特征：MediaPipe 提取 + 相对髋部中心的 32 维特征。"""

from __future__ import annotations

import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from cvpa import FEATURE_DIM, KEY_JOINT_INDICES, NUM_BODY_JOINTS

# MediaPipe Pose 身体关键点连接（跳过头部 0–10，索引相对身体部分）
POSE_CONNECTIONS = [
    (0, 1),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
    (0, 12),
    (1, 13),
    (12, 13),
    (12, 14),
    (14, 16),
    (13, 15),
    (15, 17),
    (16, 18),
    (16, 20),
    (17, 19),
    (17, 21),
    (4, 6),
    (4, 8),
    (4, 10),
    (6, 8),
    (5, 7),
    (5, 9),
    (5, 11),
    (7, 9),
]


def extract_skeleton_from_video(
    video_path: str, model_path: str
) -> tuple[np.ndarray, np.ndarray]:
    """从视频提取身体骨架。

    Returns:
        skeletons: (N, 22, 3)
        timestamps: (N,) 毫秒
    """
    base_options = python.BaseOptions(
        model_asset_path=model_path,
        delegate=python.BaseOptions.Delegate.CPU,
    )
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        num_poses=1,
        running_mode=vision.RunningMode.VIDEO,
    )
    pose_landmarker = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    skeletons: list[np.ndarray] = []
    timestamps: list[int] = []
    frame_timestamp_ms = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection_result = pose_landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            landmarks = detection_result.pose_landmarks[0]
            skeleton = np.array(
                [[landmarks[i].x, landmarks[i].y, landmarks[i].z] for i in range(11, 33)],
                dtype=np.float64,
            )
        else:
            skeleton = np.full((NUM_BODY_JOINTS, 3), np.nan, dtype=np.float64)

        skeletons.append(skeleton)
        timestamps.append(frame_timestamp_ms)
        frame_timestamp_ms += int(1000 / fps)

    cap.release()
    pose_landmarker.close()

    return np.asarray(skeletons), np.asarray(timestamps)


def compute_skeleton_features(skeletons: np.ndarray) -> np.ndarray:
    """计算相对髋部中心的 xy 特征。

    缺失帧填 FEATURE_DIM 维零向量（修复旧代码 zeros(20) 与 32 维不一致的 bug）。
    """
    n = len(skeletons)
    features = np.zeros((n, FEATURE_DIM), dtype=np.float64)

    for i, skeleton in enumerate(skeletons):
        if np.isnan(skeleton).any():
            continue

        hip_center = (skeleton[12] + skeleton[13]) / 2
        feat: list[float] = []
        for joint_idx in KEY_JOINT_INDICES:
            relative_pos = skeleton[joint_idx] - hip_center
            feat.extend([float(relative_pos[0]), float(relative_pos[1])])
        features[i] = np.asarray(feat, dtype=np.float64)

    return features


def default_pose_model_path(repo_root: str | None = None) -> str:
    """仓库内 MediaPipe pose_landmarker.task 路径（可为 symlink）。"""
    if repo_root is None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo_root, "models", "pose_landmarker.task")
