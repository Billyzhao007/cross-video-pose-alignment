"""跨视频姿态时间对齐（cross-video pose alignment）。"""

__version__ = "0.1.0"

FEATURE_DIM = 32  # 16 关键关节 × (x, y)
NUM_BODY_JOINTS = 22  # MediaPipe 身体关键点（跳过头部 0–10）
KEY_JOINT_INDICES = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
