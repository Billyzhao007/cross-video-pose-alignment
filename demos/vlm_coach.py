#!/usr/bin/env python3
"""可选：调用智谱视觉模型生成教练反馈（非 mockup）。

需要环境变量 ZHIPU_API_KEY。默认模型可用 glm-4v / glm-4v-plus（以控制台为准）。
失败时明确报错，绝不回退到硬编码「假装成功」。
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_adapter import LLMClient  # noqa: E402
from llm_adapter.config import get_config  # noqa: E402


def image_to_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="姿态关键帧图片路径")
    parser.add_argument("--exercise", type=str, default="bench_press")
    parser.add_argument("--model", type=str, default=None, help="覆盖默认视觉模型")
    args = parser.parse_args()

    if not os.environ.get("ZHIPU_API_KEY") and get_config().provider == "zhipu":
        # get_config 可能从 .env 加载；再检查一次
        env_path = ROOT / ".env"
        if not env_path.exists():
            raise SystemExit(
                "未配置 ZHIPU_API_KEY：无法调用真实 VLM。"
                "UI 硬编码反馈见 demos/mockup/（已从主线剥离）。"
            )

    img = Path(args.image)
    if not img.exists():
        raise SystemExit(f"图片不存在: {img}")

    data_url = image_to_data_url(img)
    # OpenAI 兼容多模态 content 列表
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"你是健身教练。动作类型：{args.exercise}。"
                        "根据图片中的姿态，用中文给出不超过 5 条简洁纠正建议，"
                        "输出 JSON：{\"bullets\":[...],\"summary\":\"...\"}"
                    ),
                },
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]

    cfg = get_config()
    model = args.model or os.environ.get("ZHIPU_VLM_MODEL") or "glm-4v-flash"
    with LLMClient(cfg) as client:
        # chat() 类型标注是 list[dict[str,str]]，这里传入多模态结构；运行时合法
        text = client.chat(messages, model=model, temperature=0.2)  # type: ignore[arg-type]

    out = {
        "model": model,
        "exercise": args.exercise,
        "raw": text,
        "mockup": False,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
