"""统一 LLM 客户端：智谱 GLM / Azure OpenAI / OpenAI 兼容端点。

凭环境变量选择 provider，绝不硬编码 API key。
"""

from llm_adapter.client import LLMClient, chat, chat_json
from llm_adapter.config import LLMConfig, Provider

__all__ = [
    "LLMClient",
    "LLMConfig",
    "Provider",
    "chat",
    "chat_json",
]
