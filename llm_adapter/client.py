"""LLM HTTP 客户端：统一 chat / chat_json 接口。"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from llm_adapter.config import LLMConfig, get_config


class LLMError(RuntimeError):
    """LLM 调用失败。"""


class LLMClient:
    """基于 OpenAI 兼容 chat/completions 协议的统一客户端。"""

    def __init__(self, config: LLMConfig | None = None, *, client: httpx.Client | None = None):
        self.config = config or get_config()
        self._client = client
        self._owns_client = client is None

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.config.timeout)
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """发送 chat 请求，返回 assistant 文本内容。"""
        body: dict[str, Any] = {
            "model": model or self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        if tokens is not None:
            body["max_tokens"] = tokens
        if extra_body:
            body.update(extra_body)

        url = self.config.chat_completions_url()
        resp = self._http().post(url, headers=self.config.auth_headers(), json=body)
        if resp.status_code >= 400:
            # 不回显完整响应，避免密钥或敏感内容泄漏到日志
            raise LLMError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"无法解析 LLM 响应结构: {type(data).__name__}") from exc
        if content is None:
            raise LLMError("LLM 返回空 content")
        return content if isinstance(content, str) else str(content)

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> Any:
        """请求 JSON 输出；若模型包裹了 markdown fence，会尝试剥离后解析。"""
        text = self.chat(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return parse_json_content(text)


def parse_json_content(text: str) -> Any:
    """从模型输出中提取 JSON（支持 ```json fence）。"""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if fence:
        stripped = fence.group(1).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise LLMError(f"JSON 解析失败: {exc}") from exc


def chat(messages: list[dict[str, str]], **kwargs: Any) -> str:
    """模块级便捷函数：用默认配置发一次 chat。"""
    with LLMClient() as client:
        return client.chat(messages, **kwargs)


def chat_json(messages: list[dict[str, str]], **kwargs: Any) -> Any:
    """模块级便捷函数：用默认配置发一次 JSON chat。"""
    with LLMClient() as client:
        return client.chat_json(messages, **kwargs)
