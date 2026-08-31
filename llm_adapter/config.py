"""LLM 配置：全部由环境变量驱动。"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(StrEnum):
    """支持的 LLM 提供方。"""

    ZHIPU = "zhipu"
    AZURE = "azure"
    OPENAI_COMPAT = "openai_compat"


class LLMConfig(BaseSettings):
    """从环境变量加载 LLM 连接信息。

    通用：
      LLM_PROVIDER   zhipu | azure | openai_compat（默认 zhipu）
      LLM_MODEL      覆盖各 provider 默认模型名
      LLM_TIMEOUT    请求超时秒数（默认 120）
      LLM_MAX_TOKENS 默认生成上限（可选）

    智谱 GLM：
      ZHIPU_API_KEY
      ZHIPU_BASE_URL  默认 https://open.bigmodel.cn/api/paas/v4
      ZHIPU_MODEL     默认 glm-4-flash

    Azure OpenAI：
      AZURE_OPENAI_API_KEY
      AZURE_OPENAI_ENDPOINT   形如 https://xxx.openai.azure.com
      AZURE_OPENAI_API_VERSION 默认 2024-08-01-preview
      AZURE_OPENAI_DEPLOYMENT 部署名（作模型名）

    OpenAI 兼容（含本地/代理网关）：
      OPENAI_API_KEY
      OPENAI_BASE_URL  默认 https://api.openai.com/v1
      OPENAI_MODEL     默认 gpt-4o-mini
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: Provider = Field(default=Provider.ZHIPU, validation_alias="LLM_PROVIDER")
    model_override: str | None = Field(default=None, validation_alias="LLM_MODEL")
    timeout: float = Field(default=120.0, validation_alias="LLM_TIMEOUT")
    max_tokens: int | None = Field(default=None, validation_alias="LLM_MAX_TOKENS")

    zhipu_api_key: SecretStr | None = Field(default=None, validation_alias="ZHIPU_API_KEY")
    zhipu_base_url: str = Field(
        default="https://open.bigmodel.cn/api/paas/v4",
        validation_alias="ZHIPU_BASE_URL",
    )
    zhipu_model: str = Field(default="glm-4-flash", validation_alias="ZHIPU_MODEL")

    azure_api_key: SecretStr | None = Field(default=None, validation_alias="AZURE_OPENAI_API_KEY")
    azure_endpoint: str | None = Field(default=None, validation_alias="AZURE_OPENAI_ENDPOINT")
    azure_api_version: str = Field(
        default="2024-08-01-preview",
        validation_alias="AZURE_OPENAI_API_VERSION",
    )
    azure_deployment: str | None = Field(default=None, validation_alias="AZURE_OPENAI_DEPLOYMENT")

    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias="OPENAI_BASE_URL",
    )
    openai_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_MODEL")

    @model_validator(mode="after")
    def _require_credentials(self) -> LLMConfig:
        if self.provider == Provider.ZHIPU and not self.zhipu_api_key:
            raise ValueError("使用 zhipu 时需设置环境变量 ZHIPU_API_KEY")
        if self.provider == Provider.AZURE:
            missing = [
                name
                for name, val in (
                    ("AZURE_OPENAI_API_KEY", self.azure_api_key),
                    ("AZURE_OPENAI_ENDPOINT", self.azure_endpoint),
                    ("AZURE_OPENAI_DEPLOYMENT", self.azure_deployment),
                )
                if not val
            ]
            if missing:
                raise ValueError(f"使用 azure 时需设置环境变量: {', '.join(missing)}")
        if self.provider == Provider.OPENAI_COMPAT and not self.openai_api_key:
            raise ValueError("使用 openai_compat 时需设置环境变量 OPENAI_API_KEY")
        return self

    @property
    def api_key(self) -> str:
        if self.provider == Provider.ZHIPU:
            assert self.zhipu_api_key is not None
            return self.zhipu_api_key.get_secret_value()
        if self.provider == Provider.AZURE:
            assert self.azure_api_key is not None
            return self.azure_api_key.get_secret_value()
        assert self.openai_api_key is not None
        return self.openai_api_key.get_secret_value()

    @property
    def base_url(self) -> str:
        if self.provider == Provider.ZHIPU:
            return self.zhipu_base_url.rstrip("/")
        if self.provider == Provider.AZURE:
            assert self.azure_endpoint is not None
            return self.azure_endpoint.rstrip("/")
        return self.openai_base_url.rstrip("/")

    @property
    def model(self) -> str:
        if self.model_override:
            return self.model_override
        if self.provider == Provider.ZHIPU:
            return self.zhipu_model
        if self.provider == Provider.AZURE:
            assert self.azure_deployment is not None
            return self.azure_deployment
        return self.openai_model

    def chat_completions_url(self) -> str:
        """返回 chat/completions 完整 URL（Azure 走 deployments 路径）。"""
        if self.provider == Provider.AZURE:
            dep = self.azure_deployment
            return (
                f"{self.base_url}/openai/deployments/{dep}/chat/completions"
                f"?api-version={self.azure_api_version}"
            )
        return f"{self.base_url}/chat/completions"

    def auth_headers(self) -> dict[str, str]:
        if self.provider == Provider.AZURE:
            return {"api-key": self.api_key, "Content-Type": "application/json"}
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }


@lru_cache(maxsize=1)
def get_config() -> LLMConfig:
    """进程内缓存的默认配置（测试时可 clear）。"""
    return LLMConfig()


def clear_config_cache() -> None:
    get_config.cache_clear()
