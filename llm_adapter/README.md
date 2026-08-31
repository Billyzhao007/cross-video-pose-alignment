# llm_adapter

统一 LLM 客户端（Python），供后续科研仓库复制或作为 path 依赖引用。

## 支持的 Provider

| `LLM_PROVIDER` | 用途 | 关键环境变量 |
|---|---|---|
| `zhipu`（默认） | 智谱 GLM | `ZHIPU_API_KEY`，可选 `ZHIPU_BASE_URL` / `ZHIPU_MODEL` |
| `azure` | Azure OpenAI | `AZURE_OPENAI_API_KEY` / `ENDPOINT` / `DEPLOYMENT`，可选 `API_VERSION` |
| `openai_compat` | OpenAI 或兼容网关 | `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL` / `OPENAI_MODEL` |

通用覆盖：`LLM_MODEL`、`LLM_TIMEOUT`、`LLM_MAX_TOKENS`。

## 快速用法

```python
from llm_adapter import LLMClient

with LLMClient() as client:
    text = client.chat([{"role": "user", "content": "用一句话解释 ADF 检验"}])
    data = client.chat_json(
        [
            {"role": "system", "content": "只返回 JSON 对象"},
            {"role": "user", "content": '输出 {"ok": true}'},
        ]
    )
```

## 被后续仓库消费的方式

1. **复制**：把整个 `llm_adapter/` 目录拷进新仓库根目录（RHB / GARCH 推荐起步方式）。
2. **uv path 依赖**（同机多仓开发）：在新仓库 `pyproject.toml` 里：
   ```toml
   dependencies = [
     "llm-adapter",
   ]
   [tool.uv.sources]
   llm-adapter = { path = "../_template", editable = true }
   ```
3. **TypeScript 项目**：见同级 `llm_adapter_ts/client.ts` 示意；CaE 改 `src/lib/llm.ts`，llm-git-graph / AgentCompany 改 `server.js` 时按同一环境变量约定移植。

## 安全

- 不在代码中硬编码 key；本地用 `.env`（已加入 `.gitignore`），CI 用 GitHub Secrets。
- 日志与异常信息禁止打印完整请求头或 key 明文。
