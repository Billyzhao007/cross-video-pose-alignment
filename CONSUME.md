# 后续仓库如何消费本模板

供 Phase 1（RHB / GARCH 并行）及之后仓库引用。

## 推荐流程（每个新仓库）

1. 新建空目录（例如 `Code/research-harness-bench/`），**不要**改旧目录。
2. 复制基线文件：
   ```bash
   SRC="$HOME/Documents/Code/_template"
   DST="$HOME/Documents/Code/research-harness-bench"  # 示例
   mkdir -p "$DST"
   cp -R "$SRC"/.github "$SRC"/llm_adapter "$SRC"/llm_adapter_ts \
         "$SRC"/scripts "$SRC"/tests "$SRC"/.agentdocs "$DST"/
   cp "$SRC"/pyproject.toml "$SRC"/README.md "$SRC"/.gitignore \
      "$SRC"/.env.example "$SRC"/CONSUME.md "$DST"/
   mkdir -p "$DST"/results/claims
   ```
3. 改 `pyproject.toml` 的 `name` / `description`，按项目增删依赖。
4. 改 README：清空示例 claim，换成项目真实 claim 表。
5. 更新 `.agentdocs/index.md` 为该仓库自己的索引与约束。
6. `uv sync --group dev` → `pytest` / `ruff` 绿灯后再迁业务代码。
7. 需要 LLM 时：`cp .env.example .env`，只填本地密钥。

## 与 RHB / GARCH 的衔接要点

| 仓库 | 从模板带走 | 额外注意 |
|---|---|---|
| research-harness-bench | 全套 + `llm_adapter`（Night1/2、enhance_abstracts） | 清空 mock leaderboard；grader 对抗样本结果写入 `results/claims/` |
| china-irs-volatility | 全套；LLM 可选 | 伪回归 / OOS / DM 检验结果落盘；R 子模块可用 `renv`，Python 侧保持 uv |

## TypeScript 项目

复制 `llm_adapter_ts/client.ts` 的环境变量约定，替换现有散落的 `llm.ts` / `callAzureOpenAI` / `apiUrl`。Python CI 三件套可保留给评测脚本，前端另加自己的 lint/test workflow。

## GitHub 远程

创建 GitHub 仓库前确认本机 `gh auth status` 正常。若 keyring token 失效，需在本机终端**手动**执行：

```bash
gh auth login -h github.com
```

（CI/Agent 环境无法交互式登录。）

## 不要做的事

- 不要修改计划文件
- 不要在旧项目目录里「就地重构」冒充新仓库
- 不要把真实 API key 写进 README、日志或 commit
