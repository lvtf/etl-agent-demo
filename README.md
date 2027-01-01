# etl-agent-demo

极简星型架构：**1 个个人总控小秘书 (`:8000`) + 2 个互不依赖的子 Agent（DE `:8001` / DA `:8002`，各自内嵌飞书机器人）**，统一通过 **Antigravity ACP (`agy acp`)** 接入高阶旗舰模型，免 `GEMINI_API_KEY`。

## 企业级分层目录结构（`src-layout`）

```text
etl-agent-demo/
├── AGENTS.md / CLAUDE.md         # 编码 Agent 全局契约（CLAUDE.md 软链至 AGENTS.md）
├── pyproject.toml                # src-layout 打包与短命令入口 (etl-de / etl-da / etl-supervisor)
├── .agents/                      # 研发态配置生态层（rules / skills，不打入线上包）
├── src/etl_agent/                # 业务运行时源码层（具名包）
│   ├── context.py                # 不可变旁路身份上下文 RunContext
│   ├── tracing.py                # 全链路追踪与调用审计账单入口
│   ├── registry.py               # 0-Token /health 服务发现与普通 HTTP 派活控制面
│   ├── runtime/acp_backend.py    # Antigravity ACP / SDK 双引擎 + 进程内 HTTP MCP 桥接
│   ├── policies/permission.py    # 代码级只读权限白名单审批
│   ├── tools/                    # 只读数据工具（warehouse_db.py / clean_orders.py）
│   ├── prompts/                  # 运行时提示词目录
│   ├── memory/                   # 三层长期记忆代码目录（L1 ODS -> L2 DIM -> L3 DWS）
│   └── api/                      # FastAPI 服务 (:8000/:8001/:8002) 与飞书长连接网关
├── configs/runtime.example.yaml  # 非敏感运行时配置模板
├── scripts/                      # 独立实验与本地 CI 脚本（demo_sqlite_vec.py / ci_check.sh）
├── docs/                         # 指标口径、项目进度 (progress.md) 与工程记忆 (memory.md)
├── data/                         # 样例数据（sample_orders.csv）
├── memory_data/                  # 本地运行时记忆数据（已加入 .gitignore，绝不提交）
└── tests/                        # 确定性单测（Mock LLM，每次提交秒级必跑）
```

## 快速启动

1. 复制 `.env.example` 为 `.env`，填入 `DE_FEISHU_APP_ID/SECRET` 与 `DA_FEISHU_APP_ID/SECRET`（`.env` 已被 `.gitignore` 忽略）。
2. 在 `.venv` 中执行一次可编辑安装（注册 `etl-de` / `etl-da` / `etl-supervisor` 短命令）：

```bash
.venv/bin/pip install --no-deps -e .
```

3. 启动服务（无需 `export`，自动读取 `.env` 与本机 `agy acp` 高阶模型）：

```bash
# 终端 1：DE 数开子 Agent (:8001) + DE 飞书机器人
.venv/bin/etl-de

# 终端 2：DA 数分子 Agent (:8002) + DA 飞书机器人
.venv/bin/etl-da

# 终端 3（可选）：个人总控小秘书 Web 控制台 (http://127.0.0.1:8000/)
.venv/bin/etl-supervisor
```

*(也可使用 `PYTHONPATH=src .venv/bin/python -m etl_agent.api.de_service` 方式启动。)*

## 飞书常用指令（私聊或群聊 @ 均可）

- 日常打招呼 / 提问：直接发「你好」「你是什么模型」
- 查看与热切高阶模型：`/models`、`/model opus`、`/model sonnet`、`/model neon-high`、`/model carbon`
- 重置当前对话记忆：`/reset`
- **DA 专属**：直接问指标（如「2026-12-19 的 GMV 是多少？按渠道拆一下」）
- **DE 专属**：问脏数据或清洗规则、`看明细`（0-Token 查原始脏订单）、`健康`（查服务状态）

## 运行测试

```bash
python3 -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s tests -v
```
