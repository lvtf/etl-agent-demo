# etl-agent-demo

极简星型架构：**1 个个人总控小秘书 (`:8000`) + 2 个互不依赖的子 Agent（DE `:8001` / DA `:8002`，各自内嵌飞书机器人）**，统一通过 **Antigravity ACP (`agy acp`)** 接入高阶旗舰模型，免 `GEMINI_API_KEY`。

## 项目结构（仅 10 个核心文件）

1. **底座层（3 个）**
   - `acp_agent_backend.py`：Antigravity ACP 高阶模型统一引擎、进程内 HTTP MCP 工具桥接、只读安全门禁、`.env` 加载与普通 HTTP 工具
   - `warehouse_db.py`：本地只读 SQLite 迷你数仓（`dwd_orders` / `dim_store` + 只读 SQL 安全门禁）
   - `clean_orders.py`：上游订单 ETL 清洗规则脚本
2. **飞书适配与控制面核心（2 个）**
   - `feishu_adapter.py`：DE / DA 飞书指令路由与 JSON 2.0 卡片渲染
   - `agent_registry_core.py`：`:8000` 控制面 0-Token 注册中心（只探测普通 `GET /health`）与 Token 账单审计
3. **三大 FastAPI HTTP 服务 + 两个内嵌飞书机器人（5 个）**
   - `de_agent_service.py`（`:8001`）+ `feishu_de_bot_ws.py`：**DE 数开子 Agent & DE 飞书机器人**（`POST /api/chat`、`GET /health`、`POST /api/model`）
   - `da_agent_service.py`（`:8002`）+ `feishu_da_bot_ws.py`：**DA 数分子 Agent & DA 飞书机器人**（`POST /api/ask`、`GET /health`、`POST /api/model`）
   - `supervisor_agent_service.py`（`:8000`）：**个人总控小秘书 Web 控制台**（通过普通 HTTP 统一调度 DE `:8001` 与 DA `:8002`）

## 快速启动

1. 复制 `.env.example` 为 `.env`，填入 `DE_FEISHU_APP_ID/SECRET` 与 `DA_FEISHU_APP_ID/SECRET`（`.env` 已被 `.gitignore` 忽略）。
2. 启动服务（无需 `export`，自动读取 `.env` 与本机 `agy acp` 高阶模型）：

```bash
# 终端 1：DE 数开子 Agent (:8001) + DE 飞书机器人
.venv/bin/python de_agent_service.py

# 终端 2：DA 数分子 Agent (:8002) + DA 飞书机器人
.venv/bin/python da_agent_service.py

# 终端 3（可选）：个人总控小秘书 Web 控制台 (http://127.0.0.1:8000/)
.venv/bin/python supervisor_agent_service.py
```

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
