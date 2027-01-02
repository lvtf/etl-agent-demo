# 项目长期工程记忆与踩坑沉淀（Project Engineering Memory）

> 本文件仅记录**可公开的架构决策、技术约束与真实踩坑经验**，用于跨会话/远程接力时避免重复踩坑。
> **安全红线**：本仓库为公开 GitHub 仓库，严禁在此文件或任何受控文件中记录 AppID、AppSecret、Token、API Key、个人隐私或 `.env` 明文内容。

---

## 一、核心架构决策

1. **星型调度（Hub-and-Spoke），不做横向 A2A 耦合**
   - DE（`:8001`）与 DA（`:8002`）各自作为独立 FastAPI HTTP 服务 + 嵌入式飞书长连接机器人运行，互不直接耦合。
   - 跨角色编排统一交由总控小秘书（`:8000` `supervisor_agent_service.py`）通过普通本机 HTTP 完成；子 Agent 在线探测走 0-Token `GET /health`，所有派活与 Token 消耗记入确定性审计账单。
2. **双引擎后端：`Antigravity ACP` 为主、`SDK` 兜底**
   - `acp_agent_backend.py` 默认 `AGENT_BACKEND=auto`，优先调用本机 `agy acp` 复用登录态解锁高阶模型；在无 `agy` 的 CI 或容器环境自动降级为 `sdk` 模式。
3. **受控只读边界优先于自由度**
   - DE / DA 面向数仓取数与 ETL 诊断场景，设计原则是**强源头直查 + 最小权限只读工具**，不跳过权限审批，不放开本机 Shell 或文件写权限。
4. **企业级双层目录与 `src-layout` 隔离**
   - 研发态配置（`.agents/rules/`、`.agents/skills/`）与业务运行时代码（`src/etl_agent/`）物理隔离，不污染线上打包产物；
   - 记忆模块代码放 `src/etl_agent/memory/`，运行时产生的个人聊天日志/画像/向量库统一落盘至根级 `memory_data/`（已加入 `.gitignore`），防止隐私入库；
   - 守住 `context.py`（不可变旁路身份 `RunContext`）与 `tracing.py`（全链路追踪与审计账单）两条底线。
5. **L1 长期记忆架构取舍（`MemoryStore` 抽象 + 复用进程内 MCP + 灰度开关）**
   - 定义统一抽象协议 `MemoryStore` 解耦业务与存储，确保后续升级 V2（`FTS5`）与 V3（`sqlite-vec`）时 DE/DA 业务代码零改动；
   - `profile.md` 体量极小，会话初始化时直接注入 System Prompt（0 工具调用开销）；`search_history`（只读翻 ODS）与 `update_profile`（仅限追加 `profile.md` 沙箱）直接挂载到原有进程内 HTTP MCP Server，无需额外起服务；
   - 预留 `ETL_MEMORY_MODE=off|l1|l2` 环境变量开关，支持随时切回 V0 / L1 做 A/B 对照验证。
6. **L2 混合检索底座取舍（先检索底座、后异步提炼 + 阈值调优 + 优雅降级）**
   - 将“语义 + FTS5 混合检索底座（L2）”与“后台小模型异步提炼 + 多人隔离（L3）”解耦，降低单次迭代复杂度；
   - `bge-m3` 中文跨词强相关命中的余弦距离实测集中在 `0.36 ~ 0.48`，默认阈值设为 `ETL_MEMORY_MAX_DISTANCE=0.55`（避免死卡 `0.30` 误杀正常跨词召回）；
   - `HybridMemoryStore` 继承 `FileMemoryStore`，在无 `sqlite-vec` 或 Ollama 离线环境下自动降级纯 `FTS5`，确保 CI 与离线环境零报错；预召回仅附加在本轮发给模型的 Prompt 中，不污染落盘 ODS 日志的原始提问。
7. **L3-1 后台异步提炼取舍（单守护线程队列 + 前置廉价过滤 + 故障隔离）**
   - 对话后提炼走有界队列（`maxsize=64`）+ 单后台守护线程，主线程微秒级 `enqueue()` 立刻返回，绝不拖慢飞书/Web 回复；
   - 前置廉价规则先过滤“你好/谢谢/斜杠指令”等无价值轮次，避免无谓消耗云端或本机算力；
   - 提炼通道支持 `ETL_MEMORY_EXTRACT_PROVIDER=auto|gemini|ollama`：有 `GEMINI_API_KEY` 时默认走云端 **`gemini-3.5-flash-lite`**（秒出 JSON、不占本机 CPU），无 Key 时自动回退本机 Ollama `qwen2.5:3b`；
   - 提炼结果复用 L2 `save_memory_fact()` 的精确与余弦（`< 0.12`）去重，且延迟启动后台线程（仅 `ETL_MEMORY_MODE=l3` 时启用）。

---

## 二、关键技术踩坑与解决方案

### 1. `agy acp` 挂载 MCP 必须用进程内 Streamable HTTP，不能用 stdio
- **现象**：`agy acp` 在能力声明中宣告 `mcpCapabilities.http: true`，会忽略 `session/new.params.mcpServers` 中的 `stdio` 类型服务。
- **解法**：在 `acp_agent_backend.py` 中使用纯标准库 `ThreadingHTTPServer` 实现 `InProcessMCPServer`，在 `http://127.0.0.1:<随机端口>/mcp` 暴露本地只读 Python 工具函数。工具仍在原 Python 进程内执行，完整保留 `trace_sink` 轨迹采集与只读 SQLite 门禁。
- **System Prompt 注入方式**：通过 `session/new` 的 `_meta.antigravity.systemPrompt.append` 注入角色规范。

### 2. 确定性权限白名单审批（`decide_acp_permission`）
- **原则**：绝不使用 `--dangerously-skip-permissions` 裸奔。
- **实现**：在 ACP `session/request_permission` 回调中做白名单拦截——**仅自动放行当前服务注册的只读 MCP 工具及其 lazy schema 的 `read_file`**，自动拒绝 `run_command`、`write_file`、`edit_file` 及所有外部无关 MCP。

### 3. 飞书双机器人凭据隔离（防止终端旧环境变量劫持）
- **踩坑**：曾因终端残留旧的 `FEISHU_APP_ID`，而 `load_local_dotenv(override=False)` 不覆盖已有环境变量，导致 DA 机器人静默、旧机器人意外抢答。
- **解法**：在本地 `.env`（已加入 `.gitignore`，权限 `600`）与代码中彻底拆分为独立前缀：
  - DE 专用：`DE_FEISHU_APP_ID` / `DE_FEISHU_APP_SECRET`
  - DA 专用：`DA_FEISHU_APP_ID` / `DA_FEISHU_APP_SECRET`
  - 参考模板统一维护在 `.env.example`。

### 4. 网络代理分流（云端走代理，本机与飞书必须直连）
- **踩坑**：开启系统代理/TUN 时，Python `urllib` 或飞书长连接 SDK 访问 `127.0.0.1` 或飞书网关容易被代理劫持导致超时或 502。
- **解法**：
  - 将 `127.0.0.1`、`localhost`、`open.feishu.cn`、`.feishu.cn`、`.larksuite.com` 写入 `NO_PROXY`；
  - 所有本机 HTTP 调用（小秘书调 `:8001`/`:8002`、本机调 Ollama `127.0.0.1:11434`）均显式使用 `urllib.request.build_opener(urllib.request.ProxyHandler({}))` 绕过系统代理。

### 5. DE 私聊默认路由陷阱与健康页 404
- **踩坑**：早期 DE 机器人命令路由把普通私聊消息兜底进了强制质检（`audit`），导致说“你好”也返回整份 ETL 诊断报告；另早期 `:8001` 缺少 `GET /` 导致浏览器探测报 404。
- **解法**：DE 新增自由对话接口 `POST /api/chat`（普通对话走 `action="chat"`），并补齐 `GET /` 调试页。

### 6. Python 3.9 兼容性与双环境测试约束
- **背景**：macOS 系统默认 `python3` 为 `3.9.x`（无 FastAPI/httpx），项目开发运行环境为 `.venv`（Python 3.12+）。
- **规范**：
  - 所有核心模块保持 **Python 3.9 兼容**（不使用 `X | Y` 联合类型语法，不在 f-string 表达式里写反斜杠，优先 `from typing import Optional, Dict, List, ...`）；
  - 依赖 FastAPI/可选扩展的测试用例使用 `@unittest.skipUnless(...)`，保证 `python3 -m unittest discover -s tests` 与 `.venv/bin/python -m unittest discover -s tests` 均全绿。

### 7. 本地知识库（Ollama `bge-m3` + `sqlite-vec` + `FTS5` + `RRF`）实践经验
- **分工定位**：`sqlite-vec` 是 SQLite 向量索引插件（只算距离，不懂中文），真正负责中文语义理解的是前置 Embedding 模型（本机 Ollama 纯 CPU 跑 `bge-m3`，1024 维，直连 `http://127.0.0.1:11434/api/embed`）。
- **为什么必须混合检索**：纯向量检索是粗排（Recall），对口语化表达偶发略逊于相似记录；结合 `aliases` 业务别名 + `SQLite FTS5`（零依赖英文/SQL 标识符原词 + 中文 2-gram 分词 + BM25）+ **RRF（倒数排名融合，$k=60$）**，可消除余弦距离与 BM25 量纲差异，同时兼顾跨词语义与精确表名/订单号（如 `O002`、`dwd_orders`、`is_test`）。
- **原子性与可测性**：主表（`knowledge_docs`）、向量虚表（`vec_knowledge`）、全文虚表（`fts_knowledge`）必须在同一 SQLite 事务内写入并共享 `rowid`；封装生产模块时，需支持在 CI/无 Ollama 环境下优雅降级或注入 mock `embed()` 函数。

---

## 三、GitHub 协作与发版提醒

- 本地 `gh` CLI 需具备 `workflow` 权限才能推送 `.github/workflows/*.yml` 改动。
- `gh pr create` 后 GitHub Actions 注册检查存在约 3–5 秒延迟，执行 `gh pr checks --watch` 前稍作等待即可避免误报 `no checks reported`。
- 严格遵循 `AGENTS.md`：禁止直推 `main`，所有改动走 `fix/<简短描述>` 分支并在远端写操作前等待人工确认。
