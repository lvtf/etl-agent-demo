# 项目进度与下一步计划（Project Progress）

> 最后更新：2027-01-02 | 基线分支：`main`（最新合并：PR #19）
> 适用对象：跨会话、手机端或远程 GitHub 接力开发的 Agent 与维护者。

---

## 一、已完成里程碑（均已合并至 `main`）

1. **核心精简架构（10 文件星型调度 Hub-and-Spoke，PR #11）**
   - 清理历史 A2A 横向演示与旧版单点脚本，收敛为 **3 基础底座 + 2 适配与控制面 + 3 独立 FastAPI 微服务（含 2 个嵌入式飞书长连接机器人）**。
   - 三个本地服务一键启动（自动加载本地 `.env`，无需手工 `export`）：
     - `:8001` `de_agent_service.py`（DE 数开助手 HTTP 服务 + DE 飞书机器人）
     - `:8002` `da_agent_service.py`（DA 数分助手 HTTP 服务 + DA 飞书机器人）
     - `:8000` `supervisor_agent_service.py`（个人总控小秘书，0-Token `/health` 探测、普通 HTTP 派活与 Token 审计账单）
2. **Antigravity ACP 高阶模型接入（PR #11）**
   - `acp_agent_backend.py` 支持 `ACP / SDK` 双引擎，默认走本机 `agy acp` 复用 OAuth 登录态（无需高阶 API Key），支持 `/model` 实时热切换高阶模型。
   - 通过进程内 Streamable HTTP MCP 桥接（`InProcessMCPServer`）+ 确定性只读权限白名单（`decide_acp_permission`）保护生产级只读边界。
3. **总控小秘书 Mission Control 新 UI 与持久化增强（PR #12、PR #13）**
   - 升级 `:8000` Web 控制台为无外部 CDN 依赖的双栏 AI Mission Control 界面（深浅色主题、内建 Markdown/SQL/Trace 渲染、在线子 Agent 卡片与审计账单）。
   - 补齐 SQLite 对话历史持久化、全量模型目录按节点独立热切，以及异步任务刷新续接能力。
4. **企业级 `src-layout` 架构重构（PR #16）**
   - 对标企业级 Agent 目录规范，拆分为「研发配置生态层 `.agents/`（rules/skills）」+「业务运行时具名包 `src/etl_agent/`（`context.py`、`tracing.py`、`runtime/`、`policies/`、`tools/`、`prompts/`、`memory/`、`api/`）」+「工程支撑层 `configs/`、`scripts/`、`docs/`、`tests/`」。
   - 新增 `pyproject.toml` 与 `CLAUDE.md -> AGENTS.md` 软链，注册短命令 `.venv/bin/etl-de`、`.venv/bin/etl-da`、`.venv/bin/etl-supervisor`，并将本地记忆数据目录 `memory_data/` 写入 `.gitignore`。
5. **第一层长期记忆 L1（ODS 按天日志归档 + `profile.md` 画像 + 开关，PR #17）**
   - **一句话本质**：落盘两份本地私有文件（`memory_data/logs/YYYY-MM-DD.jsonl` 按日流水 + `memory_data/profile.md` 个人画像）；对话前代码自动把 `profile.md` 塞进 System Prompt，对话后代码自动把问答追加进当日 `logs`；中间在 DE/DA 原有进程内 MCP Server 上多挂 2 个工具——按需翻 `logs`（`search_history`）与按需追加 `profile.md`（`update_profile`）。
   - **核心入口**：`src/etl_agent/memory/{base.py, archive.py, tools.py}`、`src/etl_agent/api/{de_service.py, da_service.py}`，支持 `ETL_MEMORY_MODE=off|l1` 一键切回 V0 做 A/B 对比。
6. **第二层长期记忆 L2（语义向量 + FTS5 混合检索底座，PR #18）**
   - **一句话本质**：在完全兼容 L1 的基础上，于 `memory_data/memory.db` 落地 5 张表（`memory_facts` + `vec_memory_facts` + `fts_memory_facts` + `memory_meta` + `memory_schema_comments`），用本机 Ollama `bge-m3` 实现 **`sqlite-vec` + `FTS5` + `RRF` 混合检索**与距离阈值过滤；对话前自动预召回高相关记忆注入上下文，并在原有 MCP Server 上追加 `search_memories`（混合主动查）与 `save_memory`（余弦去重存卡片），缺依赖或 Ollama 离线时自动降级纯 FTS5。
   - **核心入口**：`src/etl_agent/memory/{ollama_client.py, vector_store.py, tools.py}`，开关平滑扩展为 `ETL_MEMORY_MODE=off|l1|l2`。
7. **第三层长期记忆 L3-1（后台异步小模型自动提炼 + 飞书富文本修复，PR #19）**
   - **一句话本质**：在 L2 混合检索底座之上新增单守护线程异步队列 `AsyncFactExtractor`，每轮对话结束后非阻塞投递问答（前置过滤寒暄/指令），后台默认调用 Google Gemini **`gemini-3.5-flash-lite`**（无 Key 时自动回退本机 Ollama `qwen2.5:3b`）抽取 0~3 条干净原子事实，并复用 L2 `save_memory_fact()` 完成 `bge-m3` 向量化与精确/余弦去重，实现“无感自动记忆”。
   - **核心入口**：`src/etl_agent/memory/{extractor.py, ollama_client.py, vector_store.py}`，开关平滑扩展为 `ETL_MEMORY_MODE=off|l1|l2|l3`。

---

## 二、当前正在推进的阶段：三层长期记忆系统（由简到难：ODS → DIM → DWS）

**目标**：对标 Alma 的三层记忆架构并结合数仓分层思路，在保留 DE / DA **只读安全围栏**的前提下，由简到难补齐 Agent 的跨会话长期记忆能力，且严格保证个人记忆文件留在本地（`.gitignore` 隔离，绝不泄露到公开仓库）。

### 前置预研（已完成）
- [x] **P0：底层环境就绪** — 本机 `.venv` 已安装 `sqlite-vec`（v0.1.9），本机 Ollama（`http://127.0.0.1:11434`，纯 CPU）已下载中文向量模型 `bge-m3`（1024 维）。
- [x] **P1：DWS 向量混合检索预研跑通** — 独立实验脚本 `demo_sqlite_vec.py` 已验证「`knowledge_docs` 主表 + `vec_knowledge` 向量表 + `fts_knowledge` 全文表」三表事务入库与 `RRF` 混合检索（4/4 数仓测试问题精准 Top-1）。

### 第一层（L1）：ODS 原始对话归档 + `profile.md` 个人画像（V1 融合版，当前主线）
- [x] **L1-1：搭建记忆抽象接口与文件存储核心模块**（`src/etl_agent/memory/base.py` + `src/etl_agent/memory/archive.py`）
  - 定义统一抽象协议 `MemoryStore`（为后续 V2 FTS5 / V3 `sqlite-vec` 预留无缝替换接口）
  - 本地个人日志统一落盘至 `memory_data/logs/YYYY-MM-DD.jsonl`（按天分区、线程安全、只追加）
  - 支持受控沙箱 `memory_data/profile.md` 读取与自动追加（长度限制 + 换行清洗 + 去重）
  - 实现纯只读检索函数 `search_history(keyword, date, agent, session_id, limit)`（严格校验日期防路径穿越）
  - 补齐 `tests/test_memory_archive.py` 边界单测，双环境（Python 3.9 + `.venv` 3.12）全绿
- [x] **L1-2：接入 DE（`:8001`）与 DA（`:8002`）服务**（`src/etl_agent/memory/tools.py` + `de_service.py` + `da_service.py`）
  - 对话初始化时自动读取 `memory_data/profile.md` 注入 System Prompt
  - 每轮对话结束后自动追加落盘到当日 ODS 日志 `memory_data/logs/YYYY-MM-DD.jsonl`（磁盘异常隔离不阻断回复）
  - 为 DE / DA 挂载 `search_history`（只读翻日志）与 `update_profile`（仅限追加 `profile.md`）两个工具，纳入服务进程内 MCP 白名单
- [x] **L1-3：补充服务层集成单测与跨会话记忆验证**
  - 补充 `TestServiceMemoryIntegration`：验证 DE 写画像与对话落盘 → `/reset` 清空内存会话 → 新建 DA 会话自动注入 `profile.md` 且跨角色翻出历史 ODS 原话
  - 系统 Python 3.9 与 `.venv` Python 3.12 全量单测（35/35）全部通过
- [x] **L1-4：提交 PR 合并至 `main` 并验收云端 CI/CD**（附 `ETL_MEMORY_MODE=off|l1` 开关支持 V0/L1 随时 A/B 对比）

### 第二层（L2 精简版）：语义向量 + FTS5 混合检索底座（当前已完成本地实现）
- [x] **L2-1：新增本机 Ollama 直连客户端与 FTS5 分词器**（`src/etl_agent/memory/ollama_client.py`，绕过系统代理直连 `127.0.0.1:11434/api/embed`）
- [x] **L2-2：实现 `HybridMemoryStore`**（`src/etl_agent/memory/vector_store.py`，继承 L1，`memory_data/memory.db` 4 表建模 + 精确/余弦去重 + `sqlite-vec` / `FTS5` / `RRF` 混合检索 + 业务域过滤 + 缺依赖优雅降级纯 FTS5）
- [x] **L2-3：接入 DE/DA 对话前自动预召回与主动工具**（`tools.py`、`de_service.py`、`da_service.py`，挂载 `search_memories` / `save_memory`，扩展开关 `ETL_MEMORY_MODE=off|l1|l2`）
- [x] **L2-4：补齐 L2 边界与集成单测 + 本机 `bge-m3` 真模型联调**（`tests/test_memory_l2_hybrid.py`，双环境全绿）
- [x] **L2-5：提交 PR 合并至 `main` 并验收云端 CI/CD**（附 `memory_schema_comments` 中文表/字段注释字典与 DDL 行内注释）

### 第三层（L3）：自动化记忆提炼、多人隔离与定期治理
- [x] **L3-1：后台异步小模型自动提炼**（`src/etl_agent/memory/extractor.py` + `ollama_client.py`，优先调用 `gemini-3.5-flash-lite`、无 Key 自动回退本机 Ollama `qwen2.5:3b`，前置过滤寒暄、每轮对话后非阻塞抽取 0~3 条原子事实落盘 L2 并去重，开关扩至 `ETL_MEMORY_MODE=off|l1|l2|l3`）
- [ ] **L3-2：多人 `RunContext.user_id` 隔离（DIM 维表）**（飞书提取真实 `open_id` 旁路注入，按人隔离画像与私有记忆，群聊不串味）
- [ ] **L3-3：定期记忆整理与去重（Memory Sleep）**（类似数仓 T+1 Merge/Dedup，合并相似或过期记忆卡片）

### 其他后续可选优化
- [ ] 统一 `de_agent_service.py` / `da_agent_service.py` 调试页视觉风格，与 `:8000` 控制台保持一致

---

## 三、新会话快速接力检查项

1. 接手开发前，先同步阅读 `docs/memory.md`（长期架构决策与踩坑清单）与 `AGENTS.md`（测试、分支与 PR 规范）。
2. 提交任何远端写操作（`git push`、`gh pr create`、`gh pr merge`）前，务必先向用户汇报方案并等待确认。
3. 完成每个阶段性改动后，同步勾选上方 TODO 并更新本文件顶部的基线信息。

---

## 四、跨端接力常用提示词（电脑 / 手机通用，直接复制）

### 1. 每次开工（跨端接力开场白）

```text
先阅读 AGENTS.md、docs/progress.md 和 docs/memory.md，简述当前进度和待办，然后我们继续下一步。
```

### 2. 每次收尾（同步更新记忆与进度回 GitHub）

```text
准备收尾，请基于本次对话的实际改动和结论：
1. 更新 docs/progress.md（勾选已完成项，刷新当前进度和下一步 TODO）；
2. 如有新的架构决策或踩坑经验，严格脱敏后增量补充到 docs/memory.md（严禁写入任何密钥、Token 或隐私；没有新经验则不改）。
给我看下变更摘要，确认后按 AGENTS.md 规范同步到 GitHub。
```
