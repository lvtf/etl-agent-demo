# 项目进度与下一步计划（Project Progress）

> 最后更新：2027-01-01 | 基线分支：`main`（最新合并：PR #15）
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
4. **企业级 `src-layout` 架构重构（待合并 PR）**
   - 对标企业级 Agent 目录规范，拆分为「研发配置生态层 `.agents/`（rules/skills）」+「业务运行时具名包 `src/etl_agent/`（`context.py`、`tracing.py`、`runtime/`、`policies/`、`tools/`、`prompts/`、`memory/`、`api/`）」+「工程支撑层 `configs/`、`scripts/`、`docs/`、`tests/`」。
   - 新增 `pyproject.toml` 与 `CLAUDE.md -> AGENTS.md` 软链，注册短命令 `.venv/bin/etl-de`、`.venv/bin/etl-da`、`.venv/bin/etl-supervisor`，并将本地记忆数据目录 `memory_data/` 写入 `.gitignore`。

---

## 二、当前正在推进的阶段：三层长期记忆系统（由简到难：ODS → DIM → DWS）

**目标**：对标 Alma 的三层记忆架构并结合数仓分层思路，在保留 DE / DA **只读安全围栏**的前提下，由简到难补齐 Agent 的跨会话长期记忆能力，且严格保证个人记忆文件留在本地（`.gitignore` 隔离，绝不泄露到公开仓库）。

### 前置预研（已完成）
- [x] **P0：底层环境就绪** — 本机 `.venv` 已安装 `sqlite-vec`（v0.1.9），本机 Ollama（`http://127.0.0.1:11434`，纯 CPU）已下载中文向量模型 `bge-m3`（1024 维）。
- [x] **P1：DWS 向量混合检索预研跑通** — 独立实验脚本 `demo_sqlite_vec.py` 已验证「`knowledge_docs` 主表 + `vec_knowledge` 向量表 + `fts_knowledge` 全文表」三表事务入库与 `RRF` 混合检索（4/4 数仓测试问题精准 Top-1）。

### 第一层（L1）：ODS 原始对话归档层（最简单，当前主线）
- [ ] **L1-1：搭建归档与只读翻查核心模块 `src/etl_agent/memory/archive.py`**
  - 本地个人日志统一落盘至 `memory_data/logs/YYYY-MM-DD.jsonl`（`memory_data/` 已加入 `.gitignore` 防泄露）
  - 实现按天分区的只追加写入（记录 `timestamp`、`agent`、`session_id`、`user_id`、`user_text`、`assistant_text`）
  - 实现纯只读检索函数 `search_chat_logs(keyword, date, agent, limit)`（支持按日期、关键词、角色筛选历史原话）
- [ ] **L1-2：接入 DE（`:8001`）与 DA（`:8002`）服务**
  - 每轮对话结束后自动追加落盘到当日 ODS 日志
  - 为 DE / DA 挂载只读工具 `search_chat_logs`，纳入 `src/etl_agent/policies/permission.py` 只读白名单，并在 System Prompt 中引导“用户问及历史对话时调用”
- [ ] **L1-3：补充边界单元测试**
  - 新增 `tests/test_memory_archive.py`（覆盖写入、按天分区、关键词/日期过滤、空目录与非法参数兜底）
  - 确保系统 `python3`（3.9）与 `.venv`（3.12）双环境单测全绿
- [ ] **L1-4：端到端实测验收并同步 GitHub**
  - 实测闭环：对话一句 → `/reset` 清空短期会话 → 再问刚才聊过什么，确认 Agent 调 `search_chat_logs` 准确找回原话
  - 按 `AGENTS.md` 规范新建 `fix/` 分支、汇报确认后提 PR 合并至 `main`

### 第二层（L2）：DIM 人物画像维表层（结构化档案）
- [ ] **L2-1：设计按人隔离的结构化档案存储**（`src/etl_agent/memory/profile.py` + 本地 `memory_data/profiles/<user_id>.json`，存用户背景、交互偏好、当前关注项目）
- [ ] **L2-2：对话前自动注入画像上下文**（结合 `RunContext` 旁路身份读取对应用户画像摘要）
- [ ] **L2-3：提供人工确认的画像更新入口 + 单元测试 + PR 发布**（禁止模型静默乱改画像）

### 第三层（L3）：DWS 向量语义记忆层（`sqlite-vec` + `FTS5` + `RRF`）
- [ ] **L3-1：抽离生产级模块 `src/etl_agent/memory/knowledge_store.py`**（复用 `scripts/demo_sqlite_vec.py` 架构，支持 SQLite 文件持久化、距离阈值过滤、无 Ollama / 无 `sqlite-vec` 环境自动降级纯 FTS5）
- [ ] **L3-2：建立「ODS 日志 → 经验卡片」人工确认入库链路**（从历史对话或排错记录提炼结构化条目，经人工确认后写入 L3，防止脏记忆污染）
- [ ] **L3-3：挂载只读语义检索工具 `search_data_knowledge` 至 DE / DA**（纳入白名单，补齐双环境单测并走 PR 发布）
- [ ] **L3-4（可选增强）：定期记忆整理与去重**（类似数仓 T+1 Merge/Dedup，合并重复或过期记忆卡片）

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
