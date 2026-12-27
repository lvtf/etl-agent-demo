# 项目进度与下一步计划（Project Progress）

> 最后更新：2026-12-27 | 基线分支：`main`（最新合并：PR #13）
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

---

## 二、当前正在推进的阶段：受控本地知识库（Ollama `bge-m3` + `sqlite-vec`）

**目标**：借鉴“本地归档 + 向量语义召回 + 关键词全文检索”的长期记忆思路，在保留 DE / DA **只读安全围栏**的前提下，让数据 Agent 能够沉淀并检索历史排错经验、表规范与指标口径变更，同时**写入必须经人工确认**（禁止 Agent 自行写入脏记忆）。

### 分步路线与 TODO 清单

- [x] **Step 0：前置环境与依赖就绪**
  - 本机 `.venv` 已安装 `sqlite-vec`（v0.1.9）
  - 本机 Ollama（`http://127.0.0.1:11434`，纯 CPU）已下载就绪中文向量模型 `bge-m3`（1024 维）
- [x] **Step 1：独立极简学习实验跑通（不动主服务代码）**
  - 独立脚本 `demo_sqlite_vec.py` 已跑通「主表 `knowledge_docs` + 向量虚表 `vec_knowledge` + 全文虚表 `fts_knowledge`」三表事务入库与共享 `rowid`
  - 验证真实 `bge-m3` 语义召回 + SQLite `FTS5` BM25 关键词检索 + `RRF` 混合重排（4/4 数仓测试问题精准 Top-1）
- [ ] **Step 2：封装受控知识库模块并接入 DE / DA Agent**
  - [ ] 抽离生产级模块 `knowledge_store.py`（SQLite 文件持久化、`sqlite-vec` + `FTS5` + `RRF` 混合检索、阈值过滤、无 Ollama 时可降级纯 FTS5 / 单元测试 mock）
  - [ ] 为 `de_agent_service.py` / `da_agent_service.py` 挂载只读工具 `search_data_knowledge`，并纳入 `acp_agent_backend.py` 白名单放行
  - [ ] 提供**人工确认才能落盘**的写入入口（如受控 HTTP 接口 / `:8000` 控制台“沉淀为经验”按钮或显式指令）
  - [ ] 补充边界单元测试（覆盖 Python 3.9 系统环境与 `.venv` 全量测试，确保无 Ollama / 无 `sqlite-vec` 环境下 CI 依然全绿）
  - [ ] 按 `AGENTS.md` 规范新建 `fix/` 分支、汇报确认后提 PR 合并至 `main`
- [ ] **Step 3：后续可选演进方向**
  - [ ] 定期记忆整理与去重（类似数仓定期 Merge/Dedup，合并重复经验卡片）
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
