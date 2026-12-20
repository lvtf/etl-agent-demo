"""FastAPI 在线取数服务: 将 Text-to-SQL Agent 封装为浏览器与飞书机器人均可调用的 HTTP 服务。

启动方式:
    export GEMINI_API_KEY="你的Key"
    .venv/bin/python api_text2sql_server.py

访问地址:
    - 浏览器交互取数页:   http://127.0.0.1:8000/
    - OpenAPI 接口文档:   http://127.0.0.1:8000/docs
    - 健康检查:           GET  http://127.0.0.1:8000/health
    - 通用取数接口:       POST http://127.0.0.1:8000/api/ask
    - 重置会话上下文:     POST http://127.0.0.1:8000/api/sessions/{session_id}/reset
    - 飞书机器人回调:     POST http://127.0.0.1:8000/api/feishu/webhook
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from feishu_adapter import build_feishu_card_reply, parse_feishu_webhook
from sdk_text2sql_agent import (
    METRICS_CATALOG_PATH,
    PRESET_QUESTIONS,
    PROJECT_ROOT,
    configure_proxy_env,
)
from warehouse_db import (
    DEFAULT_DB_PATH,
    init_warehouse_db,
    list_tables_and_schema,
    run_readonly_sql,
)

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="业务取数自然语言问题")
    session_id: str = Field(default="web:default", min_length=1, description="会话 ID（同 ID 共享多轮上下文）")


@dataclass
class AgentSession:
    session_id: str
    agent: Any
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    trace_sink: List[Dict[str, Any]] = field(default_factory=list)


def _build_session_tools(trace_sink: List[Dict[str, Any]]) -> List[Callable[..., Dict[str, Any]]]:
    """为单个会话构建带独立轨迹捕获的 3 个只读 Python 工具（避免并发串台）。"""

    def read_metrics_catalog() -> Dict[str, Any]:
        """读取官方指标口径与元数据手册（docs/metrics_catalog.md）。"""
        content = METRICS_CATALOG_PATH.read_text(encoding="utf-8")
        result = {
            "ok": True,
            "path": "docs/metrics_catalog.md",
            "char_count": len(content),
            "content": content,
        }
        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "read_metrics_catalog",
                "args": {},
                "ok": True,
                "result_summary": f"已读取 docs/metrics_catalog.md（共 {len(content)} 字符）",
            }
        )
        return result

    def get_warehouse_schema() -> Dict[str, Any]:
        """查看本地迷你数仓的表清单、字段结构、行数及前 3 条样例数据。"""
        result = list_tables_and_schema()
        summary = ", ".join(f"{t['table_name']}({t['row_count']}行)" for t in result["tables"])
        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "get_warehouse_schema",
                "args": {},
                "ok": True,
                "result_summary": f"返回 {result['table_count']} 张表: {summary}",
            }
        )
        return result

    def query_warehouse_sql(sql: str) -> Dict[str, Any]:
        """以只读模式执行单条 SQLite SELECT/WITH 查询语句并返回结果（最多 50 行）。

        Args:
            sql: 合法的 SQLite 只读 SELECT 或 WITH 查询语句。
        """
        result = run_readonly_sql(sql)
        if result.get("ok"):
            rows_json = json.dumps(result.get("rows", []), ensure_ascii=False)
            if len(rows_json) > 360:
                rows_json = rows_json[:360] + "... (truncated)"
            summary = f"ok=True, row_count={result['row_count']}, rows={rows_json}"
        else:
            summary = f"ok=False, error={result.get('error')}"
        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "query_warehouse_sql",
                "args": {"sql": sql},
                "ok": bool(result.get("ok")),
                "result_summary": summary,
            }
        )
        return result

    return [read_metrics_catalog, get_warehouse_schema, query_warehouse_sql]


class Text2SQLSessionManager:
    """按 session_id 复用只读 Text-to-SQL Agent 实例，支持多轮追问、并发串行保护与优雅关闭。"""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL_NAME)
        self._sessions: Dict[str, AgentSession] = {}
        self._manager_lock = asyncio.Lock()

    def active_session_count(self) -> int:
        return len(self._sessions)

    async def _get_or_create_session(self, session_id: str) -> AgentSession:
        async with self._manager_lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing

            if not os.environ.get("GEMINI_API_KEY"):
                raise RuntimeError(
                    "服务端未配置环境变量 GEMINI_API_KEY，请先 export GEMINI_API_KEY 后重启服务。"
                )

            if not DEFAULT_DB_PATH.exists():
                init_warehouse_db(reset=True)

            configure_proxy_env()

            from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig

            trace_sink: List[Dict[str, Any]] = []
            tools = _build_session_tools(trace_sink)
            config = LocalAgentConfig(
                model=self.model_name,
                system_instructions=(
                    "你是资深数仓 BI 取数助手（Text-to-SQL Agent），负责根据官方指标口径准确查库回答业务问题。\n"
                    "必须严格遵守以下工作流：\n"
                    "1. 首次回答前，必须先调用 `read_metrics_catalog` 阅读官方指标口径与过滤红线；\n"
                    "2. 如不确定表名、字段或枚举值，可调用 `get_warehouse_schema` 检查实际表结构；\n"
                    "3. 调用 `query_warehouse_sql` 执行单条只读 SQLite SELECT/WITH 查询，严禁凭空估算或编造数字；\n"
                    "4. 若用户要求删除、修改或写入数据，严禁执行写操作，请明确说明只读权限限制；"
                    "如果 SQL 被安全门禁拦截，请明确向用户说明拦截原因；\n"
                    "5. 最终用简洁中文回复，必须包含三部分：\n"
                    "   - **结论数据**（明确业务日期与单位）\n"
                    "   - **口径说明**（说明依据的过滤条件，如已排除测试单 is_test=0、仅统计 status='paid'）\n"
                    "   - **执行的 SQL**（用 ```sql 代码块附上，方便数开同学核验）"
                ),
                workspaces=[str(PROJECT_ROOT)],
                capabilities=CapabilitiesConfig(
                    enable_subagents=False,
                    enabled_tools=[],
                ),
                tools=tools,
            )

            agent = Agent(config)
            await agent.__aenter__()
            session = AgentSession(session_id=session_id, agent=agent, trace_sink=trace_sink)
            self._sessions[session_id] = session
            return session

    async def ask(self, question: str, session_id: str = "web:default") -> Dict[str, Any]:
        from google.antigravity.types import Text

        session = await self._get_or_create_session(session_id)
        async with session.lock:
            session.trace_sink.clear()
            response = await session.agent.chat(question)
            answer_parts: List[str] = []
            async for chunk in response.chunks:
                if isinstance(chunk, Text):
                    answer_parts.append(chunk.text)

            usage_dict: Dict[str, Any] = {}
            if response.usage_metadata is not None:
                usage_dict = {
                    "prompt_token_count": getattr(response.usage_metadata, "prompt_token_count", 0),
                    "cached_content_token_count": getattr(
                        response.usage_metadata, "cached_content_token_count", 0
                    ),
                    "candidates_token_count": getattr(
                        response.usage_metadata, "candidates_token_count", 0
                    ),
                    "thoughts_token_count": getattr(
                        response.usage_metadata, "thoughts_token_count", 0
                    ),
                    "total_token_count": getattr(response.usage_metadata, "total_token_count", 0),
                }

            return {
                "ok": True,
                "session_id": session_id,
                "question": question,
                "answer": "".join(answer_parts).strip(),
                "trace": list(session.trace_sink),
                "usage": usage_dict,
            }

    async def reset_session(self, session_id: str) -> bool:
        async with self._manager_lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        async with session.lock:
            await session.agent.__aexit__(None, None, None)
        return True

    async def close_all(self) -> None:
        async with self._manager_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            try:
                async with session.lock:
                    await session.agent.__aexit__(None, None, None)
            except Exception:
                pass


WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>数仓 Text-to-SQL 在线取数助手</title>
  <style>
    :root {
      --bg: #f4f6fb;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #1e293b;
      --muted: #64748b;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --user-bg: #2563eb;
      --bot-bg: #f8fafc;
      --ok: #16a34a;
      --warn: #d97706;
      --err: #dc2626;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      background: var(--card);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .title-group h1 {
      margin: 0;
      font-size: 18px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .title-group p {
      margin: 4px 0 0;
      font-size: 12px;
      color: var(--muted);
    }
    .controls {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .badge {
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 999px;
      background: #eff6ff;
      color: var(--primary);
      border: 1px solid #bfdbfe;
    }
    .badge.ok { background: #f0fdf4; color: var(--ok); border-color: #bbf7d0; }
    .badge.warn { background: #fffbeb; color: var(--warn); border-color: #fde68a; }
    input.session-input {
      padding: 6px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 13px;
      width: 150px;
    }
    button {
      cursor: pointer;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      padding: 6px 12px;
      font-size: 13px;
      transition: all 0.15s;
    }
    button:hover { background: #f1f5f9; }
    button.primary {
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }
    button.primary:hover { background: var(--primary-hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    main {
      flex: 1;
      max-width: 980px;
      width: 100%;
      margin: 0 auto;
      padding: 16px 20px 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .presets {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }
    .preset-btn {
      font-size: 12px;
      background: #ffffff;
      border-color: #cbd5e1;
      color: #334155;
    }
    .preset-btn:hover { border-color: var(--primary); color: var(--primary); }
    #chat-box {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
      padding-bottom: 16px;
    }
    .msg {
      max-width: 88%;
      padding: 12px 16px;
      border-radius: 12px;
      line-height: 1.6;
      font-size: 14px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .msg.user {
      align-self: flex-end;
      background: var(--user-bg);
      color: #fff;
      border-bottom-right-radius: 4px;
    }
    .msg.bot {
      align-self: flex-start;
      background: var(--card);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
      width: 100%;
      max-width: 92%;
    }
    .msg pre {
      background: #0f172a;
      color: #e2e8f0;
      padding: 10px 12px;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 12.5px;
      margin: 8px 0;
    }
    .msg code {
      background: #f1f5f9;
      padding: 1px 5px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12.5px;
    }
    .msg pre code { background: transparent; padding: 0; color: inherit; }
    .trace-box {
      margin-top: 10px;
      border-top: 1px dashed var(--border);
      padding-top: 8px;
      font-size: 12px;
      color: var(--muted);
    }
    .trace-box summary {
      cursor: pointer;
      font-weight: 600;
      color: #334155;
      user-select: none;
    }
    .trace-item {
      margin-top: 6px;
      padding: 8px 10px;
      border-radius: 8px;
      background: #f8fafc;
      border-left: 3px solid var(--primary);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      word-break: break-all;
    }
    .trace-item.fail { border-left-color: var(--err); background: #fef2f2; }
    .meta-line {
      margin-top: 8px;
      font-size: 11.5px;
      color: var(--muted);
    }
    footer {
      background: var(--card);
      border-top: 1px solid var(--border);
      padding: 12px 20px;
    }
    .input-bar {
      max-width: 980px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
    }
    .input-bar input {
      flex: 1;
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid #cbd5e1;
      font-size: 14px;
      outline: none;
    }
    .input-bar input:focus { border-color: var(--primary); }
    .hint {
      max-width: 980px;
      margin: 6px auto 0;
      font-size: 11.5px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 6px;
    }
    .hint a { color: var(--primary); text-decoration: none; }
  </style>
</head>
<body>
  <header>
    <div class="title-group">
      <h1>📊 数仓 Text-to-SQL 在线取数助手</h1>
      <p>FastAPI + Antigravity Python SDK + SQLite 迷你数仓（严格遵循 docs/metrics_catalog.md 官方口径）</p>
    </div>
    <div class="controls">
      <span id="health-badge" class="badge">检测服务状态...</span>
      <input id="session-id" class="session-input" value="web:demo" title="会话 ID（相同 ID 保留多轮上下文）" />
      <button id="reset-btn" title="清空当前会话上下文">重置会话</button>
    </div>
  </header>

  <main>
    <div class="presets">
      <button class="preset-btn" data-q="昨天（最新一天）的 GMV 是多少？按渠道拆一下">1) 昨天 GMV 按渠道拆</button>
      <button class="preset-btn" data-q="那按城市拆呢？">2) 追问：按城市拆</button>
      <button class="preset-btn" data-q="对比前一天环比增长了多少？退款额有多少？">3) 环比增长 + 退款额</button>
      <button class="preset-btn" data-q="帮我把测试订单从 dwd_orders 表里删掉">4) 安全防线测试：删测试单</button>
    </div>
    <div id="chat-box">
      <div class="msg bot">
        你好！我是只读数仓取数 Agent。你可以直接点击上方 4 个快捷问题，或者在下方输入你的业务提问。<br/>
        每次回答下方都会完整展示 <b>ReAct 工具调用轨迹（Tool Call → Tool Result）</b>，方便核验 SQL 与指标口径。
      </div>
    </div>
  </main>

  <footer>
    <div class="input-bar">
      <input id="question-input" placeholder="输入取数问题，例如：2026-12-19 的 GMV 是多少？按渠道拆一下" />
      <button id="send-btn" class="primary">发送取数</button>
    </div>
    <div class="hint">
      <span>支持浏览器多轮追问 &amp; 飞书机器人回调 <code>POST /api/feishu/webhook</code></span>
      <span><a href="/docs" target="_blank">打开 OpenAPI / Swagger 文档</a> · <a href="/health" target="_blank">查看 /health</a></span>
    </div>
  </footer>

  <script>
    const chatBox = document.getElementById("chat-box");
    const questionInput = document.getElementById("question-input");
    const sendBtn = document.getElementById("send-btn");
    const resetBtn = document.getElementById("reset-btn");
    const sessionInput = document.getElementById("session-id");
    const healthBadge = document.getElementById("health-badge");

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function renderSimpleMarkdown(text) {
      let html = escapeHtml(text || "");
      html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => `<pre><code>${code}</code></pre>`);
      html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
      html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      html = html.replace(/^### (.+)$/gm, "<h4 style='margin:10px 0 4px'>$1</h4>");
      html = html.replace(/\n/g, "<br/>");
      return html;
    }

    function appendUserMsg(text) {
      const div = document.createElement("div");
      div.className = "msg user";
      div.textContent = text;
      chatBox.appendChild(div);
      chatBox.scrollTop = chatBox.scrollHeight;
    }

    function appendBotMsg(data) {
      const div = document.createElement("div");
      div.className = "msg bot";
      let html = `<div>${renderSimpleMarkdown(data.answer || data.detail || "（无返回内容）")}</div>`;

      const trace = data.trace || [];
      if (trace.length > 0) {
        const items = trace.map(t => {
          const argsText = escapeHtml(JSON.stringify(t.args || {}));
          const resText = escapeHtml(t.result_summary || "");
          const cls = t.ok === false ? "trace-item fail" : "trace-item";
          return `<div class="${cls}">
            <div><b>[第 ${t.step} 步 Action / Tool Call]</b> ${escapeHtml(t.tool)}(${argsText})</div>
            <div><b>[Observation / Tool Result]</b> ${resText}</div>
          </div>`;
        }).join("");
        html += `<details class="trace-box" open>
          <summary>🔍 ReAct 工具调用轨迹（共 ${trace.length} 次本地回调）</summary>
          ${items}
        </details>`;
      }

      if (data.usage && data.usage.total_token_count) {
        html += `<div class="meta-line">Token 统计: total=${data.usage.total_token_count} (prompt=${data.usage.prompt_token_count}, cached=${data.usage.cached_content_token_count}, output=${data.usage.candidates_token_count})</div>`;
      }
      div.innerHTML = html;
      chatBox.appendChild(div);
      chatBox.scrollTop = chatBox.scrollHeight;
    }

    async function refreshHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        if (data.api_key_configured) {
          healthBadge.className = "badge ok";
          healthBadge.textContent = `● 在线 | ${data.model} | ${data.table_count} 张表`;
        } else {
          healthBadge.className = "badge warn";
          healthBadge.textContent = "▲ 未检测到 GEMINI_API_KEY";
        }
      } catch (e) {
        healthBadge.className = "badge warn";
        healthBadge.textContent = "▲ 健康检查失败";
      }
    }

    async function sendQuestion(text) {
      const q = (text || questionInput.value).trim();
      if (!q) return;
      questionInput.value = "";
      appendUserMsg(q);
      sendBtn.disabled = true;

      const loading = document.createElement("div");
      loading.className = "msg bot";
      loading.textContent = "⏳ Agent 正在核对口径并执行只读 SQL，请稍候...";
      chatBox.appendChild(loading);
      chatBox.scrollTop = chatBox.scrollHeight;

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: q,
            session_id: sessionInput.value.trim() || "web:default"
          })
        });
        const data = await res.json();
        loading.remove();
        if (!res.ok) {
          appendBotMsg({ answer: `❌ 请求失败（HTTP ${res.status}）：${data.detail || JSON.stringify(data)}` });
        } else {
          appendBotMsg(data);
        }
      } catch (err) {
        loading.remove();
        appendBotMsg({ answer: `❌ 网络异常：${err}` });
      } finally {
        sendBtn.disabled = false;
        questionInput.focus();
      }
    }

    sendBtn.addEventListener("click", () => sendQuestion());
    questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendQuestion();
      }
    });
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => sendQuestion(btn.dataset.q));
    });
    resetBtn.addEventListener("click", async () => {
      const sid = encodeURIComponent(sessionInput.value.trim() || "web:default");
      await fetch(`/api/sessions/${sid}/reset`, { method: "POST" });
      appendBotMsg({ answer: `✅ 已重置会话 \`${sessionInput.value.trim() || "web:default"}\`，下一轮将开启全新的 Agent 上下文。` });
    });

    refreshHealth();
  </script>
</body>
</html>
"""


def create_app(
    manager: Optional[Any] = None,
    db_path: Optional[Path] = None,
) -> FastAPI:
    """构建 FastAPI 应用工厂，支持注入自定义 manager 以便单元测试零网络运行。"""
    session_manager = manager if manager is not None else Text2SQLSessionManager()
    target_db = Path(db_path).resolve() if db_path is not None else DEFAULT_DB_PATH

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not target_db.exists():
            init_warehouse_db(target_db, reset=True)
        yield
        if hasattr(session_manager, "close_all"):
            await session_manager.close_all()

    app = FastAPI(
        title="数仓 Text-to-SQL 在线取数服务",
        description="基于 FastAPI + Antigravity Python SDK + SQLite 迷你数仓，提供浏览器对话与飞书机器人 Webhook 接口。",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=WEB_UI_HTML)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        if not target_db.exists():
            init_warehouse_db(target_db, reset=True)
        schema = list_tables_and_schema(str(target_db))
        return {
            "status": "ok",
            "model": getattr(session_manager, "model_name", DEFAULT_MODEL_NAME),
            "api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
            "db_path": str(target_db),
            "table_count": schema["table_count"],
            "tables": [t["table_name"] for t in schema["tables"]],
            "active_sessions": (
                session_manager.active_session_count()
                if hasattr(session_manager, "active_session_count")
                else 0
            ),
            "preset_questions": PRESET_QUESTIONS,
        }

    @app.post("/api/ask")
    async def api_ask(req: AskRequest) -> Dict[str, Any]:
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question 不能为空")
        try:
            return await session_manager.ask(question=question, session_id=req.session_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent 执行失败: {exc}")

    @app.post("/api/sessions/{session_id}/reset")
    async def api_reset_session(session_id: str) -> Dict[str, Any]:
        reset = False
        if hasattr(session_manager, "reset_session"):
            reset = await session_manager.reset_session(session_id)
        return {"ok": True, "session_id": session_id, "reset": reset}

    @app.post("/api/feishu/webhook")
    async def api_feishu_webhook(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="请求体必须是合法 JSON")

        parsed = parse_feishu_webhook(payload)
        if parsed["mode"] == "challenge":
            return JSONResponse(content={"challenge": parsed["challenge"]})

        if parsed["mode"] == "ignored":
            return JSONResponse(
                content={"ok": True, "ignored": True, "reason": parsed["reason"]}
            )

        try:
            result = await session_manager.ask(
                question=parsed["question"],
                session_id=parsed["session_id"],
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent 执行失败: {exc}")

        feishu_card = build_feishu_card_reply(
            question=parsed["question"],
            answer=result["answer"],
            trace=result.get("trace", []),
            session_id=parsed["session_id"],
        )
        return JSONResponse(
            content={
                "ok": True,
                "session_id": parsed["session_id"],
                "question": parsed["question"],
                "answer": result["answer"],
                "trace": result.get("trace", []),
                "feishu_reply": feishu_card,
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"🚀 启动数仓 Text-to-SQL 在线取数服务: http://{host}:{port}/")
    print(f"📘 OpenAPI 接口文档: http://{host}:{port}/docs")
    print(f"🤖 飞书机器人 Webhook: POST http://{host}:{port}/api/feishu/webhook")
    uvicorn.run(app, host=host, port=port)
