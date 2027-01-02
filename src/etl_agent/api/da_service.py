"""DA 数分子 Agent 服务（FastAPI HTTP :8002 + 内嵌 DA 飞书长连接机器人）。

职责与定位:
    - 完全独立的数分子 Agent，不依赖 DE 服务（已去除横向 A2A 耦合）；
    - 只拥有本地 SQLite 只读数仓（data/warehouse.db）与指标口径手册（docs/metrics_catalog.md）的只读权限；
    - 默认使用 Antigravity ACP (`agy acp`) 高阶模型，自动加载项目 `.env`；
    - 对外暴露普通 HTTP 接口（供内嵌 DA 飞书机器人与 `:8000` 个人总控小秘书调用）:
        - GET  /                                简洁浏览器调试页
        - GET  /health                          健康检查、当前模型与飞书机器人挂载状态
        - POST /api/ask                         多轮对话与 Text-to-SQL 只读查数
        - POST /api/sessions/{session_id}/reset 重置对话上下文
        - POST /api/model                       热切换高阶模型

启动方式:
    .venv/bin/python da_agent_service.py
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from etl_agent.memory import (
    MemoryStore,
    build_memory_system_prompt_addon,
    build_memory_tools,
    format_recalled_memories_block,
    get_default_memory_store,
    resolve_memory_mode,
)
from etl_agent.runtime.acp_backend import (
    DEFAULT_ACP_MODEL,
    METRICS_CATALOG_PATH,
    PROJECT_ROOT,
    configure_proxy_env,
    create_unified_agent,
    find_agy_binary,
    normalize_model_name,
    resolve_agent_backend,
)
from etl_agent.tools.warehouse_db import (
    DEFAULT_DB_PATH,
    init_warehouse_db,
    list_tables_and_schema,
    run_readonly_sql,
)

DEFAULT_MODEL_NAME = DEFAULT_ACP_MODEL


class DAChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="发给 DA 助手的日常提问或取数问题")
    session_id: str = Field(default="feishu-da-default", min_length=1, description="多轮会话隔离 ID")


class SetModelRequest(BaseModel):
    model: str = Field(..., min_length=1, description="目标高阶模型 ID 或快捷别名")


@dataclass
class _DASession:
    session_id: str
    agent: Any
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    trace_sink: List[Dict[str, Any]] = field(default_factory=list)


class DAAgentRunner:
    """封装独立 DA 子 Agent 的多轮会话管理、只读 Text-to-SQL 工具与高阶模型热切换。"""

    def __init__(
        self,
        model_name: Optional[str] = None,
        backend: Optional[str] = None,
        memory_store: Optional[MemoryStore] = None,
        memory_mode: Optional[str] = None,
    ) -> None:
        self.backend = resolve_agent_backend(backend)
        self.model_name = normalize_model_name(model_name, self.backend)
        self.memory_mode = resolve_memory_mode(memory_mode)
        self.memory_store: Optional[MemoryStore] = (
            None if self.memory_mode == "off" else (memory_store or get_default_memory_store(mode=self.memory_mode))
        )
        self._chat_sessions: Dict[str, _DASession] = {}
        self._chat_lock = asyncio.Lock()

    async def set_model(self, model_name: str) -> str:
        normalized = normalize_model_name(model_name, self.backend)
        self.model_name = normalized
        async with self._chat_lock:
            sessions = list(self._chat_sessions.values())
        for sess in sessions:
            async with sess.lock:
                if hasattr(sess.agent, "set_model"):
                    await sess.agent.set_model(normalized)
        return normalized

    async def _get_or_create_chat_session(self, session_id: str) -> _DASession:
        async with self._chat_lock:
            existing = self._chat_sessions.get(session_id)
            if existing is not None:
                return existing

            if not DEFAULT_DB_PATH.exists():
                init_warehouse_db(reset=True)

            configure_proxy_env()
            trace_sink: List[Dict[str, Any]] = []

            def read_metrics_catalog() -> Dict[str, Any]:
                """读取官方指标口径与元数据手册（docs/metrics_catalog.md）。"""
                content = METRICS_CATALOG_PATH.read_text(encoding="utf-8")
                trace_sink.append(
                    {
                        "step": len(trace_sink) + 1,
                        "tool": "read_metrics_catalog",
                        "args": {},
                        "ok": True,
                        "result_summary": f"已读取 docs/metrics_catalog.md（共 {len(content)} 字符）",
                    }
                )
                return {"ok": True, "path": "docs/metrics_catalog.md", "content": content}

            def get_warehouse_schema() -> Dict[str, Any]:
                """查看本地迷你数仓的表清单、字段结构、行数及前 3 条样例数据。"""
                res = list_tables_and_schema()
                summary = ", ".join(f"{t['table_name']}({t['row_count']}行)" for t in res["tables"])
                trace_sink.append(
                    {
                        "step": len(trace_sink) + 1,
                        "tool": "get_warehouse_schema",
                        "args": {},
                        "ok": True,
                        "result_summary": f"返回 {res['table_count']} 张表: {summary}",
                    }
                )
                return res

            def query_warehouse_sql(sql: str) -> Dict[str, Any]:
                """以只读模式执行单条 SQLite SELECT/WITH 查询并返回结果（最多 50 行）。

                Args:
                    sql: 合法的 SQLite 只读 SELECT 或 WITH 查询语句。
                """
                res = run_readonly_sql(sql)
                if res.get("ok"):
                    rows_preview = json.dumps(res.get("rows", []), ensure_ascii=False)[:260]
                    summary = f"ok=True, row_count={res['row_count']}, rows={rows_preview}"
                else:
                    summary = f"ok=False, error={res.get('error')}"
                trace_sink.append(
                    {
                        "step": len(trace_sink) + 1,
                        "tool": "query_warehouse_sql",
                        "args": {"sql": sql},
                        "ok": bool(res.get("ok")),
                        "result_summary": summary,
                    }
                )
                return res

            def _log_tool_call(name: str, args: Dict[str, Any]) -> None:
                print(f"  [DA Agent :8002] >>> [Action / Tool Call] {name}({args})", flush=True)

            memory_tools: List[Any] = []
            memory_addon = ""
            if self.memory_store is not None:
                memory_tools = build_memory_tools(
                    self.memory_store,
                    trace_sink,
                    agent_name="da",
                )
                memory_addon = build_memory_system_prompt_addon(self.memory_store)

            agent = create_unified_agent(
                system_instructions=(
                    "你是数分团队（DA）的智能助手，运行在 Antigravity ACP 高阶模型之上，兼顾日常对话与数仓 Text-to-SQL 取数。\n"
                    "交互原则：\n"
                    "1. 当用户日常打招呼（如「你好」）、询问当前模型/能力、或咨询通用分析方法时，"
                    "直接用简洁友好的中文自然回复，**不要**强行查库；\n"
                    "2. 当用户提出具体数据/指标/GMV/订单/渠道/城市/退款等查数问题时，必须严格按流程执行：\n"
                    "   - 先调用 `read_metrics_catalog` 确认官方口径（过滤 `is_test = 0`、`status = 'paid'`）；\n"
                    "   - 必要时调用 `get_warehouse_schema` 查看表结构；\n"
                    "   - 调用 `query_warehouse_sql` 执行只读 SQL 查询，严禁编造数字；\n"
                    "   - 查数回答包含：结论数据、口径说明、执行的 SQL 代码块；\n"
                    "3. 除受控画像工具 `update_profile` 外，若用户要求删除/修改数据，严禁写操作并说明只读权限边界。"
                    + memory_addon
                ),
                cwd=PROJECT_ROOT,
                tools=[read_metrics_catalog, get_warehouse_schema, query_warehouse_sql] + memory_tools,
                model_name=self.model_name,
                backend=self.backend,
                mcp_server_name="etl_da_tools",
                readonly_guard=True,
                on_tool_call=_log_tool_call,
            )
            await agent.__aenter__()
            sess = _DASession(session_id=session_id, agent=agent, trace_sink=trace_sink)
            self._chat_sessions[session_id] = sess
            return sess

    async def ask(self, question: str, session_id: str = "feishu-da-default") -> Dict[str, Any]:
        sess = await self._get_or_create_chat_session(session_id)
        async with sess.lock:
            print(
                f"\n💬 [DA 服务 :8002] session={session_id} | backend={self.backend} | "
                f"model={self.model_name} | question={question}",
                flush=True,
            )
            sess.trace_sink.clear()
            prompt_for_agent = question
            if self.memory_store is not None and self.memory_store.supports_semantic_memory():
                try:
                    recalled = self.memory_store.recall_memories(query=question, scope="da", top_k=5)
                    recalled_block = format_recalled_memories_block(recalled)
                    if recalled_block:
                        prompt_for_agent = f"{recalled_block}\n\n【用户当前问题】\n{question}"
                        sess.trace_sink.append(
                            {
                                "step": len(sess.trace_sink) + 1,
                                "tool": "pre_recall_memories",
                                "args": {"scope": "da", "top_k": 5},
                                "ok": True,
                                "result_summary": f"自动预召回 {len(recalled)} 条 L2 语义记忆注入上下文",
                            }
                        )
                except Exception as exc:
                    print(f"  [DA Memory] L2 预召回异常（降级跳过）: {exc}", flush=True)
            result = await sess.agent.ask(prompt_for_agent)
            if self.memory_store is not None:
                try:
                    self.memory_store.append_log(
                        agent="da",
                        session_id=session_id,
                        user_text=question,
                        assistant_text=result.text,
                    )
                except Exception as exc:
                    print(f"  [DA Memory] 归档日志写入失败（不影响正常回复）: {exc}", flush=True)
                try:
                    self.memory_store.schedule_fact_extraction(
                        agent="da",
                        session_id=session_id,
                        user_text=question,
                        assistant_text=result.text,
                    )
                except Exception as exc:
                    print(f"  [DA Memory] 异步提炼投递失败（不影响正常回复）: {exc}", flush=True)
            return {
                "ok": True,
                "session_id": session_id,
                "question": question,
                "answer": result.text,
                "trace": list(sess.trace_sink),
                "usage": dict(result.usage),
                "tokens": result.total_tokens,
                "model": result.model or self.model_name,
                "backend": result.backend or self.backend,
            }

    async def reset_session(self, session_id: str) -> bool:
        async with self._chat_lock:
            sess = self._chat_sessions.pop(session_id, None)
        if sess is None:
            return False
        async with sess.lock:
            await sess.agent.__aexit__(None, None, None)
        return True

    async def close(self) -> None:
        async with self._chat_lock:
            sessions = list(self._chat_sessions.values())
            self._chat_sessions.clear()
        for sess in sessions:
            try:
                async with sess.lock:
                    await sess.agent.__aexit__(None, None, None)
            except Exception:
                pass
        if self.memory_store is not None:
            self.memory_store.close()


DA_WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DA 数分子 Agent 调试台 (:8002)</title>
  <style>
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #f4f6fb; color: #1e293b; }
    main { max-width: 820px; margin: 28px auto; padding: 0 16px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 16px; }
    h1 { margin: 0 0 6px; font-size: 18px; }
    .meta { font-size: 12.5px; color: #64748b; }
    .row { display: flex; gap: 8px; margin-top: 12px; }
    input { flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; }
    button { padding: 10px 16px; border-radius: 8px; border: 0; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.55; }
    pre { white-space: pre-wrap; background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px; font-size: 13px; line-height: 1.6; }
  </style>
</head>
<body>
  <main>
    <div class="card">
      <h1>📊 DA 数分子 Agent (:8002)</h1>
      <div class="meta" id="status">正在读取运行状态...</div>
      <div class="row">
        <input id="q" value="2026-12-19 的成交净 GMV 是多少？按渠道拆一下" />
        <button id="sendBtn" onclick="sendAsk()">发送</button>
      </div>
    </div>
    <div class="card" id="resultCard" style="display:none;">
      <div class="meta" id="traceInfo"></div>
      <pre id="answer"></pre>
    </div>
  </main>
  <script>
    async function loadHealth() {
      const r = await fetch('/health');
      const d = await r.json();
      document.getElementById('status').textContent =
        `引擎: ${d.backend} | 模型: ${d.model} | DA 飞书机器人: ${d.feishu_da_bot_configured ? '已挂载' : '未挂载'}`;
    }
    async function sendAsk() {
      const btn = document.getElementById('sendBtn');
      const q = document.getElementById('q').value.trim();
      if (!q) return;
      btn.disabled = true;
      document.getElementById('resultCard').style.display = 'block';
      document.getElementById('answer').textContent = '思考与查数中...';
      try {
        const r = await fetch('/api/ask', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question: q, session_id: 'web-da-default'})
        });
        const d = await r.json();
        document.getElementById('traceInfo').textContent =
          `模型: ${d.model || ''} | 工具步数: ${(d.trace || []).length} | Token: ${d.tokens || 0}`;
        document.getElementById('answer').textContent = d.answer || d.detail || JSON.stringify(d);
      } finally {
        btn.disabled = false;
      }
    }
    loadHealth();
  </script>
</body>
</html>
"""


def create_da_app(runner: Optional[Any] = None) -> FastAPI:
    da_runner = runner if runner is not None else DAAgentRunner()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not DEFAULT_DB_PATH.exists():
            init_warehouse_db(reset=True)
        yield
        if hasattr(da_runner, "close"):
            await da_runner.close()

    app = FastAPI(
        title="DA 数分子 Agent 服务 (HTTP :8002 + DA Bot)",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=DA_WEB_UI_HTML)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "da-agent",
            "display_name": "DA 数分助手 Agent",
            "description": "负责本地数仓只读 Text-to-SQL 取数、指标口径核对与业务数据分析对话。",
            "backend": getattr(da_runner, "backend", resolve_agent_backend()),
            "model": getattr(da_runner, "model_name", DEFAULT_MODEL_NAME),
            "acp_ready": bool(find_agy_binary()),
            "feishu_da_bot_configured": bool(
                os.environ.get("DA_FEISHU_APP_ID") and os.environ.get("DA_FEISHU_APP_SECRET")
            ),
        }

    @app.post("/api/model")
    async def api_set_model(req: SetModelRequest) -> Dict[str, Any]:
        if not hasattr(da_runner, "set_model"):
            raise HTTPException(status_code=501, detail="当前 Runner 不支持热切换模型")
        try:
            new_model = await da_runner.set_model(req.model)
            return {
                "ok": True,
                "service": "da-agent",
                "backend": getattr(da_runner, "backend", resolve_agent_backend()),
                "model": new_model,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"切换模型失败: {exc}")

    @app.post("/api/ask")
    async def api_ask(req: DAChatRequest) -> Dict[str, Any]:
        try:
            return await da_runner.ask(question=req.question.strip(), session_id=req.session_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"DA 对话/取数失败: {exc}")

    @app.post("/api/sessions/{session_id}/reset")
    async def api_reset_session(session_id: str) -> Dict[str, Any]:
        reset = False
        if hasattr(da_runner, "reset_session"):
            reset = await da_runner.reset_session(session_id)
        return {"ok": True, "session_id": session_id, "reset": reset}

    return app


app = create_da_app()


def main() -> None:
    import uvicorn
    from etl_agent.api.feishu_da_bot import start_da_feishu_bot_in_background
    from etl_agent.runtime.acp_backend import load_local_dotenv

    load_local_dotenv()
    host = os.environ.get("DA_HOST", "127.0.0.1")
    port = int(os.environ.get("DA_PORT", "8002"))
    self_url = f"http://{host}:{port}"
    service_app = create_da_app()
    print(f"📊 启动【DA 数分子 Agent (FastAPI HTTP :8002) + DA 飞书机器人】: {self_url}/")
    print(f"💬 对话/取数接口: POST {self_url}/api/ask | 🩺 状态接口: GET {self_url}/health | 🧠 记忆模式: {resolve_memory_mode()}")
    start_da_feishu_bot_in_background(da_url=self_url)
    uvicorn.run(service_app, host=host, port=port)


if __name__ == "__main__":
    main()
