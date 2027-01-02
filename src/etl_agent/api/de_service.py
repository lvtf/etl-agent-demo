"""DE 数开子 Agent 服务（FastAPI HTTP :8001 + 内嵌 DE 飞书长连接机器人）。

职责与定位:
    - 完全独立的数开子 Agent，不依赖其他服务；
    - 只拥有上游订单样例文件（data/sample_orders.csv）与清洗脚本（clean_orders.py）的只读权限；
    - 默认使用 Antigravity ACP (`agy acp`) 高阶模型，自动加载项目 `.env`；
    - 对外暴露普通 HTTP 接口（供内嵌 DE 飞书机器人与 `:8000` 个人总控小秘书调用）:
        - GET  /health                          健康检查、当前模型与飞书机器人挂载状态
        - POST /api/chat                        多轮自由对话（日常聊天 / 清洗规则解读 / ETL 脏数据排查）
        - POST /api/sessions/{session_id}/reset 重置对话上下文
        - POST /api/model                       热切换高阶模型

启动方式:
    .venv/bin/python de_agent_service.py
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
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
    PROJECT_ROOT,
    configure_proxy_env,
    create_unified_agent,
    find_agy_binary,
    normalize_model_name,
    resolve_agent_backend,
)
from etl_agent.tools.clean_orders import clean_orders, load_csv

DEFAULT_MODEL_NAME = DEFAULT_ACP_MODEL
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_orders.csv"
CLEAN_ORDERS_PATH = PROJECT_ROOT / "src" / "etl_agent" / "tools" / "clean_orders.py"
DIRTY_RATE_THRESHOLD = 0.30


class DEChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="发给 DE 助手的自然语言消息")
    session_id: str = Field(default="feishu-de-default", min_length=1, description="多轮会话隔离 ID")


class SetModelRequest(BaseModel):
    model: str = Field(..., min_length=1, description="目标高阶模型 ID 或快捷别名")


@dataclass
class _ChatSession:
    session_id: str
    agent: Any
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    trace_sink: List[Dict[str, Any]] = field(default_factory=list)


def compute_deterministic_etl_metrics(csv_path: Path = SAMPLE_CSV_PATH) -> Dict[str, Any]:
    """计算确定性 ETL 清洗统计与脏订单明细（0 Token）。"""
    raw_rows = load_csv(csv_path)
    cleaned_rows = clean_orders(raw_rows)
    valid_ids = {str(r["order_id"]) for r in cleaned_rows}
    dirty_rows = [row for row in raw_rows if row.get("order_id", "").strip() not in valid_ids]
    total = len(raw_rows)
    dirty_rate = round((len(dirty_rows) / total), 4) if total > 0 else 0.0
    return {
        "csv_path": str(csv_path),
        "total_rows": total,
        "valid_rows": len(cleaned_rows),
        "dirty_rows_count": len(dirty_rows),
        "dirty_rate": dirty_rate,
        "threshold": DIRTY_RATE_THRESHOLD,
        "alert_triggered": dirty_rate > DIRTY_RATE_THRESHOLD,
        "dirty_rows": dirty_rows,
    }


def _build_de_readonly_tools(trace_sink: List[Dict[str, Any]]) -> List[Any]:
    def de_inspect_dirty_rows() -> Dict[str, Any]:
        """检查上游订单样例文件 data/sample_orders.csv 的脏数据占比与异常明细。"""
        metrics = compute_deterministic_etl_metrics()
        print(
            f"  [DE Agent :8001] <<< [Tool Result] de_inspect_dirty_rows -> "
            f"total={metrics['total_rows']}, dirty={metrics['dirty_rows_count']} ({metrics['dirty_rate']:.1%})",
            flush=True,
        )
        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "de_inspect_dirty_rows",
                "args": {},
                "result_summary": f"dirty={metrics['dirty_rows_count']}/{metrics['total_rows']} ({metrics['dirty_rate']:.1%})",
            }
        )
        return metrics

    def de_read_clean_orders_code() -> Dict[str, Any]:
        """只读查看清洗脚本 clean_orders.py 的过滤规则源码。"""
        code = CLEAN_ORDERS_PATH.read_text(encoding="utf-8")
        print(
            f"  [DE Agent :8001] <<< [Tool Result] de_read_clean_orders_code -> 读取 {len(code)} 字符",
            flush=True,
        )
        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "de_read_clean_orders_code",
                "args": {},
                "result_summary": f"已读取 clean_orders.py ({len(code)} 字符)",
            }
        )
        return {"ok": True, "path": "clean_orders.py", "content": code}

    return [de_inspect_dirty_rows, de_read_clean_orders_code]


class DEAgentRunner:
    """封装独立 DE 子 Agent 的多轮会话管理、只读工具与高阶模型热切换。"""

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
        self._chat_sessions: Dict[str, _ChatSession] = {}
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

    async def _get_or_create_chat_session(self, session_id: str) -> _ChatSession:
        async with self._chat_lock:
            existing = self._chat_sessions.get(session_id)
            if existing is not None:
                return existing

            configure_proxy_env()
            trace_sink: List[Dict[str, Any]] = []
            tools = _build_de_readonly_tools(trace_sink)
            memory_addon = ""
            if self.memory_store is not None:
                tools = tools + build_memory_tools(
                    self.memory_store,
                    trace_sink,
                    agent_name="de",
                )
                memory_addon = build_memory_system_prompt_addon(self.memory_store)

            def _log_tool_call(name: str, args: Dict[str, Any]) -> None:
                print(f"  [DE Agent :8001] >>> [Action / Tool Call] {name}({args})", flush=True)

            agent = create_unified_agent(
                system_instructions=(
                    "你是数开团队（DE）的智能助手，运行在 Antigravity ACP 高阶模型之上。\n"
                    "交互原则：\n"
                    "1. 当用户日常打招呼（如「你好」）、询问你的模型/能力、或咨询通用数仓/ETL/SQL/调度知识时，"
                    "直接用简洁友好的中文自然回答，**不要**无故调用质检工具；\n"
                    "2. 当用户要求检查数据质量、排查脏订单、或查看清洗规则 `clean_orders.py` 时，"
                    "按需调用只读工具 `de_inspect_dirty_rows` 和 `de_read_clean_orders_code`，基于真实数据给出清晰诊断与建议；\n"
                    "3. 除受控画像工具 `update_profile` 外，你拥有只读权限，严禁修改任何代码、配置或执行写操作。"
                    + memory_addon
                ),
                cwd=PROJECT_ROOT,
                tools=tools,
                model_name=self.model_name,
                backend=self.backend,
                mcp_server_name="etl_de_tools",
                readonly_guard=True,
                on_tool_call=_log_tool_call,
            )
            await agent.__aenter__()
            sess = _ChatSession(session_id=session_id, agent=agent, trace_sink=trace_sink)
            self._chat_sessions[session_id] = sess
            return sess

    async def chat(self, message: str, session_id: str = "feishu-de-default") -> Dict[str, Any]:
        sess = await self._get_or_create_chat_session(session_id)
        async with sess.lock:
            print(
                f"\n💬 [DE 服务 :8001] session={session_id} | backend={self.backend} | "
                f"model={self.model_name} | message={message}",
                flush=True,
            )
            sess.trace_sink.clear()
            prompt_for_agent = message
            if self.memory_store is not None and self.memory_store.supports_semantic_memory():
                try:
                    recalled = self.memory_store.recall_memories(query=message, scope="de", top_k=5)
                    recalled_block = format_recalled_memories_block(recalled)
                    if recalled_block:
                        prompt_for_agent = f"{recalled_block}\n\n【用户当前消息】\n{message}"
                        sess.trace_sink.append(
                            {
                                "step": len(sess.trace_sink) + 1,
                                "tool": "pre_recall_memories",
                                "args": {"scope": "de", "top_k": 5},
                                "ok": True,
                                "result_summary": f"自动预召回 {len(recalled)} 条 L2 语义记忆注入上下文",
                            }
                        )
                except Exception as exc:
                    print(f"  [DE Memory] L2 预召回异常（降级跳过）: {exc}", flush=True)
            result = await sess.agent.ask(prompt_for_agent)
            if self.memory_store is not None:
                try:
                    self.memory_store.append_log(
                        agent="de",
                        session_id=session_id,
                        user_text=message,
                        assistant_text=result.text,
                    )
                except Exception as exc:
                    print(f"  [DE Memory] 归档日志写入失败（不影响正常回复）: {exc}", flush=True)
                try:
                    self.memory_store.schedule_fact_extraction(
                        agent="de",
                        session_id=session_id,
                        user_text=message,
                        assistant_text=result.text,
                    )
                except Exception as exc:
                    print(f"  [DE Memory] 异步提炼投递失败（不影响正常回复）: {exc}", flush=True)
            return {
                "ok": True,
                "session_id": session_id,
                "message": message,
                "answer": result.text,
                "trace": list(sess.trace_sink),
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


DE_WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DE 数开子 Agent 调试台 (:8001)</title>
  <style>
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #f4f6fb; color: #1e293b; }
    main { max-width: 820px; margin: 28px auto; padding: 0 16px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 16px; }
    h1 { margin: 0 0 6px; font-size: 18px; }
    .meta { font-size: 12.5px; color: #64748b; }
    .row { display: flex; gap: 8px; margin-top: 12px; }
    input { flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; }
    button { padding: 10px 16px; border-radius: 8px; border: 0; background: #ea580c; color: #fff; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.55; }
    pre { white-space: pre-wrap; background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px; font-size: 13px; line-height: 1.6; }
  </style>
</head>
<body>
  <main>
    <div class="card">
      <h1>🛠️ DE 数开子 Agent (:8001)</h1>
      <div class="meta" id="status">正在读取运行状态...</div>
      <div class="row">
        <input id="q" value="帮我检查下 sample_orders.csv 的脏数据情况和 clean_orders.py 的清洗规则" />
        <button id="sendBtn" onclick="sendChat()">发送</button>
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
        `引擎: ${d.backend} | 模型: ${d.model} | DE 飞书机器人: ${d.feishu_de_bot_configured ? '已挂载' : '未挂载'}`;
    }
    async function sendChat() {
      const btn = document.getElementById('sendBtn');
      const q = document.getElementById('q').value.trim();
      if (!q) return;
      btn.disabled = true;
      document.getElementById('resultCard').style.display = 'block';
      document.getElementById('answer').textContent = '思考与排查中...';
      try {
        const r = await fetch('/api/chat', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({message: q, session_id: 'web-de-default'})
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


def create_de_app(runner: Optional[Any] = None) -> FastAPI:
    de_runner = runner if runner is not None else DEAgentRunner()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if hasattr(de_runner, "close"):
            await de_runner.close()

    app = FastAPI(
        title="DE 数开子 Agent 服务 (HTTP :8001 + DE Bot)",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=DE_WEB_UI_HTML)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "de-agent",
            "display_name": "DE 数开助手 Agent",
            "description": "负责上游 CSV 脏数据排查、clean_orders.py 清洗规则解读与数开技术对话。",
            "backend": getattr(de_runner, "backend", resolve_agent_backend()),
            "model": getattr(de_runner, "model_name", DEFAULT_MODEL_NAME),
            "acp_ready": bool(find_agy_binary()),
            "feishu_de_bot_configured": bool(
                os.environ.get("DE_FEISHU_APP_ID") and os.environ.get("DE_FEISHU_APP_SECRET")
            ),
        }

    @app.post("/api/model")
    async def api_set_model(req: SetModelRequest) -> Dict[str, Any]:
        if not hasattr(de_runner, "set_model"):
            raise HTTPException(status_code=501, detail="当前 Runner 不支持热切换模型")
        try:
            new_model = await de_runner.set_model(req.model)
            return {
                "ok": True,
                "service": "de-agent",
                "backend": getattr(de_runner, "backend", resolve_agent_backend()),
                "model": new_model,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"切换模型失败: {exc}")

    @app.post("/api/chat")
    async def api_chat(req: DEChatRequest) -> Dict[str, Any]:
        try:
            return await de_runner.chat(message=req.message.strip(), session_id=req.session_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"DE 对话失败: {exc}")

    @app.post("/api/sessions/{session_id}/reset")
    async def api_reset_session(session_id: str) -> Dict[str, Any]:
        reset = False
        if hasattr(de_runner, "reset_session"):
            reset = await de_runner.reset_session(session_id)
        return {"ok": True, "session_id": session_id, "reset": reset}

    return app


app = create_de_app()


def main() -> None:
    import uvicorn
    from etl_agent.api.feishu_de_bot import start_de_feishu_bot_in_background
    from etl_agent.runtime.acp_backend import load_local_dotenv

    load_local_dotenv()
    host = os.environ.get("DE_HOST", "127.0.0.1")
    port = int(os.environ.get("DE_PORT", "8001"))
    self_url = f"http://{host}:{port}"
    service_app = create_de_app()
    print(f"🛠️  启动【DE 数开子 Agent (FastAPI HTTP :8001) + DE 飞书机器人】: {self_url}")
    print(f"💬 对话接口: POST {self_url}/api/chat | 🩺 状态接口: GET {self_url}/health | 🧠 记忆模式: {resolve_memory_mode()}")
    start_de_feishu_bot_in_background(de_url=self_url)
    uvicorn.run(service_app, host=host, port=port)


if __name__ == "__main__":
    main()
