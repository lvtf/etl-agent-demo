"""个人总控小秘书 & 子 Agent 统一调度控制台（FastAPI HTTP :8000，无 A2A）。

架构定位（星型主从调度，类似 DolphinScheduler 主控台）:
    1. 确定性控制面（0 Token）:
       - AgentRegistry 只探测各子 Agent 的普通 `GET /health`（在线状态、当前高阶模型、飞书 Bot 挂载状态、延迟）；
       - CallAuditLedger 精准统计派活次数、成功率、耗时与 Token 账单。
    2. 总控小秘书（Supervisor，纯大脑不碰底表）:
       - 默认运行在 Antigravity ACP 高阶模型之上；
       - 通过普通 HTTP 分别调度完全独立的子 Agent：
         * `call_de_agent(message)` -> `POST :8001/api/chat`
         * `call_da_agent(question)` -> `POST :8002/api/ask`

启动方式:
    .venv/bin/python supervisor_agent_service.py
    # 浏览器打开: http://127.0.0.1:8000/
"""

import asyncio
from contextlib import asynccontextmanager
import os
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from acp_agent_backend import (
    DEFAULT_ACP_MODEL,
    PROJECT_ROOT,
    RECOMMENDED_ACP_MODELS,
    configure_proxy_env,
    create_unified_agent,
    find_agy_binary,
    http_post_json,
    normalize_model_name,
    resolve_agent_backend,
)
from agent_registry_core import (
    AgentRegistry,
    CallAuditLedger,
    dispatch_da_task,
    dispatch_de_task,
)

DEFAULT_MODEL_NAME = DEFAULT_ACP_MODEL


class ConciergeAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="发给个人总控小秘书的自然语言指令")


class SetModelRequest(BaseModel):
    model: str = Field(..., min_length=1, description="目标高阶模型 ID 或快捷别名")
    sync_workers: bool = Field(default=False, description="是否同步热切换所有已注册子 Agent 的模型")


class RegisterAgentRequest(BaseModel):
    url: str = Field(..., min_length=8, description="子 Agent HTTP 地址，例如 http://127.0.0.1:8003")
    alias: Optional[str] = Field(default=None, description="可选显示别名")
    role: str = Field(default="custom_worker", description="角色标签，例如 de_worker / da_worker / custom_worker")
    endpoint: str = Field(default="/api/chat", description="该子 Agent 的对话接口路径")


class SupervisorConciergeRunner:
    """个人总控小秘书：通过普通 HTTP 统一编排独立的 DE (:8001) 与 DA (:8002) 子 Agent。"""

    def __init__(
        self,
        registry: AgentRegistry,
        ledger: CallAuditLedger,
        model_name: Optional[str] = None,
        backend: Optional[str] = None,
        de_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
        da_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
    ) -> None:
        self.registry = registry
        self.ledger = ledger
        self.backend = resolve_agent_backend(backend)
        self.model_name = normalize_model_name(model_name, self.backend)
        self._de_caller = de_caller
        self._da_caller = da_caller
        self._lock = asyncio.Lock()
        self._agent: Optional[Any] = None
        self._trace_sink: List[Dict[str, Any]] = []
        self._turn_worker_tokens: Dict[str, int] = {"de_service": 0, "da_service": 0}

    async def set_model(self, model_name: str) -> str:
        normalized = normalize_model_name(model_name, self.backend)
        async with self._lock:
            self.model_name = normalized
            if self._agent is not None and hasattr(self._agent, "set_model"):
                await self._agent.set_model(normalized)
        return normalized

    async def _ensure_agent(self) -> Any:
        if self._agent is not None:
            return self._agent

        configure_proxy_env()
        runner = self

        def list_registered_agents() -> Dict[str, Any]:
            """实时探测所有已注册子 Agent 的在线状态、运行模型、飞书机器人挂载情况与延迟。"""
            agents = runner.registry.refresh_all()
            online_count = sum(1 for a in agents if a["status"] == "online")
            roster_text = runner.registry.build_supervisor_roster_prompt()
            summary = f"已探测 {len(agents)} 个子 Agent，在线 {online_count} 个"
            print(f"  [总控小秘书 :8000] <<< [控制面] list_registered_agents -> {summary}", flush=True)
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "control_plane",
                    "service": "agent-registry (:8000)",
                    "tool": "list_registered_agents",
                    "args": {},
                    "ok": True,
                    "result_summary": summary,
                }
            )
            return {"ok": True, "total": len(agents), "online": online_count, "roster_text": roster_text, "agents": agents}

        def call_de_agent(message: str) -> Dict[str, Any]:
            """通过普通 HTTP 派活给 DE 数开子 Agent (:8001/api/chat)，处理脏数据排查、清洗规则解读与数开问题。

            Args:
                message: 需要 DE 子 Agent 执行的具体任务描述。
            """
            print(f"  [总控小秘书 :8000] 📡 [HTTP 派活 -> DE :8001] {message}", flush=True)
            res = dispatch_de_task(
                registry=runner.registry,
                ledger=runner.ledger,
                message=message,
                de_caller=runner._de_caller,
            )
            ok = bool(res.get("ok"))
            de_tokens = int(res.get("tokens") or 0)
            runner._turn_worker_tokens["de_service"] += de_tokens
            summary = (
                f"ok=True, model={res.get('model')}, tokens={de_tokens}"
                if ok
                else f"离线/失败: {res.get('error')}"
            )
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "http_delegate",
                    "service": "supervisor (:8000) -> de-agent (:8001)",
                    "tool": "call_de_agent",
                    "args": {"message": message},
                    "ok": ok,
                    "result_summary": summary,
                    "nested_trace": res.get("trace", []),
                }
            )
            return res

        def call_da_agent(question: str) -> Dict[str, Any]:
            """通过普通 HTTP 派活给 DA 数分子 Agent (:8002/api/ask)，处理指标口径查询、Text-to-SQL 取数与业务分析。

            Args:
                question: 需要 DA 子 Agent 回答的业务数据问题。
            """
            print(f"  [总控小秘书 :8000] 📡 [HTTP 派活 -> DA :8002] {question}", flush=True)
            res = dispatch_da_task(
                registry=runner.registry,
                ledger=runner.ledger,
                question=question,
                da_caller=runner._da_caller,
            )
            ok = bool(res.get("ok"))
            da_tokens = int(res.get("tokens") or 0)
            runner._turn_worker_tokens["da_service"] += da_tokens
            summary = (
                f"ok=True, model={res.get('model')}, tokens={da_tokens}"
                if ok
                else f"离线/失败: {res.get('error')}"
            )
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "http_delegate",
                    "service": "supervisor (:8000) -> da-agent (:8002)",
                    "tool": "call_da_agent",
                    "args": {"question": question},
                    "ok": ok,
                    "result_summary": summary,
                    "nested_trace": res.get("trace", []),
                }
            )
            return res

        def get_agent_usage_bill() -> Dict[str, Any]:
            """查询确定性控制面账单：查看各子 Agent 的调用次数、成功率、耗时与 Token 消耗。"""
            stats = runner.ledger.get_stats()
            summary = (
                f"派活总次数={stats['total_delegated_calls']}, "
                f"成功率={stats['success_rate']:.1%}, 累计总 Token={stats['grand_total_tokens']}"
            )
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "control_plane",
                    "service": "audit-ledger (:8000)",
                    "tool": "get_agent_usage_bill",
                    "args": {},
                    "ok": True,
                    "result_summary": summary,
                }
            )
            return {"ok": True, "stats": stats}

        def _log_tool_call(name: str, args: Dict[str, Any]) -> None:
            print(f"  [总控小秘书 :8000] >>> [Action / Tool Call] {name}({args})", flush=True)

        agent = create_unified_agent(
            system_instructions=(
                "你是用户的「个人总控小秘书 Agent（Supervisor）」，运行在统一调度控制台 (:8000) 之上。\n"
                "你的职责边界清晰：\n"
                "1. 你自己不直接读数仓 SQLite，也不直接读 CSV 或清洗代码；需要具体执行时，通过普通 HTTP 派活给 DE (:8001) 或 DA (:8002) 子 Agent。\n"
                "2. 你手头有 4 个工具：\n"
                "   - `list_registered_agents()`：查看子 Agent 在线花名册；\n"
                "   - `call_de_agent(message)`：派活给 DE 数开助手查脏数据或清洗规则；\n"
                "   - `call_da_agent(question)`：派活给 DA 数分助手查数仓指标与业务拆解；\n"
                "   - `get_agent_usage_bill()`：查调用审计与 Token 账单。\n"
                "3. 编排原则（DE 与 DA 是完全独立的两个服务，彼此互不通信，全由你统一按需派活）：\n"
                "   - 纯数开问题（脏数据、CSV 异常、clean_orders.py 规则）-> 只调 `call_de_agent`；\n"
                "   - 纯数分问题（GMV、渠道拆解、指标口径、Text-to-SQL 取数）-> 只调 `call_da_agent`；\n"
                "   - 跨领域综合问题（既要查清洗质量又要查经营指标）-> 由你分别调用 `call_de_agent` 和 `call_da_agent`，拿到两份独立结果后合并汇报；\n"
                "   - 若某子 Agent 离线，严禁编造数据，必须如实说明并给出启动命令。\n"
                "4. 用简洁结构化中文回复。"
            ),
            cwd=PROJECT_ROOT,
            tools=[list_registered_agents, call_de_agent, call_da_agent, get_agent_usage_bill],
            model_name=self.model_name,
            backend=self.backend,
            mcp_server_name="etl_supervisor_tools",
            readonly_guard=True,
            on_tool_call=_log_tool_call,
        )
        await agent.__aenter__()
        self._agent = agent
        return agent

    async def ask(self, question: str) -> Dict[str, Any]:
        async with self._lock:
            print(
                f"\n🧭 [总控小秘书 :8000] 收到指令 (backend={self.backend}, model={self.model_name}): {question}",
                flush=True,
            )
            self._trace_sink.clear()
            self._turn_worker_tokens = {"de_service": 0, "da_service": 0}

            registry_snapshot = await asyncio.to_thread(self.registry.refresh_all)
            roster_prompt = self.registry.build_supervisor_roster_prompt()
            agent = await self._ensure_agent()

            prompt = (
                f"【当前子 Agent 在线状态快照（0 Token 探测）】\n{roster_prompt}\n\n"
                f"【用户指令】\n{question}\n\n"
                "请自主决定是否派活给 DE / DA 子 Agent，并汇总清晰答复。"
            )
            result = await agent.ask(prompt)

            sup_tokens = result.total_tokens
            self.ledger.record_supervisor_turn(sup_tokens)

            de_tokens = self._turn_worker_tokens["de_service"]
            da_tokens = self._turn_worker_tokens["da_service"]
            return {
                "ok": True,
                "question": question,
                "answer": result.text,
                "model": result.model or self.model_name,
                "backend": result.backend or self.backend,
                "trace": list(self._trace_sink),
                "tokens": {
                    "supervisor": sup_tokens,
                    "de_service": de_tokens,
                    "da_service": da_tokens,
                    "turn_total": sup_tokens + de_tokens + da_tokens,
                },
                "registry_snapshot": registry_snapshot,
                "audit_stats": self.ledger.get_stats(),
            }

    async def close(self) -> None:
        async with self._lock:
            if self._agent is not None:
                try:
                    await self._agent.__aexit__(None, None, None)
                finally:
                    self._agent = None


SUPERVISOR_WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>个人总控小秘书 · AI Agent 调度控制台</title>
  <style>
    :root {
      --bg: #f4f6fb;
      --bg-glow: radial-gradient(900px 380px at 15% -10%, rgba(99, 102, 241, 0.14), transparent 60%),
                 radial-gradient(700px 340px at 88% -8%, rgba(14, 165, 233, 0.12), transparent 55%);
      --surface: rgba(255, 255, 255, 0.88);
      --surface-solid: #ffffff;
      --surface-soft: #f8fafc;
      --surface-hover: #f1f5f9;
      --border: rgba(15, 23, 42, 0.08);
      --border-strong: rgba(15, 23, 42, 0.14);
      --text: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --accent: #4f46e5;
      --accent-hover: #4338ca;
      --accent-soft: rgba(79, 70, 229, 0.10);
      --ok: #10b981;
      --ok-bg: rgba(16, 185, 129, 0.10);
      --ok-border: rgba(16, 185, 129, 0.28);
      --err: #ef4444;
      --err-bg: rgba(239, 68, 68, 0.10);
      --err-border: rgba(239, 68, 68, 0.28);
      --bot-bg: rgba(37, 99, 235, 0.09);
      --bot-text: #1d4ed8;
      --bot-border: rgba(37, 99, 235, 0.24);
      --code-bg: #0f172a;
      --code-text: #e2e8f0;
      --inline-code-bg: rgba(15, 23, 42, 0.06);
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
      --shadow-md: 0 8px 28px -12px rgba(15, 23, 42, 0.10), 0 1px 3px rgba(15, 23, 42, 0.05);
      --radius-lg: 16px;
      --radius-md: 12px;
      --radius-sm: 8px;
    }

    [data-theme="dark"] {
      --bg: #0b1120;
      --bg-glow: radial-gradient(900px 420px at 15% -10%, rgba(99, 102, 241, 0.22), transparent 60%),
                 radial-gradient(700px 360px at 88% -8%, rgba(56, 189, 248, 0.15), transparent 55%);
      --surface: rgba(15, 23, 42, 0.82);
      --surface-solid: #111a2e;
      --surface-soft: #162036;
      --surface-hover: #1e293b;
      --border: rgba(148, 163, 184, 0.14);
      --border-strong: rgba(148, 163, 184, 0.24);
      --text: #f1f5f9;
      --text-secondary: #cbd5e1;
      --text-muted: #94a3b8;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --accent-soft: rgba(99, 102, 241, 0.18);
      --ok: #34d399;
      --ok-bg: rgba(16, 185, 129, 0.14);
      --ok-border: rgba(52, 211, 153, 0.30);
      --err: #f87171;
      --err-bg: rgba(239, 68, 68, 0.14);
      --err-border: rgba(248, 113, 113, 0.30);
      --bot-bg: rgba(56, 189, 248, 0.14);
      --bot-text: #7dd3fc;
      --bot-border: rgba(56, 189, 248, 0.28);
      --code-bg: #020617;
      --code-text: #e2e8f0;
      --inline-code-bg: rgba(148, 163, 184, 0.16);
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35);
      --shadow-md: 0 12px 32px -12px rgba(0, 0, 0, 0.55);
    }

    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      background-color: var(--bg);
      background-image: var(--bg-glow);
      background-attachment: fixed;
      color: var(--text);
      -webkit-font-smoothing: antialiased;
      display: flex;
      flex-direction: column;
    }

    /* Top Glass Header */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 30;
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .brand-orb {
      width: 36px; height: 36px; border-radius: 11px; flex-shrink: 0;
      background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
      box-shadow: 0 6px 16px -4px rgba(79, 70, 229, 0.50);
      display: grid; place-items: center; color: #fff; font-size: 18px;
    }
    .brand-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
    .port-pill {
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--accent-soft); color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .brand-sub { font-size: 12px; color: var(--text-muted); margin-top: 2px; }

    .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .metric-strip {
      display: flex; align-items: center; gap: 6px; padding: 4px 10px;
      background: var(--surface-soft); border: 1px solid var(--border);
      border-radius: 999px; font-size: 12px; color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }
    .metric-chip { display: inline-flex; align-items: center; gap: 5px; padding: 2px 6px; }
    .metric-sep { width: 1px; height: 12px; background: var(--border-strong); }
    .metric-val { font-weight: 700; color: var(--text); }

    .model-bar {
      display: inline-flex; align-items: center; gap: 6px; padding: 3px;
      background: var(--surface-soft); border: 1px solid var(--border);
      border-radius: 10px;
    }
    select, input, textarea {
      font-family: inherit;
      color: var(--text);
      background: var(--surface-solid);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      outline: none;
      transition: border-color .15s, box-shadow .15s;
    }
    select:focus, input:focus, textarea:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-soft);
    }
    .model-bar select {
      border: 0; background: transparent; padding: 5px 8px; font-size: 12.5px; font-weight: 600;
      box-shadow: none;
    }

    .btn {
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      cursor: pointer; border-radius: 9px; border: 1px solid var(--border-strong);
      background: var(--surface-solid); color: var(--text);
      font-size: 12.5px; font-weight: 600; padding: 7px 12px;
      transition: all .15s ease; white-space: nowrap;
    }
    .btn:hover:not(:disabled) { background: var(--surface-hover); transform: translateY(-0.5px); }
    .btn:active:not(:disabled) { transform: translateY(0); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary {
      background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%);
      color: #fff; border-color: transparent;
      box-shadow: 0 4px 12px -3px rgba(79, 70, 229, 0.45);
    }
    .btn-primary:hover:not(:disabled) {
      background: linear-gradient(135deg, #4338ca 0%, #1d4ed8 100%);
      box-shadow: 0 6px 16px -3px rgba(79, 70, 229, 0.55);
    }
    .btn-ghost { background: transparent; border-color: transparent; color: var(--text-secondary); }
    .btn-ghost:hover:not(:disabled) { background: var(--surface-hover); color: var(--text); }
    .btn-icon { width: 34px; height: 34px; padding: 0; border-radius: 9px; font-size: 15px; }
    .btn-sm { padding: 4px 9px; font-size: 11.5px; border-radius: 7px; }
    .btn-danger { color: var(--err); border-color: var(--err-border); background: transparent; }
    .btn-danger:hover:not(:disabled) { background: var(--err-bg); }

    /* Workspace Layout */
    .workspace {
      flex: 1;
      width: 100%;
      max-width: 1380px;
      margin: 0 auto;
      padding: 20px 24px 24px;
      display: grid;
      grid-template-columns: minmax(0, 1.6fr) minmax(340px, 1fr);
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 1020px) {
      .workspace { grid-template-columns: 1fr; padding: 14px; }
    }

    .card {
      background: var(--surface-solid);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      overflow: hidden;
    }

    /* Left: Chat Console */
    .chat-card {
      display: flex;
      flex-direction: column;
      height: calc(100vh - 108px);
      min-height: 580px;
    }
    @media (max-width: 1020px) {
      .chat-card { height: 72vh; min-height: 520px; }
    }
    .card-header {
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      background: var(--surface);
    }
    .card-title-group { display: flex; align-items: center; gap: 8px; }
    .card-title { margin: 0; font-size: 14.5px; font-weight: 700; }
    .subtle-badge {
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--surface-soft); border: 1px solid var(--border); color: var(--text-muted);
    }

    .chat-stream {
      flex: 1;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      scroll-behavior: smooth;
    }

    /* Welcome Empty State */
    .welcome {
      margin: auto 0;
      padding: 20px 10px;
      text-align: center;
      max-width: 640px;
      align-self: center;
    }
    .welcome-icon {
      width: 52px; height: 52px; margin: 0 auto 14px; border-radius: 16px;
      background: linear-gradient(135deg, rgba(79, 70, 229, 0.14), rgba(14, 165, 233, 0.14));
      border: 1px solid rgba(79, 70, 229, 0.22);
      display: grid; place-items: center; font-size: 24px;
    }
    .welcome h2 { margin: 0 0 8px; font-size: 19px; font-weight: 700; letter-spacing: -0.01em; }
    .welcome p { margin: 0 0 20px; font-size: 13.5px; color: var(--text-secondary); line-height: 1.6; }
    .starter-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      text-align: left;
    }
    @media (max-width: 640px) {
      .starter-grid { grid-template-columns: 1fr; }
    }
    .starter-card {
      padding: 12px 14px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: var(--surface-soft);
      cursor: pointer;
      transition: all .16s ease;
    }
    .starter-card:hover {
      border-color: var(--accent);
      background: var(--surface-solid);
      box-shadow: var(--shadow-sm);
      transform: translateY(-1px);
    }
    .starter-title { font-size: 13px; font-weight: 700; color: var(--text); display: flex; align-items: center; gap: 6px; }
    .starter-desc { font-size: 12px; color: var(--text-muted); margin-top: 4px; line-height: 1.45; }

    /* Chat Messages */
    .msg-row { display: flex; flex-direction: column; gap: 6px; max-width: 92%; }
    .msg-row.user { align-self: flex-end; align-items: flex-end; }
    .msg-row.assistant { align-self: flex-start; align-items: stretch; width: 100%; max-width: 100%; }

    .user-bubble {
      background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%);
      color: #fff;
      padding: 11px 15px;
      border-radius: 16px 16px 4px 16px;
      font-size: 14px;
      line-height: 1.6;
      box-shadow: 0 6px 16px -6px rgba(79, 70, 229, 0.45);
      white-space: pre-wrap;
      word-break: break-word;
    }

    .assistant-card {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 4px 16px 16px 16px;
      padding: 14px 16px;
    }
    .assistant-head {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      margin-bottom: 10px; font-size: 12px; color: var(--text-muted); flex-wrap: wrap;
    }
    .assistant-who { display: inline-flex; align-items: center; gap: 6px; font-weight: 700; color: var(--text); }
    .meta-pills { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; font-variant-numeric: tabular-nums; }
    .pill {
      font-size: 11px; padding: 2px 8px; border-radius: 999px;
      background: var(--surface-solid); border: 1px solid var(--border);
      color: var(--text-secondary); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    /* Trace Accordion */
    .trace-details {
      margin-bottom: 12px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--surface-solid);
      overflow: hidden;
    }
    .trace-details summary {
      list-style: none; cursor: pointer; padding: 8px 12px;
      font-size: 12px; font-weight: 600; color: var(--text-secondary);
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      user-select: none;
    }
    .trace-details summary::-webkit-details-marker { display: none; }
    .trace-details[open] summary { border-bottom: 1px solid var(--border); }
    .trace-list { padding: 8px 12px; display: flex; flex-direction: column; gap: 8px; }
    .trace-step {
      display: flex; align-items: flex-start; gap: 8px;
      font-size: 12px; line-height: 1.5; color: var(--text-secondary);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .step-badge {
      flex-shrink: 0; font-size: 10.5px; font-weight: 700; padding: 1px 6px;
      border-radius: 6px; margin-top: 1px;
    }
    .step-badge.ok { background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); }
    .step-badge.fail { background: var(--err-bg); color: var(--err); border: 1px solid var(--err-border); }

    /* Rendered Markdown Body */
    .md-body { font-size: 14px; line-height: 1.72; color: var(--text); word-break: break-word; }
    .md-body h1, .md-body h2, .md-body h3 { margin: 14px 0 6px; font-weight: 700; line-height: 1.35; }
    .md-body h1 { font-size: 17px; }
    .md-body h2 { font-size: 15.5px; }
    .md-body h3 { font-size: 14.5px; }
    .md-body p { margin: 6px 0; }
    .md-body ul, .md-body ol { margin: 6px 0; padding-left: 20px; }
    .md-body li { margin: 3px 0; }
    .md-body code {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12.5px; background: var(--inline-code-bg);
      padding: 1px 5px; border-radius: 5px;
    }
    .md-body pre {
      margin: 10px 0; padding: 12px 14px; border-radius: 10px;
      background: var(--code-bg); color: var(--code-text);
      overflow-x: auto; font-size: 12.5px; line-height: 1.55;
    }
    .md-body pre code { background: transparent; padding: 0; color: inherit; }
    .md-body table {
      width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 13px;
      background: var(--surface-solid); border-radius: 8px; overflow: hidden;
      border: 1px solid var(--border);
    }
    .md-body th, .md-body td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }
    .md-body th { background: var(--surface-hover); font-weight: 700; }

    /* Composer */
    .composer-wrap {
      padding: 12px 16px 14px;
      border-top: 1px solid var(--border);
      background: var(--surface);
    }
    .quick-chips {
      display: flex; gap: 6px; overflow-x: auto; padding-bottom: 8px;
      scrollbar-width: none;
    }
    .quick-chips::-webkit-scrollbar { display: none; }
    .chip {
      flex-shrink: 0; font-size: 11.5px; font-weight: 500;
      padding: 4px 10px; border-radius: 999px;
      background: var(--surface-soft); border: 1px solid var(--border);
      color: var(--text-secondary); cursor: pointer; transition: all .15s;
    }
    .chip:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
    .composer-box {
      display: flex; align-items: flex-end; gap: 10px;
      background: var(--surface-solid);
      border: 1px solid var(--border-strong);
      border-radius: 14px;
      padding: 8px 8px 8px 14px;
      box-shadow: var(--shadow-sm);
      transition: border-color .15s, box-shadow .15s;
    }
    .composer-box:focus-within {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-soft);
    }
    .composer-box textarea {
      flex: 1; border: 0; background: transparent; padding: 5px 0;
      font-size: 14px; line-height: 1.5; resize: none;
      max-height: 140px; min-height: 24px; box-shadow: none;
    }
    .composer-hint {
      font-size: 11px; color: var(--text-muted); margin-top: 6px;
      display: flex; justify-content: space-between; align-items: center;
    }

    /* Right Column: Fleet & Audit */
    .side-col { display: flex; flex-direction: column; gap: 18px; }
    .card-body { padding: 14px 16px; }

    .fleet-list { display: flex; flex-direction: column; gap: 12px; }
    .agent-card {
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: var(--surface-soft);
      padding: 13px 14px;
      transition: border-color .15s, transform .15s;
    }
    .agent-card.online { border-color: var(--ok-border); }
    .agent-card.offline { border-color: var(--err-border); background: var(--err-bg); }
    .agent-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .agent-title { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 700; }

    .pulse-dot {
      width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; position: relative;
    }
    .pulse-dot.online { background: var(--ok); }
    .pulse-dot.online::after {
      content: ""; position: absolute; inset: -3px; border-radius: 50%;
      border: 2px solid var(--ok); opacity: 0.45;
      animation: pulse 2.2s infinite ease-out;
    }
    .pulse-dot.offline { background: var(--err); }
    @keyframes pulse {
      0% { transform: scale(0.8); opacity: 0.6; }
      100% { transform: scale(1.9); opacity: 0; }
    }

    .latency-pill {
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--surface-solid); border: 1px solid var(--border);
      color: var(--text-secondary); font-variant-numeric: tabular-nums;
    }
    .agent-info {
      margin-top: 8px; display: flex; flex-direction: column; gap: 4px;
      font-size: 12px; color: var(--text-secondary);
    }
    .agent-info code {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11.5px; background: var(--inline-code-bg);
      padding: 1px 5px; border-radius: 5px; color: var(--text);
    }
    .agent-footer {
      margin-top: 10px; padding-top: 9px; border-top: 1px dashed var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    }
    .bot-badge {
      display: inline-flex; align-items: center; gap: 5px;
      font-size: 11.5px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    }
    .bot-badge.on { background: var(--bot-bg); color: var(--bot-text); border: 1px solid var(--bot-border); }
    .bot-badge.off { background: var(--surface-solid); color: var(--text-muted); border: 1px solid var(--border); }
    .debug-link {
      font-size: 12px; font-weight: 600; color: var(--accent); text-decoration: none;
    }
    .debug-link:hover { text-decoration: underline; }

    .register-drawer {
      margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border);
      display: none; flex-direction: column; gap: 8px;
    }
    .register-drawer.open { display: flex; }
    .register-drawer input { padding: 8px 10px; font-size: 12.5px; width: 100%; }
    .register-row { display: flex; gap: 8px; }

    /* Audit Ledger */
    .audit-kpis {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px;
    }
    .mini-kpi {
      background: var(--surface-soft); border: 1px solid var(--border);
      border-radius: 10px; padding: 9px 10px;
    }
    .mini-kpi-label { font-size: 11px; color: var(--text-muted); }
    .mini-kpi-val {
      font-size: 15px; font-weight: 700; margin-top: 2px;
      font-variant-numeric: tabular-nums; color: var(--text);
    }
    .rate-bar {
      height: 5px; border-radius: 999px; background: var(--surface-hover);
      overflow: hidden; margin-bottom: 12px;
    }
    .rate-fill {
      height: 100%; border-radius: 999px;
      background: linear-gradient(90deg, #10b981, #38bdf8);
      transition: width .35s ease;
    }
    .audit-feed {
      display: flex; flex-direction: column; gap: 8px;
      max-height: 290px; overflow-y: auto;
    }
    .audit-item {
      padding: 9px 11px; border-radius: 10px;
      background: var(--surface-soft); border: 1px solid var(--border);
      font-size: 12px;
    }
    .audit-item-top {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      font-weight: 600; color: var(--text);
    }
    .audit-item-sub {
      margin-top: 4px; color: var(--text-muted); font-size: 11.5px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .empty-audit {
      text-align: center; padding: 20px 10px; font-size: 12.5px; color: var(--text-muted);
    }

    /* Typing Dots & Toast */
    .typing { display: inline-flex; align-items: center; gap: 5px; padding: 4px 0; }
    .typing span {
      width: 6px; height: 6px; border-radius: 50%; background: var(--accent);
      animation: bounce 1.2s infinite ease-in-out;
    }
    .typing span:nth-child(2) { animation-delay: 0.16s; }
    .typing span:nth-child(3) { animation-delay: 0.32s; }
    @keyframes bounce {
      0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
      40% { transform: scale(1); opacity: 1; }
    }
    .toast {
      position: fixed; right: 22px; bottom: 22px; z-index: 60;
      padding: 10px 15px; border-radius: 11px;
      background: #0f172a; color: #f8fafc; font-size: 13px; font-weight: 500;
      box-shadow: 0 12px 30px -8px rgba(0, 0, 0, 0.35);
      opacity: 0; transform: translateY(10px); pointer-events: none;
      transition: all .22s ease;
    }
    .toast.show { opacity: 1; transform: translateY(0); }
    .toast.err { background: #dc2626; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-orb">🧭</div>
      <div>
        <div class="brand-title-row">
          <h1>个人总控小秘书</h1>
          <span class="port-pill">ACP Hub · :8000</span>
        </div>
        <div class="brand-sub">DE (:8001) 与 DA (:8002) 独立运行 · 小秘书通过普通 HTTP 统一调度并汇总</div>
      </div>
    </div>

    <div class="topbar-right">
      <div class="metric-strip">
        <span class="metric-chip">在线 <span class="metric-val" id="kpiOnline">-</span></span>
        <span class="metric-sep"></span>
        <span class="metric-chip">派活 <span class="metric-val" id="kpiCalls">0</span></span>
        <span class="metric-sep"></span>
        <span class="metric-chip">Token <span class="metric-val" id="kpiTokens">0</span></span>
      </div>

      <div class="model-bar">
        <select id="modelSelect" title="选择高阶模型">
          <option value="neon">Gemini Neon (Medium)</option>
          <option value="neon-high">Gemini Neon (High)</option>
          <option value="opus">Claude Opus 5.5</option>
          <option value="sonnet">Claude Sonnet 5.5</option>
          <option value="carbon">Gemini Carbon</option>
          <option value="helium">Gemini Helium</option>
        </select>
        <button id="syncModelBtn" class="btn btn-primary btn-sm" onclick="syncAllModels()">同步全网</button>
      </div>

      <button class="btn btn-icon" title="刷新所有子 Agent 状态" onclick="refreshRegistry(true)">↻</button>
      <button class="btn btn-icon" id="themeBtn" title="切换深浅色主题" onclick="toggleTheme()">🌙</button>
    </div>
  </header>

  <main class="workspace">
    <!-- Left: Interactive Supervisor Chat -->
    <section class="card chat-card">
      <div class="card-header">
        <div class="card-title-group">
          <h2 class="card-title">小秘书主控工作台</h2>
          <span class="subtle-badge" id="kpiModel">加载模型中...</span>
        </div>
        <button class="btn btn-ghost btn-sm" onclick="clearChat()">清空对话</button>
      </div>

      <div class="chat-stream" id="chatStream">
        <div class="welcome" id="welcomeBox">
          <div class="welcome-icon">✨</div>
          <h2>今天想让哪个子 Agent 帮你干活？</h2>
          <p>DE（数开）与 DA（数分）彼此独立，各自挂着专属飞书机器人；在这里发一句话，小秘书自动决定单派 DE、单派 DA，或同时调度两者汇总给你。</p>
          <div class="starter-grid">
            <div class="starter-card" onclick="usePreset('让 DE 助手检查下上游订单脏数据占比和 clean_orders.py 的清洗过滤逻辑')">
              <div class="starter-title">🛠️ 单派 DE · 查脏数据</div>
              <div class="starter-desc">只调 :8001 检查上游订单脏数据占比与清洗规则</div>
            </div>
            <div class="starter-card" onclick="usePreset('让 DA 助手查一下 2026-12-19 的成交净 GMV 并按渠道拆解')">
              <div class="starter-title">📊 单派 DA · 查净 GMV</div>
              <div class="starter-desc">只调 :8002 按官方口径查库并拆分各渠道贡献</div>
            </div>
            <div class="starter-card" onclick="usePreset('分别派 DE 检查脏数据情况、派 DA 查 2026-12-19 净 GMV 渠道拆解，最后由你合并成一页简报')">
              <div class="starter-title">🧭 联合简报 · DE + DA</div>
              <div class="starter-desc">小秘书先后派活给两个子 Agent 并合并成一页汇报</div>
            </div>
            <div class="starter-card" onclick="usePreset('帮我检查现在所有子 Agent 谁在线、各自用的什么模型和飞书机器人状态')">
              <div class="starter-title">🩺 全网在线体检</div>
              <div class="starter-desc">实时盘点各子 Agent 状态、高阶模型与飞书挂载</div>
            </div>
          </div>
        </div>
      </div>

      <div class="composer-wrap">
        <div class="quick-chips">
          <button class="chip" onclick="usePreset('让 DE 助手检查下上游订单脏数据占比和 clean_orders.py 的清洗过滤逻辑')">🛠️ 单派 DE</button>
          <button class="chip" onclick="usePreset('让 DA 助手查一下 2026-12-19 的成交净 GMV 并按渠道拆解')">📊 单派 DA</button>
          <button class="chip" onclick="usePreset('分别派 DE 检查脏数据情况、派 DA 查 2026-12-19 净 GMV 渠道拆解，最后由你合并成一页简报')">🧭 DE+DA 联合简报</button>
          <button class="chip" onclick="usePreset('帮我检查现在所有子 Agent 谁在线、各自用的什么模型和飞书机器人状态')">🩺 在线体检</button>
          <button class="chip" onclick="usePreset('帮我查下历史派活次数和 Token 账单')">🧾 Token 账单</button>
        </div>
        <div class="composer-box">
          <textarea id="questionInput" rows="1" placeholder="输入指令，例如：分别让 DE 查清洗质量、DA 查 2026-12-19 GMV，然后汇总给我..."></textarea>
          <button id="askBtn" class="btn btn-primary" onclick="askSupervisor()">发送 ↵</button>
        </div>
        <div class="composer-hint">
          <span>Enter 发送 · Shift + Enter 换行</span>
          <span>纯大脑编排 · 零底表直连权限</span>
        </div>
      </div>
    </section>

    <!-- Right: Fleet & Audit -->
    <aside class="side-col">
      <section class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">子 Agent 舰队</h2>
            <span class="subtle-badge">0 Token 探测</span>
          </div>
          <button class="btn btn-sm" onclick="toggleRegisterDrawer()">+ 注册节点</button>
        </div>
        <div class="card-body">
          <div class="fleet-list" id="agentsGrid">正在探测子 Agent...</div>
          <div class="register-drawer" id="registerDrawer">
            <input id="newAgentUrl" placeholder="HTTP 地址，例如 http://127.0.0.1:8003" />
            <div class="register-row">
              <input id="newAgentAlias" placeholder="可选显示别名" />
              <button class="btn btn-primary" onclick="registerAgent()">探测并加入</button>
            </div>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">调用审计账单</h2>
            <span class="subtle-badge">实时统计</span>
          </div>
          <span class="subtle-badge" id="auditRateBadge">成功率 100%</span>
        </div>
        <div class="card-body">
          <div class="audit-kpis">
            <div class="mini-kpi">
              <div class="mini-kpi-label">小秘书轮次</div>
              <div class="mini-kpi-val" id="statTurns">0</div>
            </div>
            <div class="mini-kpi">
              <div class="mini-kpi-label">小秘书 Token</div>
              <div class="mini-kpi-val" id="statSupTok">0</div>
            </div>
            <div class="mini-kpi">
              <div class="mini-kpi-label">子 Agent Token</div>
              <div class="mini-kpi-val" id="statSubTok">0</div>
            </div>
          </div>
          <div class="rate-bar"><div class="rate-fill" id="rateFill" style="width:100%;"></div></div>
          <div class="audit-feed" id="auditFeed">
            <div class="empty-audit">暂无 HTTP 派活记录，在左侧发一句指令试试吧</div>
          </div>
        </div>
      </section>
    </aside>
  </main>

  <div class="toast" id="toast"></div>

  <script>
    const MODEL_VALUE_TO_ALIAS = {
      'gemini-4-neon-medium': 'neon',
      'gemini-4-neon-high': 'neon-high',
      'claude-opus-5-5-medium': 'opus',
      'claude-sonnet-5-5-medium': 'sonnet',
      'gemini-4-carbon-medium': 'carbon',
      'gemini-helium-medium': 'helium'
    };

    function esc(s) {
      return String(s ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function fmtNum(n) {
      const v = Number(n || 0);
      return Number.isFinite(v) ? v.toLocaleString('en-US') : '0';
    }

    let toastTimer = null;
    function showToast(msg, isErr = false) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.className = 'toast show' + (isErr ? ' err' : '');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => { el.className = 'toast'; }, 3000);
    }

    function initTheme() {
      const saved = localStorage.getItem('supervisor_theme');
      if (saved === 'dark') {
        document.documentElement.setAttribute('data-theme', 'dark');
        document.getElementById('themeBtn').textContent = '☀️';
      }
    }

    function toggleTheme() {
      const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
      if (isDark) {
        document.documentElement.removeAttribute('data-theme');
        localStorage.setItem('supervisor_theme', 'light');
        document.getElementById('themeBtn').textContent = '🌙';
      } else {
        document.documentElement.setAttribute('data-theme', 'dark');
        localStorage.setItem('supervisor_theme', 'dark');
        document.getElementById('themeBtn').textContent = '☀️';
      }
    }

    function toggleRegisterDrawer() {
      document.getElementById('registerDrawer').classList.toggle('open');
    }

    function renderInline(line) {
      let s = esc(line);
      s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
      s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      return s;
    }

    function renderMarkdown(md) {
      const text = String(md || '').replace(/\r\n/g, '\n');
      const blocks = [];
      const codeParts = text.split(/```/);
      for (let i = 0; i < codeParts.length; i++) {
        if (i % 2 === 1) {
          const lines = codeParts[i].split('\n');
          const first = (lines[0] || '').trim();
          const codeBody = (/^[a-zA-Z0-9_-]+$/.test(first) ? lines.slice(1) : lines).join('\n');
          blocks.push(`<pre><code>${esc(codeBody.trim())}</code></pre>`);
          continue;
        }
        const lines = codeParts[i].split('\n');
        let idx = 0;
        while (idx < lines.length) {
          const raw = lines[idx];
          const trimmed = raw.trim();
          if (!trimmed) { idx++; continue; }

          if (/^#{1,3}\s+/.test(trimmed)) {
            const level = trimmed.match(/^#+/)[0].length;
            blocks.push(`<h${level}>${renderInline(trimmed.replace(/^#+\s+/, ''))}</h${level}>`);
            idx++;
            continue;
          }

          if (trimmed.includes('|') && idx + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[idx + 1])) {
            const headers = trimmed.replace(/^\||\|$/g, '').split('|').map(c => c.trim());
            idx += 2;
            const rows = [];
            while (idx < lines.length && lines[idx].trim().includes('|')) {
              rows.push(lines[idx].trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
              idx++;
            }
            const thead = '<thead><tr>' + headers.map(h => `<th>${renderInline(h)}</th>`).join('') + '</tr></thead>';
            const tbody = '<tbody>' + rows.map(r => '<tr>' + r.map(c => `<td>${renderInline(c)}</td>`).join('') + '</tr>').join('') + '</tbody>';
            blocks.push(`<table>${thead}${tbody}</table>`);
            continue;
          }

          if (/^[-*•]\s+/.test(trimmed)) {
            const items = [];
            while (idx < lines.length && /^[-*•]\s+/.test(lines[idx].trim())) {
              items.push(`<li>${renderInline(lines[idx].trim().replace(/^[-*•]\s+/, ''))}</li>`);
              idx++;
            }
            blocks.push(`<ul>${items.join('')}</ul>`);
            continue;
          }

          if (/^\d+\.\s+/.test(trimmed)) {
            const items = [];
            while (idx < lines.length && /^\d+\.\s+/.test(lines[idx].trim())) {
              items.push(`<li>${renderInline(lines[idx].trim().replace(/^\d+\.\s+/, ''))}</li>`);
              idx++;
            }
            blocks.push(`<ol>${items.join('')}</ol>`);
            continue;
          }

          blocks.push(`<p>${renderInline(trimmed)}</p>`);
          idx++;
        }
      }
      return blocks.join('');
    }

    function renderRegistry(agents) {
      const grid = document.getElementById('agentsGrid');
      const onlineCount = agents.filter(a => a.status === 'online').length;
      document.getElementById('kpiOnline').textContent = `${onlineCount}/${agents.length}`;
      grid.innerHTML = agents.map(a => {
        const cls = a.status === 'online' ? 'online' : 'offline';
        const bot = a.feishu_bot || {};
        const botHtml = bot.attached === true
          ? `<span class="bot-badge on">🤖 ${esc(bot.label)}</span>`
          : `<span class="bot-badge off">⚪ ${esc(bot.label || '未挂载飞书')}</span>`;
        const openLink = a.status === 'online'
          ? `<a class="debug-link" href="${esc(a.url)}/" target="_blank">调试台 ↗</a>`
          : '';
        const delBtn = a.builtin
          ? ''
          : `<button class="btn btn-sm btn-danger" onclick="unregisterAgent('${esc(a.agent_id)}')">移除</button>`;
        const errHtml = a.status === 'offline'
          ? `<div style="color:var(--err);font-size:11.5px;margin-top:6px;">离线原因: ${esc(a.error || '不可达')}</div>`
          : '';
        return `
          <div class="agent-card ${cls}">
            <div class="agent-top">
              <div class="agent-title">
                <span class="pulse-dot ${cls}"></span>
                <span>${esc(a.display_name)}</span>
              </div>
              <div style="display:flex;align-items:center;gap:6px;">
                <span class="latency-pill">${a.status === 'online' ? `${a.latency_ms ?? '-'} ms` : '离线'}</span>
                ${delBtn}
              </div>
            </div>
            <div class="agent-info">
              <div>接口: <code>${esc(a.url)}${esc(a.endpoint)}</code></div>
              <div>模型: <code>${esc(a.backend || '-')} · ${esc(a.model || '-')}</code></div>
            </div>
            ${errHtml}
            <div class="agent-footer">
              ${botHtml}
              ${openLink}
            </div>
          </div>`;
      }).join('');
    }

    function renderAudit(stats) {
      if (!stats) return;
      document.getElementById('kpiCalls').textContent = fmtNum(stats.total_delegated_calls);
      document.getElementById('kpiTokens').textContent = fmtNum(stats.grand_total_tokens);
      document.getElementById('statTurns').textContent = fmtNum(stats.supervisor_turns);
      document.getElementById('statSupTok').textContent = fmtNum(stats.supervisor_tokens);
      document.getElementById('statSubTok').textContent = fmtNum(stats.delegated_tokens);
      const pct = Math.round((stats.success_rate ?? 1) * 100);
      document.getElementById('auditRateBadge').textContent = `成功率 ${pct}%`;
      document.getElementById('rateFill').style.width = `${pct}%`;

      const rows = stats.recent_calls || [];
      const feed = document.getElementById('auditFeed');
      if (!rows.length) {
        feed.innerHTML = '<div class="empty-audit">暂无 HTTP 派活记录，在左侧发一句指令试试吧</div>';
        return;
      }
      feed.innerHTML = rows.map(r => `
        <div class="audit-item">
          <div class="audit-item-top">
            <span>${r.ok ? '🟢' : '🔴'} ${esc(r.target_agent_id)} <span style="font-weight:500;color:var(--text-muted);">${esc(r.endpoint)}</span></span>
            <span class="pill">${esc(r.duration_ms)} ms · ${fmtNum(r.tokens)} tok</span>
          </div>
          <div class="audit-item-sub" title="${esc(r.ok ? r.summary : r.error)}">${esc(r.timestamp)} · ${esc(r.ok ? r.summary : r.error)}</div>
        </div>`).join('');
    }

    async function refreshHealth() {
      try {
        const r = await fetch('/health');
        const h = await r.json();
        document.getElementById('kpiModel').textContent = `${h.backend || 'acp'} · ${h.model || '-'}`;
        const alias = MODEL_VALUE_TO_ALIAS[h.model];
        if (alias) document.getElementById('modelSelect').value = alias;
      } catch (e) {}
    }

    async function refreshRegistry(notify = false) {
      refreshHealth();
      try {
        const res = await fetch('/api/registry');
        const data = await res.json();
        renderRegistry(data.agents || []);
        renderAudit(data.audit_stats);
        if (notify) showToast('子 Agent 状态已刷新');
      } catch (e) {
        if (notify) showToast('刷新失败: ' + e.message, true);
      }
    }

    async function syncAllModels() {
      const sel = document.getElementById('modelSelect').value;
      const btn = document.getElementById('syncModelBtn');
      btn.disabled = true;
      btn.textContent = '切换中...';
      try {
        const res = await fetch('/api/model', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({model: sel, sync_workers: true})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '切换失败');
        await refreshRegistry();
        const okCount = (data.workers || []).filter(w => w.ok).length;
        showToast(`全网已切换至 ${data.model}（子 Agent ${okCount}/${(data.workers || []).length}）`);
      } catch (err) {
        showToast('切换失败: ' + err.message, true);
      } finally {
        btn.disabled = false;
        btn.textContent = '同步全网';
      }
    }

    async function registerAgent() {
      const url = document.getElementById('newAgentUrl').value.trim();
      const alias = document.getElementById('newAgentAlias').value.trim() || null;
      if (!url) return showToast('请输入子 Agent 的 HTTP 地址', true);
      const res = await fetch('/api/registry/register', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url, alias})
      });
      const data = await res.json();
      if (!res.ok) return showToast(data.detail || '注册失败', true);
      document.getElementById('newAgentUrl').value = '';
      document.getElementById('newAgentAlias').value = '';
      document.getElementById('registerDrawer').classList.remove('open');
      showToast(`已注册子 Agent: ${data.agent.agent_id}`);
      refreshRegistry();
    }

    async function unregisterAgent(id) {
      await fetch(`/api/registry/${encodeURIComponent(id)}`, {method: 'DELETE'});
      showToast(`已移除子 Agent: ${id}`);
      refreshRegistry();
    }

    function clearChat() {
      const stream = document.getElementById('chatStream');
      stream.querySelectorAll('.msg-row').forEach(el => el.remove());
      const welcome = document.getElementById('welcomeBox');
      if (welcome) welcome.style.display = '';
    }

    function usePreset(q) {
      const input = document.getElementById('questionInput');
      input.value = q;
      autoResize(input);
      askSupervisor();
    }

    function autoResize(el) {
      el.style.height = 'auto';
      el.style.height = Math.min(el.scrollHeight, 140) + 'px';
    }

    function appendUserMessage(text) {
      const welcome = document.getElementById('welcomeBox');
      if (welcome) welcome.style.display = 'none';
      const stream = document.getElementById('chatStream');
      const row = document.createElement('div');
      row.className = 'msg-row user';
      row.innerHTML = `<div class="user-bubble">${esc(text)}</div>`;
      stream.appendChild(row);
      stream.scrollTop = stream.scrollHeight;
    }

    function appendAssistantPlaceholder() {
      const stream = document.getElementById('chatStream');
      const row = document.createElement('div');
      row.className = 'msg-row assistant';
      row.innerHTML = `
        <div class="assistant-card">
          <div class="assistant-head">
            <span class="assistant-who">🧭 总控小秘书</span>
            <span class="pill">调度推理中...</span>
          </div>
          <div class="typing"><span></span><span></span><span></span></div>
        </div>`;
      stream.appendChild(row);
      stream.scrollTop = stream.scrollHeight;
      return row;
    }

    function fillAssistantMessage(row, data) {
      const trace = data.trace || [];
      const tokens = data.tokens || {};
      const traceHtml = trace.length ? `
        <details class="trace-details" open>
          <summary>
            <span>⚡ 调度轨迹（共 ${trace.length} 步）</span>
            <span class="pill">DE ${fmtNum(tokens.de_service)} · DA ${fmtNum(tokens.da_service)}</span>
          </summary>
          <div class="trace-list">
            ${trace.map(t => `
              <div class="trace-step">
                <span class="step-badge ${t.ok ? 'ok' : 'fail'}">#${t.step}</span>
                <div><strong>${esc(t.tool)}</strong> <span style="opacity:.75;">(${esc(t.service)})</span><br/>${esc(t.result_summary)}</div>
              </div>`).join('')}
          </div>
        </details>` : '';

      row.innerHTML = `
        <div class="assistant-card">
          <div class="assistant-head">
            <span class="assistant-who">🧭 总控小秘书</span>
            <div class="meta-pills">
              <span class="pill">${esc(data.model || '-')}</span>
              <span class="pill">${fmtNum(tokens.turn_total || 0)} tokens</span>
            </div>
          </div>
          ${traceHtml}
          <div class="md-body">${renderMarkdown(data.answer || '')}</div>
        </div>`;
      const stream = document.getElementById('chatStream');
      stream.scrollTop = stream.scrollHeight;
    }

    async function askSupervisor() {
      const input = document.getElementById('questionInput');
      const q = input.value.trim();
      if (!q) return;
      const btn = document.getElementById('askBtn');
      btn.disabled = true;
      btn.textContent = '调度中...';
      input.value = '';
      autoResize(input);

      appendUserMessage(q);
      const pendingRow = appendAssistantPlaceholder();

      try {
        const res = await fetch('/api/concierge/ask', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question: q})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '执行失败');
        fillAssistantMessage(pendingRow, data);
        renderRegistry(data.registry_snapshot || []);
        renderAudit(data.audit_stats);
      } catch (err) {
        pendingRow.innerHTML = `
          <div class="assistant-card" style="border-color:var(--err-border);">
            <div class="assistant-head"><span class="assistant-who">🧭 总控小秘书</span><span class="step-badge fail">执行失败</span></div>
            <div class="md-body" style="color:var(--err);">❌ ${esc(err.message)}</div>
          </div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = '发送 ↵';
        input.focus();
      }
    }

    const qEl = document.getElementById('questionInput');
    qEl.addEventListener('input', () => autoResize(qEl));
    qEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        askSupervisor();
      }
    });

    initTheme();
    refreshRegistry();
  </script>
</body>
</html>
"""


def create_supervisor_app(
    registry: Optional[AgentRegistry] = None,
    ledger: Optional[CallAuditLedger] = None,
    runner: Optional[Any] = None,
) -> FastAPI:
    reg = registry if registry is not None else AgentRegistry()
    audit_ledger = ledger if ledger is not None else CallAuditLedger()
    sup_runner = runner if runner is not None else SupervisorConciergeRunner(registry=reg, ledger=audit_ledger)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if hasattr(sup_runner, "close"):
            await sup_runner.close()

    app = FastAPI(
        title="个人总控小秘书 & 子 Agent 调度控制台",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=SUPERVISOR_WEB_UI_HTML)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        agents = reg.list_agents()
        return {
            "status": "ok",
            "service": "supervisor-concierge-agent",
            "backend": getattr(sup_runner, "backend", resolve_agent_backend()),
            "model": getattr(sup_runner, "model_name", DEFAULT_MODEL_NAME),
            "acp_ready": bool(find_agy_binary()),
            "registered_agents_count": len(agents),
            "online_agents_count": sum(1 for a in agents if a["status"] == "online"),
        }

    @app.post("/api/model")
    async def api_set_model(req: SetModelRequest) -> Dict[str, Any]:
        if not hasattr(sup_runner, "set_model"):
            raise HTTPException(status_code=501, detail="当前 Runner 不支持热切换模型")
        try:
            new_model = await sup_runner.set_model(req.model)
            worker_results: List[Dict[str, Any]] = []
            if req.sync_workers:
                for agent_item in reg.list_agents():
                    w_url = f"{agent_item['url'].rstrip('/')}/api/model"
                    res = await asyncio.to_thread(
                        http_post_json, w_url, {"model": new_model}, 15.0
                    )
                    worker_results.append(
                        {
                            "agent_id": agent_item["agent_id"],
                            "ok": bool(res.get("ok")),
                            "model": res.get("model"),
                            "error": res.get("error"),
                        }
                    )
            return {
                "ok": True,
                "service": "supervisor-concierge-agent",
                "backend": getattr(sup_runner, "backend", resolve_agent_backend()),
                "model": new_model,
                "workers": worker_results,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"切换模型失败: {exc}")

    @app.get("/api/registry")
    async def api_registry() -> Dict[str, Any]:
        agents = await asyncio.to_thread(reg.refresh_all)
        return {"ok": True, "agents": agents, "audit_stats": audit_ledger.get_stats()}

    @app.post("/api/registry/register")
    async def api_register(req: RegisterAgentRequest) -> Dict[str, Any]:
        try:
            rec = await asyncio.to_thread(reg.register_agent, req.url, req.alias, req.role, req.endpoint)
            return {"ok": True, "agent": rec}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/registry/{agent_id}")
    async def api_unregister(agent_id: str) -> Dict[str, Any]:
        removed = reg.unregister_agent(agent_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"未找到子 Agent: {agent_id}")
        return {"ok": True, "removed_agent_id": agent_id}

    @app.get("/api/audit")
    async def api_audit() -> Dict[str, Any]:
        return {"ok": True, "stats": audit_ledger.get_stats()}

    @app.post("/api/concierge/ask")
    async def api_concierge_ask(req: ConciergeAskRequest) -> Dict[str, Any]:
        try:
            return await sup_runner.ask(question=req.question.strip())
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"总控小秘书编排失败: {exc}")

    return app


app = create_supervisor_app()


if __name__ == "__main__":
    import uvicorn
    from acp_agent_backend import load_local_dotenv

    load_local_dotenv()
    host = os.environ.get("SUPERVISOR_HOST", "127.0.0.1")
    port = int(os.environ.get("SUPERVISOR_PORT", "8000"))
    self_url = f"http://{host}:{port}"
    app = create_supervisor_app()
    print(f"🧭 启动【个人总控小秘书 & 子 Agent 调度控制台】: {self_url}/")
    print(f"📋 注册中心: GET {self_url}/api/registry | 🧾 审计账单: GET {self_url}/api/audit")
    uvicorn.run(app, host=host, port=port)
