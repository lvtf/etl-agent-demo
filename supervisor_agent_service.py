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
  <title>个人总控小秘书 &amp; 子 Agent 调度控制台 (:8000)</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #f1f5f9; color: #0f172a; }
    header { background: #0f172a; color: #f8fafc; padding: 16px 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 18px; }
    .sub { font-size: 12px; color: #94a3b8; margin-top: 4px; }
    .kpis { display: flex; gap: 10px; flex-wrap: wrap; }
    .kpi { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 8px 14px; min-width: 120px; }
    .kpi-label { font-size: 11px; color: #94a3b8; }
    .kpi-val { font-size: 16px; font-weight: 700; margin-top: 2px; color: #38bdf8; }
    main { max-width: 1080px; margin: 20px auto; padding: 0 18px 36px; display: grid; gap: 16px; }
    .panel { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; }
    .panel-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .panel-title { font-size: 15px; font-weight: 700; margin: 0; }
    .tag { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #e0f2fe; color: #0369a1; font-weight: 600; }
    .agents-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; }
    .agent-card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; background: #f8fafc; }
    .agent-card.online { border-color: #86efac; background: #f0fdf4; }
    .agent-card.offline { border-color: #fecaca; background: #fef2f2; }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
    .dot.online { background: #16a34a; }
    .dot.offline { background: #dc2626; }
    .agent-name { font-weight: 700; font-size: 14px; }
    .agent-meta { font-size: 12px; color: #475569; margin-top: 6px; line-height: 1.65; overflow-wrap: anywhere; }
    .meta-line { margin-top: 2px; }
    .bot-row { margin-top: 8px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    input, select { padding: 9px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13.5px; background: #fff; }
    input.grow { flex: 1; min-width: 240px; }
    button { cursor: pointer; padding: 8px 14px; border-radius: 8px; border: 1px solid #cbd5e1; background: #fff; font-size: 13px; color: #0f172a; }
    button.primary { background: #2563eb; color: #fff; border-color: #2563eb; font-weight: 600; }
    button.danger { color: #b91c1c; border-color: #fecaca; padding: 4px 8px; font-size: 11px; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
    .trace-item { margin-top: 8px; padding: 10px 12px; border-radius: 8px; background: #f8fafc; border-left: 4px solid #0284c7; font-family: ui-monospace, Menlo, monospace; font-size: 12px; word-break: break-all; }
    .trace-item.delegate { border-left-color: #7c3aed; background: #f5f3ff; }
    .trace-item.fail { border-left-color: #dc2626; background: #fef2f2; }
    pre.answer-box { background: #f8fafc; border: 1px solid #e2e8f0; color: #0f172a; padding: 14px; border-radius: 8px; white-space: pre-wrap; line-height: 1.7; font-family: inherit; font-size: 14px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }
    th { background: #f8fafc; color: #475569; font-weight: 600; }
    .bot-badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
    .bot-badge.on { background: #dbeafe; color: #1d4ed8; border: 1px solid #93c5fd; }
    .bot-badge.off { background: #f1f5f9; color: #64748b; border: 1px solid #cbd5e1; }
    .mini-link { font-size: 11.5px; color: #2563eb; text-decoration: none; font-weight: 600; }
    .mini-link:hover { text-decoration: underline; }
    .hint { font-size: 12px; color: #64748b; margin-top: 6px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>🧭 个人总控小秘书 &amp; 子 Agent 调度控制台 (:8000)</h1>
      <div class="sub">星型普通 HTTP 调度：DE (:8001) 与 DA (:8002) 完全独立、互不通信，由小秘书统一按需派活并汇总</div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="kpi-label">小秘书模型</div><div class="kpi-val" id="kpiModel" style="font-size:13px;">-</div></div>
      <div class="kpi"><div class="kpi-label">在线子 Agent</div><div class="kpi-val" id="kpiOnline">-</div></div>
      <div class="kpi"><div class="kpi-label">HTTP 派活次数</div><div class="kpi-val" id="kpiCalls">0</div></div>
      <div class="kpi"><div class="kpi-label">累计总 Token</div><div class="kpi-val" id="kpiTokens">0</div></div>
    </div>
  </header>

  <main>
    <section class="panel">
      <div class="panel-head">
        <div class="row">
          <h2 class="panel-title">1. 子 Agent 注册中心花名册</h2>
          <span class="tag">0 Token 确定性 /health 探测</span>
        </div>
        <div class="row">
          <select id="modelSelect" title="选择高阶模型">
            <option value="neon">Gemini Neon (Medium)</option>
            <option value="neon-high">Gemini Neon (High)</option>
            <option value="opus">Claude Opus 5.5 (Medium)</option>
            <option value="sonnet">Claude Sonnet 5.5 (Medium)</option>
            <option value="carbon">Gemini Carbon (Medium)</option>
            <option value="helium">Gemini Helium (Medium)</option>
          </select>
          <button id="syncModelBtn" onclick="syncAllModels()">一键同步全网模型</button>
          <button onclick="refreshRegistry()">刷新在线状态</button>
        </div>
      </div>
      <div class="agents-grid" id="agentsGrid">正在探测子 Agent...</div>
      <div class="row" style="margin-top: 12px;">
        <input id="newAgentUrl" class="grow" placeholder="动态注册新子 Agent HTTP 地址，例如 http://127.0.0.1:8003" />
        <input id="newAgentAlias" placeholder="可选别名" style="width: 160px;" />
        <button onclick="registerAgent()">+ 探测并注册</button>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div class="row">
          <h2 class="panel-title">2. 向个人总控小秘书发指令</h2>
          <span class="tag">按需单派 DE / 单派 DA / 独立分别派活再汇总</span>
        </div>
      </div>
      <div class="row">
        <input id="questionInput" class="grow" value="让 DA 助手查一下 2026-12-19 的成交净 GMV 并按渠道拆解" />
        <button id="askBtn" class="primary" onclick="askSupervisor()">交给总控小秘书</button>
      </div>
      <div class="presets">
        <button onclick="usePreset('让 DE 助手检查下上游订单脏数据占比和 clean_orders.py 的清洗过滤逻辑')">1) 单派 DE：查脏数据与清洗逻辑</button>
        <button onclick="usePreset('让 DA 助手查一下 2026-12-19 的成交净 GMV 并按渠道拆解')">2) 单派 DA：查 GMV 与渠道拆解</button>
        <button onclick="usePreset('分别派 DE 检查脏数据情况、派 DA 查 2026-12-19 净 GMV 渠道拆解，最后由你合并成一页简报')">3) 跨子 Agent 汇总：DE + DA 联合简报</button>
        <button onclick="usePreset('帮我检查现在所有子 Agent 谁在线、各自用的什么模型和飞书机器人状态')">4) 子 Agent 在线体检</button>
        <button onclick="usePreset('帮我查下历史派活次数和 Token 账单')">5) 查派活与 Token 账单</button>
      </div>
      <div class="hint">💡 说明：DE 与 DA 彼此独立互不调用；想单独问某一边可直接点按钮 1/2（或在飞书直接私聊对应机器人），需要两边信息合在一起时交给小秘书（按钮 3）统一派活并汇总。</div>
      <div id="conciergeOut" style="margin-top: 14px; display: none;">
        <div id="traceBox"></div>
        <h3 style="font-size: 14px; margin: 14px 0 6px;">📋 总控小秘书汇总汇报</h3>
        <pre class="answer-box" id="answerBox"></pre>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div class="row">
          <h2 class="panel-title">3. 调用审计账单</h2>
          <span class="tag">0 Token 实时记录</span>
        </div>
      </div>
      <div id="auditSummary" class="agent-meta">暂无派活记录。</div>
      <table>
        <thead><tr><th>时间</th><th>目标子 Agent</th><th>HTTP 接口</th><th>状态</th><th>耗时</th><th>Token</th><th>回执摘要</th></tr></thead>
        <tbody id="auditTableBody"><tr><td colspan="7" style="color:#64748b;">尚无派活记录</td></tr></tbody>
      </table>
    </section>
  </main>

  <script>
    function esc(s) {
      return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }
    function usePreset(q) {
      document.getElementById('questionInput').value = q;
      askSupervisor();
    }
    function renderRegistry(agents) {
      const grid = document.getElementById('agentsGrid');
      const onlineCount = agents.filter(a => a.status === 'online').length;
      document.getElementById('kpiOnline').textContent = `${onlineCount}/${agents.length}`;
      grid.innerHTML = agents.map(a => {
        const cls = a.status === 'online' ? 'online' : 'offline';
        const bot = a.feishu_bot || {};
        const botHtml = bot.attached === true
          ? `<span class="bot-badge on">🤖 已挂载飞书: ${esc(bot.label)}</span>`
          : `<span class="bot-badge off">⚪ 飞书状态: ${esc(bot.label || '未挂载')}</span>`;
        const openLink = a.status === 'online'
          ? `<a class="mini-link" href="${esc(a.url)}/" target="_blank">打开调试页 ↗</a>`
          : '';
        const delBtn = a.builtin ? '' : `<button class="danger" onclick="unregisterAgent('${esc(a.agent_id)}')">移除</button>`;
        const errHtml = a.status === 'offline' ? `<div style="color:#b91c1c;margin-top:6px;">原因: ${esc(a.error || '不可达')}</div>` : '';
        return `
          <div class="agent-card ${cls}">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <div class="agent-name"><span class="dot ${cls}"></span>${esc(a.display_name)}</div>
              ${delBtn}
            </div>
            <div class="agent-meta">
              <div class="meta-line">ID: <code>${esc(a.agent_id)}</code> | 延迟: ${a.latency_ms ?? '-'} ms</div>
              <div class="meta-line">地址: <code>${esc(a.url)}${esc(a.endpoint)}</code></div>
              <div class="meta-line">引擎 / 模型: <code>${esc(a.backend || '-')}</code> / <code>${esc(a.model || '-')}</code></div>
              <div class="bot-row">${botHtml}${openLink}</div>
              ${errHtml}
            </div>
          </div>`;
      }).join('');
    }
    function renderAudit(stats) {
      if (!stats) return;
      document.getElementById('kpiCalls').textContent = stats.total_delegated_calls ?? 0;
      document.getElementById('kpiTokens').textContent = stats.grand_total_tokens ?? 0;
      document.getElementById('auditSummary').textContent =
        `小秘书已对话 ${stats.supervisor_turns} 轮 (Token ${stats.supervisor_tokens}) | HTTP 派活 ${stats.total_delegated_calls} 次 | 成功率 ${(stats.success_rate * 100).toFixed(1)}%`;
      const rows = stats.recent_calls || [];
      const tbody = document.getElementById('auditTableBody');
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="7" style="color:#64748b;">尚无派活记录</td></tr>';
        return;
      }
      tbody.innerHTML = rows.map(r => `
        <tr>
          <td>${esc(r.timestamp)}</td>
          <td>${esc(r.target_agent_id)}</td>
          <td>${esc(r.endpoint)}</td>
          <td>${r.ok ? '✅ 成功' : '❌ 失败'}</td>
          <td>${esc(r.duration_ms)} ms</td>
          <td>${esc(r.tokens)}</td>
          <td>${esc(r.ok ? r.summary : r.error)}</td>
        </tr>`).join('');
    }
    async function refreshHealth() {
      try {
        const r = await fetch('/health');
        const h = await r.json();
        document.getElementById('kpiModel').textContent = h.model || '-';
      } catch (e) {}
    }
    async function refreshRegistry() {
      refreshHealth();
      const res = await fetch('/api/registry');
      const data = await res.json();
      renderRegistry(data.agents || []);
      renderAudit(data.audit_stats);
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
        alert(`已将小秘书与 ${okCount}/${(data.workers || []).length} 个子 Agent 切换为 ${data.model}`);
      } catch (err) {
        alert('切换失败: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = '一键同步全网模型';
      }
    }
    async function registerAgent() {
      const url = document.getElementById('newAgentUrl').value.trim();
      const alias = document.getElementById('newAgentAlias').value.trim() || null;
      if (!url) return alert('请输入子 Agent 的 HTTP 地址');
      const res = await fetch('/api/registry/register', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url, alias})
      });
      const data = await res.json();
      if (!res.ok) return alert(data.detail || '注册失败');
      document.getElementById('newAgentUrl').value = '';
      document.getElementById('newAgentAlias').value = '';
      refreshRegistry();
    }
    async function unregisterAgent(id) {
      await fetch(`/api/registry/${encodeURIComponent(id)}`, {method: 'DELETE'});
      refreshRegistry();
    }
    async function askSupervisor() {
      const q = document.getElementById('questionInput').value.trim();
      if (!q) return;
      const btn = document.getElementById('askBtn');
      btn.disabled = true;
      btn.textContent = '小秘书调度中...';
      document.getElementById('conciergeOut').style.display = 'block';
      document.getElementById('traceBox').innerHTML = '<div class="trace-item">正在规划并调用子 Agent...</div>';
      document.getElementById('answerBox').textContent = '等待汇总中...';
      try {
        const res = await fetch('/api/concierge/ask', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question: q})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '执行失败');
        const trace = data.trace || [];
        document.getElementById('traceBox').innerHTML = trace.map(t => {
          const cls = !t.ok ? 'fail' : (t.type === 'http_delegate' ? 'delegate' : '');
          return `<div class="trace-item ${cls}">[第 ${t.step} 步] ${esc(t.service)} -> ${esc(t.tool)} | ${esc(t.result_summary)}</div>`;
        }).join('') || '<div class="trace-item">本轮未派活子 Agent，直接回答。</div>';
        document.getElementById('answerBox').textContent = data.answer || '';
        renderRegistry(data.registry_snapshot || []);
        renderAudit(data.audit_stats);
      } catch (err) {
        document.getElementById('answerBox').textContent = '❌ ' + err.message;
      } finally {
        btn.disabled = false;
        btn.textContent = '交给总控小秘书';
      }
    }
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
