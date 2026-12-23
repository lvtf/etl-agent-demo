"""个人总控小秘书 Agent + Agent Registry 注册调度控制台（默认端口 8000）。

定位与架构边界（Control Plane + Supervisor Orchestrator）:
    1. 确定性控制面（0 Token）:
       - Agent Registry 自动探测已注册微服务（默认 :8001 数开 DE、:8002 数分 DA）的
         `/.well-known/agent.json` 与 `/health`，并支持网页/API 动态注册或注销新 Agent；
       - CallAuditLedger 精准记录每一次派活的目标、成功率、耗时与 Token 账单。
    2. 总控小秘书 Agent（Supervisor，纯脑不碰底表）:
       - 自己没有 SQLite 数仓权限，也没有原始 CSV / clean_orders.py 读取权限；
       - 只持有 4 个粗粒度控制/派活工具：查花名册、派活给数开 DE、派活给数分 DA、查 Token 账单；
       - 听懂你的复杂大白话需求后，自动规划调用顺序、处理离线降级并输出老板可读的综合汇总。

启动方式（终端 3，需已启动 :8001 / :8002 体验全链路，未启动也可测离线探测与降级）:
    export GEMINI_API_KEY="你的GeminiKey"
    .venv/bin/python supervisor_agent_service.py
    # 浏览器打开: http://127.0.0.1:8000/
    # 若 8000 端口被占用，可指定: SUPERVISOR_PORT=8003 .venv/bin/python supervisor_agent_service.py
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agent_registry_core import (
    AgentRegistry,
    CallAuditLedger,
    build_supervisor_agent_card,
    dispatch_da_review,
    dispatch_de_audit,
)
from sdk_text2sql_agent import PROJECT_ROOT, configure_proxy_env

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"


class ConciergeAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="发给个人总控小秘书的自然语言指令")


class RegisterAgentRequest(BaseModel):
    url: str = Field(..., min_length=8, description="待注册的远程 A2A Agent 地址，例如 http://127.0.0.1:8003")
    alias: Optional[str] = Field(default=None, description="可选显示别名 / agent_id")
    role: str = Field(default="custom_worker", description="角色标签，例如 upstream_de / downstream_da / custom_worker")


class SupervisorConciergeRunner:
    """封装总控小秘书 Agent 生命周期：只做规划、编排与汇总，绝不直接碰底层数据表。"""

    def __init__(
        self,
        registry: AgentRegistry,
        ledger: CallAuditLedger,
        model_name: Optional[str] = None,
        de_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
        da_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
    ) -> None:
        self.registry = registry
        self.ledger = ledger
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL_NAME)
        self._de_caller = de_caller
        self._da_caller = da_caller
        self._lock = asyncio.Lock()
        self._agent: Optional[Any] = None
        self._trace_sink: List[Dict[str, Any]] = []
        self._turn_worker_tokens: Dict[str, int] = {"de_service": 0, "da_service": 0}

    async def _ensure_agent(self) -> Any:
        if self._agent is not None:
            return self._agent

        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("总控小秘书服务未配置 GEMINI_API_KEY，请先 export 后重启。")

        configure_proxy_env()
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig

        runner = self

        def list_registered_agents() -> Dict[str, Any]:
            """实时刷新 Agent Registry 注册中心，查看所有已注册下属 Agent 的在线状态、A2A 名片、技能与延迟。"""
            agents = runner.registry.refresh_all()
            online_count = sum(1 for a in agents if a["status"] == "online")
            roster_text = runner.registry.build_supervisor_roster_prompt()
            summary = f"已探测 {len(agents)} 个 Agent，在线 {online_count} 个"
            print(f"  [总控小秘书 :8000] <<< [控制面查询] list_registered_agents -> {summary}", flush=True)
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
            return {
                "ok": True,
                "total": len(agents),
                "online": online_count,
                "roster_text": roster_text,
                "agents": agents,
            }

        def delegate_to_de_quality_agent(focus_date: str) -> Dict[str, Any]:
            """跨服务派活给上游「数开 ETL 质检 Agent (:8001)」，核查指定日期批次的脏数据占比与清洗规则可信度。

            Args:
                focus_date: 目标业务日期，格式 YYYY-MM-DD（例如 2026-12-19）。
            """
            print(
                f"  [总控小秘书 :8000] 🌐 [A2A 派活 -> DE] focus_date={focus_date}",
                flush=True,
            )
            res = dispatch_de_audit(
                registry=runner.registry,
                ledger=runner.ledger,
                focus_date=focus_date,
                caller="supervisor-concierge (:8000)",
                de_caller=runner._de_caller,
            )
            ok = bool(res.get("ok"))
            de_tokens = int(res.get("tokens") or 0)
            runner._turn_worker_tokens["de_service"] += de_tokens
            summary = (
                f"etl_status={res.get('etl_status')}, gmv_usable={res.get('gmv_usable')}, "
                f"dirty_rate={res.get('dirty_rate')}, tokens={de_tokens}"
                if ok
                else f"派活失败/离线降级: {res.get('error')}"
            )
            print(f"  [总控小秘书 :8000] <<< [DE 回执] {summary}", flush=True)
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "a2a_delegate",
                    "service": "supervisor (:8000) -> de-etl-quality-agent (:8001)",
                    "tool": "delegate_to_de_quality_agent",
                    "args": {"focus_date": focus_date},
                    "ok": ok,
                    "result_summary": summary,
                    "nested_trace": res.get("trace", []),
                }
            )
            return res

        def delegate_to_da_review_agent(question: str, focus_date: str) -> Dict[str, Any]:
            """跨服务派活给下游「数分业务复盘 Agent (:8002)」，执行数仓 GMV/渠道/环比拆解与经营归因。

            Args:
                question: 需要数分 Agent 回答的业务指标或复盘问题。
                focus_date: 目标业务日期，格式 YYYY-MM-DD（例如 2026-12-19）。
            """
            print(
                f"  [总控小秘书 :8000] 🌐 [A2A 派活 -> DA] focus_date={focus_date} | question={question}",
                flush=True,
            )
            res = dispatch_da_review(
                registry=runner.registry,
                ledger=runner.ledger,
                question=question,
                focus_date=focus_date,
                caller="supervisor-concierge (:8000)",
                da_caller=runner._da_caller,
            )
            ok = bool(res.get("ok"))
            tokens_obj = res.get("tokens") or {}
            da_tokens = int(tokens_obj.get("da_service") or tokens_obj.get("total") or 0)
            runner._turn_worker_tokens["da_service"] += da_tokens
            summary = (
                f"ok=True, upstream_etl={(res.get('upstream_contract') or {}).get('etl_status')}, "
                f"tokens={tokens_obj.get('total', da_tokens)}"
                if ok
                else f"派活失败/离线降级: {res.get('error')}"
            )
            print(f"  [总控小秘书 :8000] <<< [DA 回执] {summary}", flush=True)
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "a2a_delegate",
                    "service": "supervisor (:8000) -> da-business-review-agent (:8002)",
                    "tool": "delegate_to_da_review_agent",
                    "args": {"question": question, "focus_date": focus_date},
                    "ok": ok,
                    "result_summary": summary,
                    "nested_trace": res.get("trace", []),
                }
            )
            return res

        def get_agent_usage_bill() -> Dict[str, Any]:
            """查询确定性控制面账单：查看各下属 Agent 的历史调用次数、成功率、平均耗时与 Token 消耗。"""
            stats = runner.ledger.get_stats()
            summary = (
                f"派活总次数={stats['total_delegated_calls']}, "
                f"成功率={stats['success_rate']:.1%}, 累计总 Token={stats['grand_total_tokens']}"
            )
            print(f"  [总控小秘书 :8000] <<< [控制面账单] get_agent_usage_bill -> {summary}", flush=True)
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

        config = LocalAgentConfig(
            model=self.model_name,
            system_instructions=(
                "你是用户的「个人总控小秘书 Agent（Supervisor / Concierge）」，运行在统一控制面 (:8000) 之上。\n"
                "你的职责边界非常严格：\n"
                "1. 你自己不直接读写数仓 SQLite，也不直接读取 CSV 或清洗源码；所有底层执行都必须通过工具派活给注册中心里的专业下属 Agent。\n"
                "2. 你手头有 4 个粗粒度工具：\n"
                "   - `list_registered_agents()`：实时探测注册中心花名册（谁在线、谁离线、A2A 名片与技能）；\n"
                "   - `delegate_to_de_quality_agent(focus_date)`：派活给上游数开 DE Agent 查 ETL 数据质量；\n"
                "   - `delegate_to_da_review_agent(question, focus_date)`：派活给下游数分 DA Agent 做数仓取数与经营复盘；\n"
                "   - `get_agent_usage_bill()`：查确定性调用审计账单与 Token 账单。\n"
                "3. 编排原则：\n"
                "   - 涉及平台巡检/谁在线时，先调 `list_registered_agents()`；\n"
                "   - 涉及“先查数据质量，合格再复盘”等条件任务时，按顺序先调 DE，拿到 `gmv_usable` 结论后再决定是否调 DA；\n"
                "   - 若某下属 Agent 离线（ok=false），严禁编造数据，必须如实说明哪个服务离线、给出排查启动命令，并把已完成部分清晰汇总。\n"
                "4. 最终用清晰结构化中文汇报，包含：执行编排路径、核心结论（引用真实返回字段）、以及下一步行动建议。"
            ),
            workspaces=[str(PROJECT_ROOT)],
            capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
            tools=[
                list_registered_agents,
                delegate_to_de_quality_agent,
                delegate_to_da_review_agent,
                get_agent_usage_bill,
            ],
        )
        agent = Agent(config)
        await agent.__aenter__()
        self._agent = agent
        return agent

    async def ask(self, question: str) -> Dict[str, Any]:
        from google.antigravity.types import Text, ToolCall

        async with self._lock:
            print(f"\n🧭 [总控小秘书 :8000] 收到主控指令: {question}", flush=True)
            self._trace_sink.clear()
            self._turn_worker_tokens = {"de_service": 0, "da_service": 0}

            # 先做一次 0 Token 确定性花名册快照，作为上下文提示注入
            registry_snapshot = await asyncio.to_thread(self.registry.refresh_all)
            roster_prompt = self.registry.build_supervisor_roster_prompt()
            agent = await self._ensure_agent()

            prompt = (
                f"【控制面实时花名册快照（0 Token 确定性探测）】\n{roster_prompt}\n\n"
                f"【用户主控指令】\n{question}\n\n"
                "请根据花名册状态，自主决定调用哪些控制面或 A2A 派活工具完成任务，并给出结构化中文总结。"
            )
            response = await agent.chat(prompt)
            parts: List[str] = []
            async for chunk in response.chunks:
                if isinstance(chunk, ToolCall):
                    print(
                        f"  [总控小秘书 :8000] >>> [Action / Tool Call] {chunk.name}({chunk.args})",
                        flush=True,
                    )
                elif isinstance(chunk, Text):
                    parts.append(chunk.text)

            sup_tokens = 0
            if response.usage_metadata is not None:
                sup_tokens = int(getattr(response.usage_metadata, "total_token_count", 0) or 0)
            self.ledger.record_supervisor_turn(sup_tokens)

            de_tokens = self._turn_worker_tokens["de_service"]
            da_tokens = self._turn_worker_tokens["da_service"]
            return {
                "ok": True,
                "question": question,
                "answer": "".join(parts).strip(),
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
  <title>个人总控小秘书 &amp; Agent 注册调度控制台 (:8000)</title>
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
    main { max-width: 1120px; margin: 20px auto; padding: 0 18px 36px; display: grid; gap: 16px; }
    .panel { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }
    .panel-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .panel-title { font-size: 15px; font-weight: 700; margin: 0; }
    .tag { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #e0f2fe; color: #0369a1; font-weight: 600; }
    .agents-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 12px; }
    .agent-card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; background: #f8fafc; position: relative; }
    .agent-card.online { border-color: #86efac; background: #f0fdf4; }
    .agent-card.offline { border-color: #fecaca; background: #fef2f2; }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
    .dot.online { background: #16a34a; }
    .dot.offline { background: #dc2626; }
    .agent-name { font-weight: 700; font-size: 14px; }
    .agent-meta { font-size: 12px; color: #475569; margin-top: 4px; line-height: 1.5; word-break: break-all; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    input { padding: 9px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13.5px; }
    input.grow { flex: 1; min-width: 240px; }
    button { cursor: pointer; padding: 8px 14px; border-radius: 8px; border: 1px solid #cbd5e1; background: #fff; font-size: 13px; color: #0f172a; }
    button.primary { background: #2563eb; color: #fff; border-color: #2563eb; font-weight: 600; }
    button.danger { color: #b91c1c; border-color: #fecaca; background: #fff; padding: 4px 8px; font-size: 11px; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
    .trace-item { margin-top: 8px; padding: 10px 12px; border-radius: 8px; background: #f8fafc; border-left: 4px solid #0284c7; font-family: ui-monospace, Menlo, monospace; font-size: 12px; word-break: break-all; }
    .trace-item.a2a { border-left-color: #7c3aed; background: #f5f3ff; }
    .trace-item.fail { border-left-color: #dc2626; background: #fef2f2; }
    .nested { margin-top: 6px; padding-left: 12px; border-left: 2px dashed #c4b5fd; color: #4c1d95; }
    .answer { line-height: 1.7; font-size: 14px; margin-top: 8px; }
    pre { background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 8px; overflow-x: auto; font-size: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
    th { background: #f8fafc; color: #475569; font-weight: 600; }
    .ok-pill { color: #15803d; font-weight: 700; }
    .err-pill { color: #b91c1c; font-weight: 700; }
    .bot-badge { display: inline-block; margin-top: 6px; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
    .bot-badge.on { background: #dbeafe; color: #1d4ed8; border: 1px solid #93c5fd; }
    .bot-badge.off { background: #f1f5f9; color: #64748b; border: 1px solid #cbd5e1; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>🧭 个人总控小秘书 &amp; Agent 注册调度控制台 (:8000)</h1>
      <div class="sub">确定性控制面（0 Token 注册发现 + 账单审计）+ 总控小秘书大脑（Supervisor 动态派活给 :8001 / :8002）</div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="kpi-label">在线 Agent</div><div id="kpi-online" class="kpi-val">- / -</div></div>
      <div class="kpi"><div class="kpi-label">A2A 派活次数</div><div id="kpi-calls" class="kpi-val">0</div></div>
      <div class="kpi"><div class="kpi-label">累计总 Token</div><div id="kpi-tokens" class="kpi-val">0</div></div>
    </div>
  </header>

  <main>
    <section class="panel">
      <div class="panel-head">
        <div>
          <span class="panel-title">1. Agent Registry 注册中心花名册</span>
          <span class="tag">0 Token 确定性控制面</span>
        </div>
        <button id="refresh-btn">刷新心跳与 Agent Card</button>
      </div>
      <div id="agents-grid" class="agents-grid">加载中...</div>
      <div class="row" style="margin-top: 12px; padding-top: 12px; border-top: 1px dashed #e2e8f0;">
        <input id="reg-url" class="grow" placeholder="动态注册新 A2A Agent 地址，例如 http://127.0.0.1:8003" />
        <input id="reg-alias" style="width: 180px;" placeholder="可选别名（留空自动读名片）" />
        <button id="reg-btn">+ 探测并注册</button>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div>
          <span class="panel-title">2. 向你的个人总控小秘书发指令</span>
          <span class="tag">LLM Supervisor 动态编排（不直接碰底表）</span>
        </div>
      </div>
      <div class="row">
        <input id="q-input" class="grow" value="先让数开 Agent 检查 2026-12-19 批次数据是否可信；如果可用，再让数分 Agent 复盘 2026-12-19 的渠道表现和环比，最后给我一页老板能直接看的总结" />
        <button id="ask-btn" class="primary">交给总控小秘书编排</button>
      </div>
      <div class="presets">
        <button class="preset" data-q="先帮我巡检一下目前所有已注册的 Agent 谁在线、各自负责什么能力，再汇总一份平台状态简报">1) 全网 Agent 体检简报</button>
        <button class="preset" data-q="先让数开 Agent 检查 2026-12-19 批次数据是否可信；如果可用，再让数分 Agent 复盘 2026-12-19 的渠道表现和环比，最后给我一页老板能直接看的总结">2) 条件编排：先 DE 质检 → 合格再 DA 复盘</button>
        <button class="preset" data-q="汇总一下今天各个下属 Agent 被调用了多少次、成功率多少、一共消耗了多少 Token">3) 查 Agent 调用与 Token 账单</button>
      </div>
      <div id="chat-result" style="margin-top: 12px;"></div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <div>
          <span class="panel-title">3. 确定性调用审计账单（Call Audit Ledger）</span>
          <span class="tag">0 Token 实时记录</span>
        </div>
      </div>
      <div id="per-agent-summary" style="font-size: 12.5px; color: #475569; margin-bottom: 8px;">暂无调用记录</div>
      <div style="overflow-x: auto;">
        <table>
          <thead>
            <tr><th>时间</th><th>目标 Agent</th><th>调用接口</th><th>状态</th><th>耗时</th><th>Token</th><th>回执摘要</th></tr>
          </thead>
          <tbody id="audit-tbody">
            <tr><td colspan="7" style="color:#94a3b8;">尚无跨服务派活记录，点击上方预设场景体验吧</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    const agentsGrid = document.getElementById("agents-grid");
    const auditTbody = document.getElementById("audit-tbody");
    const perAgentSummary = document.getElementById("per-agent-summary");
    const chatResult = document.getElementById("chat-result");
    const qInput = document.getElementById("q-input");
    const askBtn = document.getElementById("ask-btn");

    function esc(s) {
      return String(s == null ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
    }
    function renderMd(text) {
      let h = esc(text);
      h = h.replace(/```(\w*)\n([\s\S]*?)```/g, (_, l, c) => `<pre><code>${c}</code></pre>`);
      h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
      h = h.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      h = h.replace(/^## (.+)$/gm, "<h3 style='margin:12px 0 6px'>$1</h3>");
      h = h.replace(/^### (.+)$/gm, "<h4 style='margin:10px 0 4px'>$1</h4>");
      return h.replace(/\n/g, "<br/>");
    }

    function renderAudit(stats) {
      document.getElementById("kpi-calls").textContent = stats.total_delegated_calls || 0;
      document.getElementById("kpi-tokens").textContent = stats.grand_total_tokens || 0;

      const per = stats.per_agent || [];
      if (per.length) {
        perAgentSummary.innerHTML = per.map(p =>
          `<b>${esc(p.target_agent)}</b>: ${p.calls}次 (成功 ${p.success_calls}, 平均 ${p.avg_latency_ms}ms, Token ${p.tokens})`
        ).join(" &nbsp;|&nbsp; ") + ` &nbsp;|&nbsp; <b>总控小秘书自身</b>: ${stats.supervisor_turns}轮 (Token ${stats.supervisor_tokens})`;
      } else {
        perAgentSummary.textContent = `总控小秘书已对话 ${stats.supervisor_turns || 0} 轮（Token ${stats.supervisor_tokens || 0}），尚无跨服务派活记录。`;
      }

      const rows = stats.recent_calls || [];
      if (!rows.length) {
        auditTbody.innerHTML = `<tr><td colspan="7" style="color:#94a3b8;">尚无跨服务派活记录</td></tr>`;
        return;
      }
      auditTbody.innerHTML = rows.map(r => `
        <tr>
          <td>${esc(r.timestamp)}</td>
          <td><b>${esc(r.target_agent)}</b></td>
          <td><code>${esc(r.endpoint)}</code></td>
          <td>${r.ok ? '<span class="ok-pill">✅ OK</span>' : '<span class="err-pill">❌ FAIL</span>'}</td>
          <td>${esc(r.latency_ms)} ms</td>
          <td>${esc(r.tokens)}</td>
          <td>${esc(r.summary)}</td>
        </tr>
      `).join("");
    }

    function renderRegistry(agents) {
      const online = agents.filter(a => a.status === "online").length;
      document.getElementById("kpi-online").textContent = `${online} / ${agents.length}`;
      agentsGrid.innerHTML = agents.map(a => {
        const cls = a.status === "online" ? "online" : "offline";
        const skills = (a.skills || []).map(s => `${s.id} (${s.output_schema || s.endpoint})`).join(", ") || "自动读取名片";
        const delBtn = a.builtin ? "" : `<button class="danger" onclick="removeAgent('${esc(a.agent_id)}')">移除</button>`;
        const fb = a.feishu_bot || {};
        let botHtml = "";
        if (fb.attached === true) {
          botHtml = `<div><span class="bot-badge on">🤖 已挂载飞书：${esc(fb.label)}</span></div>`;
        } else if (fb.attached === false) {
          botHtml = `<div><span class="bot-badge off">⚪ 飞书网关：${esc(fb.label)}</span></div>`;
        } else if (a.status === "online") {
          botHtml = `<div><span class="bot-badge off">⚪ ${esc(fb.label || "无内置飞书机器人")}</span></div>`;
        }
        return `
          <div class="agent-card ${cls}">
            <div class="row" style="justify-content:space-between;">
              <div class="agent-name"><span class="dot ${cls}"></span>${esc(a.display_name)}</div>
              ${delBtn}
            </div>
            <div class="agent-meta">
              <div><b>ID:</b> <code>${esc(a.agent_id)}</code> | <b>角色:</b> ${esc(a.role)}</div>
              <div><b>地址:</b> <code>${esc(a.url)}</code> | <b>延迟:</b> ${a.latency_ms != null ? a.latency_ms + " ms" : "-"}</div>
              <div><b>团队:</b> ${esc(a.owner_team)}</div>
              <div><b>技能/契约:</b> ${esc(skills)}</div>
              ${botHtml}
              ${a.error ? `<div style="color:#b91c1c;"><b>离线原因:</b> ${esc(a.error)}</div>` : ""}
            </div>
          </div>
        `;
      }).join("");
    }

    async function refreshAll() {
      try {
        const res = await fetch("/api/registry");
        const data = await res.json();
        renderRegistry(data.agents || []);
        if (data.audit_stats) renderAudit(data.audit_stats);
      } catch (e) {
        agentsGrid.innerHTML = `<div style="color:#b91c1c;">刷新失败: ${esc(e)}</div>`;
      }
    }

    async function removeAgent(agentId) {
      await fetch(`/api/registry/${encodeURIComponent(agentId)}`, { method: "DELETE" });
      refreshAll();
    }

    document.getElementById("reg-btn").addEventListener("click", async () => {
      const url = document.getElementById("reg-url").value.trim();
      const alias = document.getElementById("reg-alias").value.trim();
      if (!url) return;
      const res = await fetch("/api/registry/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, alias: alias || null })
      });
      if (!res.ok) {
        const err = await res.json();
        alert("注册失败: " + (err.detail || res.status));
        return;
      }
      document.getElementById("reg-url").value = "";
      document.getElementById("reg-alias").value = "";
      refreshAll();
    });

    async function askSupervisor() {
      const q = qInput.value.trim();
      if (!q) return;
      askBtn.disabled = true;
      chatResult.innerHTML = `<div class="trace-item">⏳ 总控小秘书 (:8000) 正在根据注册中心花名册规划并调度下属 Agent，请稍候...</div>`;
      try {
        const res = await fetch("/api/concierge/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q })
        });
        const data = await res.json();
        if (!res.ok) {
          chatResult.innerHTML = `<div class="trace-item fail">❌ HTTP ${res.status}: ${esc(data.detail || JSON.stringify(data))}</div>`;
          return;
        }
        const traceHtml = (data.trace || []).map(t => {
          const cls = !t.ok ? "trace-item fail" : (t.type === "a2a_delegate" ? "trace-item a2a" : "trace-item");
          const badge = t.type === "a2a_delegate" ? "🌐 A2A 跨服务派活" : "🧭 控制面确定性工具";
          const nested = (t.nested_trace || []).map(n =>
            `<div>↳ [下属第 ${n.step} 步] ${esc(n.service)} | ${esc(n.tool)} -> ${esc(n.result_summary)}</div>`
          ).join("");
          return `<div class="${cls}">
            <div><b>[第 ${t.step} 步 ${badge}]</b> ${esc(t.service)} | ${esc(t.tool)}(${esc(JSON.stringify(t.args || {}))})</div>
            <div><b>回执:</b> ${esc(t.result_summary)}</div>
            ${nested ? `<div class="nested">${nested}</div>` : ""}
          </div>`;
        }).join("");
        const tk = data.tokens || {};
        chatResult.innerHTML = `
          <div>
            <b>🔍 总控小秘书调度轨迹</b>
            ${traceHtml || '<div class="trace-item">本次未调用外部工具（纯推理回复）</div>'}
            <div style="margin-top:8px;font-size:12px;color:#64748b;">
              本轮 Token 账单: 小秘书 (:8000)=${tk.supervisor || 0} | 数开 (:8001)=${tk.de_service || 0} | 数分 (:8002)=${tk.da_service || 0} | 合计=${tk.turn_total || 0}
            </div>
          </div>
          <div style="margin-top:12px;padding-top:12px;border-top:1px solid #e2e8f0;">
            <b>📋 总控小秘书综合汇报</b>
            <div class="answer">${renderMd(data.answer)}</div>
          </div>
        `;
        if (data.registry_snapshot) renderRegistry(data.registry_snapshot);
        if (data.audit_stats) renderAudit(data.audit_stats);
      } catch (e) {
        chatResult.innerHTML = `<div class="trace-item fail">❌ 请求异常: ${esc(e)}</div>`;
      } finally {
        askBtn.disabled = false;
      }
    }

    askBtn.addEventListener("click", askSupervisor);
    document.getElementById("refresh-btn").addEventListener("click", refreshAll);
    document.querySelectorAll(".preset").forEach(btn => {
      btn.addEventListener("click", () => {
        qInput.value = btn.dataset.q;
        askSupervisor();
      });
    });

    refreshAll();
  </script>
</body>
</html>
"""


def create_supervisor_app(
    registry: Optional[AgentRegistry] = None,
    ledger: Optional[CallAuditLedger] = None,
    runner: Optional[Any] = None,
    base_url: str = "http://127.0.0.1:8000",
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
        title="个人总控小秘书 & Agent 注册调度控制台",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=SUPERVISOR_WEB_UI_HTML)

    @app.get("/.well-known/agent.json")
    async def agent_card() -> Dict[str, Any]:
        return build_supervisor_agent_card(base_url=base_url, registered_agents=reg.list_agents())

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        agents = reg.list_agents()
        return {
            "status": "ok",
            "service": "supervisor-concierge-agent",
            "model": getattr(sup_runner, "model_name", DEFAULT_MODEL_NAME),
            "api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
            "registered_agents_count": len(agents),
            "online_agents_count": sum(1 for a in agents if a["status"] == "online"),
        }

    @app.get("/api/registry")
    async def api_registry() -> Dict[str, Any]:
        agents = await asyncio.to_thread(reg.refresh_all)
        return {
            "ok": True,
            "agents": agents,
            "audit_stats": audit_ledger.get_stats(),
        }

    @app.post("/api/registry/register")
    async def api_register(req: RegisterAgentRequest) -> Dict[str, Any]:
        try:
            rec = await asyncio.to_thread(
                reg.register_agent,
                req.url,
                req.alias,
                req.role,
            )
            return {"ok": True, "agent": rec}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/registry/{agent_id}")
    async def api_unregister(agent_id: str) -> Dict[str, Any]:
        removed = reg.unregister_agent(agent_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"未找到 Agent: {agent_id}")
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

    host = os.environ.get("SUPERVISOR_HOST", "127.0.0.1")
    port = int(os.environ.get("SUPERVISOR_PORT", "8000"))
    self_url = f"http://{host}:{port}"
    print(f"🧭 启动【个人总控小秘书 + Agent 注册调度控制台】: {self_url}/")
    print(f"🪪 Supervisor Agent Card: {self_url}/.well-known/agent.json")
    print(f"📋 注册中心接口: GET {self_url}/api/registry | 审计账单: GET {self_url}/api/audit")
    print("💡 若端口被占用，可运行: SUPERVISOR_PORT=8003 .venv/bin/python supervisor_agent_service.py")
    uvicorn.run(app, host=host, port=port)
