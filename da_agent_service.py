"""下游服务（数分团队维护）: 业务复盘与归因 Agent 微服务（A2A Consumer, 默认端口 8002）。

模拟真实跨团队上下游协作:
    - 本服务由「数分同学」独立开发、迭代与部署；
    - 只拥有数仓（data/warehouse.db）与指标口径手册（docs/metrics_catalog.md）只读权限，
      无法直接读取数开团队维护的 ETL 样例文件与清洗源码；
    - 将上游数开服务（http://127.0.0.1:8001/a2a/etl_audit）注册为远程 A2A 工具 `call_upstream_de_audit`：
      每次业务复盘前先跨进程向数开 Agent 确认批次数据可信度，再查数仓做渠道/环比归因。

启动方式（终端 2，需先在终端 1 启动 de_agent_service.py）:
    export GEMINI_API_KEY="你的Key"
    .venv/bin/python da_agent_service.py
    # 浏览器打开: http://127.0.0.1:8002/
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from a2a_contract import (
    build_da_agent_card,
    call_remote_de_audit,
    fetch_remote_agent_card,
)
from sdk_text2sql_agent import (
    METRICS_CATALOG_PATH,
    PROJECT_ROOT,
    configure_proxy_env,
)
from warehouse_db import DEFAULT_DB_PATH, init_warehouse_db, run_readonly_sql

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"
DEFAULT_DE_URL = "http://127.0.0.1:8001"


class BusinessReviewRequest(BaseModel):
    question: str = Field(
        default="帮我复盘 2026-12-19 的业务表现，按渠道拆解并核查上游数据质量",
        min_length=1,
        description="业务复盘提问",
    )
    focus_date: str = Field(default="2026-12-19", min_length=1, description="目标复盘日期")


class DABusinessReviewRunner:
    """封装下游数分 Agent 的生命周期，通过跨服务 HTTP 工具调用上游数开 Agent (:8001)。"""

    def __init__(
        self,
        upstream_de_url: Optional[str] = None,
        model_name: Optional[str] = None,
        de_caller: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    ) -> None:
        self.upstream_de_url = (
            upstream_de_url or os.environ.get("DE_AGENT_URL", DEFAULT_DE_URL)
        ).rstrip("/")
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL_NAME)
        self._de_caller = de_caller
        self._lock = asyncio.Lock()
        self._agent: Optional[Any] = None
        self._trace_sink: List[Dict[str, Any]] = []
        self._last_upstream_contract: Optional[Dict[str, Any]] = None

    async def _ensure_agent(self) -> Any:
        if self._agent is not None:
            return self._agent

        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("下游数分服务未配置 GEMINI_API_KEY，请先 export 后重启。")

        if not DEFAULT_DB_PATH.exists():
            init_warehouse_db(reset=True)

        configure_proxy_env()
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig

        runner = self

        def call_upstream_de_audit(focus_date: str) -> Dict[str, Any]:
            """跨服务调用上游「数开 ETL 质检 Agent (:8001)」，核查指定日期的数据质量与可信度。

            Args:
                focus_date: 业务日期（格式 YYYY-MM-DD，例如 2026-12-19）。
            """
            print(
                f"  [数分 Agent :8002] 🌐 [跨服务 A2A 调用] POST {runner.upstream_de_url}/a2a/etl_audit "
                f"(focus_date={focus_date})",
                flush=True,
            )
            if runner._de_caller is not None:
                res = runner._de_caller(runner.upstream_de_url, focus_date)
            else:
                res = call_remote_de_audit(
                    base_url=runner.upstream_de_url,
                    focus_date=focus_date,
                    caller="da-business-review-agent (:8002)",
                )

            runner._last_upstream_contract = res
            status = res.get("etl_status", "UNKNOWN")
            usable = res.get("gmv_usable", False)
            dirty_rate = res.get("dirty_rate")
            summary = (
                f"etl_status={status}, gmv_usable={usable}, dirty_rate={dirty_rate}"
                if res.get("ok")
                else f"调用失败/熔断降级: {res.get('error')}"
            )
            print(
                f"  [数分 Agent :8002] <<< [A2A 契约回执] {summary}",
                flush=True,
            )
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "a2a_remote_call",
                    "service": f"da (:8002) -> de ({runner.upstream_de_url})",
                    "tool": "call_upstream_de_audit",
                    "args": {"focus_date": focus_date},
                    "ok": bool(res.get("ok")),
                    "result_summary": summary,
                    "upstream_trace": res.get("trace", []),
                }
            )
            return res

        def da_read_metrics_catalog() -> Dict[str, Any]:
            """读取官方数仓指标口径手册（docs/metrics_catalog.md）。"""
            content = METRICS_CATALOG_PATH.read_text(encoding="utf-8")
            print(
                f"  [数分 Agent :8002] <<< [Tool Result] da_read_metrics_catalog -> {len(content)} 字符",
                flush=True,
            )
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "local_tool",
                    "service": "da-business-review-agent (:8002)",
                    "tool": "da_read_metrics_catalog",
                    "args": {},
                    "ok": True,
                    "result_summary": f"已读取 docs/metrics_catalog.md ({len(content)} 字符)",
                }
            )
            return {"ok": True, "path": "docs/metrics_catalog.md", "content": content}

        def da_query_warehouse_sql(sql: str) -> Dict[str, Any]:
            """以只读模式查询本地 SQLite 数仓（dwd_orders / dim_store，最多 50 行）。

            Args:
                sql: 合法的 SQLite 只读 SELECT 或 WITH 查询语句。
            """
            res = run_readonly_sql(sql)
            if res.get("ok"):
                rows_str = json.dumps(res.get("rows", []), ensure_ascii=False)
                if len(rows_str) > 300:
                    rows_str = rows_str[:300] + "... (truncated)"
                summary = f"ok=True, row_count={res['row_count']}, rows={rows_str}"
            else:
                summary = f"ok=False, error={res.get('error')}"
            print(f"  [数分 Agent :8002] <<< [Tool Result] da_query_warehouse_sql -> {summary}", flush=True)
            runner._trace_sink.append(
                {
                    "step": len(runner._trace_sink) + 1,
                    "type": "local_tool",
                    "service": "da-business-review-agent (:8002)",
                    "tool": "da_query_warehouse_sql",
                    "args": {"sql": sql},
                    "ok": bool(res.get("ok")),
                    "result_summary": summary,
                }
            )
            return res

        config = LocalAgentConfig(
            model=self.model_name,
            system_instructions=(
                "你是数分团队（DA）维护的「业务复盘与归因 Agent」。你没有直接查看上游 ETL 日志或 CSV 原始文件的权限。\n"
                "每次做业务复盘必须严格按以下上下游协作流程执行：\n"
                "1. 第一步必须先调用跨服务工具 `call_upstream_de_audit(focus_date)`，向上游数开团队的 Agent 确认该批次数据质量与 `gmv_usable` 状态；\n"
                "2. 第二步调用 `da_read_metrics_catalog` 核对官方指标口径（严格过滤 `is_test = 0` 与 `status = 'paid'`）；\n"
                "3. 第三步调用 `da_query_warehouse_sql` 查询目标日期的净 GMV、有效单量、渠道/城市拆解、退款额与环比；\n"
                "4. 最终用清晰中文输出复盘报告，固定包含 4 部分：\n"
                "   - **上游数开质检结论**（明确引用 `etl_status`、`gmv_usable`、`dirty_rate`；若上游服务不可达或 `gmv_usable=false`，必须在报告开头挂出醒目风险警示）\n"
                "   - **核心经营指标与归因拆解**（基于真实 SQL 结果）\n"
                "   - **遵循的指标口径与执行 SQL**\n"
                "   - **给业务与数开团队的协同建议**"
            ),
            workspaces=[str(PROJECT_ROOT)],
            capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
            tools=[call_upstream_de_audit, da_read_metrics_catalog, da_query_warehouse_sql],
        )
        agent = Agent(config)
        await agent.__aenter__()
        self._agent = agent
        return agent

    async def review(self, question: str, focus_date: str) -> Dict[str, Any]:
        from google.antigravity.types import Text, ToolCall

        async with self._lock:
            print(
                f"\n📊 [下游数分服务 :8002] 收到业务复盘请求: date={focus_date} | question={question}",
                flush=True,
            )
            self._trace_sink.clear()
            self._last_upstream_contract = None
            agent = await self._ensure_agent()

            prompt = (
                f"业务方提问：{question}\n"
                f"目标复盘日期：{focus_date}\n\n"
                "请先跨服务调用 `call_upstream_de_audit` 向数开 Agent 确认数据可信度，再核对口径并查库完成复盘报告。"
            )
            response = await agent.chat(prompt)
            parts: List[str] = []
            async for chunk in response.chunks:
                if isinstance(chunk, ToolCall):
                    print(
                        f"  [数分 Agent :8002] >>> [Action / Tool Call] {chunk.name}({chunk.args})",
                        flush=True,
                    )
                elif isinstance(chunk, Text):
                    parts.append(chunk.text)

            da_tokens = 0
            if response.usage_metadata is not None:
                da_tokens = int(getattr(response.usage_metadata, "total_token_count", 0) or 0)

            de_tokens = int((self._last_upstream_contract or {}).get("tokens") or 0)
            return {
                "ok": True,
                "focus_date": focus_date,
                "question": question,
                "answer": "".join(parts).strip(),
                "upstream_contract": self._last_upstream_contract,
                "trace": list(self._trace_sink),
                "tokens": {
                    "da_service": da_tokens,
                    "de_service": de_tokens,
                    "total": da_tokens + de_tokens,
                },
            }

    async def close(self) -> None:
        async with self._lock:
            if self._agent is not None:
                try:
                    await self._agent.__aexit__(None, None, None)
                finally:
                    self._agent = None


DA_WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>跨服务 A2A 实战：数分 (:8002) ⇄ 数开 (:8001)</title>
  <style>
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #f4f6fb; color: #1e293b; }
    header { background: #fff; border-bottom: 1px solid #e2e8f0; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    h1 { margin: 0; font-size: 18px; }
    .sub { font-size: 12px; color: #64748b; margin-top: 4px; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; }
    .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; border: 1px solid #cbd5e1; background: #f8fafc; }
    .badge.ok { background: #f0fdf4; color: #15803d; border-color: #bbf7d0; }
    .badge.err { background: #fef2f2; color: #b91c1c; border-color: #fecaca; }
    main { max-width: 980px; margin: 20px auto; padding: 0 18px 30px; }
    .panel { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; margin-bottom: 16px; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; }
    input { padding: 9px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; }
    input.q { flex: 1; min-width: 260px; }
    input.d { width: 130px; }
    button { cursor: pointer; padding: 8px 14px; border-radius: 8px; border: 1px solid #cbd5e1; background: #fff; font-size: 13px; }
    button.primary { background: #2563eb; color: #fff; border-color: #2563eb; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
    .trace-item { margin-top: 8px; padding: 10px 12px; border-radius: 8px; background: #f8fafc; border-left: 4px solid #2563eb; font-family: ui-monospace, Menlo, monospace; font-size: 12px; word-break: break-all; }
    .trace-item.a2a { border-left-color: #7c3aed; background: #f5f3ff; }
    .trace-item.fail { border-left-color: #dc2626; background: #fef2f2; }
    .nested { margin-top: 6px; padding-left: 12px; border-left: 2px dashed #c4b5fd; color: #4c1d95; }
    pre { background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 8px; overflow-x: auto; font-size: 12.5px; }
    .answer { line-height: 1.7; font-size: 14px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>🤝 跨团队 A2A 多 Agent 实战：数分 (:8002) ⇄ 数开 (:8001)</h1>
      <div class="sub">数分同事维护下游归因服务 (:8002)，跨进程调用你维护的上游数开质检服务 (:8001/a2a/etl_audit)</div>
    </div>
    <div class="badges">
      <span id="da-badge" class="badge ok">● 数分服务 :8002 在线</span>
      <span id="de-badge" class="badge">检测上游数开 :8001...</span>
    </div>
  </header>

  <main>
    <div class="panel">
      <div class="row">
        <input id="date-input" class="d" value="2026-12-19" title="目标日期" />
        <input id="q-input" class="q" value="帮我复盘 2026-12-19 的业务表现，按渠道拆解并确认上游数据是否可信" />
        <button id="run-btn" class="primary">发起跨服务 A2A 复盘</button>
      </div>
      <div class="presets">
        <button class="preset" data-d="2026-12-19" data-q="帮我复盘 2026-12-19 的业务表现，按渠道拆解并确认上游数据是否可信">1) 2026-12-19 渠道复盘 + 上游质检</button>
        <button class="preset" data-d="2026-12-19" data-q="对比 2026-12-18 和 2026-12-19 的 GMV 环比增长、退款额，并附带数开质量风险评估">2) 环比 + 退款 + 数开风控</button>
        <button id="refresh-health">刷新上游数开连通状态</button>
      </div>
    </div>

    <div id="result-area"></div>
  </main>

  <script>
    const deBadge = document.getElementById("de-badge");
    const resultArea = document.getElementById("result-area");
    const runBtn = document.getElementById("run-btn");
    const dateInput = document.getElementById("date-input");
    const qInput = document.getElementById("q-input");

    function esc(s) {
      return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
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

    async function checkHealth() {
      try {
        const res = await fetch("/health");
        const d = await res.json();
        if (d.upstream_de && d.upstream_de.reachable) {
          deBadge.className = "badge ok";
          deBadge.textContent = `● 上游数开在线 (${d.upstream_de.card.name})`;
        } else {
          deBadge.className = "badge err";
          deBadge.textContent = "● 上游数开 :8001 未启动（可测试熔断降级！）";
        }
      } catch (e) {
        deBadge.className = "badge err";
        deBadge.textContent = "● 健康检查失败";
      }
    }

    async function runReview() {
      runBtn.disabled = true;
      resultArea.innerHTML = `<div class="panel">⏳ 下游数分 Agent (:8002) 正在跨服务呼叫上游数开 Agent (:8001) 并查询数仓，请稍候...</div>`;
      try {
        const res = await fetch("/api/review", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({ question: qInput.value.trim(), focus_date: dateInput.value.trim() || "2026-12-19" })
        });
        const data = await res.json();
        if (!res.ok) {
          resultArea.innerHTML = `<div class="panel">❌ HTTP ${res.status}: ${esc(data.detail || JSON.stringify(data))}</div>`;
          return;
        }

        const traceHtml = (data.trace || []).map(t => {
          const cls = !t.ok ? "trace-item fail" : (t.type === "a2a_remote_call" ? "trace-item a2a" : "trace-item");
          const tag = t.type === "a2a_remote_call" ? "🌐 跨服务 A2A 调用" : "🔧 本地只读工具";
          const nested = (t.upstream_trace || []).map(u =>
            `<div>↳ [上游 :8001 第 ${u.step} 步] ${esc(u.tool)} -> ${esc(u.result_summary)}</div>`
          ).join("");
          return `<div class="${cls}">
            <div><b>[第 ${t.step} 步 ${tag}]</b> ${esc(t.service)} | ${esc(t.tool)}(${esc(JSON.stringify(t.args || {}))})</div>
            <div><b>回执</b>: ${esc(t.result_summary)}</div>
            ${nested ? `<div class="nested">${nested}</div>` : ""}
          </div>`;
        }).join("");

        const tokens = data.tokens || {};
        resultArea.innerHTML = `
          <div class="panel">
            <h3>🔍 跨服务 A2A 调用链路（先调数开 :8001 -> 再查数仓 :8002）</h3>
            ${traceHtml || "<div>无工具调用记录</div>"}
            <div style="margin-top:10px;font-size:12px;color:#64748b">
              跨服务 Token 账单: 数分服务 (:8002)=${tokens.da_service || 0} | 数开服务 (:8001)=${tokens.de_service || 0} | 合计=${tokens.total || 0}
            </div>
          </div>
          <div class="panel">
            <h3>📋 最终跨团队业务复盘报告</h3>
            <div class="answer">${renderMd(data.answer)}</div>
          </div>
        `;
      } catch (err) {
        resultArea.innerHTML = `<div class="panel">❌ 请求异常: ${esc(err)}</div>`;
      } finally {
        runBtn.disabled = false;
        checkHealth();
      }
    }

    runBtn.addEventListener("click", runReview);
    document.getElementById("refresh-health").addEventListener("click", checkHealth);
    document.querySelectorAll(".preset").forEach(btn => {
      btn.addEventListener("click", () => {
        dateInput.value = btn.dataset.d;
        qInput.value = btn.dataset.q;
        runReview();
      });
    });
    checkHealth();
  </script>
</body>
</html>
"""


def create_da_app(
    runner: Optional[Any] = None,
    base_url: str = "http://127.0.0.1:8002",
    upstream_de_url: Optional[str] = None,
    upstream_health_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> FastAPI:
    de_url = (upstream_de_url or os.environ.get("DE_AGENT_URL", DEFAULT_DE_URL)).rstrip("/")
    da_runner = runner if runner is not None else DABusinessReviewRunner(upstream_de_url=de_url)
    probe_upstream = upstream_health_fn or fetch_remote_agent_card

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not DEFAULT_DB_PATH.exists():
            init_warehouse_db(reset=True)
        yield
        if hasattr(da_runner, "close"):
            await da_runner.close()

    app = FastAPI(
        title="下游数分业务复盘 Agent 服务 (A2A Consumer)",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=DA_WEB_UI_HTML)

    @app.get("/.well-known/agent.json")
    async def agent_card() -> Dict[str, Any]:
        return build_da_agent_card(base_url=base_url, upstream_de_url=de_url)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        upstream_status = await asyncio.to_thread(probe_upstream, de_url)
        return {
            "status": "ok",
            "service": "da-business-review-agent",
            "model": getattr(da_runner, "model_name", DEFAULT_MODEL_NAME),
            "api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
            "feishu_business_bot_configured": bool(
                os.environ.get("FEISHU_APP_ID") and os.environ.get("FEISHU_APP_SECRET")
            ),
            "upstream_de_url": de_url,
            "upstream_de": upstream_status,
        }

    @app.post("/api/review")
    async def api_review(req: BusinessReviewRequest) -> Dict[str, Any]:
        try:
            return await da_runner.review(question=req.question.strip(), focus_date=req.focus_date.strip())
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"数分 Agent 复盘失败: {exc}")

    return app


app = create_da_app()


if __name__ == "__main__":
    import uvicorn
    from feishu_bot_ws import start_business_feishu_bot_in_background

    host = os.environ.get("DA_HOST", "127.0.0.1")
    port = int(os.environ.get("DA_PORT", "8002"))
    self_url = f"http://{host}:{port}"
    de_url = os.environ.get("DE_AGENT_URL", DEFAULT_DE_URL)
    print(f"📊 启动一体化下游【数分业务复盘服务 + Bot 1 业务群机器人】: {self_url}/")
    print(f"🪪 A2A Agent Card 名片: {self_url}/.well-known/agent.json")
    print(f"🔗 依赖上游数开服务: {de_url}")
    start_business_feishu_bot_in_background(da_url=self_url)
    uvicorn.run(app, host=host, port=port)
