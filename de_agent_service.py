"""上游服务（数开团队维护）: ETL 数据质量审计 Agent 微服务（A2A Provider, 默认端口 8001）。

模拟真实跨团队分工:
    - 本服务完全由「数开同学」独立开发、迭代与部署；
    - 只拥有 ETL 样例数据（data/sample_orders.csv）与清洗脚本（clean_orders.py）的只读权限；
    - 对外暴露标准 A2A 协议接口:
        - GET  /.well-known/agent.json   (Agent Card 能力名片)
        - GET  /health                   (健康检查)
        - POST /a2a/etl_audit            (接收下游数分服务的质检请求，返回 a2a.etl_audit.v1 强契约 JSON)

启动方式（终端 1）:
    export GEMINI_API_KEY="你的Key"
    .venv/bin/python de_agent_service.py
"""

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from a2a_contract import build_de_agent_card, parse_de_audit_contract
from clean_orders import clean_orders, load_csv
from sdk_text2sql_agent import PROJECT_ROOT, configure_proxy_env

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_orders.csv"
CLEAN_ORDERS_PATH = PROJECT_ROOT / "clean_orders.py"
DIRTY_RATE_THRESHOLD = 0.30


class EtlAuditRequest(BaseModel):
    focus_date: str = Field(default="2026-12-19", min_length=1, description="待审计的业务批次日期")
    caller: str = Field(default="unknown-caller", description="下游调用方 Agent 名称")


def compute_deterministic_etl_metrics(csv_path: Path = SAMPLE_CSV_PATH) -> Dict[str, Any]:
    """计算确定性 ETL 清洗统计与脏订单明细。"""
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


class DEAuditAgentRunner:
    """封装上游数开只读 Agent 的生命周期、串行锁与轨迹采集。"""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL_NAME)
        self._lock = asyncio.Lock()
        self._agent: Optional[Any] = None
        self._trace_sink: List[Dict[str, Any]] = []

    async def _ensure_agent(self) -> Any:
        if self._agent is not None:
            return self._agent

        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("上游数开服务未配置 GEMINI_API_KEY，请先 export 后重启。")

        configure_proxy_env()
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig

        trace_sink = self._trace_sink

        def de_inspect_dirty_rows() -> Dict[str, Any]:
            """检查上游订单样例文件 data/sample_orders.csv 的脏数据占比与异常明细。"""
            metrics = compute_deterministic_etl_metrics()
            print(
                f"  [数开 Agent :8001] <<< [Tool Result] de_inspect_dirty_rows -> "
                f"total={metrics['total_rows']}, dirty={metrics['dirty_rows_count']} ({metrics['dirty_rate']:.1%})",
                flush=True,
            )
            trace_sink.append(
                {
                    "step": len(trace_sink) + 1,
                    "service": "de-etl-quality-agent (:8001)",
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
                f"  [数开 Agent :8001] <<< [Tool Result] de_read_clean_orders_code -> 读取 {len(code)} 字符",
                flush=True,
            )
            trace_sink.append(
                {
                    "step": len(trace_sink) + 1,
                    "service": "de-etl-quality-agent (:8001)",
                    "tool": "de_read_clean_orders_code",
                    "args": {},
                    "result_summary": f"已读取 clean_orders.py ({len(code)} 字符)",
                }
            )
            return {"ok": True, "path": "clean_orders.py", "content": code}

        config = LocalAgentConfig(
            model=self.model_name,
            system_instructions=(
                "你是数开团队（DE）维护的「ETL 数据质量审计 Agent」，通过 A2A 接口为下游数分团队提供批次数据可信度判定。\n"
                "必须严格按以下步骤执行：\n"
                "1. 调用 `de_inspect_dirty_rows` 检查脏数据占比与具体异常订单；\n"
                "2. 调用 `de_read_clean_orders_code` 确认清洗逻辑是否已安全拦截负金额/空金额/0 元订单；\n"
                "3. 综合判断：\n"
                "   - 若脏数据率 > 30% 但清洗脚本已正确拦截且不影响最终下游净 GMV，设 `etl_status='WARN'`, `gmv_usable=true`；\n"
                "   - 若脏数据率 <= 30%，设 `etl_status='OK'`, `gmv_usable=true`；\n"
                "   - 若清洗规则失效会导致严重污染，设 `etl_status='BLOCK'`, `gmv_usable=false`。\n"
                "4. 最终回复**必须且只能输出纯 JSON 对象**，格式：\n"
                '   {"etl_status": "WARN", "gmv_usable": true, "summary": "简洁中文质检结论", "recommendations": ["建议1", "建议2"]}'
            ),
            workspaces=[str(PROJECT_ROOT)],
            capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
            tools=[de_inspect_dirty_rows, de_read_clean_orders_code],
        )
        agent = Agent(config)
        await agent.__aenter__()
        self._agent = agent
        return agent

    async def audit(self, focus_date: str, caller: str) -> Dict[str, Any]:
        from google.antigravity.types import Text, ToolCall

        async with self._lock:
            print(
                f"\n📨 [上游数开服务 :8001] 收到来自 `{caller}` 的 A2A 质检请求 (focus_date={focus_date})",
                flush=True,
            )
            self._trace_sink.clear()
            deterministic_metrics = compute_deterministic_etl_metrics()
            agent = await self._ensure_agent()

            prompt = (
                f"下游服务 `{caller}` 请求审计 `{focus_date}` 批次的 ETL 订单清洗质量。\n"
                "请先调工具检查脏数据明细与 clean_orders.py 源码，然后严格按约定 JSON 契约输出判定结果。"
            )
            response = await agent.chat(prompt)
            parts: List[str] = []
            async for chunk in response.chunks:
                if isinstance(chunk, ToolCall):
                    print(
                        f"  [数开 Agent :8001] >>> [Action / Tool Call] {chunk.name}({chunk.args})",
                        flush=True,
                    )
                elif isinstance(chunk, Text):
                    parts.append(chunk.text)

            raw_text = "".join(parts).strip()
            contract = parse_de_audit_contract(
                raw_text=raw_text,
                focus_date=focus_date,
                deterministic_metrics=deterministic_metrics,
            )
            tokens = 0
            if response.usage_metadata is not None:
                tokens = int(getattr(response.usage_metadata, "total_token_count", 0) or 0)

            contract["caller"] = caller
            contract["trace"] = list(self._trace_sink)
            contract["tokens"] = tokens
            print(
                f"📤 [上游数开服务 :8001] 返回 A2A 契约: status={contract['etl_status']}, "
                f"gmv_usable={contract['gmv_usable']}, dirty_rate={contract['dirty_rate']:.1%}, tokens={tokens}\n",
                flush=True,
            )
            return contract

    async def close(self) -> None:
        async with self._lock:
            if self._agent is not None:
                try:
                    await self._agent.__aexit__(None, None, None)
                finally:
                    self._agent = None


def create_de_app(
    runner: Optional[Any] = None,
    base_url: str = "http://127.0.0.1:8001",
) -> FastAPI:
    de_runner = runner if runner is not None else DEAuditAgentRunner()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if hasattr(de_runner, "close"):
            await de_runner.close()

    app = FastAPI(
        title="上游数开 ETL 质检 Agent 服务 (A2A Provider)",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/.well-known/agent.json")
    async def agent_card() -> Dict[str, Any]:
        return build_de_agent_card(base_url=base_url)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "de-etl-quality-agent",
            "model": getattr(de_runner, "model_name", DEFAULT_MODEL_NAME),
            "api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
            "feishu_de_bot_configured": bool(
                os.environ.get("DE_FEISHU_APP_ID") and os.environ.get("DE_FEISHU_APP_SECRET")
            ),
        }

    @app.post("/a2a/etl_audit")
    async def etl_audit(req: EtlAuditRequest) -> Dict[str, Any]:
        try:
            return await de_runner.audit(focus_date=req.focus_date, caller=req.caller)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"数开 Agent 审计失败: {exc}")

    return app


app = create_de_app()


if __name__ == "__main__":
    import uvicorn
    from feishu_de_bot_ws import start_de_feishu_bot_in_background

    host = os.environ.get("DE_HOST", "127.0.0.1")
    port = int(os.environ.get("DE_PORT", "8001"))
    self_url = f"http://{host}:{port}"
    print(f"🛠️  启动一体化上游【数开 ETL 质检服务 + Bot 2 飞书运维机器人】: {self_url}")
    print(f"🪪 A2A Agent Card 名片: {self_url}/.well-known/agent.json")
    print(f"🔌 A2A 质检接口: POST {self_url}/a2a/etl_audit")
    start_de_feishu_bot_in_background(de_url=self_url)
    uvicorn.run(app, host=host, port=port)
