"""Antigravity Python SDK 多 Agent 实战（模式 A）: 数仓晨会巡检 3-Agent 并行协作团队。

架构（Orchestrator + Parallel Specialists 主管-专员 Fan-out / Fan-in 模式）:
    - 专员 1 [sql_analyst / 数仓取数专员]:
        独立上下文 + 仅开放 `warehouse.db` 只读查库与官方口径手册，负责核算目标日期的 GMV、环比、分渠道拆分与退款额。
    - 专员 2 [etl_auditor / ETL 质检专员]:
        独立上下文 + 仅开放 `sample_orders.csv` 脏订单检测与 `clean_orders.py` 只读源码，负责评估脏数据占比与清洗规则风险。
    - 主管 [ops_lead / 数仓晨会值班主管]:
        纯大脑（tools=[], enabled_tools=[]，零外部权限），回收两路专员交上的精炼摘要，交叉印证后输出《数仓晨会巡检综合日报》并落盘到 reports/morning_ops_brief.md。

运行方式:
    export GEMINI_API_KEY="你的Key"
    .venv/bin/python sdk_multi_agent_ops.py
    # 或指定日期:
    .venv/bin/python sdk_multi_agent_ops.py 2026-12-19
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
from google.antigravity.types import Text, ToolCall

from clean_orders import clean_orders, load_csv
from ops_multi_agent_core import run_parallel_ops_pipeline
from sdk_text2sql_agent import METRICS_CATALOG_PATH, PROJECT_ROOT, configure_proxy_env
from warehouse_db import (
    DEFAULT_DB_PATH,
    init_warehouse_db,
    list_tables_and_schema,
    run_readonly_sql,
)

SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_orders.csv"
CLEAN_ORDERS_CODE_PATH = PROJECT_ROOT / "clean_orders.py"
MORNING_REPORT_PATH = PROJECT_ROOT / "reports" / "morning_ops_brief.md"
DIRTY_RATE_THRESHOLD = 0.30


def _truncate(text: str, limit: int = 240) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "... (truncated)"


# ==============================================================================
# 专员 1 (sql_analyst) 专属只读工具箱：仅触达语义层口径文档与 SQLite 迷你数仓
# ==============================================================================
def analyst_read_metrics_catalog() -> Dict[str, Any]:
    """读取官方指标口径与元数据手册（docs/metrics_catalog.md）。"""
    content = METRICS_CATALOG_PATH.read_text(encoding="utf-8")
    print(
        f"  [专员1:sql_analyst] <<< [Tool Result] analyst_read_metrics_catalog -> "
        f"读取 docs/metrics_catalog.md ({len(content)} 字符)",
        flush=True,
    )
    return {"ok": True, "path": "docs/metrics_catalog.md", "content": content}


def analyst_get_warehouse_schema() -> Dict[str, Any]:
    """查看本地迷你数仓的表清单、字段结构与样例行。"""
    result = list_tables_and_schema()
    summary = ", ".join(f"{t['table_name']}({t['row_count']}行)" for t in result["tables"])
    print(
        f"  [专员1:sql_analyst] <<< [Tool Result] analyst_get_warehouse_schema -> {summary}",
        flush=True,
    )
    return result


def analyst_query_warehouse_sql(sql: str) -> Dict[str, Any]:
    """以只读模式安全执行单条 SQLite SELECT/WITH 查询（最多 50 行）。

    Args:
        sql: 合法的 SQLite 只读 SELECT 或 WITH 查询语句。
    """
    result = run_readonly_sql(sql)
    if result.get("ok"):
        rows_preview = _truncate(json.dumps(result.get("rows", []), ensure_ascii=False), 260)
        print(
            f"  [专员1:sql_analyst] <<< [Tool Result] analyst_query_warehouse_sql -> "
            f"ok=True, rows={rows_preview}",
            flush=True,
        )
    else:
        print(
            f"  [专员1:sql_analyst] <<< [Tool Result] analyst_query_warehouse_sql -> "
            f"ok=False, error={result.get('error')}",
            flush=True,
        )
    return result


# ==============================================================================
# 专员 2 (etl_auditor) 专属只读工具箱：仅触达样例 CSV 脏数据与清洗脚本源码
# ==============================================================================
def auditor_inspect_dirty_rows() -> Dict[str, Any]:
    """检查 data/sample_orders.csv 的清洗统计、脏数据占比与被过滤的异常订单明细。"""
    raw_rows = load_csv(SAMPLE_CSV_PATH)
    cleaned_rows = clean_orders(raw_rows)
    valid_ids = {str(r["order_id"]) for r in cleaned_rows}
    dirty_rows = [row for row in raw_rows if row.get("order_id", "").strip() not in valid_ids]
    total = len(raw_rows)
    dirty_rate = round((len(dirty_rows) / total), 4) if total > 0 else 0.0
    result = {
        "ok": True,
        "csv_path": "data/sample_orders.csv",
        "total_rows": total,
        "valid_rows": len(cleaned_rows),
        "dirty_rows_count": len(dirty_rows),
        "dirty_rate": dirty_rate,
        "threshold": DIRTY_RATE_THRESHOLD,
        "alert_triggered": dirty_rate > DIRTY_RATE_THRESHOLD,
        "dirty_rows": dirty_rows,
    }
    print(
        f"  [专员2:etl_auditor] <<< [Tool Result] auditor_inspect_dirty_rows -> "
        f"total={total}, dirty={len(dirty_rows)} ({dirty_rate:.1%}, threshold={DIRTY_RATE_THRESHOLD:.0%})",
        flush=True,
    )
    return result


def auditor_read_clean_orders_code() -> Dict[str, Any]:
    """只读查看 ETL 订单清洗脚本 clean_orders.py 的源码逻辑。"""
    code = CLEAN_ORDERS_CODE_PATH.read_text(encoding="utf-8")
    print(
        f"  [专员2:etl_auditor] <<< [Tool Result] auditor_read_clean_orders_code -> "
        f"读取 clean_orders.py ({len(code)} 字符)",
        flush=True,
    )
    return {"ok": True, "path": "clean_orders.py", "content": code}


# ==============================================================================
# 3 个独立权限隔离的 Agent 配置工厂
# ==============================================================================
def build_sql_analyst_config(model_name: str) -> LocalAgentConfig:
    return LocalAgentConfig(
        model=model_name,
        system_instructions=(
            "你是「数仓取数专员 Agent (sql_analyst)」，只负责基于本地数仓输出精准的经营指标摘要。\n"
            "工作步骤：\n"
            "1. 必须先调用 `analyst_read_metrics_catalog` 核对官方指标口径（严格过滤 `is_test = 0`、`status = 'paid'`）；\n"
            "2. 调用 `analyst_query_warehouse_sql` 查询目标日期的核心指标：成交净 GMV、有效单量、客单价、分渠道 GMV、退款额以及对比前一日的环比；\n"
            "3. 输出一份精炼的结构化 Markdown 摘要（不超过 300 字），必须保留准确数字与核心 SQL 口径说明，供值班主管汇总。"
        ),
        workspaces=[str(PROJECT_ROOT)],
        capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
        tools=[analyst_read_metrics_catalog, analyst_get_warehouse_schema, analyst_query_warehouse_sql],
    )


def build_etl_auditor_config(model_name: str) -> LocalAgentConfig:
    return LocalAgentConfig(
        model=model_name,
        system_instructions=(
            "你是「ETL 质检专员 Agent (etl_auditor)」，只负责检查上游订单清洗质量与脏数据风险。\n"
            "工作步骤：\n"
            "1. 调用 `auditor_inspect_dirty_rows` 获取样例订单的脏数据占比与具体异常明细；\n"
            "2. 调用 `auditor_read_clean_orders_code` 核对清洗脚本 `clean_orders.py` 的过滤逻辑；\n"
            "3. 输出一份精炼的结构化 Markdown 质检摘要（不超过 300 字），包含：是否触发告警、脏数据分布根因、规则是否正常拦截，供值班主管汇总。"
        ),
        workspaces=[str(PROJECT_ROOT)],
        capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
        tools=[auditor_inspect_dirty_rows, auditor_read_clean_orders_code],
    )


def build_ops_lead_config(model_name: str) -> LocalAgentConfig:
    return LocalAgentConfig(
        model=model_name,
        system_instructions=(
            "你是「数仓晨会值班主管 Agent (ops_lead)」。你没有任何数据库或文件读取工具，专门负责整合下属两位专员交上来的精炼巡检摘要。\n"
            "请基于收到的两路专员报告（严禁自行编造未出现的数据），输出一份给业务与数开团队晨会阅读的中文综合日报，固定包含 4 个小节：\n"
            "## 1. 今日晨会健康定级（红 / 黄 / 绿 及一句话理由）\n"
            "## 2. 核心经营指标摘要（GMV、环比、渠道贡献、退款额与口径备注）\n"
            "## 3. ETL 数据质量风险与告警结论（脏数据占比、异常明细与清洗拦截情况）\n"
            "## 4. 今日数开值班行动清单（P0 / P1 可落地动作）"
        ),
        workspaces=[str(PROJECT_ROOT)],
        capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
        tools=[],
    )


async def _run_agent_chat(agent: Agent, label: str, prompt: str) -> Dict[str, Any]:
    response = await agent.chat(prompt)
    parts: List[str] = []
    async for chunk in response.chunks:
        if isinstance(chunk, ToolCall):
            args_preview = _truncate(json.dumps(chunk.args or {}, ensure_ascii=False), 160)
            print(f"  [{label}] >>> [Action / Tool Call] {chunk.name}({args_preview})", flush=True)
        elif isinstance(chunk, Text):
            parts.append(chunk.text)

    tokens = 0
    if response.usage_metadata is not None:
        tokens = int(getattr(response.usage_metadata, "total_token_count", 0) or 0)
    return {"summary": "".join(parts).strip(), "tokens": tokens}


async def run_morning_ops(focus_date: str = "2026-12-19") -> Dict[str, Any]:
    if not DEFAULT_DB_PATH.exists():
        created = init_warehouse_db(reset=True)
        print(f"[数仓初始化] 已自动创建本地迷你数仓: {created}", flush=True)

    https_proxy = configure_proxy_env()
    if https_proxy:
        print(f"[网络代理] 已启用 HTTPS_PROXY={https_proxy}", flush=True)
    else:
        print("[网络代理] 未检测到 HTTPS_PROXY，将直连 Google API", flush=True)

    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    print(f"[使用模型] {model_name}（3-Agent 独立进程隔离）", flush=True)
    print(f"[巡检日期] {focus_date}", flush=True)
    print("  • 专员 1 (sql_analyst): 仅只读查 warehouse.db + metrics_catalog.md", flush=True)
    print("  • 专员 2 (etl_auditor): 仅只读查 sample_orders.csv + clean_orders.py", flush=True)
    print("  • 主管   (ops_lead):    零工具纯大脑，只汇总两路摘要\n", flush=True)

    sql_cfg = build_sql_analyst_config(model_name)
    etl_cfg = build_etl_auditor_config(model_name)
    lead_cfg = build_ops_lead_config(model_name)

    async with Agent(sql_cfg) as sql_agent, \
            Agent(etl_cfg) as etl_agent, \
            Agent(lead_cfg) as lead_agent:
        print("============================================================", flush=True)
        print("⚡ [阶段 1/2: Fan-out 并行巡检] 同时派出 专员 1 与 专员 2...", flush=True)
        print("============================================================", flush=True)

        async def run_sql_specialist(date_str: str) -> Dict[str, Any]:
            prompt = (
                f"请核查 {date_str} 的数仓核心经营指标：成交净 GMV、有效成交单量、客单价、"
                "分渠道 GMV 拆解、当日退款额，以及对比前一日的日环比增长率，输出精炼摘要。"
            )
            return await _run_agent_chat(sql_agent, "专员1:sql_analyst", prompt)

        async def run_etl_specialist(date_str: str) -> Dict[str, Any]:
            prompt = (
                f"请针对 {date_str} 批次的订单清洗任务，检查 data/sample_orders.csv 的脏数据明细与占比，"
                "结合 clean_orders.py 的清洗规则输出精炼的 ETL 质量告警摘要。"
            )
            return await _run_agent_chat(etl_agent, "专员2:etl_auditor", prompt)

        async def run_lead_summarizer(
            date_str: str,
            sql_report: Dict[str, Any],
            etl_report: Dict[str, Any],
        ) -> Dict[str, Any]:
            print("\n============================================================", flush=True)
            print("🔗 [阶段 2/2: Fan-in 汇合汇总] 两路专员交卷完毕，移交值班主管 ops_lead...", flush=True)
            print(
                f"   • 专员 1 (sql_analyst): ok={sql_report['ok']}, 耗时={sql_report['duration_sec']}s, tokens={sql_report['tokens']}",
                flush=True,
            )
            print(
                f"   • 专员 2 (etl_auditor): ok={etl_report['ok']}, 耗时={etl_report['duration_sec']}s, tokens={etl_report['tokens']}",
                flush=True,
            )
            print("============================================================\n", flush=True)

            prompt = (
                f"请整合以下两位专员关于 {date_str} 的巡检报告，输出最终《数仓晨会巡检综合日报》：\n\n"
                f"--- [专员 1: sql_analyst 数仓经营指标摘要] ---\n"
                f"{sql_report['summary']}\n\n"
                f"--- [专员 2: etl_auditor ETL 数据质量摘要] ---\n"
                f"{etl_report['summary']}\n"
            )
            return await _run_agent_chat(lead_agent, "主管:ops_lead", prompt)

        outcome = await run_parallel_ops_pipeline(
            focus_date=focus_date,
            sql_analyst_fn=run_sql_specialist,
            etl_auditor_fn=run_etl_specialist,
            ops_lead_fn=run_lead_summarizer,
            report_path=MORNING_REPORT_PATH,
        )

    timing = outcome["timing"]
    tokens = outcome["tokens"]
    print("=== [最终《数仓晨会巡检综合日报》] ===\n", flush=True)
    print(outcome["brief_md"], flush=True)
    print("\n============================================================", flush=True)
    print(
        f"⏱️  [并发提速统计] 并行总耗时={timing['parallel_wall_sec']}s "
        f"(SQL 专员 {timing['sql_sec']}s / ETL 专员 {timing['etl_sec']}s，"
        f"相比串行 {timing['serial_estimate_sec']}s 节省 {timing['saved_sec']}s) | "
        f"主管汇总={timing['lead_sec']}s",
        flush=True,
    )
    print(
        f"🪙 [3-Agent Token 账单] sql_analyst={tokens['sql_analyst']} | "
        f"etl_auditor={tokens['etl_auditor']} | ops_lead={tokens['ops_lead']} | 合计={tokens['total']}",
        flush=True,
    )
    if outcome["report_path"]:
        print(f"✅ 晨会日报已落盘: {outcome['report_path']}", flush=True)
    print("============================================================", flush=True)
    return outcome


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "⚠️  未检测到环境变量 GEMINI_API_KEY。\n"
            "请先在终端设置 API Key 后再运行：\n"
            '  export GEMINI_API_KEY="你的Key"\n'
            "  .venv/bin/python sdk_multi_agent_ops.py"
        )
        return

    focus_date = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else "2026-12-19"
    asyncio.run(run_morning_ops(focus_date))


if __name__ == "__main__":
    main()
