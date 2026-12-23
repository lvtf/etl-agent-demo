"""数仓晨会巡检多 Agent（主管-专员并行 Fan-out / Fan-in）核心编排模块。

纯标准库实现（兼容 Python 3.9+，零第三方依赖），职责:
    1. run_parallel_ops_pipeline(...):
       - Fan-out: 通过 asyncio.gather 真正并行调度两个只读专员（sql_analyst + etl_auditor）；
       - 故障隔离: 单个专员异常时捕获降级，不影响另一路专员与主管汇总；
       - 耗时度量: 统计两路各自耗时与并行总墙钟耗时，量化并行提速效果；
       - Fan-in: 将两份干净摘要交由值班主管 Agent (ops_lead) 汇总生成《数仓晨会巡检日报》。
    2. build_morning_brief_feishu_card(...):
       将晨会巡检日报封装为飞书 JSON Schema 2.0 交互式卡片。
"""

import asyncio
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

SpecialistFn = Callable[[str], Awaitable[Dict[str, Any]]]
LeadFn = Callable[[str, Dict[str, Any], Dict[str, Any]], Awaitable[Dict[str, Any]]]


async def _run_timed_specialist(
    name: str,
    fn: SpecialistFn,
    focus_date: str,
) -> Dict[str, Any]:
    """执行单个专员任务，记录墙钟耗时并提供故障隔离。"""
    started = time.perf_counter()
    try:
        res = await fn(focus_date)
        elapsed = round(time.perf_counter() - started, 3)
        return {
            "specialist": name,
            "ok": True,
            "duration_sec": elapsed,
            "summary": str(res.get("summary") or "").strip(),
            "tokens": int(res.get("tokens") or 0),
            "error": "",
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - started, 3)
        return {
            "specialist": name,
            "ok": False,
            "duration_sec": elapsed,
            "summary": f"【降级告警】专员 {name} 巡检执行失败: {exc}",
            "tokens": 0,
            "error": str(exc),
        }


async def run_parallel_ops_pipeline(
    focus_date: str,
    sql_analyst_fn: SpecialistFn,
    etl_auditor_fn: SpecialistFn,
    ops_lead_fn: LeadFn,
    report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """执行「Fan-out 并行双专员巡检 -> Fan-in 值班主管汇总 -> 可选落盘」完整流水线。"""
    parallel_started = time.perf_counter()
    sql_report, etl_report = await asyncio.gather(
        _run_timed_specialist("sql_analyst", sql_analyst_fn, focus_date),
        _run_timed_specialist("etl_auditor", etl_auditor_fn, focus_date),
    )
    parallel_wall_sec = round(time.perf_counter() - parallel_started, 3)
    serial_estimate_sec = round(sql_report["duration_sec"] + etl_report["duration_sec"], 3)
    saved_sec = round(max(0.0, serial_estimate_sec - parallel_wall_sec), 3)

    lead_started = time.perf_counter()
    lead_res = await ops_lead_fn(focus_date, sql_report, etl_report)
    lead_duration_sec = round(time.perf_counter() - lead_started, 3)

    brief_md = str(lead_res.get("summary") or "").strip()
    lead_tokens = int(lead_res.get("tokens") or 0)
    total_tokens = sql_report["tokens"] + etl_report["tokens"] + lead_tokens

    saved_path: Optional[str] = None
    if report_path is not None and brief_md:
        target = Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# 数仓晨会巡检综合日报（{focus_date}）\n\n"
            f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- 并行巡检耗时：`{parallel_wall_sec}s`（SQL 专员 `{sql_report['duration_sec']}s` / "
            f"ETL 专员 `{etl_report['duration_sec']}s`，相比串行节省约 `{saved_sec}s`）\n"
            f"- 主管汇总耗时：`{lead_duration_sec}s`\n\n"
        )
        target.write_text(header + brief_md + "\n", encoding="utf-8")
        saved_path = str(target)

    all_specialists_ok = bool(sql_report["ok"] and etl_report["ok"])
    return {
        "ok": True,
        "all_specialists_ok": all_specialists_ok,
        "focus_date": focus_date,
        "sql_report": sql_report,
        "etl_report": etl_report,
        "brief_md": brief_md,
        "report_path": saved_path,
        "timing": {
            "sql_sec": sql_report["duration_sec"],
            "etl_sec": etl_report["duration_sec"],
            "parallel_wall_sec": parallel_wall_sec,
            "serial_estimate_sec": serial_estimate_sec,
            "saved_sec": saved_sec,
            "lead_sec": lead_duration_sec,
        },
        "tokens": {
            "sql_analyst": sql_report["tokens"],
            "etl_auditor": etl_report["tokens"],
            "ops_lead": lead_tokens,
            "total": total_tokens,
        },
    }


def build_morning_brief_feishu_card(outcome: Dict[str, Any]) -> Dict[str, Any]:
    """将晨会巡检结果封装为飞书交互式卡片 JSON 2.0 结构。"""
    focus_date = outcome.get("focus_date", "")
    timing = outcome.get("timing") or {}
    tokens = outcome.get("tokens") or {}
    brief_md = str(outcome.get("brief_md") or "").replace("&nbsp;", " ").strip()
    template_color = "blue" if outcome.get("all_specialists_ok") else "orange"

    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {
                "update_multi": True,
                "width_mode": "fill",
            },
            "header": {
                "template": template_color,
                "title": {"tag": "plain_text", "content": f"☀️ 数仓晨会巡检日报（{focus_date}）"},
                "subtitle": {
                    "tag": "plain_text",
                    "content": (
                        f"3-Agent 并行巡检完成 | 并行耗时 {timing.get('parallel_wall_sec', 0)}s "
                        f"(节省 {timing.get('saved_sec', 0)}s)"
                    ),
                },
            },
            "body": {
                "direction": "vertical",
                "padding": "12px 12px 12px 12px",
                "elements": [
                    {
                        "tag": "markdown",
                        "content": brief_md,
                    },
                    {"tag": "hr"},
                    {
                        "tag": "markdown",
                        "text_size": "notation",
                        "content": (
                            f"<font color='grey'>角色协作: sql_analyst + etl_auditor (并行) -> ops_lead (汇总) | "
                            f"总 Token: {tokens.get('total', 0)}</font>"
                        ),
                    },
                ],
            },
        },
    }
