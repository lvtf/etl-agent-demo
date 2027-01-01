"""全链路可观测追踪与确定性调用审计入口。

说明：
    - 统一收敛 Tool 轨迹记录（TraceEvent）与跨服务派活审计账单（CallAuditLedger），
      便于后续平滑扩展至 OpenTelemetry / Langfuse 或独立 observability/ 包。
"""

from typing import Any, Dict, List, Optional

from etl_agent.registry import CallAuditLedger


def append_trace(
    trace_sink: Optional[List[Dict[str, Any]]],
    tool: str,
    args: Dict[str, Any],
    result_summary: str,
) -> None:
    """向可选的轨迹收集器追加一条脱敏后的工具调用摘要。"""
    if trace_sink is None:
        return
    trace_sink.append(
        {
            "tool": tool,
            "args": args,
            "result_summary": result_summary,
        }
    )


__all__ = ["CallAuditLedger", "append_trace"]
