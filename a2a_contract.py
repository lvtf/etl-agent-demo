"""跨团队分布式多 Agent（A2A: Agent-to-Agent）共享契约与远程调用客户端模块。

纯标准库实现（兼容 Python 3.9+，零第三方依赖），类比数仓跨团队约定的接口表 Schema：
    - 上游（数开团队 DE）维护 `de_agent_service.py` (:8001)，保证输出符合 `a2a.etl_audit.v1` 契约；
    - 下游（数分团队 DA）维护 `da_agent_service.py` (:8002)，只依赖契约字段，不耦合上游内部实现。
"""

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from review_workflow_core import extract_json_object

CONTRACT_VERSION = "a2a.etl_audit.v1"
VALID_ETL_STATUSES = {"OK", "WARN", "BLOCK", "UNREACHABLE"}


def build_de_agent_card(base_url: str = "http://127.0.0.1:8001") -> Dict[str, Any]:
    """构建上游「数开质检 Agent」的 A2A Agent Card（服务自我介绍与能力名片）。"""
    return {
        "protocol": "a2a-demo/1.0",
        "name": "de-etl-quality-agent",
        "display_name": "数开 ETL 数据质量审计 Agent（上游）",
        "owner_team": "Data Engineering (数开团队)",
        "url": base_url.rstrip("/"),
        "description": "负责检查指定日期批次的上游订单清洗质量、脏数据占比与规则拦截情况，向下游数分提供数据可信度判定。",
        "skills": [
            {
                "id": "etl_audit",
                "name": "ETL 批次数据质量审计",
                "endpoint": "/a2a/etl_audit",
                "method": "POST",
                "output_schema": CONTRACT_VERSION,
            }
        ],
    }


def build_da_agent_card(
    base_url: str = "http://127.0.0.1:8002",
    upstream_de_url: str = "http://127.0.0.1:8001",
) -> Dict[str, Any]:
    """构建下游「数分归因 Agent」的 A2A Agent Card。"""
    return {
        "protocol": "a2a-demo/1.0",
        "name": "da-business-review-agent",
        "display_name": "数分业务复盘与归因 Agent（下游）",
        "owner_team": "Data Analytics (数分团队)",
        "url": base_url.rstrip("/"),
        "description": "面向业务与管理层提供指标拆解与经营复盘；查数前必须先跨服务调用上游数开 Agent 校验数据可信度。",
        "skills": [
            {
                "id": "business_review",
                "name": "数仓指标归因与跨服务经营复盘",
                "endpoint": "/api/review",
                "method": "POST",
                "output_schema": "a2a.da_review.v1",
            }
        ],
        "upstream_agents": [
            {
                "name": "de-etl-quality-agent",
                "url": upstream_de_url.rstrip("/"),
                "endpoint": "/a2a/etl_audit",
                "contract": CONTRACT_VERSION,
            }
        ],
    }


def parse_de_audit_contract(
    raw_text: str,
    focus_date: str,
    deterministic_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """将上游数开 Agent 的文本回复解析并校验为强契约 `a2a.etl_audit.v1` JSON。

    即使 LLM 偶尔未严格按 JSON 输出，也通过确定性底表统计兜底，确保契约永不破坏下游。
    """
    dirty_rate = float(deterministic_metrics.get("dirty_rate", 0.0))
    dirty_rows_count = int(deterministic_metrics.get("dirty_rows_count", 0))
    total_rows = int(deterministic_metrics.get("total_rows", 0))
    default_status = "WARN" if dirty_rate > 0.30 else "OK"

    parsed: Dict[str, Any] = {}
    try:
        parsed = extract_json_object(raw_text)
    except ValueError:
        parsed = {}

    status = str(parsed.get("etl_status") or default_status).upper().strip()
    if status not in VALID_ETL_STATUSES:
        status = default_status

    if "gmv_usable" in parsed:
        gmv_usable = bool(parsed["gmv_usable"])
    else:
        gmv_usable = status != "BLOCK"

    summary = str(parsed.get("summary") or raw_text or "").strip()
    if len(summary) > 600:
        summary = summary[:597] + "..."

    raw_recs = parsed.get("recommendations") or []
    if isinstance(raw_recs, str):
        recommendations = [raw_recs.strip()] if raw_recs.strip() else []
    elif isinstance(raw_recs, list):
        recommendations = [str(item).strip() for item in raw_recs if str(item).strip()]
    else:
        recommendations = []

    return {
        "ok": True,
        "schema_version": CONTRACT_VERSION,
        "owner": "Data Engineering (数开团队)",
        "focus_date": focus_date,
        "etl_status": status,
        "gmv_usable": gmv_usable,
        "dirty_rate": round(dirty_rate, 4),
        "dirty_rows_count": dirty_rows_count,
        "total_rows": total_rows,
        "summary": summary,
        "recommendations": recommendations,
    }


def _direct_http_opener() -> urllib.request.OpenerDirector:
    """构造绕过系统代理的直连 Opener，确保本机 127.0.0.1 跨服务通信不被代理劫持。"""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_remote_agent_card(base_url: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """探测远程 Agent 服务的 /.well-known/agent.json 名片。"""
    url = f"{base_url.rstrip('/')}/.well-known/agent.json"
    req = urllib.request.Request(url, method="GET")
    opener = _direct_http_opener()
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {"reachable": True, "url": url, "card": data}
    except Exception as exc:
        return {"reachable": False, "url": url, "error": str(exc)}


def call_remote_de_audit(
    base_url: str,
    focus_date: str,
    caller: str = "da-business-review-agent",
    timeout_sec: float = 90.0,
) -> Dict[str, Any]:
    """由下游数分服务跨进程调用上游数开服务的 `POST /a2a/etl_audit` 接口（带熔断降级）。"""
    url = f"{base_url.rstrip('/')}/a2a/etl_audit"
    payload = json.dumps({"focus_date": focus_date, "caller": caller}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = _direct_http_opener()
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if isinstance(body, dict):
                return body
            return {
                "ok": False,
                "schema_version": CONTRACT_VERSION,
                "focus_date": focus_date,
                "etl_status": "UNREACHABLE",
                "gmv_usable": False,
                "error": "上游数开服务返回了非 JSON 对象",
            }
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        return {
            "ok": False,
            "schema_version": CONTRACT_VERSION,
            "focus_date": focus_date,
            "etl_status": "UNREACHABLE",
            "gmv_usable": False,
            "error": f"上游数开服务返回 HTTP {exc.code}: {detail}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "schema_version": CONTRACT_VERSION,
            "focus_date": focus_date,
            "etl_status": "UNREACHABLE",
            "gmv_usable": False,
            "error": f"无法连接上游数开 Agent 服务 ({url}): {exc}",
        }


def call_remote_da_review(
    base_url: str,
    question: str,
    focus_date: str = "2026-12-19",
    timeout_sec: float = 120.0,
) -> Dict[str, Any]:
    """由飞书网关跨进程调用下游数分服务的 `POST /api/review` 接口（绕过系统代理）。"""
    url = f"{base_url.rstrip('/')}/api/review"
    payload = json.dumps(
        {"question": question, "focus_date": focus_date}, ensure_ascii=False
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = _direct_http_opener()
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if isinstance(body, dict):
                return body
            return {"ok": False, "error": "下游数分服务返回了非 JSON 对象"}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        return {"ok": False, "error": f"下游数分服务返回 HTTP {exc.code}: {detail}"}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"无法连接下游数分服务 ({url}): {exc}（请确认已启动 da_agent_service.py）",
        }


def build_a2a_review_feishu_card(outcome: Dict[str, Any]) -> Dict[str, Any]:
    """将跨服务 A2A（数分 :8002 ⇄ 数开 :8001）业务复盘结果封装为飞书 JSON 2.0 卡片。"""
    focus_date = outcome.get("focus_date", "")
    upstream = outcome.get("upstream_contract") or {}
    etl_status = str(upstream.get("etl_status") or "UNKNOWN").upper()
    gmv_usable = upstream.get("gmv_usable")
    usable_label = "是" if gmv_usable is True else ("否" if gmv_usable is False else "未知")

    if etl_status == "OK":
        header_template = "green"
    elif etl_status == "WARN":
        header_template = "blue"
    else:
        header_template = "orange"

    trace = outcome.get("trace") or []
    step_labels: List[str] = []
    for item in trace:
        tool_name = str(item.get("tool") or "")
        if item.get("type") == "a2a_remote_call":
            step_labels.append(f"🌐{tool_name}(:8001)")
        elif tool_name:
            step_labels.append(tool_name)
    trace_text = " -> ".join(step_labels) if step_labels else "无工具调用"

    tokens = outcome.get("tokens") or {}
    answer = str(outcome.get("answer") or "").replace("&nbsp;", " ").strip()

    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {
                "update_multi": True,
                "width_mode": "fill",
            },
            "header": {
                "template": header_template,
                "title": {
                    "tag": "plain_text",
                    "content": f"🤝 跨团队 A2A 业务复盘报告（{focus_date}）",
                },
                "subtitle": {
                    "tag": "plain_text",
                    "content": f"数分 :8002 ⇄ 数开 :8001 | 上游状态: {etl_status} | 净 GMV 可信: {usable_label}",
                },
            },
            "body": {
                "direction": "vertical",
                "padding": "12px 12px 12px 12px",
                "elements": [
                    {
                        "tag": "markdown",
                        "content": answer,
                    },
                    {"tag": "hr"},
                    {
                        "tag": "markdown",
                        "text_size": "notation",
                        "content": (
                            f"<font color='grey'>A2A 链路: {trace_text} | "
                            f"Token: 数分={tokens.get('da_service', 0)} + 数开={tokens.get('de_service', 0)} "
                            f"= {tokens.get('total', 0)}</font>"
                        ),
                    },
                ],
            },
        },
    }


def build_de_ops_feishu_card(
    contract: Dict[str, Any],
    dirty_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """构建数开内部值班群（Bot 2）专用的 ETL 质检与异常明细飞书 JSON 2.0 卡片。"""
    focus_date = contract.get("focus_date", "")
    etl_status = str(contract.get("etl_status") or "UNKNOWN").upper()
    dirty_rate = float(contract.get("dirty_rate") or 0.0)
    dirty_cnt = int(contract.get("dirty_rows_count") or 0)
    total_cnt = int(contract.get("total_rows") or 0)
    gmv_usable = "是（已拦截脏数据）" if contract.get("gmv_usable") else "否（需阻断下游）"

    if etl_status == "OK":
        header_template = "green"
    elif etl_status == "WARN":
        header_template = "orange"
    else:
        header_template = "red"

    recs = contract.get("recommendations") or []
    rec_lines = "\n".join(f"- {r}" for r in recs) if recs else "- 暂无额外动作"

    dirty_block = ""
    if dirty_rows:
        preview_lines = [
            f"- `order_id={r.get('order_id')}` | `date={r.get('order_date')}` | `amount={r.get('amount')}`"
            for r in dirty_rows[:10]
        ]
        dirty_block = "\n\n### 3. 被清洗脚本拦截的原始脏订单明细（仅数开内部可见）\n" + "\n".join(preview_lines)

    body_md = (
        f"### 1. 质检判定\n"
        f"- **状态等级**：`{etl_status}` | **下游净 GMV 可用**：{gmv_usable}\n"
        f"- **脏数据统计**：`{dirty_cnt} / {total_cnt}`（占比 **{dirty_rate:.1%}**）\n"
        f"- **诊断摘要**：{contract.get('summary', '')}\n\n"
        f"### 2. 给数开同学的排查建议\n{rec_lines}"
        f"{dirty_block}"
    )

    trace = contract.get("trace") or []
    tools = " -> ".join(str(t.get("tool", "")) for t in trace if t.get("tool")) or "无工具调用"

    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {
                "update_multi": True,
                "width_mode": "fill",
            },
            "header": {
                "template": header_template,
                "title": {
                    "tag": "plain_text",
                    "content": f"🛠️ [数开内部] ETL 质检诊断报告（{focus_date}）",
                },
                "subtitle": {
                    "tag": "plain_text",
                    "content": f"上游服务 :8001 | 契约 {contract.get('schema_version', CONTRACT_VERSION)} | 脏数据率 {dirty_rate:.1%}",
                },
            },
            "body": {
                "direction": "vertical",
                "padding": "12px 12px 12px 12px",
                "elements": [
                    {"tag": "markdown", "content": body_md},
                    {"tag": "hr"},
                    {
                        "tag": "markdown",
                        "text_size": "notation",
                        "content": (
                            f"<font color='grey'>DE Agent 工具链路: {tools} | "
                            f"Token: {contract.get('tokens', 0)} | 权限隔离: 仅限数开值班群</font>"
                        ),
                    },
                ],
            },
        },
    }
