"""确定性控制面（Control Plane）: Agent Registry 注册中心与调用审计账单。

设计原则（类比数仓元数据中心 + DolphinScheduler 运维台）:
    - 0 Token、毫秒级、100% 确定性：绝不把“谁在线、谁挂了、调用几次、花多少 Token”交给大模型猜测；
    - 动态发现：通过拉取各专业 Agent 微服务的 `GET /.well-known/agent.json` 与 `GET /health` 自动同步能力名片；
    - 即插即用：支持运行时动态注册 / 注销新的 A2A Agent URL；
    - 审计账单：记录每一次跨服务派活的目标、耗时、成功/失败状态与 Token 消耗。

纯 Python 标准库实现（兼容 Python 3.9+），可直接被单元测试与总控小秘书服务复用。
"""

import json
import os
import threading
import time
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from a2a_contract import (
    _direct_http_opener,
    call_remote_da_review,
    call_remote_de_audit,
    fetch_remote_agent_card,
)

DEFAULT_DE_URL = "http://127.0.0.1:8001"
DEFAULT_DA_URL = "http://127.0.0.1:8002"


def build_supervisor_agent_card(
    base_url: str = "http://127.0.0.1:8000",
    registered_agents: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """构建总控小秘书自身的 A2A Agent Card 名片。"""
    subordinates = []
    for item in registered_agents or []:
        subordinates.append(
            {
                "agent_id": item.get("agent_id"),
                "url": item.get("url"),
                "role": item.get("role"),
                "status": item.get("status"),
            }
        )
    return {
        "protocol": "a2a-demo/1.0",
        "name": "supervisor-concierge-agent",
        "display_name": "个人总控小秘书 Agent（Supervisor / Orchestrator）",
        "owner_team": "Personal Control Plane (个人主控)",
        "url": base_url.rstrip("/"),
        "description": (
            "个人全权总控小秘书：不直接读写数仓或原始 CSV，仅基于 Agent Registry 注册中心的能力名片，"
            "按需编排并派活给上游数开 (:8001)、下游数分 (:8002) 等专业 Agent 微服务，并汇总结果。"
        ),
        "subordinate_agents": subordinates,
    }


def fetch_remote_health(base_url: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """探测远程 Agent 服务的 `GET /health` 健康状态（绕过系统代理）。"""
    url = f"{base_url.rstrip('/')}/health"
    req = urllib.request.Request(url, method="GET")
    opener = _direct_http_opener()
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                return {"reachable": True, "url": url, "health": data}
            return {"reachable": True, "url": url, "health": {"raw": data}}
    except Exception as exc:
        return {"reachable": False, "url": url, "error": str(exc)}


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _extract_feishu_bot_status(health: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """根据各微服务的 `/health` 返回，确定性识别是否挂载了内置飞书长连接机器人。"""
    if not isinstance(health, dict):
        return {"attached": None, "bot_role": None, "label": "未知（未获取健康状态）"}
    if "feishu_de_bot_configured" in health:
        attached = bool(health.get("feishu_de_bot_configured"))
        return {
            "attached": attached,
            "bot_role": "bot2_de_ops",
            "label": "Bot 2 · 数开值班群飞书机器人" if attached else "Bot 2 未挂载（纯 HTTP 模式）",
        }
    if "feishu_business_bot_configured" in health:
        attached = bool(health.get("feishu_business_bot_configured"))
        return {
            "attached": attached,
            "bot_role": "bot1_business",
            "label": "Bot 1 · 业务群飞书机器人" if attached else "Bot 1 未挂载（纯 HTTP 模式）",
        }
    return {"attached": None, "bot_role": None, "label": "无内置飞书机器人"}


def _slugify_agent_id(url: str, card_name: Optional[str] = None, alias: Optional[str] = None) -> str:
    raw = (alias or card_name or "").strip()
    if raw:
        cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in raw.lower()).strip("-")
        if cleaned:
            return cleaned
    stripped = url.replace("http://", "").replace("https://", "").rstrip("/")
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in stripped.lower()).strip("-")
    return f"agent-{cleaned or 'custom'}"


class AgentRegistry:
    """确定性 Agent 注册中心（线程安全）：维护所有下属 Agent 的花名册与实时心跳。"""

    def __init__(
        self,
        initial_entries: Optional[List[Dict[str, Any]]] = None,
        card_probe_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        health_probe_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._card_probe = card_probe_fn or fetch_remote_agent_card
        self._health_probe = health_probe_fn or fetch_remote_health
        self._agents: Dict[str, Dict[str, Any]] = {}

        entries = initial_entries if initial_entries is not None else self._default_entries()
        for entry in entries:
            agent_id = str(entry["agent_id"]).strip()
            self._agents[agent_id] = {
                "agent_id": agent_id,
                "url": str(entry["url"]).rstrip("/"),
                "role": str(entry.get("role") or "custom_worker"),
                "access_level": str(entry.get("access_level") or "standard"),
                "display_name": str(entry.get("display_name") or agent_id),
                "owner_team": str(entry.get("owner_team") or "未探测"),
                "description": str(entry.get("description") or ""),
                "skills": list(entry.get("skills") or []),
                "builtin": bool(entry.get("builtin", False)),
                "status": "unknown",
                "latency_ms": None,
                "last_checked_at": None,
                "error": None,
                "card": None,
                "health": None,
                "feishu_bot": {"attached": None, "bot_role": None, "label": "未探测"},
            }

    @staticmethod
    def _default_entries() -> List[Dict[str, Any]]:
        de_url = os.environ.get("DE_AGENT_URL", DEFAULT_DE_URL).rstrip("/")
        da_url = os.environ.get("DA_AGENT_URL", DEFAULT_DA_URL).rstrip("/")
        entries = [
            {
                "agent_id": "de-etl-quality-agent",
                "url": de_url,
                "role": "upstream_de",
                "access_level": "internal_ops",
                "display_name": "数开 ETL 数据质量审计 Agent（上游）",
                "owner_team": "Data Engineering (数开团队)",
                "description": "检查上游 CSV 脏数据占比与 clean_orders.py 清洗规则，输出 a2a.etl_audit.v1 契约。",
                "builtin": True,
            },
            {
                "agent_id": "da-business-review-agent",
                "url": da_url,
                "role": "downstream_da",
                "access_level": "business_analytics",
                "display_name": "数分业务复盘与归因 Agent（下游）",
                "owner_team": "Data Analytics (数分团队)",
                "description": "结合上游质检与本地数仓指标口径，完成业务 GMV 拆解、环比与归因复盘。",
                "builtin": True,
            },
        ]
        extra_urls = os.environ.get("EXTRA_AGENT_URLS", "").strip()
        if extra_urls:
            for raw_url in extra_urls.split(","):
                cleaned_url = raw_url.strip().rstrip("/")
                if cleaned_url:
                    entries.append(
                        {
                            "agent_id": _slugify_agent_id(cleaned_url),
                            "url": cleaned_url,
                            "role": "custom_worker",
                            "access_level": "standard",
                            "builtin": False,
                        }
                    )
        return entries

    def _probe_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """在锁外执行 HTTP 探测，避免阻塞控制面读写。"""
        base_url = record["url"]
        t0 = time.perf_counter()
        card_res = self._card_probe(base_url)
        health_res = self._health_probe(base_url)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        updated = dict(record)
        updated["latency_ms"] = latency_ms
        updated["last_checked_at"] = _now_iso()

        health_data = health_res.get("health") if health_res.get("reachable") else None
        if card_res.get("reachable"):
            card = card_res.get("card") or {}
            updated["status"] = "online"
            updated["error"] = None
            updated["card"] = card
            updated["health"] = health_data
            updated["feishu_bot"] = _extract_feishu_bot_status(health_data)
            if card.get("display_name"):
                updated["display_name"] = str(card["display_name"])
            if card.get("owner_team"):
                updated["owner_team"] = str(card["owner_team"])
            if card.get("description"):
                updated["description"] = str(card["description"])
            if isinstance(card.get("skills"), list):
                updated["skills"] = card["skills"]
        else:
            updated["status"] = "offline"
            updated["error"] = str(card_res.get("error") or "unreachable")
            updated["card"] = None
            updated["health"] = health_data
            updated["feishu_bot"] = _extract_feishu_bot_status(health_data)

        return updated

    def refresh_all(self) -> List[Dict[str, Any]]:
        """并发/逐个刷新所有已注册 Agent 的在线状态与 A2A 名片。"""
        with self._lock:
            snapshot = [dict(v) for v in self._agents.values()]

        refreshed: List[Dict[str, Any]] = []
        for rec in snapshot:
            updated = self._probe_record(rec)
            with self._lock:
                if updated["agent_id"] in self._agents:
                    self._agents[updated["agent_id"]] = updated
            refreshed.append(updated)
        return refreshed

    def list_agents(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._agents.values()]

    def get_agent(self, agent_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._agents.get(agent_id)
            return dict(rec) if rec is not None else None

    def get_url_by_role(self, role: str, fallback_url: str) -> str:
        with self._lock:
            for rec in self._agents.values():
                if rec.get("role") == role:
                    return str(rec["url"]).rstrip("/")
        return fallback_url.rstrip("/")

    def register_agent(
        self,
        url: str,
        alias: Optional[str] = None,
        role: str = "custom_worker",
        access_level: str = "standard",
    ) -> Dict[str, Any]:
        """动态注册一个新 A2A Agent URL，并立刻拉取其 Agent Card 名片。"""
        normalized_url = url.strip().rstrip("/")
        if not (normalized_url.startswith("http://") or normalized_url.startswith("https://")):
            raise ValueError("Agent URL 必须以 http:// 或 https:// 开头")

        temp_record = {
            "agent_id": _slugify_agent_id(normalized_url, alias=alias),
            "url": normalized_url,
            "role": role.strip() or "custom_worker",
            "access_level": access_level.strip() or "standard",
            "display_name": alias.strip() if alias and alias.strip() else normalized_url,
            "owner_team": "外部注册 Agent",
            "description": "",
            "skills": [],
            "builtin": False,
            "status": "unknown",
            "latency_ms": None,
            "last_checked_at": None,
            "error": None,
            "card": None,
            "health": None,
        }
        probed = self._probe_record(temp_record)
        card = probed.get("card") or {}
        if not alias and card.get("name"):
            probed["agent_id"] = _slugify_agent_id(normalized_url, card_name=str(card["name"]))

        with self._lock:
            # 若同一 URL 已存在（非内置），覆盖更新；避免重复条目
            existing_id = None
            for aid, item in self._agents.items():
                if item["url"] == normalized_url:
                    existing_id = aid
                    break
            if existing_id is not None:
                probed["agent_id"] = existing_id
                probed["builtin"] = self._agents[existing_id].get("builtin", False)
            self._agents[probed["agent_id"]] = probed
        return dict(probed)

    def unregister_agent(self, agent_id: str) -> bool:
        with self._lock:
            if agent_id not in self._agents:
                return False
            del self._agents[agent_id]
            return True

    def build_supervisor_roster_prompt(self) -> str:
        """将当前注册中心花名册转为紧凑结构，注入给总控小秘书推理决策。"""
        agents = self.list_agents()
        if not agents:
            return "当前注册中心暂无任何下属 Agent。"
        lines = ["当前注册中心（Agent Registry）在线花名册："]
        for item in agents:
            status_icon = "ONLINE" if item["status"] == "online" else item["status"].upper()
            skills = item.get("skills") or []
            skill_desc = (
                ", ".join(
                    f"{s.get('id')}({s.get('method', 'POST')} {s.get('endpoint', '')} -> {s.get('output_schema', '')})"
                    for s in skills
                    if isinstance(s, dict)
                )
                or "通用业务接口"
            )
            feishu_info = item.get("feishu_bot") or {}
            feishu_label = feishu_info.get("label") or "未探测"
            lines.append(
                f"- [{status_icon}] {item['agent_id']} | {item['display_name']} | "
                f"url={item['url']} | role={item['role']} | team={item['owner_team']} | "
                f"feishu_bot={feishu_label} | skills={skill_desc}"
            )
            if item.get("error"):
                lines.append(f"    (离线原因: {item['error']})")
        return "\n".join(lines)


class CallAuditLedger:
    """确定性调用审计账单（0 Token，线程安全）：统计每个下属 Agent 的调用次数、成功率、耗时与 Token。"""

    def __init__(self, max_entries: int = 100) -> None:
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._entries: List[Dict[str, Any]] = []
        self._supervisor_tokens: int = 0
        self._supervisor_turns: int = 0

    def record_delegated_call(
        self,
        target_agent: str,
        endpoint: str,
        ok: bool,
        latency_ms: float,
        tokens: int = 0,
        summary: str = "",
        caller: str = "supervisor-concierge",
    ) -> Dict[str, Any]:
        entry = {
            "id": len(self._entries) + 1,
            "timestamp": _now_iso(),
            "caller": caller,
            "target_agent": target_agent,
            "endpoint": endpoint,
            "ok": bool(ok),
            "latency_ms": round(float(latency_ms), 1),
            "tokens": int(tokens or 0),
            "summary": str(summary or "")[:240],
        }
        with self._lock:
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries :]
        return entry

    def record_supervisor_turn(self, tokens: int) -> None:
        with self._lock:
            self._supervisor_turns += 1
            self._supervisor_tokens += int(tokens or 0)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            entries = list(self._entries)
            sup_tokens = self._supervisor_tokens
            sup_turns = self._supervisor_turns

        by_agent: Dict[str, Dict[str, Any]] = {}
        total_ok = 0
        delegated_tokens = 0
        for e in entries:
            aid = e["target_agent"]
            bucket = by_agent.setdefault(
                aid,
                {
                    "target_agent": aid,
                    "calls": 0,
                    "success_calls": 0,
                    "failed_calls": 0,
                    "tokens": 0,
                    "avg_latency_ms": 0.0,
                    "_latency_sum": 0.0,
                },
            )
            bucket["calls"] += 1
            if e["ok"]:
                bucket["success_calls"] += 1
                total_ok += 1
            else:
                bucket["failed_calls"] += 1
            bucket["tokens"] += int(e["tokens"])
            delegated_tokens += int(e["tokens"])
            bucket["_latency_sum"] += float(e["latency_ms"])

        per_agent_summary: List[Dict[str, Any]] = []
        for bucket in by_agent.values():
            calls = bucket["calls"]
            avg_lat = round(bucket["_latency_sum"] / calls, 1) if calls > 0 else 0.0
            per_agent_summary.append(
                {
                    "target_agent": bucket["target_agent"],
                    "calls": calls,
                    "success_calls": bucket["success_calls"],
                    "failed_calls": bucket["failed_calls"],
                    "success_rate": round(bucket["success_calls"] / calls, 4) if calls > 0 else 0.0,
                    "tokens": bucket["tokens"],
                    "avg_latency_ms": avg_lat,
                }
            )

        total_calls = len(entries)
        return {
            "total_delegated_calls": total_calls,
            "success_calls": total_ok,
            "failed_calls": total_calls - total_ok,
            "success_rate": round(total_ok / total_calls, 4) if total_calls > 0 else 1.0,
            "supervisor_turns": sup_turns,
            "supervisor_tokens": sup_tokens,
            "delegated_tokens": delegated_tokens,
            "grand_total_tokens": sup_tokens + delegated_tokens,
            "per_agent": per_agent_summary,
            "recent_calls": list(reversed(entries[-30:])),
        }


def dispatch_de_audit(
    registry: AgentRegistry,
    ledger: CallAuditLedger,
    focus_date: str,
    caller: str = "supervisor-concierge (:8000)",
    de_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """通过注册中心查找上游数开服务地址，跨服务发起 A2A 质检并自动记账。"""
    base_url = registry.get_url_by_role("upstream_de", DEFAULT_DE_URL)
    t0 = time.perf_counter()
    if de_caller is not None:
        res = de_caller(base_url, focus_date, caller)
    else:
        res = call_remote_de_audit(base_url=base_url, focus_date=focus_date, caller=caller)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    ok = bool(res.get("ok"))
    tokens = int(res.get("tokens") or 0)
    summary = (
        f"etl_status={res.get('etl_status')}, gmv_usable={res.get('gmv_usable')}, "
        f"dirty_rate={res.get('dirty_rate')}"
        if ok
        else f"失败/熔断: {res.get('error')}"
    )
    ledger.record_delegated_call(
        target_agent="de-etl-quality-agent",
        endpoint=f"{base_url}/a2a/etl_audit",
        ok=ok,
        latency_ms=latency_ms,
        tokens=tokens,
        summary=summary,
        caller=caller,
    )
    return res


def dispatch_da_review(
    registry: AgentRegistry,
    ledger: CallAuditLedger,
    question: str,
    focus_date: str,
    caller: str = "supervisor-concierge (:8000)",
    da_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """通过注册中心查找下游数分服务地址，跨服务发起业务复盘并自动记账。"""
    base_url = registry.get_url_by_role("downstream_da", DEFAULT_DA_URL)
    t0 = time.perf_counter()
    if da_caller is not None:
        res = da_caller(base_url, question, focus_date)
    else:
        res = call_remote_da_review(base_url=base_url, question=question, focus_date=focus_date)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    ok = bool(res.get("ok"))
    tokens_obj = res.get("tokens") or {}
    da_tokens = int(tokens_obj.get("total") or tokens_obj.get("da_service") or 0)
    upstream_status = (res.get("upstream_contract") or {}).get("etl_status", "N/A")
    summary = (
        f"focus_date={focus_date}, upstream_etl={upstream_status}, answer_len={len(str(res.get('answer') or ''))}"
        if ok
        else f"失败/熔断: {res.get('error')}"
    )
    ledger.record_delegated_call(
        target_agent="da-business-review-agent",
        endpoint=f"{base_url}/api/review",
        ok=ok,
        latency_ms=latency_ms,
        tokens=da_tokens,
        summary=summary,
        caller=caller,
    )
    return res
