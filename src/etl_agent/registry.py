"""确定性控制面（Control Plane）: 子 Agent 注册中心与调用审计账单（纯普通 HTTP，无 A2A）。

设计原则（类比数仓调度主控台 DolphinScheduler）:
    - 0 Token、毫秒级、100% 确定性：只探测各子 Agent 的普通 `GET /health` 接口；
    - 星型调度架构：总控小秘书 (:8000) 通过普通 HTTP `POST /api/chat` 与 `POST /api/ask`
      分别调度完全独立的 DE (:8001) 与 DA (:8002) 子 Agent，两者彼此无横向耦合；
    - 审计账单：精准记录每次派活的目标、耗时、成功/失败状态与 Token 消耗。
"""

from datetime import datetime
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from etl_agent.runtime.acp_backend import http_get_json, http_post_json

DEFAULT_DE_URL = "http://127.0.0.1:8001"
DEFAULT_DA_URL = "http://127.0.0.1:8002"


def fetch_remote_health(base_url: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """探测子 Agent 服务的 `GET /health` 状态（绕过系统代理）。"""
    url = f"{base_url.rstrip('/')}/health"
    res = http_get_json(url, timeout_sec=timeout_sec)
    if res.get("ok"):
        return {"reachable": True, "url": url, "health": res.get("data") or {}}
    return {"reachable": False, "url": url, "error": res.get("error", "连接失败")}


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _extract_feishu_bot_status(health: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """根据子 Agent 的 `/health` 返回，确定性识别是否挂载了内置飞书长连接机器人。"""
    if not isinstance(health, dict):
        return {"attached": None, "bot_role": None, "label": "未知（未获取健康状态）"}
    if "feishu_de_bot_configured" in health:
        attached = bool(health.get("feishu_de_bot_configured"))
        return {
            "attached": attached,
            "bot_role": "de_feishu_bot",
            "label": "DE 飞书机器人（数开）" if attached else "DE 飞书机器人未挂载（纯 HTTP 模式）",
        }
    if "feishu_da_bot_configured" in health:
        attached = bool(health.get("feishu_da_bot_configured"))
        return {
            "attached": attached,
            "bot_role": "da_feishu_bot",
            "label": "DA 飞书机器人（数分）" if attached else "DA 飞书机器人未挂载（纯 HTTP 模式）",
        }
    return {"attached": None, "bot_role": None, "label": "无内置飞书机器人"}


def _slugify_agent_id(url: str, service_name: Optional[str] = None, alias: Optional[str] = None) -> str:
    raw = (alias or service_name or "").strip()
    if raw:
        cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in raw.lower()).strip("-")
        if cleaned:
            return cleaned
    stripped = url.replace("http://", "").replace("https://", "").rstrip("/")
    cleaned = "".join(ch if ch.isalnum() else "-" for ch in stripped.lower()).strip("-")
    return f"agent-{cleaned or 'custom'}"


class AgentRegistry:
    """确定性子 Agent 注册中心（线程安全）：通过 `GET /health` 维护在线花名册。"""

    def __init__(
        self,
        initial_entries: Optional[List[Dict[str, Any]]] = None,
        health_probe_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._health_probe = health_probe_fn or fetch_remote_health
        self._agents: Dict[str, Dict[str, Any]] = {}

        entries = initial_entries if initial_entries is not None else self._default_entries()
        for entry in entries:
            agent_id = str(entry["agent_id"]).strip()
            self._agents[agent_id] = {
                "agent_id": agent_id,
                "url": str(entry["url"]).rstrip("/"),
                "role": str(entry.get("role") or "custom_worker"),
                "display_name": str(entry.get("display_name") or agent_id),
                "owner_team": str(entry.get("owner_team") or "子 Agent"),
                "description": str(entry.get("description") or ""),
                "endpoint": str(entry.get("endpoint") or "/api/chat"),
                "builtin": bool(entry.get("builtin", False)),
                "status": "unknown",
                "backend": None,
                "model": None,
                "latency_ms": None,
                "last_checked_at": None,
                "error": None,
                "health": None,
                "feishu_bot": {"attached": None, "bot_role": None, "label": "未探测"},
            }

    @staticmethod
    def _default_entries() -> List[Dict[str, Any]]:
        de_url = os.environ.get("DE_AGENT_URL", DEFAULT_DE_URL).rstrip("/")
        da_url = os.environ.get("DA_AGENT_URL", DEFAULT_DA_URL).rstrip("/")
        return [
            {
                "agent_id": "de-agent",
                "url": de_url,
                "role": "de_worker",
                "display_name": "DE 数开助手 Agent",
                "owner_team": "Data Engineering (数开)",
                "description": "负责上游 CSV 脏数据排查、clean_orders.py 清洗规则解读与数开技术对话。",
                "endpoint": "/api/chat",
                "builtin": True,
            },
            {
                "agent_id": "da-agent",
                "url": da_url,
                "role": "da_worker",
                "display_name": "DA 数分助手 Agent",
                "owner_team": "Data Analytics (数分)",
                "description": "负责本地数仓只读 Text-to-SQL 取数、指标口径核对与业务数据分析对话。",
                "endpoint": "/api/ask",
                "builtin": True,
            },
        ]

    def list_agents(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._agents.values()]

    def get_agent(self, agent_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._agents.get(agent_id)
            return dict(item) if item else None

    def find_url_by_role(self, role: str, default_url: str) -> str:
        with self._lock:
            for item in self._agents.values():
                if item.get("role") == role:
                    return str(item["url"])
        return default_url.rstrip("/")

    def _probe_single(self, record: Dict[str, Any]) -> Dict[str, Any]:
        url = record["url"]
        start = time.perf_counter()
        health_probe = self._health_probe(url)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 1)

        updated = dict(record)
        updated["latency_ms"] = latency_ms
        updated["last_checked_at"] = _now_iso()

        if health_probe.get("reachable"):
            health = health_probe.get("health") or {}
            updated["status"] = "online"
            updated["error"] = None
            updated["health"] = health
            updated["backend"] = health.get("backend")
            updated["model"] = health.get("model")
            if health.get("display_name"):
                updated["display_name"] = str(health["display_name"])
            if health.get("description"):
                updated["description"] = str(health["description"])
            updated["feishu_bot"] = _extract_feishu_bot_status(health)
        else:
            updated["status"] = "offline"
            updated["health"] = None
            updated["error"] = str(health_probe.get("error") or "服务不可达")
            updated["feishu_bot"] = {"attached": None, "bot_role": None, "label": "离线（未探测）"}

        return updated

    def refresh_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            snapshot = [dict(v) for v in self._agents.values()]
        refreshed = [self._probe_single(rec) for rec in snapshot]
        with self._lock:
            for rec in refreshed:
                if rec["agent_id"] in self._agents:
                    self._agents[rec["agent_id"]] = rec
            return [dict(v) for v in self._agents.values()]

    def register_agent(
        self,
        url: str,
        alias: Optional[str] = None,
        role: str = "custom_worker",
        endpoint: str = "/api/chat",
    ) -> Dict[str, Any]:
        cleaned_url = (url or "").strip().rstrip("/")
        if not (cleaned_url.startswith("http://") or cleaned_url.startswith("https://")):
            raise ValueError("Agent 地址必须以 http:// 或 https:// 开头")

        probe = self._health_probe(cleaned_url)
        health = probe.get("health") if probe.get("reachable") else {}
        service_name = (health or {}).get("service")
        agent_id = _slugify_agent_id(cleaned_url, service_name=service_name, alias=alias)

        base_record = {
            "agent_id": agent_id,
            "url": cleaned_url,
            "role": (role or "custom_worker").strip(),
            "display_name": str((health or {}).get("display_name") or alias or service_name or agent_id),
            "owner_team": "自定义子 Agent",
            "description": str((health or {}).get("description") or "通过 HTTP 动态注册的子 Agent 服务"),
            "endpoint": endpoint,
            "builtin": False,
            "status": "unknown",
            "backend": None,
            "model": None,
            "latency_ms": None,
            "last_checked_at": None,
            "error": None,
            "health": None,
            "feishu_bot": {"attached": None, "bot_role": None, "label": "未探测"},
        }
        probed = self._probe_single(base_record)
        with self._lock:
            self._agents[agent_id] = probed
            return dict(probed)

    def unregister_agent(self, agent_id: str) -> bool:
        with self._lock:
            return self._agents.pop(agent_id, None) is not None

    def build_supervisor_roster_prompt(self) -> str:
        agents = self.list_agents()
        lines = [f"当前注册中心共有 {len(agents)} 个子 Agent："]
        for a in agents:
            status_tag = "ONLINE" if a["status"] == "online" else "OFFLINE"
            bot_label = (a.get("feishu_bot") or {}).get("label") or "未知"
            model_str = a.get("model") or "未知"
            line = (
                f"- [{status_tag}] {a['agent_id']} ({a['display_name']}) | "
                f"role={a['role']} | url={a['url']} | endpoint={a['endpoint']} | "
                f"model={model_str} | feishu_bot={bot_label}"
            )
            if a["status"] == "offline" and a.get("error"):
                line += f" | error={a['error']}"
            lines.append(line)
        return "\n".join(lines)


class CallAuditLedger:
    """确定性调用审计账单（0 Token，线程安全）。"""

    def __init__(self, max_records: int = 100) -> None:
        self._lock = threading.Lock()
        self._max_records = max_records
        self._records: List[Dict[str, Any]] = []
        self._supervisor_turns: int = 0
        self._supervisor_tokens: int = 0

    def record_delegation(
        self,
        *,
        target_agent_id: str,
        target_url: str,
        endpoint: str,
        ok: bool,
        duration_ms: float,
        tokens: int = 0,
        summary: str = "",
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        entry = {
            "timestamp": _now_iso(),
            "target_agent_id": target_agent_id,
            "target_url": target_url,
            "endpoint": endpoint,
            "ok": bool(ok),
            "duration_ms": round(float(duration_ms), 1),
            "tokens": int(tokens or 0),
            "summary": summary[:200],
            "error": error,
        }
        with self._lock:
            self._records.append(entry)
            if len(self._records) > self._max_records:
                self._records = self._records[-self._max_records :]
        return entry

    def record_supervisor_turn(self, tokens: int) -> None:
        with self._lock:
            self._supervisor_turns += 1
            self._supervisor_tokens += int(tokens or 0)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            records = list(self._records)
            sup_turns = self._supervisor_turns
            sup_tokens = self._supervisor_tokens

        total_calls = len(records)
        success_calls = sum(1 for r in records if r["ok"])
        failed_calls = total_calls - success_calls
        delegated_tokens = sum(r["tokens"] for r in records)
        avg_latency = (
            round(sum(r["duration_ms"] for r in records) / total_calls, 1)
            if total_calls > 0
            else 0.0
        )

        by_agent: Dict[str, Dict[str, Any]] = {}
        for r in records:
            aid = r["target_agent_id"]
            bucket = by_agent.setdefault(
                aid,
                {"agent_id": aid, "calls": 0, "success": 0, "failed": 0, "tokens": 0},
            )
            bucket["calls"] += 1
            if r["ok"]:
                bucket["success"] += 1
            else:
                bucket["failed"] += 1
            bucket["tokens"] += r["tokens"]

        return {
            "supervisor_turns": sup_turns,
            "supervisor_tokens": sup_tokens,
            "total_delegated_calls": total_calls,
            "success_calls": success_calls,
            "failed_calls": failed_calls,
            "success_rate": round(success_calls / total_calls, 4) if total_calls > 0 else 1.0,
            "avg_latency_ms": avg_latency,
            "delegated_tokens": delegated_tokens,
            "grand_total_tokens": sup_tokens + delegated_tokens,
            "by_agent": list(by_agent.values()),
            "recent_calls": list(reversed(records[-20:])),
        }


def dispatch_de_task(
    registry: AgentRegistry,
    ledger: CallAuditLedger,
    message: str,
    session_id: str = "supervisor:de",
    de_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """总控小秘书通过普通 HTTP `POST /api/chat` 派活给 DE 子 Agent (:8001)。"""
    de_url = registry.find_url_by_role("de_worker", DEFAULT_DE_URL)
    start = time.perf_counter()
    if de_caller is not None:
        res = de_caller(de_url, message, session_id)
    else:
        res = http_post_json(
            f"{de_url.rstrip('/')}/api/chat",
            {"message": message, "session_id": session_id},
            timeout_sec=120.0,
        )
    duration_ms = round((time.perf_counter() - start) * 1000.0, 1)

    ok = bool(res.get("ok"))
    tokens = int(res.get("tokens") or 0)
    summary = str(res.get("answer") or "")[:120] if ok else str(res.get("error") or "DE 服务调用失败")
    ledger.record_delegation(
        target_agent_id="de-agent",
        target_url=de_url,
        endpoint="/api/chat",
        ok=ok,
        duration_ms=duration_ms,
        tokens=tokens,
        summary=summary,
        error=None if ok else str(res.get("error") or "DE 调用失败"),
    )
    return res


def dispatch_da_task(
    registry: AgentRegistry,
    ledger: CallAuditLedger,
    question: str,
    session_id: str = "supervisor:da",
    da_caller: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """总控小秘书通过普通 HTTP `POST /api/ask` 派活给 DA 子 Agent (:8002)。"""
    da_url = registry.find_url_by_role("da_worker", DEFAULT_DA_URL)
    start = time.perf_counter()
    if da_caller is not None:
        res = da_caller(da_url, question, session_id)
    else:
        res = http_post_json(
            f"{da_url.rstrip('/')}/api/ask",
            {"question": question, "session_id": session_id},
            timeout_sec=120.0,
        )
    duration_ms = round((time.perf_counter() - start) * 1000.0, 1)

    ok = bool(res.get("ok"))
    tokens = int(res.get("tokens") or 0)
    summary = str(res.get("answer") or "")[:120] if ok else str(res.get("error") or "DA 服务调用失败")
    ledger.record_delegation(
        target_agent_id="da-agent",
        target_url=da_url,
        endpoint="/api/ask",
        ok=ok,
        duration_ms=duration_ms,
        tokens=tokens,
        summary=summary,
        error=None if ok else str(res.get("error") or "DA 调用失败"),
    )
    return res
