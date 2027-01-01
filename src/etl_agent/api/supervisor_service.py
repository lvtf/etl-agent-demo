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
from datetime import datetime
import inspect
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from etl_agent.registry import (
    AgentRegistry,
    CallAuditLedger,
    dispatch_da_task,
    dispatch_de_task,
)
from etl_agent.runtime.acp_backend import (
    ACP_MODEL_ALIASES,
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

DEFAULT_MODEL_NAME = DEFAULT_ACP_MODEL
DEFAULT_HISTORY_DB_PATH = Path(
    os.environ.get("SUPERVISOR_HISTORY_DB", str(PROJECT_ROOT / "data" / "supervisor_history.db"))
)

_MODEL_CATALOG_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    (
        "Gemini Neon（旗舰主力）",
        [
            ("gemini-4-neon-low", "Gemini Neon (Low)"),
            ("gemini-4-neon-medium", "Gemini Neon (Medium) · 推荐"),
            ("gemini-4-neon-high", "Gemini Neon (High)"),
            ("gemini-4-neon-xhigh", "Gemini Neon (XHigh)"),
        ],
    ),
    (
        "Gemini Carbon（前沿深度）",
        [
            ("gemini-4-carbon-low", "Gemini Carbon (Low)"),
            ("gemini-4-carbon-medium", "Gemini Carbon (Medium)"),
            ("gemini-4-carbon-high", "Gemini Carbon (High)"),
        ],
    ),
    (
        "Gemini Helium（极速轻量）",
        [
            ("gemini-helium-low", "Gemini Helium (Low)"),
            ("gemini-helium-medium", "Gemini Helium (Medium)"),
            ("gemini-helium-high", "Gemini Helium (High)"),
        ],
    ),
    (
        "Gemini Hydrogen（高吞吐）",
        [
            ("gemini-4-hydrogen-medium", "Gemini Hydrogen (Medium)"),
            ("gemini-4-hydrogen-high", "Gemini Hydrogen (High)"),
        ],
    ),
    (
        "Claude Opus 5.5（顶级推理）",
        [
            ("claude-opus-5-5-low", "Claude Opus 5.5 (Low)"),
            ("claude-opus-5-5-medium", "Claude Opus 5.5 (Medium) · 推荐"),
            ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
        ],
    ),
    (
        "Claude Sonnet 5.5（均衡高质）",
        [
            ("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)"),
            ("claude-sonnet-5-5-medium", "Claude Sonnet 5.5 (Medium)"),
            ("claude-sonnet-5-5-high", "Claude Sonnet 5.5 (High)"),
        ],
    ),
    (
        "Orchestrator（多步编排）",
        [
            ("gemini-pro-orchestrator-neon", "Orchestrator (Neon)"),
            ("gemini-pro-orchestrator", "Orchestrator (Carbon)"),
        ],
    ),
]


def build_acp_model_catalog() -> Dict[str, Any]:
    """基于 acp_agent_backend 的模型别名与推荐清单构建按系列分组的完整可选模型目录。"""
    recommended_ids = {item["model_id"]: item for item in RECOMMENDED_ACP_MODELS}
    id_to_alias: Dict[str, str] = {}
    for alias, model_id in ACP_MODEL_ALIASES.items():
        # 优先保留更短/语义更清晰的别名（例如 neon / neon-high）
        if model_id not in id_to_alias or len(alias) < len(id_to_alias[model_id]):
            id_to_alias[model_id] = alias

    groups: List[Dict[str, Any]] = []
    flat_models: List[Dict[str, Any]] = []
    seen_ids = set()

    for group_name, entries in _MODEL_CATALOG_GROUPS:
        group_items: List[Dict[str, Any]] = []
        for model_id, label in entries:
            if model_id in seen_ids:
                continue
            seen_ids.add(model_id)
            rec = recommended_ids.get(model_id)
            item = {
                "model_id": model_id,
                "alias": (rec["alias"] if rec else id_to_alias.get(model_id, model_id)),
                "label": label,
                "desc": (rec["desc"] if rec else label),
                "recommended": bool(rec),
                "group": group_name,
            }
            group_items.append(item)
            flat_models.append(item)
        if group_items:
            groups.append({"group": group_name, "models": group_items})

    # 兜底收录 ACP_MODEL_ALIASES 中任何新增但未手动归类的模型
    extra_items: List[Dict[str, Any]] = []
    for alias, model_id in ACP_MODEL_ALIASES.items():
        if model_id in seen_ids:
            continue
        seen_ids.add(model_id)
        item = {
            "model_id": model_id,
            "alias": alias,
            "label": model_id,
            "desc": model_id,
            "recommended": False,
            "group": "其他高阶模型",
        }
        extra_items.append(item)
        flat_models.append(item)
    if extra_items:
        groups.append({"group": "其他高阶模型", "models": extra_items})

    return {
        "default_model": DEFAULT_MODEL_NAME,
        "groups": groups,
        "models": flat_models,
        "aliases": dict(ACP_MODEL_ALIASES),
    }


class SupervisorHistoryStore:
    """小秘书对话与派活历史的本地 SQLite 持久化存储（重启服务不丢失）。"""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_HISTORY_DB_PATH
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS supervisor_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'done',
                        timestamp TEXT NOT NULL,
                        question TEXT NOT NULL,
                        answer TEXT NOT NULL DEFAULT '',
                        elapsed_ms INTEGER NOT NULL DEFAULT 0,
                        total_tokens INTEGER NOT NULL DEFAULT 0,
                        tokens_json TEXT NOT NULL DEFAULT '{}',
                        model TEXT NOT NULL DEFAULT '',
                        backend TEXT NOT NULL DEFAULT '',
                        trace_json TEXT NOT NULL DEFAULT '[]',
                        error TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                existing_cols = {
                    row["name"] for row in conn.execute("PRAGMA table_info(supervisor_history)").fetchall()
                }
                if "task_id" not in existing_cols:
                    conn.execute("ALTER TABLE supervisor_history ADD COLUMN task_id TEXT NOT NULL DEFAULT ''")
                if "status" not in existing_cols:
                    conn.execute("ALTER TABLE supervisor_history ADD COLUMN status TEXT NOT NULL DEFAULT 'done'")
                if "error" not in existing_cols:
                    conn.execute("ALTER TABLE supervisor_history ADD COLUMN error TEXT NOT NULL DEFAULT ''")
                conn.commit()

    def _row_to_item(self, row: sqlite3.Row) -> Dict[str, Any]:
        try:
            tokens_dict = json.loads(row["tokens_json"] or "{}")
        except Exception:
            tokens_dict = {}
        try:
            trace_list = json.loads(row["trace_json"] or "[]")
        except Exception:
            trace_list = []
        row_id = int(row["id"])
        ts = row["timestamp"] or ""
        return {
            "id": row_id,
            "task_id": row["task_id"] or f"hist-{row_id}",
            "status": row["status"] or "done",
            "timestamp": ts,
            "created_at": ts,
            "question": row["question"] or "",
            "answer": row["answer"] or "",
            "elapsed_ms": int(row["elapsed_ms"] or 0),
            "total_tokens": int(row["total_tokens"] or 0),
            "tokens": tokens_dict if isinstance(tokens_dict, dict) else {},
            "model": row["model"] or "",
            "backend": row["backend"] or "",
            "trace": trace_list if isinstance(trace_list, list) else [],
            "error": row["error"] or "",
        }

    def create_task(
        self,
        *,
        question: str,
        model: str = "",
        backend: str = "",
        task_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        tid = task_id or uuid.uuid4().hex[:12]
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO supervisor_history (
                        task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                        tokens_json, model, backend, trace_json, error
                    )
                    VALUES (?, 'running', ?, ?, '', 0, 0, '{}', ?, ?, '[]', '')
                    """,
                    (tid, ts, question, model, backend),
                )
                row_id = int(cursor.lastrowid)
                conn.commit()
        return {
            "id": row_id,
            "task_id": tid,
            "status": "running",
            "timestamp": ts,
            "created_at": ts,
            "question": question,
            "answer": "",
            "elapsed_ms": 0,
            "total_tokens": 0,
            "tokens": {},
            "model": model,
            "backend": backend,
            "trace": [],
            "error": "",
        }

    def update_trace(self, task_id: str, trace: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        trace_json = json.dumps(list(trace or []), ensure_ascii=False)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE supervisor_history SET trace_json = ? WHERE task_id = ?",
                    (trace_json, task_id),
                )
                conn.commit()
                row = conn.execute(
                    """
                    SELECT id, task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                           tokens_json, model, backend, trace_json, error
                    FROM supervisor_history
                    WHERE task_id = ?
                    """,
                    (task_id,),
                ).fetchone()
        return self._row_to_item(row) if row is not None else None

    def complete_task(
        self,
        task_id: str,
        *,
        answer: str,
        elapsed_ms: int = 0,
        total_tokens: int = 0,
        tokens: Optional[Dict[str, Any]] = None,
        model: str = "",
        backend: str = "",
        trace: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        tokens_json = json.dumps(dict(tokens or {}), ensure_ascii=False)
        trace_json = json.dumps(list(trace or []), ensure_ascii=False)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE supervisor_history
                    SET status = 'done',
                        answer = ?,
                        elapsed_ms = ?,
                        total_tokens = ?,
                        tokens_json = ?,
                        model = ?,
                        backend = ?,
                        trace_json = ?,
                        error = ''
                    WHERE task_id = ?
                    """,
                    (answer, int(elapsed_ms), int(total_tokens), tokens_json, model, backend, trace_json, task_id),
                )
                conn.commit()
                row = conn.execute(
                    """
                    SELECT id, task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                           tokens_json, model, backend, trace_json, error
                    FROM supervisor_history
                    WHERE task_id = ?
                    """,
                    (task_id,),
                ).fetchone()
        return self._row_to_item(row) if row is not None else None

    def fail_task(
        self,
        task_id: str,
        *,
        error: str,
        elapsed_ms: int = 0,
        trace: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                if trace is not None:
                    conn.execute(
                        """
                        UPDATE supervisor_history
                        SET status = 'error', error = ?, elapsed_ms = ?, trace_json = ?
                        WHERE task_id = ?
                        """,
                        (error, int(elapsed_ms), json.dumps(list(trace), ensure_ascii=False), task_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE supervisor_history
                        SET status = 'error', error = ?, elapsed_ms = ?
                        WHERE task_id = ?
                        """,
                        (error, int(elapsed_ms), task_id),
                    )
                conn.commit()
                row = conn.execute(
                    """
                    SELECT id, task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                           tokens_json, model, backend, trace_json, error
                    FROM supervisor_history
                    WHERE task_id = ?
                    """,
                    (task_id,),
                ).fetchone()
        return self._row_to_item(row) if row is not None else None

    def get_by_task_id(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT id, task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                           tokens_json, model, backend, trace_json, error
                    FROM supervisor_history
                    WHERE task_id = ?
                    """,
                    (task_id,),
                ).fetchone()
        return self._row_to_item(row) if row is not None else None

    def append(
        self,
        *,
        question: str,
        answer: str,
        elapsed_ms: int = 0,
        total_tokens: int = 0,
        tokens: Optional[Dict[str, Any]] = None,
        model: str = "",
        backend: str = "",
        trace: Optional[List[Dict[str, Any]]] = None,
        timestamp: Optional[str] = None,
        task_id: Optional[str] = None,
        status: str = "done",
        error: str = "",
    ) -> Dict[str, Any]:
        tid = task_id or uuid.uuid4().hex[:12]
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tokens_dict = dict(tokens or {})
        trace_list = list(trace or [])
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO supervisor_history (
                        task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                        tokens_json, model, backend, trace_json, error
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid,
                        status,
                        ts,
                        question,
                        answer,
                        int(elapsed_ms),
                        int(total_tokens),
                        json.dumps(tokens_dict, ensure_ascii=False),
                        model,
                        backend,
                        json.dumps(trace_list, ensure_ascii=False),
                        error,
                    ),
                )
                row_id = int(cursor.lastrowid)
                conn.commit()
        return {
            "id": row_id,
            "task_id": tid,
            "status": status,
            "timestamp": ts,
            "created_at": ts,
            "question": question,
            "answer": answer,
            "elapsed_ms": int(elapsed_ms),
            "total_tokens": int(total_tokens),
            "tokens": tokens_dict,
            "model": model,
            "backend": backend,
            "trace": trace_list,
            "error": error,
        }

    def list_all(self, limit: int = 200) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 1000))
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                           tokens_json, model, backend, trace_json, error
                    FROM (
                        SELECT id, task_id, status, timestamp, question, answer, elapsed_ms, total_tokens,
                               tokens_json, model, backend, trace_json, error
                        FROM supervisor_history
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def clear(self, keep_running: bool = False) -> int:
        with self._lock:
            with self._connect() as conn:
                if keep_running:
                    cursor = conn.execute("DELETE FROM supervisor_history WHERE status != 'running'")
                else:
                    cursor = conn.execute("DELETE FROM supervisor_history")
                deleted = int(cursor.rowcount or 0)
                conn.commit()
        return deleted


class ConciergeAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="发给个人总控小秘书的自然语言指令")


class SetModelRequest(BaseModel):
    model: str = Field(..., min_length=1, description="目标高阶模型 ID 或快捷别名")
    sync_workers: bool = Field(default=False, description="是否同步热切换所有已注册子 Agent 的模型")


class SetWorkerModelRequest(BaseModel):
    model: str = Field(..., min_length=1, description="目标子 Agent 的高阶模型 ID 或快捷别名")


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
        self._on_trace_update: Optional[Callable[[List[Dict[str, Any]]], None]] = None
        self._turn_worker_tokens: Dict[str, int] = {"de_service": 0, "da_service": 0}

    def _append_trace(self, entry: Dict[str, Any]) -> None:
        self._trace_sink.append(entry)
        cb = self._on_trace_update
        if cb is not None:
            try:
                cb(list(self._trace_sink))
            except Exception:
                pass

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
            runner._append_trace(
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
            runner._append_trace(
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
            runner._append_trace(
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
            runner._append_trace(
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

    async def ask(
        self,
        question: str,
        on_trace: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    ) -> Dict[str, Any]:
        async with self._lock:
            print(
                f"\n🧭 [总控小秘书 :8000] 收到指令 (backend={self.backend}, model={self.model_name}): {question}",
                flush=True,
            )
            self._trace_sink.clear()
            self._on_trace_update = on_trace
            self._turn_worker_tokens = {"de_service": 0, "da_service": 0}
            try:
                registry_snapshot = await asyncio.to_thread(self.registry.refresh_all)
                roster_prompt = self.registry.build_supervisor_roster_prompt()
                agent = await self._ensure_agent()

                prompt = (
                    f"【当前子 Agent 在线状态快照（0 Token 探测）】\n{roster_prompt}\n\n"
                    f"【用户指令】\n{question}\n\n"
                    "请自主决定是否派活给 DE / DA 子 Agent，并汇总清晰答复。"
                )
                result = await agent.ask(prompt)
            finally:
                self._on_trace_update = None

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
  <title>个人总控小秘书 · AI Agent 调度控制台</title>
  <style>
    :root {
      --bg: #f4f6fb;
      --bg-glow: radial-gradient(900px 380px at 15% -10%, rgba(99, 102, 241, 0.14), transparent 60%),
                 radial-gradient(700px 340px at 88% -8%, rgba(14, 165, 233, 0.12), transparent 55%);
      --surface: rgba(255, 255, 255, 0.88);
      --surface-solid: #ffffff;
      --surface-soft: #f8fafc;
      --surface-hover: #f1f5f9;
      --border: rgba(15, 23, 42, 0.08);
      --border-strong: rgba(15, 23, 42, 0.14);
      --text: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --accent: #4f46e5;
      --accent-hover: #4338ca;
      --accent-soft: rgba(79, 70, 229, 0.10);
      --ok: #10b981;
      --ok-bg: rgba(16, 185, 129, 0.10);
      --ok-border: rgba(16, 185, 129, 0.28);
      --err: #ef4444;
      --err-bg: rgba(239, 68, 68, 0.10);
      --err-border: rgba(239, 68, 68, 0.28);
      --bot-bg: rgba(37, 99, 235, 0.09);
      --bot-text: #1d4ed8;
      --bot-border: rgba(37, 99, 235, 0.24);
      --code-bg: #0f172a;
      --code-text: #e2e8f0;
      --inline-code-bg: rgba(15, 23, 42, 0.06);
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
      --shadow-md: 0 8px 28px -12px rgba(15, 23, 42, 0.10), 0 1px 3px rgba(15, 23, 42, 0.05);
      --radius-lg: 16px;
      --radius-md: 12px;
      --radius-sm: 8px;
    }

    [data-theme="dark"] {
      --bg: #0b1120;
      --bg-glow: radial-gradient(900px 420px at 15% -10%, rgba(99, 102, 241, 0.22), transparent 60%),
                 radial-gradient(700px 360px at 88% -8%, rgba(56, 189, 248, 0.15), transparent 55%);
      --surface: rgba(15, 23, 42, 0.82);
      --surface-solid: #111a2e;
      --surface-soft: #162036;
      --surface-hover: #1e293b;
      --border: rgba(148, 163, 184, 0.14);
      --border-strong: rgba(148, 163, 184, 0.24);
      --text: #f1f5f9;
      --text-secondary: #cbd5e1;
      --text-muted: #94a3b8;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --accent-soft: rgba(99, 102, 241, 0.18);
      --ok: #34d399;
      --ok-bg: rgba(16, 185, 129, 0.14);
      --ok-border: rgba(52, 211, 153, 0.30);
      --err: #f87171;
      --err-bg: rgba(239, 68, 68, 0.14);
      --err-border: rgba(248, 113, 113, 0.30);
      --bot-bg: rgba(56, 189, 248, 0.14);
      --bot-text: #7dd3fc;
      --bot-border: rgba(56, 189, 248, 0.28);
      --code-bg: #020617;
      --code-text: #e2e8f0;
      --inline-code-bg: rgba(148, 163, 184, 0.16);
      --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35);
      --shadow-md: 0 12px 32px -12px rgba(0, 0, 0, 0.55);
    }

    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      background-color: var(--bg);
      background-image: var(--bg-glow);
      background-attachment: fixed;
      color: var(--text);
      -webkit-font-smoothing: antialiased;
      display: flex;
      flex-direction: column;
    }

    /* Top Glass Header */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 30;
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 12px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .brand-orb {
      width: 36px; height: 36px; border-radius: 11px; flex-shrink: 0;
      background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
      box-shadow: 0 6px 16px -4px rgba(79, 70, 229, 0.50);
      display: grid; place-items: center; color: #fff; font-size: 18px;
    }
    .brand-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
    .port-pill {
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--accent-soft); color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .brand-sub { font-size: 12px; color: var(--text-muted); margin-top: 2px; }

    .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .metric-strip {
      display: flex; align-items: center; gap: 6px; padding: 4px 10px;
      background: var(--surface-soft); border: 1px solid var(--border);
      border-radius: 999px; font-size: 12px; color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }
    .metric-chip { display: inline-flex; align-items: center; gap: 5px; padding: 2px 6px; }
    .metric-sep { width: 1px; height: 12px; background: var(--border-strong); }
    .metric-val { font-weight: 700; color: var(--text); }

    .model-bar {
      display: inline-flex; align-items: center; gap: 6px; padding: 3px;
      background: var(--surface-soft); border: 1px solid var(--border);
      border-radius: 10px;
    }
    select, input, textarea {
      font-family: inherit;
      color: var(--text);
      background: var(--surface-solid);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      outline: none;
      transition: border-color .15s, box-shadow .15s;
    }
    select:focus, input:focus, textarea:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-soft);
    }
    .model-bar select {
      border: 0; background: transparent; padding: 5px 8px; font-size: 12.5px; font-weight: 600;
      box-shadow: none; max-width: 230px;
    }

    .btn {
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      cursor: pointer; border-radius: 9px; border: 1px solid var(--border-strong);
      background: var(--surface-solid); color: var(--text);
      font-size: 12.5px; font-weight: 600; padding: 7px 12px;
      transition: all .15s ease; white-space: nowrap;
    }
    .btn:hover:not(:disabled) { background: var(--surface-hover); transform: translateY(-0.5px); }
    .btn:active:not(:disabled) { transform: translateY(0); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary {
      background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%);
      color: #fff; border-color: transparent;
      box-shadow: 0 4px 12px -3px rgba(79, 70, 229, 0.45);
    }
    .btn-primary:hover:not(:disabled) {
      background: linear-gradient(135deg, #4338ca 0%, #1d4ed8 100%);
      box-shadow: 0 6px 16px -3px rgba(79, 70, 229, 0.55);
    }
    .btn-ghost { background: transparent; border-color: transparent; color: var(--text-secondary); }
    .btn-ghost:hover:not(:disabled) { background: var(--surface-hover); color: var(--text); }
    .btn-icon { width: 34px; height: 34px; padding: 0; border-radius: 9px; font-size: 15px; }
    .btn-sm { padding: 4px 9px; font-size: 11.5px; border-radius: 7px; }
    .btn-danger { color: var(--err); border-color: var(--err-border); background: transparent; }
    .btn-danger:hover:not(:disabled) { background: var(--err-bg); }

    /* Workspace Layout */
    .workspace {
      flex: 1;
      width: 100%;
      max-width: 1380px;
      margin: 0 auto;
      padding: 20px 24px 24px;
      display: grid;
      grid-template-columns: minmax(0, 1.6fr) minmax(340px, 1fr);
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 1020px) {
      .workspace { grid-template-columns: 1fr; padding: 14px; }
    }

    .card {
      background: var(--surface-solid);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      overflow: hidden;
    }

    /* Left: Chat Console */
    .chat-card {
      display: flex;
      flex-direction: column;
      height: calc(100vh - 108px);
      min-height: 580px;
    }
    @media (max-width: 1020px) {
      .chat-card { height: 72vh; min-height: 520px; }
    }
    .card-header {
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      background: var(--surface);
    }
    .card-title-group { display: flex; align-items: center; gap: 8px; }
    .card-title { margin: 0; font-size: 14.5px; font-weight: 700; }
    .subtle-badge {
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--surface-soft); border: 1px solid var(--border); color: var(--text-muted);
    }

    .chat-stream {
      flex: 1;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      scroll-behavior: smooth;
    }

    /* Welcome Empty State */
    .welcome {
      margin: auto 0;
      padding: 20px 10px;
      text-align: center;
      max-width: 640px;
      align-self: center;
    }
    .welcome-icon {
      width: 52px; height: 52px; margin: 0 auto 14px; border-radius: 16px;
      background: linear-gradient(135deg, rgba(79, 70, 229, 0.14), rgba(14, 165, 233, 0.14));
      border: 1px solid rgba(79, 70, 229, 0.22);
      display: grid; place-items: center; font-size: 24px;
    }
    .welcome h2 { margin: 0 0 8px; font-size: 19px; font-weight: 700; letter-spacing: -0.01em; }
    .welcome p { margin: 0 0 20px; font-size: 13.5px; color: var(--text-secondary); line-height: 1.6; }
    .starter-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      text-align: left;
    }
    @media (max-width: 640px) {
      .starter-grid { grid-template-columns: 1fr; }
    }
    .starter-card {
      padding: 12px 14px;
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: var(--surface-soft);
      cursor: pointer;
      transition: all .16s ease;
    }
    .starter-card:hover {
      border-color: var(--accent);
      background: var(--surface-solid);
      box-shadow: var(--shadow-sm);
      transform: translateY(-1px);
    }
    .starter-title { font-size: 13px; font-weight: 700; color: var(--text); display: flex; align-items: center; gap: 6px; }
    .starter-desc { font-size: 12px; color: var(--text-muted); margin-top: 4px; line-height: 1.45; }

    /* Chat Messages */
    .msg-row { display: flex; flex-direction: column; gap: 6px; max-width: 92%; }
    .msg-row.user { align-self: flex-end; align-items: flex-end; }
    .msg-row.assistant { align-self: flex-start; align-items: stretch; width: 100%; max-width: 100%; }

    .user-bubble {
      background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%);
      color: #fff;
      padding: 11px 15px;
      border-radius: 16px 16px 4px 16px;
      font-size: 14px;
      line-height: 1.6;
      box-shadow: 0 6px 16px -6px rgba(79, 70, 229, 0.45);
      white-space: pre-wrap;
      word-break: break-word;
    }
    .msg-time {
      font-size: 11px;
      color: var(--text-muted);
      font-variant-numeric: tabular-nums;
      padding: 0 4px;
    }

    .assistant-card {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 4px 16px 16px 16px;
      padding: 14px 16px;
    }
    .assistant-head {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      margin-bottom: 10px; font-size: 12px; color: var(--text-muted); flex-wrap: wrap;
    }
    .assistant-who { display: inline-flex; align-items: center; gap: 6px; font-weight: 700; color: var(--text); }
    .meta-pills { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; font-variant-numeric: tabular-nums; }
    .pill {
      font-size: 11px; padding: 2px 8px; border-radius: 999px;
      background: var(--surface-solid); border: 1px solid var(--border);
      color: var(--text-secondary); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    /* Trace Accordion */
    .trace-details {
      margin-bottom: 12px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--surface-solid);
      overflow: hidden;
    }
    .trace-details summary {
      list-style: none; cursor: pointer; padding: 8px 12px;
      font-size: 12px; font-weight: 600; color: var(--text-secondary);
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      user-select: none;
    }
    .trace-details summary::-webkit-details-marker { display: none; }
    .trace-details[open] summary { border-bottom: 1px solid var(--border); }
    .trace-list { padding: 8px 12px; display: flex; flex-direction: column; gap: 8px; }
    .trace-step {
      display: flex; align-items: flex-start; gap: 8px;
      font-size: 12px; line-height: 1.5; color: var(--text-secondary);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .step-badge {
      flex-shrink: 0; font-size: 10.5px; font-weight: 700; padding: 1px 6px;
      border-radius: 6px; margin-top: 1px;
    }
    .step-badge.ok { background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); }
    .step-badge.fail { background: var(--err-bg); color: var(--err); border: 1px solid var(--err-border); }

    /* Rendered Markdown Body */
    .md-body { font-size: 14px; line-height: 1.72; color: var(--text); word-break: break-word; }
    .md-body h1, .md-body h2, .md-body h3 { margin: 14px 0 6px; font-weight: 700; line-height: 1.35; }
    .md-body h1 { font-size: 17px; }
    .md-body h2 { font-size: 15.5px; }
    .md-body h3 { font-size: 14.5px; }
    .md-body p { margin: 6px 0; }
    .md-body ul, .md-body ol { margin: 6px 0; padding-left: 20px; }
    .md-body li { margin: 3px 0; }
    .md-body code {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12.5px; background: var(--inline-code-bg);
      padding: 1px 5px; border-radius: 5px;
    }
    .md-body pre {
      margin: 10px 0; padding: 12px 14px; border-radius: 10px;
      background: var(--code-bg); color: var(--code-text);
      overflow-x: auto; font-size: 12.5px; line-height: 1.55;
    }
    .md-body pre code { background: transparent; padding: 0; color: inherit; }
    .md-body table {
      width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 13px;
      background: var(--surface-solid); border-radius: 8px; overflow: hidden;
      border: 1px solid var(--border);
    }
    .md-body th, .md-body td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }
    .md-body th { background: var(--surface-hover); font-weight: 700; }

    /* Composer */
    .composer-wrap {
      padding: 12px 16px 14px;
      border-top: 1px solid var(--border);
      background: var(--surface);
    }
    .quick-chips {
      display: flex; gap: 6px; overflow-x: auto; padding-bottom: 8px;
      scrollbar-width: none;
    }
    .quick-chips::-webkit-scrollbar { display: none; }
    .chip {
      flex-shrink: 0; font-size: 11.5px; font-weight: 500;
      padding: 4px 10px; border-radius: 999px;
      background: var(--surface-soft); border: 1px solid var(--border);
      color: var(--text-secondary); cursor: pointer; transition: all .15s;
    }
    .chip:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
    .composer-box {
      display: flex; align-items: flex-end; gap: 10px;
      background: var(--surface-solid);
      border: 1px solid var(--border-strong);
      border-radius: 14px;
      padding: 8px 8px 8px 14px;
      box-shadow: var(--shadow-sm);
      transition: border-color .15s, box-shadow .15s;
    }
    .composer-box:focus-within {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-soft);
    }
    .composer-box textarea {
      flex: 1; border: 0; background: transparent; padding: 5px 0;
      font-size: 14px; line-height: 1.5; resize: none;
      max-height: 140px; min-height: 24px; box-shadow: none;
    }
    .composer-hint {
      font-size: 11px; color: var(--text-muted); margin-top: 6px;
      display: flex; justify-content: space-between; align-items: center;
    }

    /* Right Column: Fleet & Audit */
    .side-col { display: flex; flex-direction: column; gap: 18px; }
    .card-body { padding: 14px 16px; }

    .fleet-list { display: flex; flex-direction: column; gap: 12px; }
    .agent-card {
      border-radius: var(--radius-md);
      border: 1px solid var(--border);
      background: var(--surface-soft);
      padding: 13px 14px;
      transition: border-color .15s, transform .15s;
    }
    .agent-card.online { border-color: var(--ok-border); }
    .agent-card.offline { border-color: var(--err-border); background: var(--err-bg); }
    .agent-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
    .agent-title { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 700; }

    .pulse-dot {
      width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; position: relative;
    }
    .pulse-dot.online { background: var(--ok); }
    .pulse-dot.online::after {
      content: ""; position: absolute; inset: -3px; border-radius: 50%;
      border: 2px solid var(--ok); opacity: 0.45;
      animation: pulse 2.2s infinite ease-out;
    }
    .pulse-dot.offline { background: var(--err); }
    @keyframes pulse {
      0% { transform: scale(0.8); opacity: 0.6; }
      100% { transform: scale(1.9); opacity: 0; }
    }

    .latency-pill {
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--surface-solid); border: 1px solid var(--border);
      color: var(--text-secondary); font-variant-numeric: tabular-nums;
    }
    .agent-info {
      margin-top: 8px; display: flex; flex-direction: column; gap: 6px;
      font-size: 12px; color: var(--text-secondary);
    }
    .agent-info code {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11.5px; background: var(--inline-code-bg);
      padding: 1px 5px; border-radius: 5px; color: var(--text);
      overflow-wrap: anywhere;
    }
    .agent-model-row {
      display: flex; align-items: center; gap: 6px; width: 100%;
    }
    .agent-model-select {
      flex: 1; min-width: 0; max-width: 100%;
      padding: 4px 8px; font-size: 12px; font-weight: 600;
      border-radius: 7px; background: var(--surface-solid);
      border: 1px solid var(--border-strong); color: var(--text);
      text-overflow: ellipsis;
    }
    .agent-model-select:disabled {
      opacity: 0.55; cursor: not-allowed; background: var(--surface-hover);
    }
    .agent-footer {
      margin-top: 10px; padding-top: 9px; border-top: 1px dashed var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    }
    .bot-badge {
      display: inline-flex; align-items: center; gap: 5px;
      font-size: 11.5px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    }
    .bot-badge.on { background: var(--bot-bg); color: var(--bot-text); border: 1px solid var(--bot-border); }
    .bot-badge.off { background: var(--surface-solid); color: var(--text-muted); border: 1px solid var(--border); }
    .debug-link {
      font-size: 12px; font-weight: 600; color: var(--accent); text-decoration: none;
    }
    .debug-link:hover { text-decoration: underline; }

    .register-drawer {
      margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border);
      display: none; flex-direction: column; gap: 8px;
    }
    .register-drawer.open { display: flex; }
    .register-drawer input { padding: 8px 10px; font-size: 12.5px; width: 100%; }
    .register-row { display: flex; gap: 8px; }

    /* Audit Ledger */
    .audit-kpis {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px;
    }
    .mini-kpi {
      background: var(--surface-soft); border: 1px solid var(--border);
      border-radius: 10px; padding: 9px 10px;
    }
    .mini-kpi-label { font-size: 11px; color: var(--text-muted); }
    .mini-kpi-val {
      font-size: 15px; font-weight: 700; margin-top: 2px;
      font-variant-numeric: tabular-nums; color: var(--text);
    }
    .rate-bar {
      height: 5px; border-radius: 999px; background: var(--surface-hover);
      overflow: hidden; margin-bottom: 12px;
    }
    .rate-fill {
      height: 100%; border-radius: 999px;
      background: linear-gradient(90deg, #10b981, #38bdf8);
      transition: width .35s ease;
    }
    .audit-feed {
      display: flex; flex-direction: column; gap: 8px;
      max-height: 290px; overflow-y: auto;
    }
    .audit-item {
      padding: 9px 11px; border-radius: 10px;
      background: var(--surface-soft); border: 1px solid var(--border);
      font-size: 12px;
    }
    .audit-item-top {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      font-weight: 600; color: var(--text);
    }
    .audit-item-sub {
      margin-top: 4px; color: var(--text-muted); font-size: 11.5px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .empty-audit {
      text-align: center; padding: 20px 10px; font-size: 12.5px; color: var(--text-muted);
    }

    /* Typing Dots & Toast */
    .typing { display: inline-flex; align-items: center; gap: 5px; padding: 4px 0; }
    .running-hint {
      display: flex; align-items: center; gap: 10px;
      font-size: 13px; color: var(--text-secondary); padding: 4px 0;
    }
    .status-pill-running {
      font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
      background: var(--accent-soft); color: var(--accent);
      border: 1px solid rgba(99, 102, 241, 0.25);
    }
    .typing span {
      width: 6px; height: 6px; border-radius: 50%; background: var(--accent);
      animation: bounce 1.2s infinite ease-in-out;
    }
    .typing span:nth-child(2) { animation-delay: 0.16s; }
    .typing span:nth-child(3) { animation-delay: 0.32s; }
    @keyframes bounce {
      0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
      40% { transform: scale(1); opacity: 1; }
    }
    .toast {
      position: fixed; right: 22px; bottom: 22px; z-index: 60;
      padding: 10px 15px; border-radius: 11px;
      background: #0f172a; color: #f8fafc; font-size: 13px; font-weight: 500;
      box-shadow: 0 12px 30px -8px rgba(0, 0, 0, 0.35);
      opacity: 0; transform: translateY(10px); pointer-events: none;
      transition: all .22s ease;
    }
    .toast.show { opacity: 1; transform: translateY(0); }
    .toast.err { background: #dc2626; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-orb">🧭</div>
      <div>
        <div class="brand-title-row">
          <h1>个人总控小秘书</h1>
          <span class="port-pill">ACP Hub · :8000</span>
        </div>
        <div class="brand-sub">DE (:8001) 与 DA (:8002) 独立运行 · 小秘书通过普通 HTTP 统一调度并汇总</div>
      </div>
    </div>

    <div class="topbar-right">
      <div class="metric-strip">
        <span class="metric-chip">在线 <span class="metric-val" id="kpiOnline">-</span></span>
        <span class="metric-sep"></span>
        <span class="metric-chip">派活 <span class="metric-val" id="kpiCalls">0</span></span>
        <span class="metric-sep"></span>
        <span class="metric-chip">Token <span class="metric-val" id="kpiTokens">0</span></span>
      </div>

      <div class="model-bar">
        <select id="modelSelect" title="选择小秘书自身高阶模型（切换后立即生效）" onchange="switchSupervisorModel(this.value)">
          <option value="">加载模型清单中...</option>
        </select>
        <button id="syncModelBtn" class="btn btn-primary btn-sm" title="将当前所选模型一键同步给小秘书及所有在线子 Agent" onclick="syncAllModels()">同步全网</button>
      </div>

      <button class="btn btn-icon" title="刷新所有子 Agent 状态" onclick="refreshRegistry(true)">↻</button>
      <button class="btn btn-icon" id="themeBtn" title="切换深浅色主题" onclick="toggleTheme()">🌙</button>
    </div>
  </header>

  <main class="workspace">
    <!-- Left: Interactive Supervisor Chat -->
    <section class="card chat-card">
      <div class="card-header">
        <div class="card-title-group">
          <h2 class="card-title">小秘书主控工作台</h2>
          <span class="subtle-badge" id="kpiModel">加载模型中...</span>
        </div>
        <button class="btn btn-ghost btn-sm" onclick="clearChat()">清空对话</button>
      </div>

      <div class="chat-stream" id="chatStream">
        <div class="welcome" id="welcomeBox">
          <div class="welcome-icon">✨</div>
          <h2>今天想让哪个子 Agent 帮你干活？</h2>
          <p>DE（数开）与 DA（数分）彼此独立，各自挂着专属飞书机器人；在这里发一句话，小秘书自动决定单派 DE、单派 DA，或同时调度两者汇总给你。</p>
          <div class="starter-grid">
            <div class="starter-card" onclick="usePreset('让 DE 助手检查下上游订单脏数据占比和 clean_orders.py 的清洗过滤逻辑')">
              <div class="starter-title">🛠️ 单派 DE · 查脏数据</div>
              <div class="starter-desc">只调 :8001 检查上游订单脏数据占比与清洗规则</div>
            </div>
            <div class="starter-card" onclick="usePreset('让 DA 助手查一下 2026-12-19 的成交净 GMV 并按渠道拆解')">
              <div class="starter-title">📊 单派 DA · 查净 GMV</div>
              <div class="starter-desc">只调 :8002 按官方口径查库并拆分各渠道贡献</div>
            </div>
            <div class="starter-card" onclick="usePreset('分别派 DE 检查脏数据情况、派 DA 查 2026-12-19 净 GMV 渠道拆解，最后由你合并成一页简报')">
              <div class="starter-title">🧭 联合简报 · DE + DA</div>
              <div class="starter-desc">小秘书先后派活给两个子 Agent 并合并成一页汇报</div>
            </div>
            <div class="starter-card" onclick="usePreset('帮我检查现在所有子 Agent 谁在线、各自用的什么模型和飞书机器人状态')">
              <div class="starter-title">🩺 全网在线体检</div>
              <div class="starter-desc">实时盘点各子 Agent 状态、高阶模型与飞书挂载</div>
            </div>
          </div>
        </div>
      </div>

      <div class="composer-wrap">
        <div class="quick-chips">
          <button class="chip" onclick="usePreset('让 DE 助手检查下上游订单脏数据占比和 clean_orders.py 的清洗过滤逻辑')">🛠️ 单派 DE</button>
          <button class="chip" onclick="usePreset('让 DA 助手查一下 2026-12-19 的成交净 GMV 并按渠道拆解')">📊 单派 DA</button>
          <button class="chip" onclick="usePreset('分别派 DE 检查脏数据情况、派 DA 查 2026-12-19 净 GMV 渠道拆解，最后由你合并成一页简报')">🧭 DE+DA 联合简报</button>
          <button class="chip" onclick="usePreset('帮我检查现在所有子 Agent 谁在线、各自用的什么模型和飞书机器人状态')">🩺 在线体检</button>
          <button class="chip" onclick="usePreset('帮我查下历史派活次数和 Token 账单')">🧾 Token 账单</button>
        </div>
        <div class="composer-box">
          <textarea id="questionInput" rows="1" placeholder="输入指令，例如：分别让 DE 查清洗质量、DA 查 2026-12-19 GMV，然后汇总给我..."></textarea>
          <button id="askBtn" class="btn btn-primary" onclick="askSupervisor()">发送 ↵</button>
        </div>
        <div class="composer-hint">
          <span>Enter 发送 · Shift + Enter 换行</span>
          <span>纯大脑编排 · 零底表直连权限</span>
        </div>
      </div>
    </section>

    <!-- Right: Fleet & Audit -->
    <aside class="side-col">
      <section class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">子 Agent 舰队</h2>
            <span class="subtle-badge">0 Token 探测</span>
          </div>
          <button class="btn btn-sm" onclick="toggleRegisterDrawer()">+ 注册节点</button>
        </div>
        <div class="card-body">
          <div class="fleet-list" id="agentsGrid">正在探测子 Agent...</div>
          <div class="register-drawer" id="registerDrawer">
            <input id="newAgentUrl" placeholder="HTTP 地址，例如 http://127.0.0.1:8003" />
            <div class="register-row">
              <input id="newAgentAlias" placeholder="可选显示别名" />
              <button class="btn btn-primary" onclick="registerAgent()">探测并加入</button>
            </div>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">调用审计账单</h2>
            <span class="subtle-badge">实时统计</span>
          </div>
          <span class="subtle-badge" id="auditRateBadge">成功率 100%</span>
        </div>
        <div class="card-body">
          <div class="audit-kpis">
            <div class="mini-kpi">
              <div class="mini-kpi-label">小秘书轮次</div>
              <div class="mini-kpi-val" id="statTurns">0</div>
            </div>
            <div class="mini-kpi">
              <div class="mini-kpi-label">小秘书 Token</div>
              <div class="mini-kpi-val" id="statSupTok">0</div>
            </div>
            <div class="mini-kpi">
              <div class="mini-kpi-label">子 Agent Token</div>
              <div class="mini-kpi-val" id="statSubTok">0</div>
            </div>
          </div>
          <div class="rate-bar"><div class="rate-fill" id="rateFill" style="width:100%;"></div></div>
          <div class="audit-feed" id="auditFeed">
            <div class="empty-audit">暂无 HTTP 派活记录，在左侧发一句指令试试吧</div>
          </div>
        </div>
      </section>
    </aside>
  </main>

  <div class="toast" id="toast"></div>

  <script>
    const HISTORY_STORAGE_KEY = 'supervisor_chat_history_v1';
    let modelCatalogGroups = [];
    let currentSupervisorModel = '';
    let chatHistoryItems = [];
    const activePollTimers = new Map();
    const taskRowElements = new Map();

    function esc(s) {
      return String(s ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function fmtNum(n) {
      const v = Number(n || 0);
      return Number.isFinite(v) ? v.toLocaleString('en-US') : '0';
    }

    function fmtElapsed(ms) {
      const v = Number(ms || 0);
      if (!Number.isFinite(v) || v <= 0) return '';
      if (v >= 1000) return `${(v / 1000).toFixed(2)} s`;
      return `${Math.round(v)} ms`;
    }

    function nowTimestamp() {
      const d = new Date();
      const pad = n => String(n).padStart(2, '0');
      return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
    }

    function saveLocalHistory(items) {
      try {
        localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(items || []));
      } catch (e) {}
    }

    function loadLocalHistory() {
      try {
        const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed : [];
      } catch (e) {
        return [];
      }
    }

    function buildModelOptionsHtml(selectedModelId) {
      const target = String(selectedModelId || '').trim();
      const knownIds = new Set();
      const groupHtml = modelCatalogGroups.map(g => {
        const opts = (g.models || []).map(m => {
          knownIds.add(m.model_id);
          const sel = m.model_id === target ? ' selected' : '';
          return `<option value="${esc(m.model_id)}"${sel}>${esc(m.label)}</option>`;
        }).join('');
        return `<optgroup label="${esc(g.group)}">${opts}</optgroup>`;
      }).join('');

      if (target && !knownIds.has(target)) {
        return `<option value="${esc(target)}" selected>${esc(target)} (当前)</option>${groupHtml}`;
      }
      if (!groupHtml) {
        return `<option value="${esc(target)}" selected>${esc(target || '默认模型')}</option>`;
      }
      return groupHtml;
    }

    let toastTimer = null;
    function showToast(msg, isErr = false) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.className = 'toast show' + (isErr ? ' err' : '');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(() => { el.className = 'toast'; }, 3000);
    }

    function initTheme() {
      const saved = localStorage.getItem('supervisor_theme');
      if (saved === 'dark') {
        document.documentElement.setAttribute('data-theme', 'dark');
        document.getElementById('themeBtn').textContent = '☀️';
      }
    }

    function toggleTheme() {
      const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
      if (isDark) {
        document.documentElement.removeAttribute('data-theme');
        localStorage.setItem('supervisor_theme', 'light');
        document.getElementById('themeBtn').textContent = '🌙';
      } else {
        document.documentElement.setAttribute('data-theme', 'dark');
        localStorage.setItem('supervisor_theme', 'dark');
        document.getElementById('themeBtn').textContent = '☀️';
      }
    }

    function toggleRegisterDrawer() {
      document.getElementById('registerDrawer').classList.toggle('open');
    }

    function renderInline(line) {
      let s = esc(line);
      s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
      s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      return s;
    }

    function renderMarkdown(md) {
      const text = String(md || '').replace(/\r\n/g, '\n');
      const blocks = [];
      const codeParts = text.split(/```/);
      for (let i = 0; i < codeParts.length; i++) {
        if (i % 2 === 1) {
          const lines = codeParts[i].split('\n');
          const first = (lines[0] || '').trim();
          const codeBody = (/^[a-zA-Z0-9_-]+$/.test(first) ? lines.slice(1) : lines).join('\n');
          blocks.push(`<pre><code>${esc(codeBody.trim())}</code></pre>`);
          continue;
        }
        const lines = codeParts[i].split('\n');
        let idx = 0;
        while (idx < lines.length) {
          const raw = lines[idx];
          const trimmed = raw.trim();
          if (!trimmed) { idx++; continue; }

          if (/^#{1,3}\s+/.test(trimmed)) {
            const level = trimmed.match(/^#+/)[0].length;
            blocks.push(`<h${level}>${renderInline(trimmed.replace(/^#+\s+/, ''))}</h${level}>`);
            idx++;
            continue;
          }

          if (trimmed.includes('|') && idx + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[idx + 1])) {
            const headers = trimmed.replace(/^\||\|$/g, '').split('|').map(c => c.trim());
            idx += 2;
            const rows = [];
            while (idx < lines.length && lines[idx].trim().includes('|')) {
              rows.push(lines[idx].trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
              idx++;
            }
            const thead = '<thead><tr>' + headers.map(h => `<th>${renderInline(h)}</th>`).join('') + '</tr></thead>';
            const tbody = '<tbody>' + rows.map(r => '<tr>' + r.map(c => `<td>${renderInline(c)}</td>`).join('') + '</tr>').join('') + '</tbody>';
            blocks.push(`<table>${thead}${tbody}</table>`);
            continue;
          }

          if (/^[-*•]\s+/.test(trimmed)) {
            const items = [];
            while (idx < lines.length && /^[-*•]\s+/.test(lines[idx].trim())) {
              items.push(`<li>${renderInline(lines[idx].trim().replace(/^[-*•]\s+/, ''))}</li>`);
              idx++;
            }
            blocks.push(`<ul>${items.join('')}</ul>`);
            continue;
          }

          if (/^\d+\.\s+/.test(trimmed)) {
            const items = [];
            while (idx < lines.length && /^\d+\.\s+/.test(lines[idx].trim())) {
              items.push(`<li>${renderInline(lines[idx].trim().replace(/^\d+\.\s+/, ''))}</li>`);
              idx++;
            }
            blocks.push(`<ol>${items.join('')}</ol>`);
            continue;
          }

          blocks.push(`<p>${renderInline(trimmed)}</p>`);
          idx++;
        }
      }
      return blocks.join('');
    }

    function renderRegistry(agents) {
      const grid = document.getElementById('agentsGrid');
      const onlineCount = agents.filter(a => a.status === 'online').length;
      document.getElementById('kpiOnline').textContent = `${onlineCount}/${agents.length}`;
      grid.innerHTML = agents.map(a => {
        const isOnline = a.status === 'online';
        const cls = isOnline ? 'online' : 'offline';
        const bot = a.feishu_bot || {};
        const botHtml = bot.attached === true
          ? `<span class="bot-badge on">🤖 ${esc(bot.label)}</span>`
          : `<span class="bot-badge off">⚪ ${esc(bot.label || '未挂载飞书')}</span>`;
        const openLink = isOnline
          ? `<a class="debug-link" href="${esc(a.url)}/" target="_blank">调试台 ↗</a>`
          : '';
        const delBtn = a.builtin
          ? ''
          : `<button class="btn btn-sm btn-danger" onclick="unregisterAgent('${esc(a.agent_id)}')">移除</button>`;
        const errHtml = !isOnline
          ? `<div style="color:var(--err);font-size:11.5px;margin-top:6px;">离线原因: ${esc(a.error || '不可达')}</div>`
          : '';
        const modelOptionsHtml = buildModelOptionsHtml(a.model || '');
        return `
          <div class="agent-card ${cls}">
            <div class="agent-top">
              <div class="agent-title">
                <span class="pulse-dot ${cls}"></span>
                <span>${esc(a.display_name)}</span>
              </div>
              <div style="display:flex;align-items:center;gap:6px;">
                <span class="latency-pill">${isOnline ? `${a.latency_ms ?? '-'} ms` : '离线'}</span>
                ${delBtn}
              </div>
            </div>
            <div class="agent-info">
              <div>接口: <code>${esc(a.url)}${esc(a.endpoint)}</code></div>
              <div class="agent-model-row">
                <span class="pill" style="flex-shrink:0;">${esc(a.backend || 'acp')}</span>
                <select
                  class="agent-model-select"
                  data-agent-id="${esc(a.agent_id)}"
                  data-current-model="${esc(a.model || '')}"
                  title="${isOnline ? '独立切换该子 Agent 模型' : '节点离线，无法切换模型'}"
                  ${isOnline ? '' : 'disabled'}
                  onchange="switchWorkerModel('${esc(a.agent_id)}', this)"
                >${modelOptionsHtml}</select>
              </div>
            </div>
            ${errHtml}
            <div class="agent-footer">
              ${botHtml}
              ${openLink}
            </div>
          </div>`;
      }).join('');
    }

    function renderAudit(stats) {
      if (!stats) return;
      document.getElementById('kpiCalls').textContent = fmtNum(stats.total_delegated_calls);
      document.getElementById('kpiTokens').textContent = fmtNum(stats.grand_total_tokens);
      document.getElementById('statTurns').textContent = fmtNum(stats.supervisor_turns);
      document.getElementById('statSupTok').textContent = fmtNum(stats.supervisor_tokens);
      document.getElementById('statSubTok').textContent = fmtNum(stats.delegated_tokens);
      const pct = Math.round((stats.success_rate ?? 1) * 100);
      document.getElementById('auditRateBadge').textContent = `成功率 ${pct}%`;
      document.getElementById('rateFill').style.width = `${pct}%`;

      const rows = stats.recent_calls || [];
      const feed = document.getElementById('auditFeed');
      if (!rows.length) {
        feed.innerHTML = '<div class="empty-audit">暂无 HTTP 派活记录，在左侧发一句指令试试吧</div>';
        return;
      }
      feed.innerHTML = rows.map(r => `
        <div class="audit-item">
          <div class="audit-item-top">
            <span>${r.ok ? '🟢' : '🔴'} ${esc(r.target_agent_id)} <span style="font-weight:500;color:var(--text-muted);">${esc(r.endpoint)}</span></span>
            <span class="pill">${esc(r.duration_ms)} ms · ${fmtNum(r.tokens)} tok</span>
          </div>
          <div class="audit-item-sub" title="${esc(r.ok ? r.summary : r.error)}">${esc(r.timestamp)} · ${esc(r.ok ? r.summary : r.error)}</div>
        </div>`).join('');
    }

    async function loadModelCatalog() {
      try {
        const res = await fetch('/api/models');
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '获取模型列表失败');
        modelCatalogGroups = data.groups || [];
        const active = data.current_model || data.default_model || '';
        currentSupervisorModel = active;
        const selectEl = document.getElementById('modelSelect');
        selectEl.innerHTML = buildModelOptionsHtml(active);
        if (active) selectEl.value = active;
      } catch (e) {
        showToast('加载模型清单失败: ' + e.message, true);
      }
    }

    async function refreshHealth() {
      try {
        const r = await fetch('/health');
        const h = await r.json();
        document.getElementById('kpiModel').textContent = `${h.backend || 'acp'} · ${h.model || '-'}`;
        if (h.model) {
          currentSupervisorModel = h.model;
          const selectEl = document.getElementById('modelSelect');
          if (modelCatalogGroups.length) {
            selectEl.innerHTML = buildModelOptionsHtml(h.model);
          }
          selectEl.value = h.model;
        }
      } catch (e) {}
    }

    async function refreshRegistry(notify = false) {
      await refreshHealth();
      try {
        const res = await fetch('/api/registry');
        const data = await res.json();
        renderRegistry(data.agents || []);
        renderAudit(data.audit_stats);
        if (notify) showToast('子 Agent 状态已刷新');
      } catch (e) {
        if (notify) showToast('刷新失败: ' + e.message, true);
      }
    }

    async function switchSupervisorModel(modelId) {
      if (!modelId) return;
      const selectEl = document.getElementById('modelSelect');
      const prev = currentSupervisorModel;
      selectEl.disabled = true;
      try {
        const res = await fetch('/api/model', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({model: modelId, sync_workers: false})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '切换失败');
        currentSupervisorModel = data.model;
        document.getElementById('kpiModel').textContent = `${data.backend || 'acp'} · ${data.model || '-'}`;
        showToast(`小秘书已切换至 ${data.model}`);
      } catch (err) {
        if (prev) selectEl.value = prev;
        showToast('小秘书切换模型失败: ' + err.message, true);
      } finally {
        selectEl.disabled = false;
      }
    }

    async function switchWorkerModel(agentId, selectEl) {
      const targetModel = selectEl.value;
      const prevModel = selectEl.dataset.currentModel || '';
      if (!targetModel || targetModel === prevModel) return;
      selectEl.disabled = true;
      try {
        const res = await fetch(`/api/registry/${encodeURIComponent(agentId)}/model`, {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({model: targetModel})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '子 Agent 切换失败');
        showToast(`${agentId} 已切换至 ${data.model}`);
        await refreshRegistry();
      } catch (err) {
        if (prevModel) selectEl.value = prevModel;
        selectEl.disabled = false;
        showToast(`${agentId} 切换模型失败: ${err.message}`, true);
        await refreshRegistry();
      }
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
        showToast(`全网已切换至 ${data.model}（子 Agent ${okCount}/${(data.workers || []).length}）`);
      } catch (err) {
        showToast('切换失败: ' + err.message, true);
      } finally {
        btn.disabled = false;
        btn.textContent = '同步全网';
      }
    }

    async function registerAgent() {
      const url = document.getElementById('newAgentUrl').value.trim();
      const alias = document.getElementById('newAgentAlias').value.trim() || null;
      if (!url) return showToast('请输入子 Agent 的 HTTP 地址', true);
      const res = await fetch('/api/registry/register', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url, alias})
      });
      const data = await res.json();
      if (!res.ok) return showToast(data.detail || '注册失败', true);
      document.getElementById('newAgentUrl').value = '';
      document.getElementById('newAgentAlias').value = '';
      document.getElementById('registerDrawer').classList.remove('open');
      showToast(`已注册子 Agent: ${data.agent.agent_id}`);
      refreshRegistry();
    }

    async function unregisterAgent(id) {
      await fetch(`/api/registry/${encodeURIComponent(id)}`, {method: 'DELETE'});
      showToast(`已移除子 Agent: ${id}`);
      refreshRegistry();
    }

    function hasRunningTasks() {
      return chatHistoryItems.some(item => item && item.status === 'running');
    }

    function syncComposerState() {
      const btn = document.getElementById('askBtn');
      const running = hasRunningTasks();
      btn.disabled = running;
      btn.textContent = running ? '推理中...' : '发送 ↵';
    }

    function stopTaskPolling(taskId) {
      const timer = activePollTimers.get(taskId);
      if (timer) {
        clearTimeout(timer);
        activePollTimers.delete(taskId);
      }
    }

    function stopAllPolling() {
      activePollTimers.forEach(timer => clearTimeout(timer));
      activePollTimers.clear();
    }

    async function clearChat() {
      const running = hasRunningTasks();
      const confirmMsg = running
        ? '当前仍有任务正在后台推理中。确定清空已完成的旧记录吗？（正在运行的任务将保留并继续执行）'
        : '确定要清空所有对话与派活历史记录吗？确认后将同步清空页面、本地缓存与服务端 SQLite 历史。';
      if (!window.confirm(confirmMsg)) {
        return;
      }
      try {
        const url = running ? '/api/history?keep_running=true' : '/api/history';
        const res = await fetch(url, {method: 'DELETE'});
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || '清空服务端历史失败');
        }
        if (running) {
          await loadChatHistory();
          showToast('已清空历史记录（运行中任务已保留）');
        } else {
          stopAllPolling();
          taskRowElements.clear();
          chatHistoryItems = [];
          try { localStorage.removeItem(HISTORY_STORAGE_KEY); } catch (e) {}
          const stream = document.getElementById('chatStream');
          stream.querySelectorAll('.msg-row').forEach(el => el.remove());
          const welcome = document.getElementById('welcomeBox');
          if (welcome) welcome.style.display = '';
          syncComposerState();
          showToast('已清空全部对话历史');
        }
      } catch (err) {
        showToast('清空失败: ' + err.message, true);
      }
    }

    function usePreset(q) {
      if (hasRunningTasks()) {
        return showToast('当前有任务正在推理中，请等待本轮完成', true);
      }
      const input = document.getElementById('questionInput');
      input.value = q;
      autoResize(input);
      askSupervisor();
    }

    function autoResize(el) {
      el.style.height = 'auto';
      el.style.height = Math.min(el.scrollHeight, 140) + 'px';
    }

    function appendUserMessage(text, timestamp = '') {
      const welcome = document.getElementById('welcomeBox');
      if (welcome) welcome.style.display = 'none';
      const stream = document.getElementById('chatStream');
      const row = document.createElement('div');
      row.className = 'msg-row user';
      const timeHtml = timestamp ? `<div class="msg-time">${esc(timestamp)}</div>` : '';
      row.innerHTML = `<div class="user-bubble">${esc(text)}</div>${timeHtml}`;
      stream.appendChild(row);
      stream.scrollTop = stream.scrollHeight;
      return row;
    }

    function buildTraceHtml(trace, tokens, isOpen) {
      if (!trace || !trace.length) return '';
      const deTok = (tokens && tokens.de_service) || 0;
      const daTok = (tokens && tokens.da_service) || 0;
      const openAttr = isOpen ? ' open' : '';
      return `
        <details class="trace-details"${openAttr}>
          <summary>
            <span>⚡ 派活追踪（共 ${trace.length} 步）</span>
            <span class="pill">DE ${fmtNum(deTok)} · DA ${fmtNum(daTok)}</span>
          </summary>
          <div class="trace-list">
            ${trace.map(t => `
              <div class="trace-step">
                <span class="step-badge ${t.ok ? 'ok' : 'fail'}">#${t.step}</span>
                <div><strong>${esc(t.tool)}</strong> <span style="opacity:.75;">(${esc(t.service)})</span><br/>${esc(t.result_summary)}</div>
              </div>`).join('')}
          </div>
        </details>`;
    }

    function fillAssistantMessage(row, data, traceOpen = true) {
      const status = data.status || 'done';
      const trace = data.trace || [];
      const tokens = data.tokens || {};
      const totalTokens = data.total_tokens ?? tokens.turn_total ?? 0;
      const ts = data.timestamp || data.created_at || '';
      const timePill = ts ? `<span class="pill">${esc(ts)}</span>` : '';
      const elapsedText = fmtElapsed(data.elapsed_ms);
      const elapsedPill = elapsedText ? `<span class="pill">⏱ ${esc(elapsedText)}</span>` : '';

      if (status === 'running') {
        const liveTraceHtml = buildTraceHtml(trace, tokens, true);
        row.innerHTML = `
          <div class="assistant-card" style="border-color: var(--accent);">
            <div class="assistant-head">
              <span class="assistant-who">🧭 总控小秘书</span>
              <div class="meta-pills">
                ${timePill}
                <span class="pill">${esc(data.model || '-')}</span>
                <span class="status-pill-running">⏳ 思考 / 派活中...</span>
              </div>
            </div>
            ${liveTraceHtml}
            <div class="running-hint">
              <div class="typing"><span></span><span></span><span></span></div>
              <span>小秘书正在后台推理与派活中（刷新页面会自动续接进度）</span>
            </div>
          </div>`;
      } else if (status === 'error') {
        const errTraceHtml = buildTraceHtml(trace, tokens, true);
        row.innerHTML = `
          <div class="assistant-card" style="border-color:var(--err-border);">
            <div class="assistant-head">
              <span class="assistant-who">🧭 总控小秘书</span>
              <div class="meta-pills">
                ${timePill}
                <span class="pill">${esc(data.model || '-')}</span>
                ${elapsedPill}
                <span class="step-badge fail">执行失败</span>
              </div>
            </div>
            ${errTraceHtml}
            <div class="md-body" style="color:var(--err);">❌ ${esc(data.error || '执行失败')}</div>
          </div>`;
      } else {
        const traceHtml = buildTraceHtml(trace, tokens, traceOpen);
        row.innerHTML = `
          <div class="assistant-card">
            <div class="assistant-head">
              <span class="assistant-who">🧭 总控小秘书</span>
              <div class="meta-pills">
                ${timePill}
                <span class="pill">${esc(data.model || '-')}</span>
                ${elapsedPill}
                <span class="pill">${fmtNum(totalTokens)} tokens</span>
              </div>
            </div>
            ${traceHtml}
            <div class="md-body">${renderMarkdown(data.answer || '')}</div>
          </div>`;
      }
      const stream = document.getElementById('chatStream');
      stream.scrollTop = stream.scrollHeight;
    }

    function upsertHistoryItem(task) {
      const idx = chatHistoryItems.findIndex(x => x.task_id === task.task_id);
      if (idx >= 0) {
        chatHistoryItems[idx] = task;
      } else {
        chatHistoryItems.push(task);
      }
      saveLocalHistory(chatHistoryItems);
    }

    function startTaskPolling(taskId) {
      if (!taskId || activePollTimers.has(taskId)) return;

      const pollOnce = async () => {
        try {
          const res = await fetch(`/api/concierge/tasks/${encodeURIComponent(taskId)}`);
          if (res.status === 404) {
            stopTaskPolling(taskId);
            syncComposerState();
            return;
          }
          const data = await res.json();
          if (res.ok && data.task) {
            const task = data.task;
            upsertHistoryItem(task);
            const row = taskRowElements.get(taskId);
            if (row) {
              fillAssistantMessage(row, task, task.status === 'running' ? true : true);
            }
            if (task.status === 'done' || task.status === 'error') {
              stopTaskPolling(taskId);
              if (data.audit_stats) renderAudit(data.audit_stats);
              refreshRegistry();
              syncComposerState();
              return;
            }
          }
        } catch (e) {
          // 网络抖动时保留轮询，下一拍继续重试
        }
        const nextTimer = setTimeout(pollOnce, 1000);
        activePollTimers.set(taskId, nextTimer);
      };

      const initialTimer = setTimeout(pollOnce, 1000);
      activePollTimers.set(taskId, initialTimer);
    }

    function renderChatHistory(items) {
      stopAllPolling();
      taskRowElements.clear();
      const stream = document.getElementById('chatStream');
      stream.querySelectorAll('.msg-row').forEach(el => el.remove());
      const welcome = document.getElementById('welcomeBox');
      if (!items || !items.length) {
        if (welcome) welcome.style.display = '';
        syncComposerState();
        return;
      }
      if (welcome) welcome.style.display = 'none';
      items.forEach(item => {
        appendUserMessage(item.question || '', item.timestamp || item.created_at || '');
        const row = document.createElement('div');
        row.className = 'msg-row assistant';
        if (item.task_id) {
          row.dataset.taskId = item.task_id;
          taskRowElements.set(item.task_id, row);
        }
        stream.appendChild(row);
        const isRunning = item.status === 'running';
        fillAssistantMessage(row, item, isRunning);
        if (isRunning && item.task_id) {
          startTaskPolling(item.task_id);
        }
      });
      syncComposerState();
      stream.scrollTop = stream.scrollHeight;
    }

    async function loadChatHistory() {
      let items = [];
      try {
        const res = await fetch('/api/history');
        const data = await res.json();
        if (res.ok && Array.isArray(data.items)) {
          items = data.items;
          saveLocalHistory(items);
        } else {
          items = loadLocalHistory();
        }
      } catch (e) {
        items = loadLocalHistory();
      }
      chatHistoryItems = items;
      renderChatHistory(chatHistoryItems);
    }

    async function askSupervisor() {
      if (hasRunningTasks()) {
        return showToast('当前有任务正在推理中，请稍候完成后再发新指令', true);
      }
      const input = document.getElementById('questionInput');
      const q = input.value.trim();
      if (!q) return;
      const btn = document.getElementById('askBtn');
      btn.disabled = true;
      btn.textContent = '提交中...';
      input.value = '';
      autoResize(input);

      try {
        const res = await fetch('/api/concierge/tasks', {
          method: 'POST', headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question: q})
        });
        const data = await res.json();
        if (!res.ok || !data.task) throw new Error(data.detail || '提交任务失败');

        const task = data.task;
        upsertHistoryItem(task);
        appendUserMessage(task.question, task.timestamp || task.created_at || nowTimestamp());
        const row = document.createElement('div');
        row.className = 'msg-row assistant';
        row.dataset.taskId = task.task_id;
        taskRowElements.set(task.task_id, row);
        document.getElementById('chatStream').appendChild(row);
        fillAssistantMessage(row, task, true);

        syncComposerState();
        startTaskPolling(task.task_id);
      } catch (err) {
        showToast('提交失败: ' + err.message, true);
        syncComposerState();
      } finally {
        input.focus();
      }
    }

    const qEl = document.getElementById('questionInput');
    qEl.addEventListener('input', () => autoResize(qEl));
    qEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        askSupervisor();
      }
    });

    async function initApp() {
      initTheme();
      await loadModelCatalog();
      await Promise.all([refreshRegistry(), loadChatHistory()]);
    }

    initApp();
  </script>
</body>
</html>
"""


def create_supervisor_app(
    registry: Optional[AgentRegistry] = None,
    ledger: Optional[CallAuditLedger] = None,
    runner: Optional[Any] = None,
    history_store: Optional[SupervisorHistoryStore] = None,
    history_db_path: Optional[Union[str, Path]] = None,
) -> FastAPI:
    reg = registry if registry is not None else AgentRegistry()
    audit_ledger = ledger if ledger is not None else CallAuditLedger()
    sup_runner = runner if runner is not None else SupervisorConciergeRunner(registry=reg, ledger=audit_ledger)
    store = history_store if history_store is not None else SupervisorHistoryStore(db_path=history_db_path)
    active_bg_tasks: Dict[str, asyncio.Task] = {}

    async def _invoke_runner_ask(
        question: str,
        on_trace: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    ) -> Dict[str, Any]:
        ask_fn = sup_runner.ask
        try:
            sig = inspect.signature(ask_fn)
            if "on_trace" in sig.parameters:
                return await ask_fn(question=question, on_trace=on_trace)
        except (TypeError, ValueError):
            pass
        return await ask_fn(question=question)

    async def _run_background_task(task_id: str, question: str) -> None:
        t0 = time.perf_counter()

        def _on_trace(trace_snapshot: List[Dict[str, Any]]) -> None:
            store.update_trace(task_id, trace_snapshot)

        try:
            payload = await _invoke_runner_ask(question=question, on_trace=_on_trace)
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            tokens_dict = payload.get("tokens") or {}
            total_tokens = int(tokens_dict.get("turn_total") or 0)
            model_used = payload.get("model") or getattr(sup_runner, "model_name", DEFAULT_MODEL_NAME)
            backend_used = payload.get("backend") or getattr(sup_runner, "backend", resolve_agent_backend())
            trace_list = payload.get("trace") or []
            await asyncio.to_thread(
                store.complete_task,
                task_id,
                answer=str(payload.get("answer") or ""),
                elapsed_ms=elapsed_ms,
                total_tokens=total_tokens,
                tokens=tokens_dict,
                model=model_used,
                backend=backend_used,
                trace=trace_list,
            )
        except asyncio.CancelledError:
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            await asyncio.to_thread(
                store.fail_task,
                task_id,
                error="服务关闭，任务已取消",
                elapsed_ms=elapsed_ms,
            )
            raise
        except Exception as exc:
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            await asyncio.to_thread(
                store.fail_task,
                task_id,
                error=str(exc),
                elapsed_ms=elapsed_ms,
            )
        finally:
            active_bg_tasks.pop(task_id, None)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        for bg_task in list(active_bg_tasks.values()):
            if not bg_task.done():
                bg_task.cancel()
        if active_bg_tasks:
            await asyncio.gather(*list(active_bg_tasks.values()), return_exceptions=True)
        if hasattr(sup_runner, "close"):
            await sup_runner.close()

    app = FastAPI(
        title="个人总控小秘书 & 子 Agent 调度控制台",
        version="2.1.0",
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

    @app.get("/api/models")
    async def api_models() -> Dict[str, Any]:
        catalog = build_acp_model_catalog()
        return {
            "ok": True,
            "current_model": getattr(sup_runner, "model_name", DEFAULT_MODEL_NAME),
            **catalog,
        }

    @app.get("/api/history")
    async def api_get_history(limit: int = 200) -> Dict[str, Any]:
        items = await asyncio.to_thread(store.list_all, limit)
        return {"ok": True, "count": len(items), "items": items}

    @app.delete("/api/history")
    async def api_clear_history(keep_running: bool = False) -> Dict[str, Any]:
        deleted = await asyncio.to_thread(store.clear, keep_running)
        return {"ok": True, "deleted": deleted, "keep_running": keep_running}

    @app.post("/api/concierge/tasks")
    async def api_submit_concierge_task(req: ConciergeAskRequest) -> Dict[str, Any]:
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="问题不能为空")
        model_used = getattr(sup_runner, "model_name", DEFAULT_MODEL_NAME)
        backend_used = getattr(sup_runner, "backend", resolve_agent_backend())
        task_item = await asyncio.to_thread(
            store.create_task,
            question=question,
            model=model_used,
            backend=backend_used,
        )
        task_id = task_item["task_id"]
        bg = asyncio.create_task(_run_background_task(task_id, question))
        active_bg_tasks[task_id] = bg
        return {"ok": True, "task_id": task_id, "task": task_item}

    @app.get("/api/concierge/tasks/{task_id}")
    async def api_get_concierge_task(task_id: str) -> Dict[str, Any]:
        task_item = await asyncio.to_thread(store.get_by_task_id, task_id)
        if task_item is None:
            raise HTTPException(status_code=404, detail=f"未找到任务: {task_id}")
        return {
            "ok": True,
            "task": task_item,
            "audit_stats": audit_ledger.get_stats(),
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

    @app.post("/api/registry/{agent_id}/model")
    async def api_set_worker_model(agent_id: str, req: SetWorkerModelRequest) -> Dict[str, Any]:
        target = next((a for a in reg.list_agents() if a["agent_id"] == agent_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"未找到子 Agent: {agent_id}")

        target_backend = target.get("backend") or "acp"
        normalized_model = normalize_model_name(req.model, target_backend)
        w_url = f"{target['url'].rstrip('/')}/api/model"
        res = await asyncio.to_thread(http_post_json, w_url, {"model": normalized_model}, 15.0)
        if not res.get("ok"):
            raise HTTPException(
                status_code=502,
                detail=f"子 Agent ({agent_id}) 切换模型失败: {res.get('error') or '目标服务返回失败'}",
            )

        refreshed = await asyncio.to_thread(reg.refresh_all)
        updated_agent = next((a for a in refreshed if a["agent_id"] == agent_id), target)
        return {
            "ok": True,
            "agent_id": agent_id,
            "model": res.get("model") or normalized_model,
            "backend": res.get("backend") or updated_agent.get("backend"),
            "agent": updated_agent,
        }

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
        t0 = time.perf_counter()
        question = req.question.strip()
        try:
            payload = await sup_runner.ask(question=question)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"总控小秘书编排失败: {exc}")

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        tokens_dict = payload.get("tokens") or {}
        total_tokens = int(tokens_dict.get("turn_total") or 0)
        model_used = payload.get("model") or getattr(sup_runner, "model_name", DEFAULT_MODEL_NAME)
        backend_used = payload.get("backend") or getattr(sup_runner, "backend", resolve_agent_backend())
        trace_list = payload.get("trace") or []

        saved = await asyncio.to_thread(
            store.append,
            question=question,
            answer=str(payload.get("answer") or ""),
            elapsed_ms=elapsed_ms,
            total_tokens=total_tokens,
            tokens=tokens_dict,
            model=model_used,
            backend=backend_used,
            trace=trace_list,
        )
        enriched = dict(payload)
        enriched["model"] = model_used
        enriched["backend"] = backend_used
        enriched["elapsed_ms"] = saved["elapsed_ms"]
        enriched["timestamp"] = saved["timestamp"]
        enriched["history_id"] = saved["id"]
        return enriched

    return app


app = create_supervisor_app()


def main() -> None:
    import uvicorn
    from etl_agent.runtime.acp_backend import load_local_dotenv

    load_local_dotenv()
    host = os.environ.get("SUPERVISOR_HOST", "127.0.0.1")
    port = int(os.environ.get("SUPERVISOR_PORT", "8000"))
    self_url = f"http://{host}:{port}"
    service_app = create_supervisor_app()
    print(f"🧭 启动【个人总控小秘书 & 子 Agent 调度控制台】: {self_url}/")
    print(f"📋 注册中心: GET {self_url}/api/registry | 🧾 审计账单: GET {self_url}/api/audit")
    uvicorn.run(service_app, host=host, port=port)


if __name__ == "__main__":
    main()
