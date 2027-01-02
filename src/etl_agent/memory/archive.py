"""第一层长期记忆（L1）：ODS 按天对话归档 + 受控 profile.md 个人画像（FileMemoryStore）。

存储布局（全部位于项目根目录 memory_data/ 下，已加入 .gitignore，绝不提交公开仓库）:
    memory_data/
    ├── profile.md                 # 个人偏好与常用业务信息（人类可直接打开手改）
    └── logs/
        ├── 2027-01-01.jsonl       # 按天分区的原始对话明细（ODS 层，只追加不覆盖）
        └── 2027-01-02.jsonl

安全边界:
    1. date 参数严格校验 YYYY-MM-DD 格式，彻底阻断路径穿越（如 ../../.env）；
    2. append_profile 仅允许向沙箱文件 memory_data/profile.md 末尾追加，带长度限制与去重；
    3. search_history 纯只读，限制返回条数与单条字符截断，防止撑爆大模型上下文窗口。
"""

from datetime import datetime
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional

from etl_agent import PROJECT_ROOT
from etl_agent.memory.base import ChatLogEntry, MemoryStore

DEFAULT_MEMORY_DATA_DIR = PROJECT_ROOT / "memory_data"
_OFF_MODES = {"off", "none", "0", "false", "v0", "disabled"}
_L1_MODES = {"l1", "file", "v1"}
_L2_MODES = {"l2", "hybrid", "v2"}


def resolve_memory_mode(mode: Optional[str] = None) -> str:
    """解析长期记忆模式开关（ETL_MEMORY_MODE: off / l1 / l2 / l3，默认 l3）。"""
    raw = mode if mode is not None else os.environ.get("ETL_MEMORY_MODE", "l3")
    normalized = str(raw or "l3").strip().lower()
    if normalized in _OFF_MODES:
        return "off"
    if normalized in _L1_MODES:
        return "l1"
    if normalized in _L2_MODES:
        return "l2"
    return "l3"
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MAX_PROFILE_NOTE_LEN = 300
_MAX_SEARCH_LIMIT = 20
_MAX_SNIPPET_LEN = 500
_DEFAULT_PROFILE_HEADER = (
    "# 个人长期画像与业务偏好（profile.md）\n\n"
    "> 本文件保存在本地 `memory_data/`（已加入 `.gitignore`），可随时手动编辑。\n\n"
)


def _truncate_text(text: str, max_len: int = _MAX_SNIPPET_LEN) -> str:
    clean = str(text or "").strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


def _sanitize_single_line(text: str, max_len: int = _MAX_PROFILE_NOTE_LEN) -> str:
    collapsed = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(collapsed) > max_len:
        collapsed = collapsed[:max_len].rstrip()
    return collapsed


def _validate_date_str(date_str: Optional[str]) -> Optional[str]:
    if date_str is None:
        return None
    cleaned = str(date_str).strip()
    if not cleaned:
        return None
    if not _DATE_PATTERN.match(cleaned):
        raise ValueError(f"日期格式非法（必须为 YYYY-MM-DD）: {cleaned!r}")
    return cleaned


class FileMemoryStore(MemoryStore):
    """基于本地文件的 V1 记忆存储实现（零外部依赖、线程安全、100% 肉眼可读）。"""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        env_dir = os.environ.get("ETL_MEMORY_DATA_DIR", "").strip()
        if data_dir is not None:
            base = Path(data_dir)
        elif env_dir:
            base = Path(env_dir)
        else:
            base = DEFAULT_MEMORY_DATA_DIR
        self.data_dir = base.resolve()
        self.logs_dir = self.data_dir / "logs"
        self.profile_path = self.data_dir / "profile.md"
        self._lock = threading.Lock()

    def _ensure_dirs(self) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. 个人画像（profile.md）：开机直读 + 受控沙箱追加
    # ------------------------------------------------------------------
    def load_profile(self, user_id: str = "default") -> str:
        """读取 memory_data/profile.md 内容；若尚未创建则返回空字符串。"""
        _ = user_id  # V1 单人模式预留参数，V2 按人分文件时直接启用
        with self._lock:
            if not self.profile_path.is_file():
                return ""
            return self.profile_path.read_text(encoding="utf-8").strip()

    def append_profile(
        self,
        note: str,
        user_id: str = "default",
        category: str = "preference",
    ) -> Dict[str, Any]:
        """仅向 memory_data/profile.md 末尾安全追加一条清洗后的偏好或业务事实。"""
        _ = user_id
        clean_note = _sanitize_single_line(note, max_len=_MAX_PROFILE_NOTE_LEN)
        if not clean_note:
            return {"ok": False, "error": "记忆内容不能为空"}

        clean_cat = _sanitize_single_line(category, max_len=32) or "preference"
        today_str = datetime.now().strftime("%Y-%m-%d")
        entry_line = f"- [{today_str}] ({clean_cat}) {clean_note}"

        with self._lock:
            self._ensure_dirs()
            existing = self.profile_path.read_text(encoding="utf-8") if self.profile_path.is_file() else ""

            # 避免完全相同的内容重复追加
            if clean_note in existing:
                return {
                    "ok": True,
                    "deduplicated": True,
                    "path": str(self.profile_path.name),
                    "entry": entry_line,
                }

            prefix = "" if existing else _DEFAULT_PROFILE_HEADER
            sep = "" if (not existing or existing.endswith("\n")) else "\n"
            with open(self.profile_path, mode="a", encoding="utf-8") as f:
                f.write(f"{prefix}{sep}{entry_line}\n")

        return {
            "ok": True,
            "deduplicated": False,
            "path": str(self.profile_path.name),
            "entry": entry_line,
        }

    # ------------------------------------------------------------------
    # 2. ODS 原始对话日志（logs/YYYY-MM-DD.jsonl）：只追加归档 + 只读翻查
    # ------------------------------------------------------------------
    def append_log(
        self,
        agent: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        user_id: str = "default",
        timestamp: Optional[str] = None,
    ) -> ChatLogEntry:
        """将一轮完整问答追加写入当日 JSONL 分区文件（线程安全）。"""
        now_iso = timestamp or datetime.now().isoformat(timespec="seconds")
        date_str = now_iso[:10]
        _validate_date_str(date_str)

        entry = ChatLogEntry(
            timestamp=now_iso,
            date=date_str,
            agent=str(agent or "unknown").strip().lower(),
            session_id=str(session_id or "default").strip(),
            user_id=str(user_id or "default").strip(),
            user_text=str(user_text or "").strip(),
            assistant_text=str(assistant_text or "").strip(),
        )

        target_file = self.logs_dir / f"{date_str}.jsonl"
        line = json.dumps(entry.to_dict(), ensure_ascii=False)
        with self._lock:
            self._ensure_dirs()
            with open(target_file, mode="a", encoding="utf-8") as f:
                f.write(line + "\n")
        return entry

    def list_log_dates(self) -> List[str]:
        """按日期倒序返回已归档的 ODS 分区日期清单。"""
        with self._lock:
            if not self.logs_dir.is_dir():
                return []
            dates = [
                p.stem
                for p in self.logs_dir.glob("*.jsonl")
                if _DATE_PATTERN.match(p.stem)
            ]
        return sorted(dates, reverse=True)

    def search_history(
        self,
        keyword: str = "",
        date: Optional[str] = None,
        agent: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """只读检索 ODS 历史对话日志（按日期与轮次倒序返回，支持多关键词 AND 匹配）。"""
        validated_date = _validate_date_str(date)
        safe_limit = max(1, min(int(limit), _MAX_SEARCH_LIMIT))
        agent_filter = str(agent).strip().lower() if agent else None
        session_filter = str(session_id).strip() if session_id else None
        terms = [t.lower() for t in str(keyword or "").split() if t.strip()]

        with self._lock:
            if not self.logs_dir.is_dir():
                return []

            if validated_date is not None:
                candidate_files = [self.logs_dir / f"{validated_date}.jsonl"]
                candidate_files = [p for p in candidate_files if p.is_file()]
            else:
                candidate_files = sorted(
                    (p for p in self.logs_dir.glob("*.jsonl") if _DATE_PATTERN.match(p.stem)),
                    key=lambda p: p.stem,
                    reverse=True,
                )

            hits: List[Dict[str, Any]] = []
            for log_file in candidate_files:
                try:
                    raw_lines = log_file.read_text(encoding="utf-8").splitlines()
                except OSError:
                    continue

                for raw_line in reversed(raw_lines):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict):
                        continue

                    if agent_filter and str(record.get("agent", "")).lower() != agent_filter:
                        continue
                    if session_filter and str(record.get("session_id", "")) != session_filter:
                        continue

                    if terms:
                        haystack = (
                            f"{record.get('user_text', '')}\n{record.get('assistant_text', '')}"
                        ).lower()
                        if not all(term in haystack for term in terms):
                            continue

                    hits.append(
                        {
                            "timestamp": record.get("timestamp", ""),
                            "date": record.get("date", log_file.stem),
                            "agent": record.get("agent", ""),
                            "session_id": record.get("session_id", ""),
                            "user_text": _truncate_text(str(record.get("user_text", ""))),
                            "assistant_text": _truncate_text(str(record.get("assistant_text", ""))),
                        }
                    )
                    if len(hits) >= safe_limit:
                        return hits
            return hits


def get_default_memory_store(
    data_dir: Optional[Path] = None,
    mode: Optional[str] = None,
) -> MemoryStore:
    """按记忆模式获取默认存储实例（l3=混合检索+异步提炼，l2=混合检索，l1=纯文件）。"""
    resolved = resolve_memory_mode(mode)
    if resolved in ("l2", "l3"):
        from etl_agent.memory.vector_store import HybridMemoryStore

        return HybridMemoryStore(data_dir=data_dir, auto_extract=(resolved == "l3"))
    return FileMemoryStore(data_dir=data_dir)
