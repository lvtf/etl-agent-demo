"""长期记忆统一抽象接口（MemoryStore）。

架构设计（数仓视角）:
    - V1 (L1): FileMemoryStore（本地按天 JSONL 明细日志 + profile.md 个人画像）；
    - V2 (L2): HybridMemoryStore（向下兼容 L1，叠加 SQLite + sqlite-vec + FTS5 + RRF 混合记忆库）；
    - V3 (L3): 后台异步小模型自动提炼 + 多人 RunContext.user_id 隔离 + Memory Sleep 定期去重；
    - 上层 DE / DA 服务只依赖本抽象接口，底层存储升级时业务代码零改动。
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ChatLogEntry:
    """单轮对话 ODS 原始明细记录。"""

    timestamp: str
    date: str
    agent: str
    session_id: str
    user_id: str
    user_text: str
    assistant_text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryFact:
    """L2 语义记忆库中的单条原子事实 / 经验卡片。"""

    id: int
    content: str
    scope: str
    category: str
    importance: int
    source_session: str
    source_agent: str
    created_at: str
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MemoryStore(ABC):
    """三层长期记忆统一存储协议（供 L1 文件 / L2 混合检索 / L3 自动化治理复用）。"""

    @abstractmethod
    def load_profile(self, user_id: str = "default") -> str:
        """读取用户画像文本（用于对话前常驻注入上下文）。"""

    @abstractmethod
    def append_profile(
        self,
        note: str,
        user_id: str = "default",
        category: str = "preference",
    ) -> Dict[str, Any]:
        """向受控画像文件安全追加一条用户偏好或常用业务信息。"""

    @abstractmethod
    def append_log(
        self,
        agent: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        user_id: str = "default",
        timestamp: Optional[str] = None,
    ) -> ChatLogEntry:
        """追加写入一轮对话明细到 ODS 归档层。"""

    @abstractmethod
    def search_history(
        self,
        keyword: str = "",
        date: Optional[str] = None,
        agent: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """只读检索历史对话原话（按时间倒序返回）。"""

    # ------------------------------------------------------------------
    # L2 可选扩展能力（默认空实现，保证 L1 FileMemoryStore 100% 向下兼容）
    # ------------------------------------------------------------------
    def supports_semantic_memory(self) -> bool:
        """当前存储实例是否启用 L2 语义/混合记忆库能力。"""
        return False

    def save_memory_fact(
        self,
        content: str,
        scope: str = "global",
        category: str = "fact",
        importance: int = 3,
        source_session: str = "",
        source_agent: str = "",
    ) -> Dict[str, Any]:
        """保存一条原子事实到语义记忆库（L1 默认不支持）。"""
        _ = (content, scope, category, importance, source_session, source_agent)
        return {"ok": False, "error": "当前记忆模式未启用 L2 语义记忆库"}

    def recall_memories(
        self,
        query: str,
        scope: Optional[str] = None,
        top_k: int = 5,
        max_distance: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """按语义 + 关键词混合检索记忆条目（L1 默认返回空列表）。"""
        _ = (query, scope, top_k, max_distance)
        return []

    # ------------------------------------------------------------------
    # L3 可选扩展能力（后台异步小模型自动提炼，默认空实现）
    # ------------------------------------------------------------------
    def schedule_fact_extraction(
        self,
        agent: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
    ) -> bool:
        """非阻塞投递本轮问答到后台异步提炼队列（L1/L2 默认不启用，返回 False）。"""
        _ = (agent, session_id, user_text, assistant_text)
        return False

    def close(self) -> None:
        """释放可选后台线程或连接资源（默认无操作）。"""
        return None
