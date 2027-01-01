"""长期记忆统一抽象接口（MemoryStore）。

架构设计（数仓视角）:
    - V1 使用 FileMemoryStore（本地按天 JSONL 明细日志 + profile.md 个人画像）；
    - V2 可平滑扩展 SQLite FTS5 倒排索引与按人隔离画像；
    - V3 可无缝切换至 SQLite + sqlite-vec（Ollama bge-m3 + RRF 混合检索）；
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


class MemoryStore(ABC):
    """三层长期记忆统一存储协议（供 V1 文件 / V2 FTS5 / V3 向量实现复用）。"""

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
