"""不可变旁路身份上下文（RunContext）。

生产安全底线：
    - user_id / session_id / channel / roles 等身份信息必须由网关/调用入口构造并冻结，
      严禁在 Tool ArgsSchema 中暴露给大模型自行填写，防止越权访问或并发串租户。
    - 保持 Python 3.9 兼容（使用 stdlib frozen dataclass）。
"""

from dataclasses import dataclass, field
from typing import Tuple
import uuid


@dataclass(frozen=True)
class RunContext:
    """单次 Agent 请求的不可变旁路身份与追踪上下文。"""

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    session_id: str = "default"
    user_id: str = "local_user"
    channel: str = "http"
    roles: Tuple[str, ...] = ("readonly",)
    dry_run: bool = False

    def with_session(self, session_id: str) -> "RunContext":
        """返回替换 session_id 后的新不可变上下文副本。"""
        return RunContext(
            trace_id=self.trace_id,
            session_id=session_id,
            user_id=self.user_id,
            channel=self.channel,
            roles=self.roles,
            dry_run=self.dry_run,
        )
