"""面向 DE / DA 运行时的记忆工具与画像提示词拼装器。

作用:
    1. 将 `MemoryStore` 封装为可直接挂载到进程内 HTTP MCP Server 的两个工具:
       - `search_history`: 只读翻查本地 ODS 对话归档 (`memory_data/logs/*.jsonl`)
       - `update_profile`: 仅限向 `memory_data/profile.md` 末尾安全追加偏好/背景
    2. 构造对话初始化时的「个人长期画像 + 记忆工具使用指引」Prompt 片段。
"""

from typing import Any, Dict, List

from etl_agent.memory.base import MemoryStore


def build_memory_system_prompt_addon(
    memory_store: MemoryStore,
    user_id: str = "default",
) -> str:
    """读取用户画像并拼装长期记忆使用指引，追加到角色 System Prompt 末尾。"""
    profile_text = memory_store.load_profile(user_id=user_id)
    parts: List[str] = [
        "\n\n【长期记忆能力与安全边界】\n"
        "- 当用户提及过去聊过的内容、上次的问题或历史记录时，调用 `search_history` 翻查本地 ODS 归档日志，基于真实记录作答，切勿编造；\n"
        "- 当用户明确表达长期偏好、常用业务背景或要求「记住某事」时，调用 `update_profile` 追加保存到受控画像文件 `profile.md`（仅限该沙箱文件，严禁尝试修改任何其他文件）。"
    ]
    if profile_text:
        parts.append(
            "\n\n【已加载的用户长期画像（请自然遵循其中偏好）】\n"
            + profile_text
        )
    return "".join(parts)


def build_memory_tools(
    memory_store: MemoryStore,
    trace_sink: List[Dict[str, Any]],
    agent_name: str,
) -> List[Any]:
    """构造可挂载到 DE / DA MCP Server 的 `search_history` 与 `update_profile` 工具。"""

    def search_history(
        keyword: str = "",
        date: str = "",
        agent: str = "",
        limit: int = 5,
    ) -> Dict[str, Any]:
        """只读翻查本地历史对话 ODS 归档日志（memory_data/logs/*.jsonl）。

        Args:
            keyword: 可选关键词，多个词用空格分隔（按 AND 匹配）；留空则返回最近对话。
            date: 可选日期分区过滤，格式 YYYY-MM-DD（如 2027-01-01）。
            agent: 可选角色过滤（如 de 或 da）；留空则查全部角色。
            limit: 最多返回条数（1~20，默认 5）。
        """
        try:
            hits = memory_store.search_history(
                keyword=keyword,
                date=date or None,
                agent=agent or None,
                limit=limit,
            )
            res: Dict[str, Any] = {"ok": True, "count": len(hits), "hits": hits}
            summary = f"命中 {len(hits)} 条历史对话（keyword={keyword!r}, date={date!r}）"
        except ValueError as exc:
            res = {"ok": False, "error": str(exc), "hits": []}
            summary = f"参数校验失败: {exc}"

        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "search_history",
                "args": {"keyword": keyword, "date": date, "agent": agent, "limit": limit},
                "ok": bool(res.get("ok")),
                "result_summary": summary,
            }
        )
        print(f"  [{agent_name.upper()} Memory] <<< search_history -> {summary}", flush=True)
        return res

    def update_profile(note: str, category: str = "preference") -> Dict[str, Any]:
        """向受控个人画像文件 memory_data/profile.md 末尾安全追加一条长期偏好或业务背景。

        Args:
            note: 要长期记住的一句话（如“回答优先先给结论并结合数仓类比”）。
            category: 可选分类标签（如 preference / background / project，默认 preference）。
        """
        res = memory_store.append_profile(note=note, category=category)
        if res.get("ok"):
            status = "已存在无需重复写入" if res.get("deduplicated") else "已追加写入 profile.md"
            summary = f"{status}: {res.get('entry', '')}"
        else:
            summary = f"写入被拒绝: {res.get('error', '')}"

        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "update_profile",
                "args": {"note": note, "category": category},
                "ok": bool(res.get("ok")),
                "result_summary": summary,
            }
        )
        print(f"  [{agent_name.upper()} Memory] <<< update_profile -> {summary}", flush=True)
        return res

    return [search_history, update_profile]
