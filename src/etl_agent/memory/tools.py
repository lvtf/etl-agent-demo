"""面向 DE / DA 运行时的记忆工具、画像提示词与 L2 预召回上下文拼装器。

作用:
    1. 将 `MemoryStore` 封装为可直接挂载到进程内 HTTP MCP Server 的工具:
       - L1 工具:
         - `search_history`: 只读翻查本地 ODS 对话归档 (`memory_data/logs/*.jsonl`)
         - `update_profile`: 仅限向 `memory_data/profile.md` 末尾安全追加偏好/背景
       - L2 扩展工具（当启用 `HybridMemoryStore` 时自动挂载）:
         - `search_memories`: 语义 + 关键词混合主动检索 (`sqlite-vec + FTS5 + RRF`)
         - `save_memory`: 显式沉淀一条原子事实/业务口径/排错经验（带余弦去重）
    2. 构造对话初始化时的「个人长期画像 + 记忆工具使用指引」Prompt 片段；
    3. 构造每轮对话前的「L2 自动预召回记忆」轻量参考块。
"""

from typing import Any, Dict, List

from etl_agent.memory.base import MemoryStore


def build_memory_system_prompt_addon(
    memory_store: MemoryStore,
    user_id: str = "default",
) -> str:
    """读取用户画像并拼装长期记忆使用指引，追加到角色 System Prompt 末尾。"""
    profile_text = memory_store.load_profile(user_id=user_id)
    l2_lines = ""
    if memory_store.supports_semantic_memory():
        l2_lines = (
            "- 每轮对话前系统会自动附带高相关的「语义预召回记忆」供参考；若信息不足，可主动调用 `search_memories` 按语义扩大检索；\n"
            "- 当用户交代重要的业务口径、表结构踩坑点或排错结论并希望以后跨问法也能想起时，可调用 `save_memory` 沉淀为原子事实卡片；\n"
        )

    parts: List[str] = [
        "\n\n【长期记忆能力与安全边界】\n"
        + l2_lines
        + "- 当用户提及过去聊过的内容、上次的问题或历史记录时，调用 `search_history` 翻查本地 ODS 归档日志，基于真实记录作答，切勿编造；\n"
        "- 当用户明确表达长期偏好、常用业务背景或要求「记住某事」时，调用 `update_profile` 追加保存到受控画像文件 `profile.md`（仅限该沙箱文件，严禁尝试修改任何其他文件）。"
    ]
    if profile_text:
        parts.append(
            "\n\n【已加载的用户长期画像（请自然遵循其中偏好）】\n"
            + profile_text
        )
    return "".join(parts)


def format_recalled_memories_block(memories: List[Dict[str, Any]]) -> str:
    """将 L2 对话前自动预召回的记忆条目格式化为紧凑参考块。"""
    if not memories:
        return ""
    lines = ["【系统自动召回的长期记忆参考（按语义+关键词混合相关性排序，仅供参考，实时数字仍以查库为准）】"]
    for idx, item in enumerate(memories, start=1):
        cat = item.get("category", "fact")
        scope = item.get("scope", "global")
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"{idx}. [{cat}/{scope}] {content}")
    return "\n".join(lines) if len(lines) > 1 else ""


def build_memory_tools(
    memory_store: MemoryStore,
    trace_sink: List[Dict[str, Any]],
    agent_name: str,
) -> List[Any]:
    """构造可挂载到 DE / DA MCP Server 的记忆工具（L1 2 个，L2 自动追加 2 个）。"""
    default_scope = agent_name.strip().lower() if agent_name.strip().lower() in ("de", "da") else "global"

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

    tools: List[Any] = [search_history, update_profile]
    if not memory_store.supports_semantic_memory():
        return tools

    def search_memories(
        query: str,
        scope: str = "",
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """按语义向量 + 关键词混合检索本地 L2 长期记忆库（sqlite-vec + FTS5 + RRF）。

        Args:
            query: 自然语言查询或业务关键词（支持跨词语义召回，如用“交易额”搜“GMV”）。
            scope: 可选业务域过滤（de / da / global / all，默认当前角色 + global）。
            top_k: 最多返回条数（1~20，默认 5）。
        """
        effective_scope = scope.strip().lower() if scope else default_scope
        hits = memory_store.recall_memories(
            query=query,
            scope=effective_scope,
            top_k=top_k,
        )
        mode = hits[0]["retrieval_mode"] if hits else "hybrid"
        summary = f"混合检索命中 {len(hits)} 条语义记忆（mode={mode}, scope={effective_scope}）"
        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "search_memories",
                "args": {"query": query, "scope": effective_scope, "top_k": top_k},
                "ok": True,
                "result_summary": summary,
            }
        )
        print(f"  [{agent_name.upper()} Memory] <<< search_memories -> {summary}", flush=True)
        return {"ok": True, "count": len(hits), "hits": hits}

    def save_memory(
        content: str,
        category: str = "fact",
        scope: str = "",
        importance: int = 3,
    ) -> Dict[str, Any]:
        """将一条高价值原子事实、业务口径或排错经验写入本地 L2 记忆库（自动向量化并去重）。

        Args:
            content: 精炼的一句话事实（例如“官方成交净 GMV 需排除 is_test = 1 的内部测试单”）。
            category: 分类标签（metric / pitfall / preference / project / fact，默认 fact）。
            scope: 业务域（de / da / global，默认归属当前角色）。
            importance: 重要度 1~5（默认 3）。
        """
        effective_scope = scope.strip().lower() if scope else default_scope
        res = memory_store.save_memory_fact(
            content=content,
            scope=effective_scope,
            category=category,
            importance=importance,
            source_agent=default_scope,
        )
        if res.get("ok"):
            if res.get("deduplicated"):
                summary = f"语义/精确去重命中已有记忆 #{res.get('fact_id')}"
            else:
                vec_flag = "含向量" if res.get("vector_indexed") else "仅FTS5"
                summary = f"已入库记忆 #{res.get('fact_id')} ({vec_flag}, scope={effective_scope})"
        else:
            summary = f"入库失败: {res.get('error', '')}"

        trace_sink.append(
            {
                "step": len(trace_sink) + 1,
                "tool": "save_memory",
                "args": {"content": content, "category": category, "scope": effective_scope, "importance": importance},
                "ok": bool(res.get("ok")),
                "result_summary": summary,
            }
        )
        print(f"  [{agent_name.upper()} Memory] <<< save_memory -> {summary}", flush=True)
        return res

    tools.extend([search_memories, save_memory])
    return tools
