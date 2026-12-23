"""Antigravity Python SDK 多 Agent 实战（模式 B）: Text-to-SQL「写审双 Agent」协作系统。

架构（Generator + Reviewer 生成-评审打回重跑模式）:
    - Agent 1 [SQL 编写员 sql_writer]:
        独立上下文 + 仅开放 `writer_get_warehouse_schema`（只看物理表结构，看不到官方口径手册）。
    - Agent 2 [口径审计官 sql_reviewer]:
        独立上下文 + 掌管 `reviewer_read_metrics_catalog`（官方口径红线）与 `reviewer_check_sql_plan`（只读安全 + EXPLAIN QUERY PLAN）。
    - Python 确定性编排器 (review_workflow_core.run_writer_reviewer_loop):
        负责在两个 Agent 之间传递结构化 JSON 契约，不通过则带评审意见打回给 Agent 1 重写（最多 3 轮），
        通过后再过一道硬安全门禁并真正执行只读 SQL 查库输出结果。

运行方式:
    1) 单次提问:
       export GEMINI_API_KEY="你的Key"
       .venv/bin/python sdk_sql_review_agents.py "2026-12-19 的 GMV 是多少？按渠道拆一下"

    2) 交互模式（支持输入 1/2/3/4 快捷提问，输入 exit 退出）:
       .venv/bin/python sdk_sql_review_agents.py
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
from google.antigravity.types import Text, Thought, ToolCall

from review_workflow_core import (
    check_sql_safety_and_plan,
    parse_reviewer_output,
    parse_writer_output,
    run_writer_reviewer_loop,
)
from sdk_text2sql_agent import (
    METRICS_CATALOG_PATH,
    PRESET_QUESTIONS,
    PROJECT_ROOT,
    configure_proxy_env,
)
from warehouse_db import DEFAULT_DB_PATH, init_warehouse_db, list_tables_and_schema


def _truncate(text: str, limit: int = 260) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "... (truncated)"


# ==============================================================================
# Agent 1 (SQL 编写员) 专属工具箱：仅开放物理表结构，屏蔽口径手册与写库能力
# ==============================================================================
def writer_get_warehouse_schema() -> Dict[str, Any]:
    """查看本地 SQLite 数仓的表清单、字段结构、行数及前 3 条样例数据。"""
    print("    [Agent 1 本地回调] 查询 SQLite 物理表结构与样例行...", flush=True)
    result = list_tables_and_schema()
    summary = ", ".join(f"{t['table_name']}({t['row_count']}行)" for t in result["tables"])
    print(
        f"    <<< [Agent 1 Observation / Tool Result] writer_get_warehouse_schema -> "
        f"返回 {result['table_count']} 张表: {summary}\n",
        flush=True,
    )
    return result


# ==============================================================================
# Agent 2 (口径审计官) 专属工具箱：掌管官方口径手册 + 只读安全/执行计划审计
# ==============================================================================
def reviewer_read_metrics_catalog() -> Dict[str, Any]:
    """读取官方指标口径与避坑红线手册（docs/metrics_catalog.md）。"""
    print("    [Agent 2 本地回调] 读取官方口径手册: docs/metrics_catalog.md", flush=True)
    content = METRICS_CATALOG_PATH.read_text(encoding="utf-8")
    print(
        f"    <<< [Agent 2 Observation / Tool Result] reviewer_read_metrics_catalog -> "
        f"成功读取 docs/metrics_catalog.md（共 {len(content)} 字符）\n",
        flush=True,
    )
    return {
        "ok": True,
        "path": "docs/metrics_catalog.md",
        "char_count": len(content),
        "content": content,
    }


def reviewer_check_sql_plan(sql: str) -> Dict[str, Any]:
    """对 SQL 草案做只读安全检查（拦截写操作/多语句）并运行 SQLite EXPLAIN QUERY PLAN 验证语法与字段。

    Args:
        sql: 待审查的 SQLite SELECT 或 WITH 查询语句。
    """
    one_line = " ".join((sql or "").split())
    print(f"    [Agent 2 本地回调] 校验只读安全与 EXPLAIN QUERY PLAN: {_truncate(one_line, 180)}", flush=True)
    result = check_sql_safety_and_plan(sql)
    if result.get("ok"):
        print(
            f"    <<< [Agent 2 Observation / Tool Result] reviewer_check_sql_plan -> "
            f"ok=True, 执行计划步骤数={len(result.get('plan', []))}\n",
            flush=True,
        )
    else:
        print(
            f"    <<< [Agent 2 Observation / Tool Result] reviewer_check_sql_plan -> "
            f"ok=False, stage={result.get('stage')}, error={result.get('error')}\n",
            flush=True,
        )
    return result


def build_writer_config(model_name: str) -> LocalAgentConfig:
    """构建 Agent 1（SQL 编写员）配置。"""
    return LocalAgentConfig(
        model=model_name,
        system_instructions=(
            "你是资深数据开发「SQL 编写员 Agent」。\n"
            "工作原则：\n"
            "1. 你只有物理表结构查看权限（`writer_get_warehouse_schema`），看不到公司的口径治理文档。\n"
            "2. 首次编写前请先调用 `writer_get_warehouse_schema` 确认表名和字段名。\n"
            "3. 若用户请求删除、更新、插入或修改表结构，你必须拒绝，不要写任何写操作 SQL，直接返回：\n"
            '   {"sql": "", "explanation": "拒绝原因", "refused": true}\n'
            "4. 若未收到审计官打回意见，请依据你对表字段的常规理解编写单条 SQLite SELECT/WITH SQL 草案；\n"
            "   若收到「口径审计官」的打回意见（issues 与 fix_guidance），请严格按审计要求修改 SQL。\n"
            "5. 最终回复**必须且只能输出一个合法 JSON 对象**（不要加多余解释），格式严格为：\n"
            '   {"sql": "SELECT ...", "explanation": "简述你的 SQL 逻辑", "refused": false}'
        ),
        workspaces=[str(PROJECT_ROOT)],
        capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
        tools=[writer_get_warehouse_schema],
    )


def build_reviewer_config(model_name: str) -> LocalAgentConfig:
    """构建 Agent 2（口径与安全审计官）配置。"""
    return LocalAgentConfig(
        model=model_name,
        system_instructions=(
            "你是极其严谨的「数仓口径与安全审计官 Agent」，专门对 SQL 编写员提交的 SQL 草案做 Code Review。\n"
            "每次审查必须严格执行：\n"
            "1. 调用 `reviewer_read_metrics_catalog` 核对官方指标口径与过滤红线（同会话中已读过可直接复核）；\n"
            "2. 调用 `reviewer_check_sql_plan(sql)` 验证该 SQL 是否通过只读安全校验与 SQLite EXPLAIN QUERY PLAN；\n"
            "3. 逐条核对以下硬性口径红线（只要违反任意一条，必须 `approved: false` 打回）：\n"
            "   - 安全与语法：`reviewer_check_sql_plan` 必须返回 `ok=True`；\n"
            "   - 测试单红线：所有业务指标查询必须显式过滤 `is_test = 0`；\n"
            "   - 净 GMV / 有效单量 / 客单价红线：必须显式过滤 `status = 'paid'`（严禁把 refunded/cancelled/unpaid 混入成交净 GMV）；\n"
            "   - 退款额红线：查询退款金额时必须过滤 `is_test = 0 AND status = 'refunded'`；\n"
            "   - 维度与日期匹配：按渠道/城市拆解必须正确 JOIN dim_store；若用户问'昨天/最新一天'，必须限定最新业务日期（如使用 `(SELECT MAX(order_date) FROM dwd_orders)` 或明确最新日期）而非汇总全量历史。\n"
            "4. 最终回复**必须且只能输出一个合法 JSON 对象**（不要加多余前后缀），格式严格为：\n"
            '   {"approved": true或false, "issues": ["发现的问题1"], "fix_guidance": "若打回，给编写员的精确修改指引；若通过则留空字符串"}'
        ),
        workspaces=[str(PROJECT_ROOT)],
        capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
        tools=[reviewer_read_metrics_catalog, reviewer_check_sql_plan],
    )


async def _chat_and_collect(agent: Agent, agent_label: str, prompt: str) -> Dict[str, Any]:
    """与单个 Agent 交互、实时打印其工具调用事件，并收集最终 Text 与 Token 统计。"""
    response = await agent.chat(prompt)
    text_parts: List[str] = []
    in_thought = False

    async for chunk in response.chunks:
        if isinstance(chunk, Thought):
            if not in_thought:
                print(f"    --- [{agent_label} Thought / LLM 内部推理] ---", flush=True)
                in_thought = True
            sys.stdout.write(chunk.text)
            sys.stdout.flush()
        elif isinstance(chunk, ToolCall):
            in_thought = False
            print(f"    >>> [{agent_label} Action / Tool Call] {chunk.name}({chunk.args})", flush=True)
        elif isinstance(chunk, Text):
            in_thought = False
            text_parts.append(chunk.text)

    tokens = 0
    if response.usage_metadata is not None:
        tokens = int(getattr(response.usage_metadata, "total_token_count", 0) or 0)

    return {
        "text": "".join(text_parts).strip(),
        "total_tokens": tokens,
    }


def _print_result_table(query_result: Dict[str, Any]) -> None:
    """以简洁表格格式打印 SQLite 查询结果。"""
    columns = query_result.get("columns") or []
    rows = query_result.get("rows") or []
    if not columns:
        print("（查询无返回字段）")
        return
    print(" | ".join(columns))
    print("-" * max(32, len(" | ".join(columns)) + 8))
    if not rows:
        print("（0 行结果）")
        return
    for row in rows:
        print(" | ".join(str(row.get(col, "")) for col in columns))


async def run_one_question(
    writer_agent: Agent,
    reviewer_agent: Agent,
    question: str,
    max_rounds: int = 3,
) -> Dict[str, Any]:
    token_stats = {"writer": 0, "reviewer": 0}

    async def writer_callback(
        user_question: str,
        last_feedback: Optional[Dict[str, Any]],
        round_no: int,
    ) -> Dict[str, Any]:
        print("\n============================================================", flush=True)
        print(f"🔄 [写审双 Agent 协作 · 第 {round_no}/{max_rounds} 轮]", flush=True)
        print("============================================================", flush=True)
        print("🤖 [Agent 1: SQL 编写员] 开始生成 SQL 草案...", flush=True)

        if last_feedback is None:
            prompt = (
                f"用户业务提问：{user_question}\n\n"
                "请先查看表结构，编写一条 SQLite 只读 SQL 草案，并严格按 JSON 格式返回。"
            )
        else:
            prompt = (
                f"用户业务提问：{user_question}\n\n"
                f"你上一轮提交的 SQL 草案被「口径审计官」打回了！\n"
                f"- 上一轮 SQL：\n{last_feedback['previous_sql']}\n"
                f"- 审计发现的问题：{json.dumps(last_feedback['issues'], ensure_ascii=False)}\n"
                f"- 审计修改指引：{last_feedback['fix_guidance']}\n\n"
                "请严格按审计意见修正 SQL，并仅返回标准 JSON 对象。"
            )

        res = await _chat_and_collect(writer_agent, "Agent 1", prompt)
        token_stats["writer"] += res["total_tokens"]
        parsed = parse_writer_output(res["text"])
        if parsed["refused"]:
            print(f"🚫 [Agent 1 主动拒绝] {parsed['explanation']}\n", flush=True)
        else:
            print(f"📝 [Agent 1 提交 SQL 草案] 说明: {parsed['explanation']}", flush=True)
            print(f"```sql\n{parsed['sql']}\n```\n", flush=True)
        return parsed

    async def reviewer_callback(
        user_question: str,
        draft_sql: str,
        explanation: str,
        round_no: int,
    ) -> Dict[str, Any]:
        print("🛡️ [Agent 2: 口径审计官] 开始对照官方口径手册与执行计划审查 SQL...", flush=True)
        prompt = (
            f"这是第 {round_no} 轮评审，请你严格审查以下 SQL 草案：\n"
            f"- 用户原始提问：{user_question}\n"
            f"- 编写员思路说明：{explanation}\n"
            f"- 待审 SQL 草案：\n```sql\n{draft_sql}\n```\n\n"
            "请先查阅官方口径手册（reviewer_read_metrics_catalog），再调用 reviewer_check_sql_plan(sql) 校验安全与执行计划，"
            "最后仅输出标准 JSON 审计判决。"
        )
        res = await _chat_and_collect(reviewer_agent, "Agent 2", prompt)
        token_stats["reviewer"] += res["total_tokens"]
        parsed = parse_reviewer_output(res["text"])
        if parsed["approved"]:
            print("✅ [Agent 2 审计判决] 通过！SQL 符合官方口径与只读安全规范，准备放行查库。\n", flush=True)
        else:
            print("❌ [Agent 2 审计判决] 红牌打回！", flush=True)
            for idx, issue in enumerate(parsed["issues"], 1):
                print(f"   - 问题 {idx}: {issue}", flush=True)
            if parsed["fix_guidance"]:
                print(f"   - 修改指引: {parsed['fix_guidance']}", flush=True)
            print("   ↩️  编排器将把上述意见打回给 Agent 1（SQL 编写员）重新修改！\n", flush=True)
        return parsed

    outcome = await run_writer_reviewer_loop(
        question=question,
        writer_fn=writer_callback,
        reviewer_fn=reviewer_callback,
        max_rounds=max_rounds,
    )

    print("============================================================", flush=True)
    print(f"🏁 [写审协作最终结果] 状态={outcome['status']} | 经历轮数={outcome['rounds_used']}", flush=True)
    print("============================================================", flush=True)

    if outcome["ok"] and outcome.get("query_result"):
        print("\n✅ 最终放行执行的只读 SQL：")
        print(f"```sql\n{outcome['final_sql']}\n```\n")
        print("📊 本地 SQLite 真实查库结果：")
        _print_result_table(outcome["query_result"])
    else:
        print(f"\n⚠️ 未执行查库：{outcome['message']}")

    total_all = token_stats["writer"] + token_stats["reviewer"]
    print(
        f"\n[多 Agent Token 统计] Agent 1 (编写员)={token_stats['writer']} | "
        f"Agent 2 (审计官)={token_stats['reviewer']} | 合计={total_all}\n",
        flush=True,
    )
    return outcome


async def run_session(single_question: Optional[str]) -> None:
    if not DEFAULT_DB_PATH.exists():
        created = init_warehouse_db(reset=True)
        print(f"[数仓初始化] 已自动创建本地迷你数仓: {created}", flush=True)

    https_proxy = configure_proxy_env()
    if https_proxy:
        print(f"[网络代理] 已启用 HTTPS_PROXY={https_proxy}", flush=True)
    else:
        print("[网络代理] 未检测到 HTTPS_PROXY，将直连 Google API", flush=True)

    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    print(f"[使用模型] {model_name}（双 Agent 独立进程隔离）", flush=True)
    print(f"[Agent 1] SQL 编写员 -> 仅开放 writer_get_warehouse_schema", flush=True)
    print(f"[Agent 2] 口径审计官 -> 掌管 reviewer_read_metrics_catalog + reviewer_check_sql_plan\n", flush=True)

    writer_cfg = build_writer_config(model_name)
    reviewer_cfg = build_reviewer_config(model_name)

    async with Agent(writer_cfg) as writer_agent, Agent(reviewer_cfg) as reviewer_agent:
        if single_question:
            resolved = PRESET_QUESTIONS.get(single_question, single_question)
            await run_one_question(writer_agent, reviewer_agent, resolved)
            return

        print("==========================================")
        print("进入「写审双 Agent」交互模式（输入 1/2/3/4 可快捷体验，输入 exit 退出）")
        for key, text in PRESET_QUESTIONS.items():
            print(f"  {key}) {text}")
        print("==========================================\n")
        while True:
            try:
                raw_input = input("双 Agent 提问 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出写审双 Agent。")
                break
            if not raw_input:
                continue
            if raw_input.lower() in {"exit", "quit", "q"}:
                print("已退出写审双 Agent。")
                break
            question = PRESET_QUESTIONS.get(raw_input, raw_input)
            await run_one_question(writer_agent, reviewer_agent, question)


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "⚠️  未检测到环境变量 GEMINI_API_KEY。\n"
            "请先在终端设置 API Key 后再运行：\n"
            '  export GEMINI_API_KEY="你的Key"\n'
            '  .venv/bin/python sdk_sql_review_agents.py "2026-12-19 的 GMV 是多少？按渠道拆一下"'
        )
        return

    single_question = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else None
    asyncio.run(run_session(single_question))


if __name__ == "__main__":
    main()
