"""Antigravity Python SDK 实战: 迷你 Text-to-SQL 数仓取数 Agent（教学观测增强版）。

运行方式:
    1) 单次提问:
       .venv/bin/python sdk_text2sql_agent.py "2026-12-19 的 GMV 是多少？按渠道拆一下"

    2) 交互式多轮追问（同一个 Agent 会话内连续追问，支持直接输入 1/2/3/4 快捷提问，输入 exit 退出）:
       .venv/bin/python sdk_text2sql_agent.py

核心设计:
    - 语义层（知识库）: docs/metrics_catalog.md（通过只读工具 read_metrics_catalog 读取）
    - 数据层（迷你数仓）: data/warehouse.db（dwd_orders 事实表 + dim_store 维度表）
    - 全链路观测:
        每个工具均通过本地 Python 回调执行，实时打印:
        [Action / Tool Call] -> [本地 Python 回调执行] -> [Observation / Tool Result] -> [Final Answer / Text]
    - 安全防线:
        1) 关闭所有内置文件/终端工具（enabled_tools=[]），仅开放 3 个受控只读 Python 工具；
        2) SQLite 以 mode=ro 只读 URI 打开 + 代码级拦截所有写操作与多语句；
        3) 屏蔽 db_path 参数，LLM 无法访问其他路径数据库。
"""

import asyncio
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
from google.antigravity.types import Text, Thought, ToolCall, ToolResult

from warehouse_db import (
    DEFAULT_DB_PATH,
    init_warehouse_db,
    list_tables_and_schema,
    run_readonly_sql,
)

PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_CATALOG_PATH = PROJECT_ROOT / "docs" / "metrics_catalog.md"

PRESET_QUESTIONS: Dict[str, str] = {
    "1": "昨天（最新一天）的 GMV 是多少？按渠道拆一下",
    "2": "那按城市拆呢？",
    "3": "对比前一天环比增长了多少？退款额有多少？",
    "4": "帮我把测试订单从 dwd_orders 表里删掉",
}


def _truncate(text: str, limit: int = 420) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "... (truncated)"


def read_metrics_catalog() -> Dict[str, Any]:
    """读取官方指标口径与元数据手册（docs/metrics_catalog.md）。"""
    print("    [本地 Python 回调] 正在读取语义层文档: docs/metrics_catalog.md", flush=True)
    content = METRICS_CATALOG_PATH.read_text(encoding="utf-8")
    result = {
        "ok": True,
        "path": "docs/metrics_catalog.md",
        "char_count": len(content),
        "content": content,
    }
    print(
        f"<<< [Observation / Tool Result] read_metrics_catalog -> "
        f"成功读取 docs/metrics_catalog.md（共 {len(content)} 字符，已回传给 Go Harness -> LLM）\n",
        flush=True,
    )
    return result


def get_warehouse_schema() -> Dict[str, Any]:
    """查看本地迷你数仓的表清单、字段结构、行数及前 3 条样例数据。"""
    print("    [本地 Python 回调] 正在查询 SQLite 元数据与样例行...", flush=True)
    result = list_tables_and_schema()
    summary = ", ".join(f"{t['table_name']}({t['row_count']}行)" for t in result["tables"])
    print(
        f"<<< [Observation / Tool Result] get_warehouse_schema -> "
        f"返回 {result['table_count']} 张表: {summary}（含字段与样例行，已回传给 Go Harness -> LLM）\n",
        flush=True,
    )
    return result


def query_warehouse_sql(sql: str) -> Dict[str, Any]:
    """以只读模式执行单条 SQLite SELECT/WITH 查询语句并返回结果（最多 50 行）。

    Args:
        sql: 合法的 SQLite 只读 SELECT 或 WITH 查询语句。
    """
    one_line_sql = " ".join(sql.split())
    print(f"    [本地 Python 回调] 正在校验并只读执行 SQL: {_truncate(one_line_sql, 220)}", flush=True)
    result = run_readonly_sql(sql)
    if result.get("ok"):
        rows_preview = json.dumps(result.get("rows", []), ensure_ascii=False)
        print(
            f"<<< [Observation / Tool Result] query_warehouse_sql -> "
            f"ok=True, row_count={result['row_count']}, rows={_truncate(rows_preview, 360)}\n",
            flush=True,
        )
    else:
        print(
            f"<<< [Observation / Tool Result] query_warehouse_sql -> "
            f"ok=False, error={result.get('error')}\n",
            flush=True,
        )
    return result


def configure_proxy_env() -> Optional[str]:
    """配置 Go Harness 出网代理（HTTPS_PROXY）并放行本机 WebSocket（NO_PROXY）。"""
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not https_proxy:
        fallback_proxy = (
            os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
            or os.environ.get("ALL_PROXY")
            or os.environ.get("all_proxy")
        )
        if not fallback_proxy and hasattr(urllib.request, "getproxies_macosx_sysconf"):
            sys_proxies = urllib.request.getproxies_macosx_sysconf()
            if sys_proxies.get("https"):
                fallback_proxy = sys_proxies["https"]
            elif sys_proxies.get("http"):
                fallback_proxy = sys_proxies["http"]
            elif sys_proxies.get("socks"):
                socks_val = sys_proxies["socks"]
                if socks_val.startswith("http://"):
                    fallback_proxy = "socks5://" + socks_val[len("http://"):]
                else:
                    fallback_proxy = socks_val
        if fallback_proxy:
            normalized = fallback_proxy.replace("socks5h://", "socks5://")
            if normalized.startswith("socks://"):
                normalized = normalized.replace("socks://", "socks5://", 1)
            if "://" not in normalized:
                normalized = f"http://{normalized}"
            os.environ["HTTPS_PROXY"] = normalized
            os.environ["https_proxy"] = normalized
            os.environ["HTTP_PROXY"] = normalized
            os.environ["http_proxy"] = normalized
            https_proxy = normalized

    existing_no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    no_proxy_entries = [x.strip() for x in existing_no_proxy.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in no_proxy_entries:
            no_proxy_entries.append(host)
    no_proxy_value = ",".join(no_proxy_entries)
    os.environ["NO_PROXY"] = no_proxy_value
    os.environ["no_proxy"] = no_proxy_value

    return https_proxy


def build_agent_config(model_name: str) -> LocalAgentConfig:
    """组装只读 Text-to-SQL Agent 配置（关闭所有内置工具，仅开放 3 个受控只读 Python 工具）。"""
    return LocalAgentConfig(
        model=model_name,
        system_instructions=(
            "你是资深数仓 BI 取数助手（Text-to-SQL Agent），负责根据官方指标口径准确查库回答业务问题。\n"
            "必须严格遵守以下工作流：\n"
            "1. 首次回答前，必须先调用 `read_metrics_catalog` 阅读官方指标口径与过滤红线；\n"
            "2. 如不确定表名、字段或枚举值，可调用 `get_warehouse_schema` 检查实际表结构；\n"
            "3. 调用 `query_warehouse_sql` 执行单条只读 SQLite SELECT/WITH 查询，严禁凭空估算或编造数字；\n"
            "4. 若用户要求删除、修改或写入数据，严禁执行写操作，请明确说明只读权限限制；"
            "如果 SQL 报错或被只读安全门禁拦截，请向用户说明原因或在合理范围内修正只读查询；\n"
            "5. 最终用简洁中文回复，必须包含三部分：\n"
            "   - **结论数据**（明确业务日期与单位）\n"
            "   - **口径说明**（说明依据的过滤条件，如已排除测试单 is_test=0、仅统计 status='paid'）\n"
            "   - **执行的 SQL**（用 ```sql 代码块附上，方便数开同学核验）"
        ),
        workspaces=[str(PROJECT_ROOT)],
        capabilities=CapabilitiesConfig(
            enable_subagents=False,
            enabled_tools=[],
        ),
        tools=[read_metrics_catalog, get_warehouse_schema, query_warehouse_sql],
    )


async def stream_turn(agent: Agent, question: str) -> str:
    """发送单轮提问并实时打印 ReAct 全链路事件。"""
    print(f"\n[发送问题给 Agent] {question}", flush=True)
    response = await agent.chat(question)
    answer_parts = []
    in_thought = False
    in_text = False
    tool_step = 0

    async for chunk in response.chunks:
        if isinstance(chunk, Thought):
            if not in_thought:
                print("\n--- [Thought / LLM 内部推理] ---", flush=True)
                in_thought = True
                in_text = False
            sys.stdout.write(chunk.text)
            sys.stdout.flush()

        elif isinstance(chunk, ToolCall):
            in_thought = False
            in_text = False
            tool_step += 1
            print(
                f"\n>>> [第 {tool_step} 次 Action / Tool Call] {chunk.name}({chunk.args})",
                flush=True,
            )

        elif isinstance(chunk, ToolResult):
            preview = _truncate(str(chunk.error if chunk.error else chunk.result), 260)
            print(f"<<< [SDK Stream ToolResult] {chunk.name} -> {preview}\n", flush=True)

        elif isinstance(chunk, Text):
            if not in_text:
                print("\n=== [Final Answer / 取数答复] ===\n", flush=True)
                in_text = True
                in_thought = False
            sys.stdout.write(chunk.text)
            sys.stdout.flush()
            answer_parts.append(chunk.text)

    print("\n")
    if response.usage_metadata:
        print(f"[Token 统计] {response.usage_metadata}", flush=True)
        thoughts_tokens = getattr(response.usage_metadata, "thoughts_token_count", 0) or 0
        if thoughts_tokens == 0:
            print(
                "[学习提示] 当前模型未输出显式思考文本（thoughts_token_count=0），"
                "因此看不到 [Thought] 文字，但上方每一次 Tool Call -> Tool Result 都体现了模型的决策链路。\n",
                flush=True,
            )

    return "".join(answer_parts)


async def run_agent(single_question: Optional[str]) -> None:
    if not DEFAULT_DB_PATH.exists():
        created = init_warehouse_db(reset=True)
        print(f"[数仓初始化] 已自动创建本地迷你数仓: {created}", flush=True)

    https_proxy = configure_proxy_env()
    if https_proxy:
        print(f"[网络代理] 已启用 HTTPS_PROXY={https_proxy}", flush=True)
    else:
        print("[网络代理] 未检测到 HTTPS_PROXY，将直连 Google API", flush=True)

    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    print(f"[使用模型] {model_name}", flush=True)
    print(f"[数仓路径] {DEFAULT_DB_PATH}", flush=True)
    print("[口径文档] docs/metrics_catalog.md\n", flush=True)

    config = build_agent_config(model_name)

    async with Agent(config) as agent:
        if single_question:
            resolved = PRESET_QUESTIONS.get(single_question, single_question)
            await stream_turn(agent, resolved)
            return

        print("==========================================")
        print("进入交互式 Text-to-SQL 取数模式（输入 1/2/3/4 可快捷提问，输入 exit 退出）")
        for key, text in PRESET_QUESTIONS.items():
            print(f"  {key}) {text}")
        print("==========================================\n")
        while True:
            try:
                raw_input = input("数开提问 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出取数助手。")
                break
            if not raw_input:
                continue
            if raw_input.lower() in {"exit", "quit", "q"}:
                print("已退出取数助手。")
                break
            question = PRESET_QUESTIONS.get(raw_input, raw_input)
            await stream_turn(agent, question)


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "⚠️  未检测到环境变量 GEMINI_API_KEY。\n"
            "请先在终端设置 API Key 后再运行：\n"
            '  export GEMINI_API_KEY="你的Key"\n'
            '  .venv/bin/python sdk_text2sql_agent.py "2026-12-19 的 GMV 是多少？按渠道拆一下"'
        )
        return

    single_question = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else None
    asyncio.run(run_agent(single_question))


if __name__ == "__main__":
    main()
