"""Antigravity Python SDK Demo: 数仓 ETL 数据质量告警 + 自动排障值班脚本。

运行方式:
    .venv/bin/python sdk_etl_monitor.py

演示要点:
    1. 传统确定性 Python 质检：数据正常时不调用 AI，仅在脏数据占比超阈值时自动拉起 Agent；
    2. 最小权限隔离：通过 workspaces 与 enabled_tools 将 Agent 限制为只读模式；
    3. 自定义 Python 工具：把本地函数 inspect_dirty_rows 注册进 Agent 工具箱；
    4. 实时观测 ReAct 闭环：监听 Thought -> ToolCall -> ToolResult -> Text 流式输出；
    5. 结果接入业务动作：将诊断报告自动落盘到 reports/alert_report.md（生产环境可替换为飞书/钉钉告警）。
"""

import asyncio
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from google.antigravity import Agent, BuiltinTools, CapabilitiesConfig, LocalAgentConfig
from google.antigravity.types import Text, Thought, ToolCall, ToolResult

from clean_orders import clean_orders, load_csv, summarize_daily_gmv

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_orders.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "alert_report.md"
DIRTY_RATE_THRESHOLD = 0.30  # 脏数据占比超过 30% 触发自动排障告警


def inspect_dirty_rows(csv_path: str) -> Dict[str, Any]:
    """检查指定 CSV 文件中被 clean_orders 过滤掉的异常订单明细。

    Args:
        csv_path: CSV 文件路径（相对项目根目录或绝对路径）。
    """
    path = Path(csv_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    raw_rows = load_csv(path)
    cleaned_rows = clean_orders(raw_rows)
    valid_ids = {str(r["order_id"]) for r in cleaned_rows}
    dirty_rows: List[Dict[str, str]] = [
        row for row in raw_rows if row.get("order_id", "").strip() not in valid_ids
    ]
    return {
        "csv_path": str(path),
        "total_rows": len(raw_rows),
        "valid_rows": len(cleaned_rows),
        "dirty_rows_count": len(dirty_rows),
        "dirty_rows": dirty_rows,
    }


async def run_alert_diagnosis(alert_summary: str) -> str:
    """拉起只读 Agent，自动排查 ETL 异常并输出诊断报告。"""
    # 1) Go harness 只读取环境变量 HTTPS_PROXY/HTTP_PROXY，不会自动读取 macOS 系统代理设置；
    # 注意：必须直接调用 getproxies_macosx_sysconf()，否则在设置 NO_PROXY 后 urllib.request.getproxies() 会短路跳过系统代理。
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

    # 2) 确保本机 SDK 与 harness 间的 localhost WebSocket 不走代理
    existing_no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    no_proxy_entries = [x.strip() for x in existing_no_proxy.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in no_proxy_entries:
            no_proxy_entries.append(host)
    no_proxy_value = ",".join(no_proxy_entries)
    os.environ["NO_PROXY"] = no_proxy_value
    os.environ["no_proxy"] = no_proxy_value

    if https_proxy:
        print(f"[网络代理] 已为 Agent 启用 HTTPS_PROXY={https_proxy}", flush=True)
    else:
        print(
            "[网络代理] 未检测到 HTTPS_PROXY，将直连 Google API（如遇超时，请先 export HTTPS_PROXY=http://127.0.0.1:<你的代理端口>）",
            flush=True,
        )

    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    print(f"[使用模型] {model_name}", flush=True)

    config = LocalAgentConfig(
        model=model_name,
        system_instructions=(
            "你是资深数据开发值班工程师，负责排查 ETL 质量告警。"
            "你只有只读权限，严禁修改任何文件。"
            "请先调用工具检查源码和脏数据明细，再用简洁中文输出诊断报告，包含："
            "1) 告警定性；2) 脏数据具体分布与根因；3) 给数开同学的排查与处理建议。"
        ),
        workspaces=[str(PROJECT_ROOT)],
        capabilities=CapabilitiesConfig(
            enable_subagents=False,
            enabled_tools=[BuiltinTools.VIEW_FILE, BuiltinTools.LIST_DIR],
        ),
        tools=[inspect_dirty_rows],
    )

    prompt = (
        f"ETL 每日订单清洗任务触发数据质量告警：\n{alert_summary}\n\n"
        f"请你使用 inspect_dirty_rows 工具检查 `data/sample_orders.csv` 的脏数据明细，"
        f"并结合 `clean_orders.py` 的清洗规则，输出一份值班排障诊断报告。"
    )

    report_parts: List[str] = []
    in_thought = False
    in_text = False

    async with Agent(config) as agent:
        response = await agent.chat(prompt)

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
                print(f"\n\n>>> [Action / Tool Call] {chunk.name}({chunk.args})", flush=True)

            elif isinstance(chunk, ToolResult):
                preview = str(chunk.error if chunk.error else chunk.result)
                if len(preview) > 220:
                    preview = preview[:220] + "... (truncated)"
                print(f"<<< [Observation / Tool Result] {chunk.name} -> {preview}\n", flush=True)

            elif isinstance(chunk, Text):
                if not in_text:
                    print("\n=== [最终值班诊断报告] ===\n", flush=True)
                    in_text = True
                    in_thought = False
                sys.stdout.write(chunk.text)
                sys.stdout.flush()
                report_parts.append(chunk.text)

        print("\n")
        if response.usage_metadata:
            print(f"[Token 统计] {response.usage_metadata}")

    return "".join(report_parts)


def main() -> None:
    print("==========================================")
    print("[1/3] 执行 ETL 清洗与数据质量规则检查...")
    print("==========================================")
    raw_rows = load_csv(SAMPLE_CSV)
    cleaned_rows = clean_orders(raw_rows)
    daily_gmv = summarize_daily_gmv(cleaned_rows)

    total = len(raw_rows)
    valid = len(cleaned_rows)
    dirty = total - valid
    dirty_rate = (dirty / total) if total > 0 else 0.0

    print(f"总记录数: {total} | 有效记录数: {valid} | 异常过滤数: {dirty} | 异常占比: {dirty_rate:.1%}")
    print(f"按日 GMV 汇总: {daily_gmv}")

    if dirty_rate <= DIRTY_RATE_THRESHOLD:
        print(f"✅ 异常占比 <= {DIRTY_RATE_THRESHOLD:.0%}，数据质量正常，无需拉起 AI Agent。")
        return

    alert_summary = (
        f"- 任务名称: daily_orders_etl\n"
        f"- 样例文件: data/sample_orders.csv\n"
        f"- 总记录数: {total}, 有效记录: {valid}, 过滤异常: {dirty}（占比 {dirty_rate:.1%}，超过阈值 {DIRTY_RATE_THRESHOLD:.0%}）\n"
        f"- 当前 GMV 汇总: {daily_gmv}"
    )

    print("\n==========================================")
    print("[2/3] 🚨 触发质量告警！自动通过 Python SDK 拉起只读值班 Agent...")
    print("==========================================")
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "⚠️  未检测到环境变量 GEMINI_API_KEY。\n"
            "请先在 Google AI Studio (https://aistudio.google.com/apikey) 免费获取一个 Gemini API Key，\n"
            "然后在终端执行：\n"
            "  export GEMINI_API_KEY=\"你的Key\"\n"
            "  .venv/bin/python sdk_etl_monitor.py"
        )
        return
    report_md = asyncio.run(run_alert_diagnosis(alert_summary))

    print("==========================================")
    print("[3/3] 将诊断报告落盘（生产环境此处可换成飞书/钉钉 Webhook）...")
    print("==========================================")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = f"# ETL 数据质量告警自动排障报告\n\n- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    REPORT_PATH.write_text(header + report_md, encoding="utf-8")
    print(f"✅ 诊断报告已保存到: {REPORT_PATH}")


if __name__ == "__main__":
    main()
