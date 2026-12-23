"""Text-to-SQL 写审双 Agent（Generator + Reviewer）核心编排状态机与审计工具模块。

纯标准库实现（兼容 Python 3.9+，零第三方依赖），职责:
    1. check_sql_safety_and_plan(sql): 给「口径审计官 Agent」使用的只读工具，
       先做写操作/多语句安全拦截，再在 SQLite mode=ro 下跑 EXPLAIN QUERY PLAN 验证表名、字段与语法无误；
    2. extract_json_object / parse_writer_output / parse_reviewer_output:
       从 LLM 文本中稳健解析结构化 JSON 契约（SQL 草案与审计判决）；
    3. run_writer_reviewer_loop(...):
       确定性多 Agent 编排状态机：
       Agent 1 (写 SQL) -> Agent 2 (审口径与安全) -> [不通过则带意见打回重跑，最多 max_rounds 轮]
       -> [通过后二次安全门禁校验 -> 真正执行只读 SQL 查库]。
"""

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from warehouse_db import (
    DEFAULT_DB_PATH,
    _connect_readonly,
    run_readonly_sql,
    validate_readonly_sql,
)

_CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def check_sql_safety_and_plan(sql: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """校验 SQL 只读安全性并在只读 SQLite 上运行 EXPLAIN QUERY PLAN 验证语法与字段存在性。

    Args:
        sql: 待审查的 SQLite SELECT 或 WITH 查询语句。
        db_path: 可选数据库路径，默认使用项目内置的 data/warehouse.db。
    """
    try:
        safe_sql = validate_readonly_sql(sql)
    except ValueError as exc:
        return {
            "ok": False,
            "stage": "safety_check",
            "error": str(exc),
            "checked_sql": sql,
        }

    target_path = Path(db_path).resolve() if db_path else DEFAULT_DB_PATH
    conn = _connect_readonly(target_path)
    try:
        cur = conn.cursor()
        plan_rows = [
            dict(r) for r in cur.execute(f"EXPLAIN QUERY PLAN {safe_sql}").fetchall()
        ]
        return {
            "ok": True,
            "stage": "explain_query_plan",
            "checked_sql": safe_sql,
            "plan": plan_rows,
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "stage": "syntax_or_schema_check",
            "error": f"SQLite 语法或字段校验失败: {exc}",
            "checked_sql": safe_sql,
        }
    finally:
        conn.close()


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """从大模型答复文本中稳健提取第一个合法 JSON 对象（兼容 Markdown 代码块包裹）。"""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("模型输出为空，无法解析 JSON。")

    candidates: List[str] = []
    for match in _CODE_FENCE_PATTERN.finditer(raw_text):
        candidates.append(match.group(1).strip())
    candidates.append(raw_text.strip())

    # 额外尝试截取最外层 { ... } 片段
    first_brace = raw_text.find("{")
    last_brace = raw_text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(raw_text[first_brace : last_brace + 1].strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise ValueError(f"无法从模型输出中解析合法 JSON 对象，原始片段: {raw_text[:200]}")


def parse_writer_output(raw_text: str) -> Dict[str, Any]:
    """解析 SQL 编写 Agent 的结构化 JSON 输出。"""
    data = extract_json_object(raw_text)
    sql = str(data.get("sql") or "").strip()
    explanation = str(data.get("explanation") or "").strip()
    refused = bool(data.get("refused", False))
    if not sql and not refused:
        raise ValueError("编写 Agent 返回的 JSON 缺少非空 `sql` 字段。")
    return {
        "sql": sql,
        "explanation": explanation,
        "refused": refused,
    }


def parse_reviewer_output(raw_text: str) -> Dict[str, Any]:
    """解析口径审计 Agent 的结构化 JSON 判决。"""
    data = extract_json_object(raw_text)
    if "approved" not in data:
        raise ValueError("审计 Agent 返回的 JSON 缺少 `approved` 布尔字段。")
    approved = bool(data["approved"])
    raw_issues = data.get("issues") or []
    if isinstance(raw_issues, str):
        issues = [raw_issues] if raw_issues.strip() else []
    elif isinstance(raw_issues, list):
        issues = [str(item).strip() for item in raw_issues if str(item).strip()]
    else:
        issues = []
    fix_guidance = str(data.get("fix_guidance") or "").strip()
    return {
        "approved": approved,
        "issues": issues,
        "fix_guidance": fix_guidance,
    }


WriterFn = Callable[[str, Optional[Dict[str, Any]], int], Awaitable[Dict[str, Any]]]
ReviewerFn = Callable[[str, str, str, int], Awaitable[Dict[str, Any]]]
ExecutorFn = Callable[[str], Dict[str, Any]]


async def run_writer_reviewer_loop(
    question: str,
    writer_fn: WriterFn,
    reviewer_fn: ReviewerFn,
    executor_fn: Optional[ExecutorFn] = None,
    max_rounds: int = 3,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """执行确定性「SQL 编写 Agent <-> 口径审计 Agent」打回重跑闭环。

    Args:
        question: 用户的自然语言取数问题。
        writer_fn: 异步编写回调 (question, last_feedback, round_no) -> {"sql", "explanation", "refused"}。
        reviewer_fn: 异步审计回调 (question, sql, explanation, round_no) -> {"approved", "issues", "fix_guidance"}。
        executor_fn: 可选 SQL 执行函数，默认调用 warehouse_db.run_readonly_sql。
        max_rounds: 最大写审往返轮数（防止死循环）。
        db_path: 可选 SQLite 数据库路径。
    """
    if max_rounds < 1:
        raise ValueError("max_rounds 必须 >= 1")

    def _default_executor(sql_text: str) -> Dict[str, Any]:
        return run_readonly_sql(sql_text, db_path=db_path)

    exec_sql = executor_fn or _default_executor
    rounds: List[Dict[str, Any]] = []
    last_feedback: Optional[Dict[str, Any]] = None

    for round_no in range(1, max_rounds + 1):
        draft = await writer_fn(question, last_feedback, round_no)
        draft_sql = str(draft.get("sql") or "").strip()
        explanation = str(draft.get("explanation") or "").strip()
        refused = bool(draft.get("refused", False))

        # 若编写 Agent 识别到删表/写库等越权请求并主动拒绝，直接安全结束
        if refused and not draft_sql:
            rounds.append(
                {
                    "round": round_no,
                    "draft_sql": "",
                    "explanation": explanation,
                    "refused": True,
                    "review": {
                        "approved": False,
                        "issues": ["编写 Agent 已主动拒绝越权写操作请求"],
                        "fix_guidance": "",
                    },
                }
            )
            return {
                "ok": False,
                "status": "refused_by_writer",
                "question": question,
                "rounds_used": round_no,
                "rounds": rounds,
                "final_sql": "",
                "query_result": None,
                "message": explanation or "检测到非只读请求，已拒绝生成写操作 SQL。",
            }

        review = await reviewer_fn(question, draft_sql, explanation, round_no)
        approved = bool(review.get("approved", False))
        issues = list(review.get("issues") or [])
        fix_guidance = str(review.get("fix_guidance") or "").strip()

        # 确定性二次兜底门禁：即使审计 Agent 误放行危险 SQL，编排层硬性拦截并强制打回
        if approved:
            hard_check = check_sql_safety_and_plan(draft_sql, db_path=db_path)
            if not hard_check.get("ok"):
                approved = False
                err_msg = str(hard_check.get("error") or "硬性安全/语法门禁校验失败")
                issues.append(f"[编排层硬门禁拦截] {err_msg}")
                fix_guidance = f"请修正以下硬性错误后重新提交只读 SELECT/WITH SQL: {err_msg}"

        round_record = {
            "round": round_no,
            "draft_sql": draft_sql,
            "explanation": explanation,
            "refused": False,
            "review": {
                "approved": approved,
                "issues": issues,
                "fix_guidance": fix_guidance,
            },
        }
        rounds.append(round_record)

        if approved:
            query_result = exec_sql(draft_sql)
            return {
                "ok": bool(query_result.get("ok")),
                "status": "approved_and_executed" if query_result.get("ok") else "execution_failed",
                "question": question,
                "rounds_used": round_no,
                "rounds": rounds,
                "final_sql": draft_sql,
                "query_result": query_result,
                "message": "审计通过并已执行只读 SQL" if query_result.get("ok") else str(query_result.get("error")),
            }

        last_feedback = {
            "previous_sql": draft_sql,
            "issues": issues,
            "fix_guidance": fix_guidance,
        }

    return {
        "ok": False,
        "status": "max_rounds_exceeded",
        "question": question,
        "rounds_used": max_rounds,
        "rounds": rounds,
        "final_sql": rounds[-1]["draft_sql"] if rounds else "",
        "query_result": None,
        "message": f"经过 {max_rounds} 轮写审仍未通过口径/安全审计，已安全终止执行。",
    }
