"""飞书机器人 Webhook 协议适配模块（纯标准库，无第三方依赖）。

支持:
    1. 飞书开放平台事件订阅 URL 校验（url_verification -> 原样回传 challenge）；
    2. 飞书 2.0 机器人收消息事件（im.message.receive_v1），自动解析 content JSON 并剔除 @_user_1 等提及占位符；
    3. 简化调试格式 {"text": "...", "session_id": "..."}，方便本地 curl / Postman 联调；
    4. 生成标准飞书交互式卡片回复结构（msg_type="interactive"）。
"""

import json
import re
from typing import Any, Dict, List

_MENTION_PATTERN = re.compile(r"@_user_\d+\s*")
_DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_A2A_INTENT_KEYWORDS = (
    "复盘",
    "归因",
    "可信",
    "准不准",
    "准确吗",
    "数据质量",
    "质量风险",
    "脏数据",
    "有没有异常",
    "有无异常",
    "上游",
    "etl",
)


def clean_feishu_text(raw_text: str) -> str:
    """移除飞书群聊消息中类似 `@_user_1` 的 @机器人 占位符并裁剪空白。"""
    cleaned = _MENTION_PATTERN.sub("", raw_text or "")
    return cleaned.strip()


def classify_business_intent(text: str, default_date: str = "2026-12-19") -> Dict[str, Any]:
    """业务群 Bot 1 轻量意图分类器：无需用户背指令，自动区分简单取数与跨服务 A2A 联合复盘。"""
    cleaned = clean_feishu_text(text)
    lowered = cleaned.lower()
    date_match = _DATE_PATTERN.search(cleaned)
    focus_date = date_match.group(1) if date_match else default_date

    matched = [kw for kw in _A2A_INTENT_KEYWORDS if kw in lowered]
    if matched:
        return {
            "intent": "a2a_review",
            "focus_date": focus_date,
            "question": cleaned,
            "matched_signals": matched,
        }
    return {
        "intent": "simple_sql",
        "focus_date": focus_date,
        "question": cleaned,
        "matched_signals": [],
    }


def route_feishu_command(text: str, default_date: str = "2026-12-19") -> Dict[str, Any]:
    """将业务群 Bot 1 文本路由到对应后端能力（支持显式指令 + 自然语言自动意图分流）。

    支持路由:
        - reset: /reset | reset | 重置 | 重置会话
        - help: /help | help | 帮助
        - morning_ops: /ops | 晨会巡检 | 巡检（同进程 3-Agent 晨会巡检）
        - a2a_review: /a2a | 业务复盘 | 或自然语言命中复盘/数据质量/可信度意图（跨服务 :8002 ⇄ :8001）
        - ask: 常规单指标/多维 SQL 取数（Text-to-SQL 秒回）
    """
    cleaned = clean_feishu_text(text)
    lowered = cleaned.lower()

    if lowered in {"/reset", "reset", "重置", "重置会话"}:
        return {"action": "reset"}

    if lowered in {"/help", "help", "帮助", "?"}:
        return {"action": "help"}

    if (
        lowered == "/ops"
        or lowered.startswith("/ops ")
        or cleaned.startswith("晨会巡检")
        or cleaned.startswith("巡检")
    ):
        date_match = _DATE_PATTERN.search(cleaned)
        focus_date = date_match.group(1) if date_match else default_date
        return {"action": "morning_ops", "focus_date": focus_date}

    if (
        lowered == "/a2a"
        or lowered.startswith("/a2a ")
        or lowered.startswith("a2a复盘")
        or cleaned.startswith("业务复盘")
    ):
        date_match = _DATE_PATTERN.search(cleaned)
        focus_date = date_match.group(1) if date_match else default_date
        question = cleaned
        for prefix in ("/a2a", "/A2A", "a2a复盘", "A2A复盘", "业务复盘"):
            if question.startswith(prefix):
                question = question[len(prefix) :].strip()
                break
        if not question or question == focus_date:
            question = f"帮我复盘 {focus_date} 的业务表现，按渠道拆解并确认上游数据质量是否可信"
        return {
            "action": "a2a_review",
            "focus_date": focus_date,
            "question": question,
            "routed_by": "explicit_command",
        }

    # 自然语言自动意图识别（业务同学说人话即可，不用记 /a2a 命令）
    classified = classify_business_intent(cleaned, default_date=default_date)
    if classified["intent"] == "a2a_review":
        return {
            "action": "a2a_review",
            "focus_date": classified["focus_date"],
            "question": classified["question"],
            "routed_by": f"intent_router({','.join(classified['matched_signals'])})",
        }

    return {"action": "ask", "question": cleaned, "routed_by": "intent_router(simple_sql)"}


def route_de_ops_command(text: str, default_date: str = "2026-12-19") -> Dict[str, Any]:
    """数开内部值班群 Bot 2 专属指令路由（仅面向数开团队，直连上游 :8001 服务）。"""
    cleaned = clean_feishu_text(text)
    lowered = cleaned.lower()
    date_match = _DATE_PATTERN.search(cleaned)
    focus_date = date_match.group(1) if date_match else default_date

    if lowered in {"/help", "help", "帮助", "?"}:
        return {"action": "help"}

    if lowered in {"/health", "health", "健康", "状态", "名片", "/card"}:
        return {"action": "health"}

    if any(kw in lowered for kw in ("明细", "脏订单", "dirty", "/dirty")):
        return {"action": "dirty_rows", "focus_date": focus_date}

    return {"action": "audit", "focus_date": focus_date, "raw_text": cleaned}


def parse_feishu_webhook(payload: Dict[str, Any]) -> Dict[str, Any]:
    """解析飞书 Webhook 请求体，统一归一化为 challenge / message / ignored 三种模式。

    Returns:
        - {"mode": "challenge", "challenge": "..."}
        - {"mode": "message", "question": "...", "session_id": "...", "chat_id": "..."}
        - {"mode": "ignored", "reason": "..."}
    """
    if not isinstance(payload, dict):
        return {"mode": "ignored", "reason": "无效的请求体格式"}

    # 1) 飞书开放平台配置事件回调 URL 时的握手校验
    if payload.get("type") == "url_verification" and "challenge" in payload:
        return {"mode": "challenge", "challenge": str(payload["challenge"])}

    # 2) 标准飞书 2.0 事件结构（im.message.receive_v1）
    event = payload.get("event")
    if isinstance(event, dict) and isinstance(event.get("message"), dict):
        message = event["message"]
        chat_id = str(message.get("chat_id") or "")
        sender = event.get("sender") or {}
        sender_id = (sender.get("sender_id") or {}) if isinstance(sender, dict) else {}
        open_id = str(sender_id.get("open_id") or "")
        session_id = f"feishu:{chat_id or open_id or 'default'}"

        raw_content = message.get("content", "")
        text = ""
        if isinstance(raw_content, str):
            try:
                parsed_content = json.loads(raw_content)
                if isinstance(parsed_content, dict):
                    text = str(parsed_content.get("text", ""))
                else:
                    text = raw_content
            except json.JSONDecodeError:
                text = raw_content
        elif isinstance(raw_content, dict):
            text = str(raw_content.get("text", ""))

        question = clean_feishu_text(text)
        if not question:
            return {"mode": "ignored", "reason": "消息文本为空"}
        return {
            "mode": "message",
            "question": question,
            "session_id": session_id,
            "chat_id": chat_id,
        }

    # 3) 简化本地调试格式: {"text": "2026-12-19 的 GMV 是多少", "session_id": "feishu-dev"}
    if "text" in payload or "question" in payload:
        raw_text = str(payload.get("text") or payload.get("question") or "")
        question = clean_feishu_text(raw_text)
        if not question:
            return {"mode": "ignored", "reason": "消息文本为空"}
        session_id = str(payload.get("session_id") or "feishu:local-demo")
        return {
            "mode": "message",
            "question": question,
            "session_id": session_id,
            "chat_id": str(payload.get("chat_id") or ""),
        }

    return {"mode": "ignored", "reason": "未识别的飞书事件类型"}


def build_feishu_card_reply(
    question: str,
    answer: str,
    trace: List[Dict[str, Any]],
    session_id: str,
) -> Dict[str, Any]:
    """组装飞书交互式消息卡片（JSON Schema 2.0，原生支持 Markdown 代码块与多级列表渲染）。"""
    tool_names = [str(item.get("tool", "")) for item in trace if item.get("tool")]
    trace_summary = " -> ".join(tool_names) if tool_names else "无工具调用"
    cleaned_answer = (answer or "").replace("&nbsp;", " ").strip()
    subtitle = f"业务提问：{question}"
    if len(subtitle) > 80:
        subtitle = subtitle[:77] + "..."

    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {
                "update_multi": True,
                "width_mode": "fill",
            },
            "header": {
                "template": "blue",
                "title": {"tag": "plain_text", "content": "📊 数仓 Text-to-SQL 取数结果"},
                "subtitle": {"tag": "plain_text", "content": subtitle},
            },
            "body": {
                "direction": "vertical",
                "padding": "12px 12px 12px 12px",
                "elements": [
                    {
                        "tag": "markdown",
                        "content": cleaned_answer,
                    },
                    {"tag": "hr"},
                    {
                        "tag": "markdown",
                        "text_size": "notation",
                        "content": (
                            f"<font color='grey'>会话: {session_id} | "
                            f"ReAct 工具链路 ({len(trace)} 步): {trace_summary}</font>"
                        ),
                    },
                ],
            },
        },
    }
