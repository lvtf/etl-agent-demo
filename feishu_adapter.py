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


def clean_feishu_text(raw_text: str) -> str:
    """移除飞书群聊消息中类似 `@_user_1` 的 @机器人 占位符并裁剪空白。"""
    cleaned = _MENTION_PATTERN.sub("", raw_text or "")
    return cleaned.strip()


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
