"""飞书机器人指令路由与交互式卡片 JSON 2.0 适配模块（纯标准库，无第三方依赖）。

极简双 Bot 架构（无横向 A2A，DE 与 DA 彼此独立）:
    1. DA 机器人（`route_da_command` / `route_feishu_command`）:
       - `/help`、`/models`、`/model <别名>`、`/reset`
       - 其余自然语言（日常聊天 / Text-to-SQL 取数）-> `POST :8002/api/ask`
    2. DE 机器人（`route_de_command` / `route_de_ops_command`）:
       - `/help`、`/models`、`/model <别名>`、`/health`、`/reset`
       - `看明细` / `脏订单` / `/dirty` -> 0-Token 秒看原始脏订单明细
       - 其余自然语言（日常聊天 / 问清洗逻辑 / ETL 质量检查）-> `POST :8001/api/chat`
"""

import json
import re
from typing import Any, Dict, List, Optional

_MENTION_PATTERN = re.compile(r"@_user_\d+\s*")


def clean_feishu_text(raw_text: str) -> str:
    """移除飞书群聊消息中类似 `@_user_1` 的 @机器人 占位符并裁剪空白。"""
    cleaned = _MENTION_PATTERN.sub("", raw_text or "")
    return cleaned.strip()


def extract_feishu_message_text(message_type: str, raw_content: str) -> Optional[str]:
    """统一提取飞书 `text` 与 `post`（富文本/行内代码/加粗粘贴）消息中的纯文本。

    返回 None 表示不支持的消息类型（如图片、语音、文件等）。
    """
    msg_type = str(message_type or "").strip().lower()
    if msg_type == "text":
        try:
            payload = json.loads(raw_content or "{}")
            text = str(payload.get("text", "")) if isinstance(payload, dict) else str(raw_content or "")
        except json.JSONDecodeError:
            text = str(raw_content or "")
        return clean_feishu_text(text)

    if msg_type == "post":
        try:
            payload = json.loads(raw_content or "{}")
        except json.JSONDecodeError:
            return clean_feishu_text(str(raw_content or ""))
        if not isinstance(payload, dict):
            return ""

        # 兼容两种飞书 post 结构：平铺 {"title": ..., "content": [[...]]} 或带语言键 {"zh_cn": {...}}
        body: Dict[str, Any] = payload
        if "content" not in body:
            for val in payload.values():
                if isinstance(val, dict) and "content" in val:
                    body = val
                    break

        lines: List[str] = []
        title = str(body.get("title", "")).strip()
        if title:
            lines.append(title)

        paragraphs = body.get("content", [])
        if isinstance(paragraphs, list):
            for para in paragraphs:
                if not isinstance(para, list):
                    continue
                parts: List[str] = []
                for elem in para:
                    if not isinstance(elem, dict):
                        continue
                    tag = str(elem.get("tag", "")).lower()
                    if tag == "at":
                        continue
                    piece = elem.get("text")
                    if piece is not None:
                        parts.append(str(piece))
                line = "".join(parts).strip()
                if line:
                    lines.append(line)

        return clean_feishu_text("\n".join(lines))

    return None


def _parse_model_command(cleaned: str, lowered: str) -> Dict[str, Any]:
    if lowered in {"/models", "models", "模型列表", "查看模型"}:
        return {"action": "list_models"}
    if lowered == "/model" or lowered.startswith("/model ") or cleaned.startswith("切模型"):
        target = ""
        if lowered.startswith("/model"):
            target = cleaned[len("/model") :].strip()
        elif cleaned.startswith("切模型"):
            target = cleaned[len("切模型") :].strip()
        if not target:
            return {"action": "list_models"}
        return {"action": "set_model", "model": target}
    return {}


def route_da_command(text: str) -> Dict[str, Any]:
    """DA 机器人指令路由（私聊 / 群聊通用）。"""
    cleaned = clean_feishu_text(text)
    lowered = cleaned.lower()

    if lowered in {"/reset", "reset", "重置", "重置会话"}:
        return {"action": "reset"}

    if lowered in {"/help", "help", "帮助", "?"}:
        return {"action": "help"}

    model_cmd = _parse_model_command(cleaned, lowered)
    if model_cmd:
        return model_cmd

    return {"action": "ask", "question": cleaned}


def route_de_command(text: str) -> Dict[str, Any]:
    """DE 机器人指令路由（私聊 / 群聊通用）。"""
    cleaned = clean_feishu_text(text)
    lowered = cleaned.lower()

    if lowered in {"/reset", "reset", "重置", "重置会话"}:
        return {"action": "reset"}

    if lowered in {"/help", "help", "帮助", "?"}:
        return {"action": "help"}

    model_cmd = _parse_model_command(cleaned, lowered)
    if model_cmd:
        return model_cmd

    if lowered in {"/health", "health", "健康", "状态"}:
        return {"action": "health"}

    if any(kw in lowered for kw in ("明细", "脏订单", "dirty", "/dirty")):
        return {"action": "dirty_rows"}

    return {"action": "chat", "message": cleaned}


# 兼容旧函数名
route_feishu_command = route_da_command
route_de_ops_command = route_de_command


def build_feishu_card_reply(
    question: str,
    answer: str,
    trace: List[Dict[str, Any]],
    session_id: str,
    model_name: str = "",
    backend: str = "",
    title: str = "📊 DA 数分助手回复",
    header_template: str = "blue",
) -> Dict[str, Any]:
    """组装飞书交互式消息卡片（JSON Schema 2.0，原生支持 Markdown 代码块与列表）。"""
    tool_names = [str(item.get("tool", "")) for item in trace if item.get("tool")]
    trace_summary = " -> ".join(tool_names) if tool_names else "直接对话"
    cleaned_answer = (answer or "").replace("&nbsp;", " ").strip()
    subtitle = f"提问：{question}"
    if len(subtitle) > 80:
        subtitle = subtitle[:77] + "..."

    engine_parts = []
    if backend:
        engine_parts.append(f"引擎: {backend}")
    if model_name:
        engine_parts.append(f"模型: {model_name}")
    engine_prefix = (" | ".join(engine_parts) + " | ") if engine_parts else ""

    return {
        "msg_type": "interactive",
        "card": {
            "schema": "2.0",
            "config": {
                "update_multi": True,
                "width_mode": "fill",
            },
            "header": {
                "template": header_template,
                "title": {"tag": "plain_text", "content": title},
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
                            f"<font color='grey'>{engine_prefix}会话: {session_id} | "
                            f"工具链路 ({len(trace)} 步): {trace_summary}</font>"
                        ),
                    },
                ],
            },
        },
    }
