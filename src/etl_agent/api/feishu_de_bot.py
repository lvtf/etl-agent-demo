"""DE 飞书长连接机器人（数开助手，默认内嵌于 de_agent_service.py :8001）。

工作原理:
    - 本模块只是「飞书接线员」（后台线程跑 WebSocket 长连接）；
    - 收到飞书消息后毫秒级 ACK，再通过普通本机 HTTP 调用 `:8001/api/chat`；
    - 专属读取 `.env` 中的 `DE_FEISHU_APP_ID` / `DE_FEISHU_APP_SECRET`。
"""

import asyncio
import json
import os
import threading

from etl_agent.runtime.acp_backend import (
    configure_feishu_and_gemini_proxy,
    format_available_models_text,
    http_get_json,
    http_post_json,
    load_local_dotenv,
    normalize_model_name,
    resolve_agent_backend,
)
from etl_agent.api.de_service import compute_deterministic_etl_metrics
from etl_agent.api.feishu_adapter import build_feishu_card_reply, clean_feishu_text, route_de_command
from etl_agent.api.feishu_da_bot import (
    _BackgroundAsyncRunner,
    _MessageDeduplicator,
    _reply_card,
    _reply_text,
)

DEFAULT_DE_URL = "http://127.0.0.1:8001"


def _run_de_bot_forever(
    app_id: str,
    app_secret: str,
    de_url: str,
    in_background_thread: bool = False,
) -> None:
    configure_feishu_and_gemini_proxy()

    if in_background_thread:
        import lark_oapi.ws.client as lark_ws_client

        ws_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(ws_loop)
        lark_ws_client.loop = ws_loop

    import lark_oapi as lark
    from lark_oapi.api.im.v1 import P2ImMessageReceiveV1

    api_client = lark.Client.builder().app_id(app_id).app_secret(app_secret).build()
    bg_runner = _BackgroundAsyncRunner()
    dedup = _MessageDeduplicator()
    target_de_url = de_url.rstrip("/")

    async def handle_de_message(message_id: str, session_id: str, text: str) -> None:
        route = route_de_command(text)
        action = route["action"]
        print(f"\n🛠️  [DE 飞书收到消息] session={session_id} | action={action} | text={text}", flush=True)

        if action == "reset":
            await asyncio.to_thread(http_post_json, f"{target_de_url}/api/sessions/{session_id}/reset")
            await asyncio.to_thread(
                _reply_text, api_client, message_id, "✅ 已重置当前 DE 对话上下文，可以开始新提问啦！"
            )
            return

        if action == "help":
            h = await asyncio.to_thread(http_get_json, f"{target_de_url}/health")
            hd = h.get("data") if h.get("ok") else {}
            cur_backend = str(hd.get("backend") or resolve_agent_backend())
            cur_model = str(hd.get("model") or normalize_model_name(None, cur_backend))
            help_text = (
                f"🛠️ 【DE 数开机器人】（引擎: `{cur_backend}` | 当前模型: `{cur_model}`）\n"
                "支持私聊与群聊自然语言对话：\n"
                "1) 日常对话 / 问清洗逻辑 / 查数据质量：直接说「你好」「帮我检查下脏数据情况」\n"
                "2) 0 Token 秒看原始脏订单明细：发「看明细」或「脏订单」\n"
                "3) 查看服务状态：发「健康」\n"
                "4) 查看/热切换高阶模型：发 `/models` 或 `/model opus`、`/model sonnet`、`/model neon-high`\n"
                "5) 重置会话记忆：发 `/reset`"
            )
            await asyncio.to_thread(_reply_text, api_client, message_id, help_text)
            return

        if action == "list_models":
            h = await asyncio.to_thread(http_get_json, f"{target_de_url}/health")
            hd = h.get("data") if h.get("ok") else {}
            cur_backend = str(hd.get("backend") or resolve_agent_backend())
            cur_model = str(hd.get("model") or normalize_model_name(None, cur_backend))
            await asyncio.to_thread(
                _reply_text,
                api_client,
                message_id,
                format_available_models_text(current_model=cur_model, backend=cur_backend),
            )
            return

        if action == "set_model":
            res = await asyncio.to_thread(
                http_post_json, f"{target_de_url}/api/model", {"model": route["model"]}
            )
            if res.get("ok"):
                msg = (
                    f"✅ 已将 DE 数开服务热切换为高阶模型：\n"
                    f"- 引擎: `{res.get('backend')}`\n"
                    f"- 模型: `{res.get('model')}`\n"
                    "下一条消息立即使用新模型推理。"
                )
            else:
                msg = f"❌ 切换 DE 模型失败：{res.get('error')}"
            await asyncio.to_thread(_reply_text, api_client, message_id, msg)
            return

        if action == "health":
            h = await asyncio.to_thread(http_get_json, f"{target_de_url}/health")
            if h.get("ok"):
                hd = h.get("data") or {}
                msg = (
                    f"✅ DE 数开服务在线 ({target_de_url})\n"
                    f"- 名称: {hd.get('display_name')}\n"
                    f"- 运行引擎 / 模型: `{hd.get('backend', 'acp')}` / `{hd.get('model', 'unknown')}`"
                )
            else:
                msg = f"❌ DE 数开服务不可达 ({target_de_url})：{h.get('error')}"
            await asyncio.to_thread(_reply_text, api_client, message_id, msg)
            return

        if action == "dirty_rows":
            metrics = await asyncio.to_thread(compute_deterministic_etl_metrics)
            lines = [
                f"🔍 [0 Token 确定性排查] {metrics['csv_path']}",
                f"总记录: {metrics['total_rows']} | 有效: {metrics['valid_rows']} | 脏数据: {metrics['dirty_rows_count']} ({metrics['dirty_rate']:.1%})",
                "被 clean_orders.py 拦截的异常订单明细：",
            ]
            for r in metrics["dirty_rows"]:
                lines.append(
                    f"- order_id={r.get('order_id')} | date={r.get('order_date')} | amount={r.get('amount')!r}"
                )
            await asyncio.to_thread(_reply_text, api_client, message_id, "\n".join(lines))
            return

        # 日常对话 / ETL 质量检查 -> POST :8001/api/chat
        res = await asyncio.to_thread(
            http_post_json,
            f"{target_de_url}/api/chat",
            {"message": route["message"], "session_id": session_id},
        )
        if not res.get("ok"):
            err = f"❌ DE 助手回复失败：{res.get('error')}"
            print(err, flush=True)
            await asyncio.to_thread(_reply_text, api_client, message_id, err)
            return

        trace = res.get("trace") or []
        answer = str(res.get("answer") or "").strip()
        model_name = str(res.get("model") or "")
        backend = str(res.get("backend") or "")
        if not trace:
            suffix = f"\n\n[引擎: {backend} | 模型: {model_name}]" if model_name else ""
            await asyncio.to_thread(_reply_text, api_client, message_id, answer + suffix)
            return

        card_payload = build_feishu_card_reply(
            question=route["message"],
            answer=answer,
            trace=trace,
            session_id=session_id,
            model_name=model_name,
            backend=backend,
            title="🛠️ DE 数开排查结果",
            header_template="orange",
        )
        await asyncio.to_thread(_reply_card, api_client, message_id, card_payload["card"])

    def on_message_receive(data: P2ImMessageReceiveV1) -> None:
        event = data.event
        if not event or not event.message:
            return
        msg = event.message
        message_id = msg.message_id or ""
        if not dedup.mark_if_new(message_id):
            return
        if msg.message_type != "text":
            bg_runner.submit(
                asyncio.to_thread(
                    _reply_text,
                    api_client,
                    message_id,
                    "请发文字消息，例如：你好 / 看明细 / 健康 / /models",
                )
            )
            return

        raw_text = ""
        try:
            raw_text = str(json.loads(msg.content or "{}").get("text", ""))
        except json.JSONDecodeError:
            raw_text = str(msg.content or "")

        cleaned = clean_feishu_text(raw_text)
        if not cleaned:
            return
        session_id = f"feishu-de-{msg.chat_id or 'default'}"
        bg_runner.submit(handle_de_message(message_id, session_id, cleaned))

    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(on_message_receive)
        .build()
    )

    print(
        f"🛠️  [DE 飞书长连接] 正在连接飞书网关 (DE_FEISHU_APP_ID={app_id}) -> DE HTTP 服务: {target_de_url}",
        flush=True,
    )
    ws_client = lark.ws.Client(
        app_id,
        app_secret,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    ws_client.start()


def start_de_feishu_bot_in_background(de_url: str) -> bool:
    app_id = os.environ.get("DE_FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("DE_FEISHU_APP_SECRET", "").strip()
    if not app_id or not app_secret:
        print(
            "ℹ️  [DE 飞书长连接] 未设置 DE_FEISHU_APP_ID / DE_FEISHU_APP_SECRET，当前仅运行纯 HTTP 服务。",
            flush=True,
        )
        return False

    t = threading.Thread(
        target=_run_de_bot_forever,
        args=(app_id, app_secret, de_url, True),
        name="feishu-de-ws",
        daemon=True,
    )
    t.start()
    return True


def main() -> None:
    load_local_dotenv()
    app_id = os.environ.get("DE_FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("DE_FEISHU_APP_SECRET", "").strip()
    de_url = os.environ.get("DE_AGENT_URL", DEFAULT_DE_URL).rstrip("/")
    if not app_id or not app_secret:
        print("⚠️  请在 .env 中配置 DE_FEISHU_APP_ID 与 DE_FEISHU_APP_SECRET。")
        return
    _run_de_bot_forever(app_id=app_id, app_secret=app_secret, de_url=de_url, in_background_thread=False)


if __name__ == "__main__":
    main()
