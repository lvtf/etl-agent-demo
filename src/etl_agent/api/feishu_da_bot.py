"""DA 飞书长连接机器人（数分助手，默认内嵌于 da_agent_service.py :8002）。

工作原理:
    - 本模块只是「飞书接线员」（后台线程跑 WebSocket 长连接）；
    - 收到飞书消息后毫秒级 ACK，再通过普通本机 HTTP 调用 `:8002/api/ask`；
    - 专属读取 `.env` 中的 `DA_FEISHU_APP_ID` / `DA_FEISHU_APP_SECRET`。
"""

import asyncio
from collections import deque
import json
import os
import threading
from typing import Deque, Set

from etl_agent.runtime.acp_backend import (
    configure_feishu_and_gemini_proxy,
    format_available_models_text,
    http_get_json,
    http_post_json,
    load_local_dotenv,
    normalize_model_name,
    resolve_agent_backend,
)
from etl_agent.api.feishu_adapter import build_feishu_card_reply, clean_feishu_text, route_da_command

DEFAULT_DA_URL = "http://127.0.0.1:8002"


class _BackgroundAsyncRunner:
    """独立后台 asyncio 事件循环线程，避免阻塞 WebSocket 心跳导致断连或 3 秒重推。"""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="feishu-agent-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def submit(self, coro) -> None:
        asyncio.run_coroutine_threadsafe(coro, self._loop)


class _MessageDeduplicator:
    """基于 message_id 的幂等去重器，防止飞书网络抖动重推导致重复执行。"""

    def __init__(self, max_size: int = 500) -> None:
        self._max_size = max_size
        self._seen: Set[str] = set()
        self._order: Deque[str] = deque()
        self._lock = threading.Lock()

    def mark_if_new(self, message_id: str) -> bool:
        if not message_id:
            return True
        with self._lock:
            if message_id in self._seen:
                return False
            self._seen.add(message_id)
            self._order.append(message_id)
            while len(self._order) > self._max_size:
                oldest = self._order.popleft()
                self._seen.discard(oldest)
            return True


def _reply_card(api_client, message_id: str, card_body: dict) -> None:
    """调用飞书开放 API 回复交互式卡片（JSON 2.0）。"""
    from lark_oapi.api.im.v1 import ReplyMessageRequest, ReplyMessageRequestBody

    req = (
        ReplyMessageRequest.builder()
        .message_id(message_id)
        .request_body(
            ReplyMessageRequestBody.builder()
            .msg_type("interactive")
            .content(json.dumps(card_body, ensure_ascii=False))
            .build()
        )
        .build()
    )
    resp = api_client.im.v1.message.reply(req)
    if not resp.success():
        print(f"[飞书卡片回复失败] code={resp.code}, msg={resp.msg}", flush=True)
    else:
        print(f"[飞书卡片回复成功] reply_to={message_id}", flush=True)


def _reply_text(api_client, message_id: str, text: str) -> None:
    """调用飞书开放 API 回复纯文本消息。"""
    from lark_oapi.api.im.v1 import ReplyMessageRequest, ReplyMessageRequestBody

    req = (
        ReplyMessageRequest.builder()
        .message_id(message_id)
        .request_body(
            ReplyMessageRequestBody.builder()
            .msg_type("text")
            .content(json.dumps({"text": text}, ensure_ascii=False))
            .build()
        )
        .build()
    )
    resp = api_client.im.v1.message.reply(req)
    if not resp.success():
        print(f"[飞书文本回复失败] code={resp.code}, msg={resp.msg}", flush=True)


def _run_da_bot_forever(
    app_id: str,
    app_secret: str,
    da_url: str,
    in_background_thread: bool = False,
) -> None:
    https_proxy = configure_feishu_and_gemini_proxy()
    if https_proxy:
        print("[网络分流] 云端模型走代理 | 飞书 & 本机走 NO_PROXY 直连", flush=True)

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
    target_da_url = da_url.rstrip("/")

    async def handle_da_message(message_id: str, session_id: str, text: str) -> None:
        route = route_da_command(text)
        action = route["action"]
        print(f"\n📩 [DA 飞书收到消息] session={session_id} | action={action} | text={text}", flush=True)

        if action == "reset":
            await asyncio.to_thread(http_post_json, f"{target_da_url}/api/sessions/{session_id}/reset")
            await asyncio.to_thread(
                _reply_text, api_client, message_id, "✅ 已重置当前 DA 对话上下文，可以开始新提问啦！"
            )
            return

        if action == "help":
            h = await asyncio.to_thread(http_get_json, f"{target_da_url}/health")
            hd = h.get("data") if h.get("ok") else {}
            cur_backend = str(hd.get("backend") or resolve_agent_backend())
            cur_model = str(hd.get("model") or normalize_model_name(None, cur_backend))
            help_text = (
                f"📊 【DA 数分机器人】（引擎: `{cur_backend}` | 当前模型: `{cur_model}`）\n"
                "支持私聊与群聊自然语言对话：\n"
                "1) 日常聊天 / 咨询分析：直接说「你好」「你是什么模型」\n"
                "2) 数仓只读查数（Text-to-SQL）：如「2026-12-19 的 GMV 是多少？按渠道拆一下」\n"
                "3) 查看/热切换高阶模型：发 `/models` 或 `/model opus`、`/model sonnet`、`/model neon-high`\n"
                "4) 重置会话记忆：发 `/reset`"
            )
            await asyncio.to_thread(_reply_text, api_client, message_id, help_text)
            return

        if action == "list_models":
            h = await asyncio.to_thread(http_get_json, f"{target_da_url}/health")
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
                http_post_json, f"{target_da_url}/api/model", {"model": route["model"]}
            )
            if res.get("ok"):
                msg = (
                    f"✅ 已将 DA 数分服务热切换为高阶模型：\n"
                    f"- 引擎: `{res.get('backend')}`\n"
                    f"- 模型: `{res.get('model')}`\n"
                    "下一条消息立即使用新模型推理。"
                )
            else:
                msg = f"❌ 切换 DA 模型失败：{res.get('error')}"
            await asyncio.to_thread(_reply_text, api_client, message_id, msg)
            return

        result = await asyncio.to_thread(
            http_post_json,
            f"{target_da_url}/api/ask",
            {"question": route["question"], "session_id": session_id},
        )
        if not result.get("ok"):
            err_msg = f"❌ DA 助手处理失败：{result.get('error')}"
            print(err_msg, flush=True)
            await asyncio.to_thread(_reply_text, api_client, message_id, err_msg)
            return

        trace = result.get("trace") or []
        answer = str(result.get("answer") or "").strip()
        model_name = str(result.get("model") or "")
        backend = str(result.get("backend") or "")
        if not trace:
            suffix = f"\n\n[引擎: {backend} | 模型: {model_name}]" if model_name else ""
            await asyncio.to_thread(_reply_text, api_client, message_id, answer + suffix)
            return

        card_payload = build_feishu_card_reply(
            question=route["question"],
            answer=answer,
            trace=trace,
            session_id=session_id,
            model_name=model_name,
            backend=backend,
            title="📊 DA 数分取数结果",
            header_template="blue",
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
                    "目前仅支持文字消息，例如：你好 / /models / 2026-12-19 的 GMV 是多少",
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
        session_id = f"feishu-da-{msg.chat_id or 'default'}"
        bg_runner.submit(handle_da_message(message_id, session_id, cleaned))

    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(on_message_receive)
        .build()
    )

    print(
        f"🤖 [DA 飞书长连接] 正在连接飞书网关 (DA_FEISHU_APP_ID={app_id}) -> DA HTTP 服务: {target_da_url}",
        flush=True,
    )
    ws_client = lark.ws.Client(
        app_id,
        app_secret,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    ws_client.start()


def start_da_feishu_bot_in_background(da_url: str) -> bool:
    app_id = os.environ.get("DA_FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("DA_FEISHU_APP_SECRET", "").strip()
    if not app_id or not app_secret:
        print(
            "ℹ️  [DA 飞书长连接] 未设置 DA_FEISHU_APP_ID / DA_FEISHU_APP_SECRET，当前仅运行纯 HTTP 服务。",
            flush=True,
        )
        return False

    t = threading.Thread(
        target=_run_da_bot_forever,
        args=(app_id, app_secret, da_url, True),
        name="feishu-da-ws",
        daemon=True,
    )
    t.start()
    return True


def main() -> None:
    load_local_dotenv()
    app_id = os.environ.get("DA_FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("DA_FEISHU_APP_SECRET", "").strip()
    da_url = os.environ.get("DA_AGENT_URL", DEFAULT_DA_URL).rstrip("/")
    if not app_id or not app_secret:
        print("⚠️  请在 .env 中配置 DA_FEISHU_APP_ID 与 DA_FEISHU_APP_SECRET。")
        return
    _run_da_bot_forever(app_id=app_id, app_secret=app_secret, da_url=da_url, in_background_thread=False)


if __name__ == "__main__":
    main()
