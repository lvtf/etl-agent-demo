"""飞书机器人「长连接（WebSocket）」双向对话桥接脚本。

特点:
    - 无需公网 IP、无需云服务器、无需内网穿透；
    - 本机主动连接飞书长连接网关，在飞书单聊或群聊 @机器人 发消息即可实时触发本地 Text-to-SQL Agent；
    - 收到消息后毫秒级应答飞书（避免 3 秒超时重推），后台异步调用本地只读数仓 Agent，
      算完后通过飞书开放 API 回复蓝色交互式卡片（含结论数据 + 口径说明 + 执行 SQL + ReAct 工具链路）。

运行方式:
    export GEMINI_API_KEY="你的GeminiKey"
    export FEISHU_APP_ID="cli_xxxxxxxx"
    export FEISHU_APP_SECRET="你的AppSecret"
    .venv/bin/python feishu_bot_ws.py
"""

import asyncio
import json
import os
import threading
from collections import deque
from typing import Deque, Optional, Set

from api_text2sql_server import Text2SQLSessionManager
from feishu_adapter import build_feishu_card_reply, clean_feishu_text
from sdk_text2sql_agent import PRESET_QUESTIONS, configure_proxy_env
from warehouse_db import DEFAULT_DB_PATH, init_warehouse_db


def configure_feishu_and_gemini_proxy() -> Optional[str]:
    """同时兼顾两路网络:
    - 云端 Gemini API (googleapis.com) -> 走 HTTPS_PROXY（自动探测 macOS 系统代理）
    - 本机 Go Harness (127.0.0.1/localhost) 与飞书国内节点 (open.feishu.cn) -> 进 NO_PROXY 直连
    """
    https_proxy = configure_proxy_env()
    existing = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    entries = [x.strip() for x in existing.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost", "open.feishu.cn", ".feishu.cn", ".larksuite.com"):
        if host not in entries:
            entries.append(host)
    no_proxy_val = ",".join(entries)
    os.environ["NO_PROXY"] = no_proxy_val
    os.environ["no_proxy"] = no_proxy_val
    return https_proxy


class _BackgroundAsyncRunner:
    """在独立后台线程运行专用 asyncio 事件循环，避免与 lark_oapi.ws 主循环冲突。"""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="agent-async-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def submit(self, coro) -> None:
        asyncio.run_coroutine_threadsafe(coro, self._loop)


class _MessageDeduplicator:
    """线程安全的 message_id 去重缓存，防止飞书事件重推导致重复回复。"""

    def __init__(self, max_size: int = 500) -> None:
        self._lock = threading.Lock()
        self._seen: Set[str] = set()
        self._order: Deque[str] = deque()
        self._max_size = max_size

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
    """调用飞书开放 API 将交互式卡片回复到原消息。"""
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
        print(
            f"❌ 飞书回复消息失败: code={resp.code}, msg={resp.msg} "
            f"（请确认已在飞书后台开通 im:message:send_as_bot 权限并发布应用版本）",
            flush=True,
        )
    else:
        print(f"✅ 已将取数卡片回复到飞书消息 {message_id}", flush=True)


def _reply_text(api_client, message_id: str, text: str) -> None:
    """调用飞书开放 API 回复纯文本提示。"""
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
        print(f"❌ 飞书文本回复失败: code={resp.code}, msg={resp.msg}", flush=True)


def main() -> None:
    app_id = os.environ.get("FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("FEISHU_APP_SECRET", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    missing = []
    if not app_id:
        missing.append("FEISHU_APP_ID")
    if not app_secret:
        missing.append("FEISHU_APP_SECRET")
    if not gemini_key:
        missing.append("GEMINI_API_KEY")

    if missing:
        print("⚠️  缺少必要环境变量: " + ", ".join(missing))
        print("请先在终端设置后再启动：")
        print('  export GEMINI_API_KEY="你的GeminiKey"')
        print('  export FEISHU_APP_ID="cli_xxxxxxxx"')
        print('  export FEISHU_APP_SECRET="你的AppSecret"')
        print("  .venv/bin/python feishu_bot_ws.py")
        return

    if not DEFAULT_DB_PATH.exists():
        created = init_warehouse_db(reset=True)
        print(f"[数仓初始化] 已创建本地迷你数仓: {created}", flush=True)

    https_proxy = configure_feishu_and_gemini_proxy()
    if https_proxy:
        print(f"[网络分流] Gemini 走 HTTPS_PROXY={https_proxy} | 飞书 & 本机走 NO_PROXY 直连", flush=True)
    else:
        print("[网络分流] 未检测到 HTTPS_PROXY，全部直连", flush=True)

    import lark_oapi as lark
    from lark_oapi.api.im.v1 import P2ImMessageReceiveV1

    api_client = lark.Client.builder().app_id(app_id).app_secret(app_secret).build()
    manager = Text2SQLSessionManager()
    bg_runner = _BackgroundAsyncRunner()
    dedup = _MessageDeduplicator()

    async def handle_question_async(message_id: str, session_id: str, question: str) -> None:
        print(f"\n📩 [收到飞书提问] session={session_id} | question={question}", flush=True)
        if question.lower() in {"/reset", "reset", "重置", "重置会话"}:
            await manager.reset_session(session_id)
            await asyncio.to_thread(_reply_text, api_client, message_id, "✅ 已重置当前飞书对话上下文，可以开始新提问啦！")
            return

        resolved_question = PRESET_QUESTIONS.get(question, question)
        try:
            result = await manager.ask(question=resolved_question, session_id=session_id)
            for step in result.get("trace", []):
                print(
                    f"   >>> [第 {step['step']} 步 Tool] {step['tool']}({step['args']}) -> {step['result_summary']}",
                    flush=True,
                )
            card_payload = build_feishu_card_reply(
                question=resolved_question,
                answer=result["answer"],
                trace=result.get("trace", []),
                session_id=session_id,
            )
            await asyncio.to_thread(_reply_card, api_client, message_id, card_payload["card"])
        except Exception as exc:
            err_msg = f"❌ 取数 Agent 处理失败：{exc}"
            print(err_msg, flush=True)
            await asyncio.to_thread(_reply_text, api_client, message_id, err_msg)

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
                    "目前仅支持文字提问哦，试着发一句：昨天（最新一天）的 GMV 是多少？按渠道拆一下",
                )
            )
            return

        raw_text = ""
        try:
            content_obj = json.loads(msg.content or "{}")
            raw_text = str(content_obj.get("text", ""))
        except json.JSONDecodeError:
            raw_text = str(msg.content or "")

        question = clean_feishu_text(raw_text)
        if not question:
            return

        chat_id = msg.chat_id or "default"
        session_id = f"feishu:{chat_id}"
        # 立即交由后台线程异步处理，本回调毫秒级返回给飞书，防止超时重试
        bg_runner.submit(handle_question_async(message_id, session_id, question))

    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(on_message_receive)
        .build()
    )

    print("==========================================", flush=True)
    print(f"🤖 正在建立飞书长连接 (App ID: {app_id})...", flush=True)
    print(f"🧠 后端模型: {manager.model_name} | 本地数仓: {DEFAULT_DB_PATH}", flush=True)
    print("💡 看到 `connected to wss://...` 后，即可在飞书后台保存「长连接」并开始对话！", flush=True)
    print("==========================================", flush=True)

    ws_client = lark.ws.Client(
        app_id,
        app_secret,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    ws_client.start()


if __name__ == "__main__":
    main()
