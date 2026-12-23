"""Bot 2（数开内部值班群专用）: DE 运维质检飞书长连接机器人。

定位与权限隔离（大厂经典 2-Bot 架构）:
    - Bot 1 (`feishu_bot_ws.py`) 只进业务群，面向运营/老板提供脱敏后的取数与复盘；
    - Bot 2 (`feishu_de_bot_ws.py`) 只进数开内部值班群，使用独立的飞书应用凭证
      （DE_FEISHU_APP_ID / DE_FEISHU_APP_SECRET），直连你维护的上游数开服务 :8001，
      可查看业务群不可见的原始脏订单明细、清洗规则诊断与 Agent Card 健康状态。

运行方式:
    export DE_FEISHU_APP_ID="cli_你的第2个DE机器人AppID"
    export DE_FEISHU_APP_SECRET="你的DE机器人AppSecret"
    # 需先启动上游数开服务: .venv/bin/python de_agent_service.py (:8001)
    .venv/bin/python feishu_de_bot_ws.py
"""

import asyncio
import json
import os
import threading
from collections import deque
from typing import Deque, Set

from a2a_contract import (
    build_de_ops_feishu_card,
    call_remote_de_audit,
    fetch_remote_agent_card,
)
from de_agent_service import compute_deterministic_etl_metrics
from feishu_adapter import clean_feishu_text, route_de_ops_command
from feishu_bot_ws import (
    _BackgroundAsyncRunner,
    _MessageDeduplicator,
    _reply_card,
    _reply_text,
    configure_feishu_and_gemini_proxy,
)

DEFAULT_DE_URL = "http://127.0.0.1:8001"


def _run_de_bot_forever(
    app_id: str,
    app_secret: str,
    de_url: str,
    in_background_thread: bool = False,
) -> None:
    """运行 Bot 2（数开值班群飞书长连接网关），支持前台独立运行或内嵌于 de_agent_service 后台线程。"""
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

    async def handle_de_message(message_id: str, chat_id: str, text: str) -> None:
        route = route_de_ops_command(text)
        action = route["action"]
        print(
            f"\n🛠️  [Bot 2 数开值班群收到指令] chat={chat_id} | action={action} | text={text}",
            flush=True,
        )

        if action == "help":
            help_text = (
                "🛠️ 【Bot 2 · DE 运维质检机器人】（仅数开内部值班群可见）\n"
                "1) 全量 AI 质检诊断（调 :8001 DE Agent）：发「质检」或「巡检 2026-12-19」\n"
                "2) 0 Token 秒看原始脏订单明细：发「看明细」或「脏订单」\n"
                "3) 查看上游 DE 服务与 A2A 名片状态：发「健康」或「名片」"
            )
            await asyncio.to_thread(_reply_text, api_client, message_id, help_text)
            return

        if action == "health":
            probe = await asyncio.to_thread(fetch_remote_agent_card, de_url)
            if probe.get("reachable"):
                card = probe.get("card") or {}
                msg = (
                    f"✅ 上游数开 Agent 服务在线 ({de_url})\n"
                    f"- Agent 名称: {card.get('display_name')} ({card.get('name')})\n"
                    f"- 归属团队: {card.get('owner_team')}\n"
                    f"- 对外契约: {card.get('skills', [{}])[0].get('output_schema')}"
                )
            else:
                msg = f"❌ 上游数开 Agent 服务不可达 ({de_url})：{probe.get('error')}\n请确认已启动 de_agent_service.py"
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

        focus_date = route["focus_date"]
        await asyncio.to_thread(
            _reply_text,
            api_client,
            message_id,
            f"⏳ 正在呼叫上游数开 Agent ({de_url}/a2a/etl_audit) 深度诊断 {focus_date} 批次脏数据与清洗规则...",
        )
        contract = await asyncio.to_thread(
            call_remote_de_audit,
            de_url,
            focus_date,
            "feishu-de-ops-bot",
        )
        if not contract.get("ok"):
            err = f"❌ 调用上游数开服务失败：{contract.get('error')}"
            print(err, flush=True)
            await asyncio.to_thread(_reply_text, api_client, message_id, err)
            return

        metrics = await asyncio.to_thread(compute_deterministic_etl_metrics)
        card_payload = build_de_ops_feishu_card(contract, dirty_rows=metrics.get("dirty_rows"))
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
                asyncio.to_thread(_reply_text, api_client, message_id, "请发文字指令，例如：质检 / 看明细 / 健康")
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
        bg_runner.submit(handle_de_message(message_id, msg.chat_id or "default", cleaned))

    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(on_message_receive)
        .build()
    )

    print(f"🛠️  [Bot 2 飞书长连接] 正在连接飞书网关 (App ID: {app_id}) -> 本机数开服务: {de_url}", flush=True)
    ws_client = lark.ws.Client(
        app_id,
        app_secret,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    ws_client.start()


def start_de_feishu_bot_in_background(de_url: str) -> bool:
    """若已配置 DE_FEISHU_APP_ID / DE_FEISHU_APP_SECRET，则在独立守护线程中自动启动 Bot 2。"""
    app_id = os.environ.get("DE_FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("DE_FEISHU_APP_SECRET", "").strip()
    if not app_id or not app_secret:
        print(
            "ℹ️  [Bot 2 飞书长连接] 未设置 DE_FEISHU_APP_ID / DE_FEISHU_APP_SECRET，当前仅运行纯 HTTP A2A 服务。",
            flush=True,
        )
        return False

    t = threading.Thread(
        target=_run_de_bot_forever,
        args=(app_id, app_secret, de_url, True),
        name="feishu-bot2-de-ws",
        daemon=True,
    )
    t.start()
    return True


def main() -> None:
    app_id = os.environ.get("DE_FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("DE_FEISHU_APP_SECRET", "").strip()
    de_url = os.environ.get("DE_AGENT_URL", DEFAULT_DE_URL).rstrip("/")

    missing = []
    if not app_id:
        missing.append("DE_FEISHU_APP_ID")
    if not app_secret:
        missing.append("DE_FEISHU_APP_SECRET")

    if missing:
        print("⚠️  缺少 Bot 2（数开内部运维机器人）环境变量: " + ", ".join(missing))
        print("请先在飞书开放平台创建一个仅供数开内部可见的「DE 运维质检机器人」应用，然后在终端设置：")
        print('  export DE_FEISHU_APP_ID="cli_xxxxxxxx"')
        print('  export DE_FEISHU_APP_SECRET="你的AppSecret"')
        print("  .venv/bin/python feishu_de_bot_ws.py")
        return

    _run_de_bot_forever(app_id=app_id, app_secret=app_secret, de_url=de_url, in_background_thread=False)


if __name__ == "__main__":
    main()
