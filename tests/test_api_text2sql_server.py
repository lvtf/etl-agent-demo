import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from feishu_adapter import (
    build_feishu_card_reply,
    classify_business_intent,
    clean_feishu_text,
    parse_feishu_webhook,
    route_de_ops_command,
    route_feishu_command,
)
from warehouse_db import init_warehouse_db

try:
    from fastapi.testclient import TestClient
    from api_text2sql_server import create_app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class _FakeSessionManager:
    """单元测试用的零网络 Fake Agent 管理器，用于验证 FastAPI 路由与会话管理。"""

    def __init__(self) -> None:
        self.model_name = "gemini-3.5-flash-lite"
        self.history: Dict[str, List[str]] = {}
        self.closed = False

    def active_session_count(self) -> int:
        return len(self.history)

    async def ask(self, question: str, session_id: str = "web:default") -> Dict[str, Any]:
        self.history.setdefault(session_id, []).append(question)
        return {
            "ok": True,
            "session_id": session_id,
            "question": question,
            "answer": f"收到问题：{question}（2026-12-19 净 GMV = 1000.50 元）",
            "trace": [
                {
                    "step": 1,
                    "tool": "read_metrics_catalog",
                    "args": {},
                    "ok": True,
                    "result_summary": "已读取 docs/metrics_catalog.md",
                },
                {
                    "step": 2,
                    "tool": "query_warehouse_sql",
                    "args": {"sql": "SELECT ROUND(SUM(amount),2) FROM dwd_orders WHERE is_test=0 AND status='paid'"},
                    "ok": True,
                    "result_summary": "ok=True, row_count=1, rows=[{'net_gmv': 1000.5}]",
                },
            ],
            "usage": {
                "prompt_token_count": 100,
                "cached_content_token_count": 0,
                "candidates_token_count": 50,
                "thoughts_token_count": 0,
                "total_token_count": 150,
            },
        }

    async def reset_session(self, session_id: str) -> bool:
        return self.history.pop(session_id, None) is not None

    async def close_all(self) -> None:
        self.closed = True
        self.history.clear()


class TestFeishuAdapter(unittest.TestCase):
    def test_clean_feishu_text_strips_mentions(self) -> None:
        self.assertEqual(
            clean_feishu_text("@_user_1  2026-12-19 的 GMV 是多少？ "),
            "2026-12-19 的 GMV 是多少？",
        )

    def test_parse_url_verification_challenge(self) -> None:
        parsed = parse_feishu_webhook(
            {"type": "url_verification", "challenge": "abc-123-xyz", "token": "t"}
        )
        self.assertEqual(parsed, {"mode": "challenge", "challenge": "abc-123-xyz"})

    def test_parse_feishu_v2_event_message(self) -> None:
        payload = {
            "schema": "2.0",
            "header": {"event_type": "im.message.receive_v1"},
            "event": {
                "sender": {"sender_id": {"open_id": "ou_123"}},
                "message": {
                    "chat_id": "oc_group_001",
                    "content": json.dumps({"text": "@_user_1 昨天 GMV 按渠道拆一下"}),
                },
            },
        }
        parsed = parse_feishu_webhook(payload)
        self.assertEqual(parsed["mode"], "message")
        self.assertEqual(parsed["question"], "昨天 GMV 按渠道拆一下")
        self.assertEqual(parsed["session_id"], "feishu:oc_group_001")

    def test_parse_simple_debug_payload_and_ignored(self) -> None:
        simple = parse_feishu_webhook({"text": "按城市拆一下", "session_id": "feishu:dev"})
        self.assertEqual(simple["mode"], "message")
        self.assertEqual(simple["question"], "按城市拆一下")
        self.assertEqual(simple["session_id"], "feishu:dev")

        ignored = parse_feishu_webhook({"event": {"message": {"content": '{"text": "@_user_1   "}'}}})
        self.assertEqual(ignored["mode"], "ignored")

    def test_build_feishu_card_reply(self) -> None:
        card = build_feishu_card_reply(
            question="昨天 GMV 是多少",
            answer="1000.50 元&nbsp;\n```sql\nSELECT 1;\n```",
            trace=[{"tool": "read_metrics_catalog"}, {"tool": "query_warehouse_sql"}],
            session_id="feishu:oc_1",
        )
        self.assertEqual(card["msg_type"], "interactive")
        self.assertEqual(card["card"]["schema"], "2.0")
        self.assertIn("昨天 GMV 是多少", card["card"]["header"]["subtitle"]["content"])
        elements = card["card"]["body"]["elements"]
        self.assertIn("1000.50 元", elements[0]["content"])
        self.assertNotIn("&nbsp;", elements[0]["content"])
        self.assertIn("read_metrics_catalog -> query_warehouse_sql", elements[2]["content"])

    def test_route_feishu_command(self) -> None:
        self.assertEqual(route_feishu_command("重置会话"), {"action": "reset"})
        self.assertEqual(route_feishu_command("/help"), {"action": "help"})
        self.assertEqual(
            route_feishu_command("晨会巡检"),
            {"action": "morning_ops", "focus_date": "2026-12-19"},
        )
        self.assertEqual(
            route_feishu_command("@_user_1 /ops 2026-12-18"),
            {"action": "morning_ops", "focus_date": "2026-12-18"},
        )
        a2a_default = route_feishu_command("业务复盘")
        self.assertEqual(a2a_default["action"], "a2a_review")
        self.assertEqual(a2a_default["focus_date"], "2026-12-19")
        a2a_custom = route_feishu_command("@_user_1 /a2a 2026-12-18 渠道波动原因")
        self.assertEqual(a2a_custom["action"], "a2a_review")
        self.assertEqual(a2a_custom["focus_date"], "2026-12-18")
        self.assertIn("渠道波动原因", a2a_custom["question"])
        self.assertEqual(
            route_feishu_command("昨天 GMV 是多少")["action"],
            "ask",
        )
        # 自然语言自动意图分流：无需用户背 /a2a 指令
        auto_a2a = route_feishu_command("帮我看看 2026-12-19 的大盘数据准不准，有没有异常")
        self.assertEqual(auto_a2a["action"], "a2a_review")
        self.assertEqual(auto_a2a["focus_date"], "2026-12-19")
        self.assertIn("intent_router", auto_a2a["routed_by"])

        intent_sql = classify_business_intent("按渠道拆一下昨天的成交额")
        self.assertEqual(intent_sql["intent"], "simple_sql")

    def test_route_de_ops_command(self) -> None:
        self.assertEqual(route_de_ops_command("帮助")["action"], "help")
        self.assertEqual(route_de_ops_command("健康")["action"], "health")
        self.assertEqual(route_de_ops_command("看明细")["action"], "dirty_rows")
        audit = route_de_ops_command("@_user_1 质检 2026-12-18")
        self.assertEqual(audit["action"], "audit")
        self.assertEqual(audit["focus_date"], "2026-12-18")


@unittest.skipUnless(HAS_FASTAPI, "FastAPI 未安装在当前 Python 环境中（在 .venv 中运行完整 HTTP 测试）")
class TestFastApiServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "api_test_warehouse.db"
        init_warehouse_db(self.db_path, reset=True)
        self.manager = _FakeSessionManager()
        self.app = create_app(manager=self.manager, db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_web_ui_and_health(self) -> None:
        with TestClient(self.app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("数仓 Text-to-SQL 在线取数助手", home.text)

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            data = health.json()
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["table_count"], 2)
            self.assertEqual(data["tables"], ["dim_store", "dwd_orders"])

    def test_ask_and_session_reset(self) -> None:
        with TestClient(self.app) as client:
            res = client.post(
                "/api/ask",
                json={"question": "2026-12-19 的 GMV 是多少", "session_id": "web:u1"},
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["session_id"], "web:u1")
            self.assertEqual(len(body["trace"]), 2)
            self.assertIn("1000.50", body["answer"])

            reset_res = client.post("/api/sessions/web:u1/reset")
            self.assertEqual(reset_res.status_code, 200)
            self.assertTrue(reset_res.json()["reset"])

        self.assertTrue(self.manager.closed)

    def test_feishu_webhook_challenge_and_message(self) -> None:
        with TestClient(self.app) as client:
            ch = client.post(
                "/api/feishu/webhook",
                json={"type": "url_verification", "challenge": "feishu-verify-token"},
            )
            self.assertEqual(ch.status_code, 200)
            self.assertEqual(ch.json(), {"challenge": "feishu-verify-token"})

            msg = client.post(
                "/api/feishu/webhook",
                json={
                    "schema": "2.0",
                    "event": {
                        "message": {
                            "chat_id": "oc_test_chat",
                            "content": json.dumps({"text": "@_user_1 昨天 GMV 是多少"}),
                        }
                    },
                },
            )
            self.assertEqual(msg.status_code, 200)
            body = msg.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["session_id"], "feishu:oc_test_chat")
            self.assertEqual(body["question"], "昨天 GMV 是多少")
            self.assertEqual(body["feishu_reply"]["msg_type"], "interactive")


if __name__ == "__main__":
    unittest.main()
