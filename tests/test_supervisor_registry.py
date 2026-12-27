"""个人总控小秘书控制面（AgentRegistry / CallAuditLedger / 普通 HTTP 调度）单元测试。"""

import unittest

from agent_registry_core import (
    AgentRegistry,
    CallAuditLedger,
    dispatch_da_task,
    dispatch_de_task,
)

try:
    from fastapi.testclient import TestClient
    from supervisor_agent_service import create_supervisor_app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class TestAgentRegistryCore(unittest.TestCase):
    def test_refresh_all_distinguishes_online_and_offline_agents(self) -> None:
        def fake_health_probe(url: str):
            if url.endswith(":8001"):
                return {
                    "reachable": True,
                    "health": {
                        "status": "ok",
                        "service": "de-agent",
                        "display_name": "DE 数开助手 Agent",
                        "backend": "acp",
                        "model": "gemini-4-neon-medium",
                        "feishu_de_bot_configured": True,
                    },
                }
            return {"reachable": False, "error": "Connection refused"}

        reg = AgentRegistry(health_probe_fn=fake_health_probe)
        by_id = {a["agent_id"]: a for a in reg.refresh_all()}

        self.assertEqual(by_id["de-agent"]["status"], "online")
        self.assertEqual(by_id["de-agent"]["model"], "gemini-4-neon-medium")
        self.assertTrue(by_id["de-agent"]["feishu_bot"]["attached"])
        self.assertIn("DE 飞书机器人", by_id["de-agent"]["feishu_bot"]["label"])

        self.assertEqual(by_id["da-agent"]["status"], "offline")
        self.assertIsNone(by_id["da-agent"]["feishu_bot"]["attached"])
        self.assertIn("Connection refused", by_id["da-agent"]["error"])

        roster_prompt = reg.build_supervisor_roster_prompt()
        self.assertIn("[ONLINE] de-agent", roster_prompt)
        self.assertIn("feishu_bot=DE 飞书机器人", roster_prompt)
        self.assertIn("[OFFLINE] da-agent", roster_prompt)

    def test_feishu_bot_detection_variants(self) -> None:
        def fake_health_probe(url: str):
            if url.endswith(":8002"):
                return {"reachable": True, "health": {"status": "ok", "feishu_da_bot_configured": False}}
            return {"reachable": True, "health": {"status": "ok"}}

        reg = AgentRegistry(health_probe_fn=fake_health_probe)
        by_id = {a["agent_id"]: a for a in reg.refresh_all()}
        self.assertFalse(by_id["da-agent"]["feishu_bot"]["attached"])
        self.assertIn("纯 HTTP 模式", by_id["da-agent"]["feishu_bot"]["label"])
        self.assertIsNone(by_id["de-agent"]["feishu_bot"]["attached"])
        self.assertIn("无内置飞书机器人", by_id["de-agent"]["feishu_bot"]["label"])

    def test_dynamic_register_and_unregister_custom_agent(self) -> None:
        reg = AgentRegistry(
            initial_entries=[],
            health_probe_fn=lambda url: {
                "reachable": True,
                "health": {"status": "ok", "service": "sql-helper", "display_name": "SQL 助手"},
            },
        )
        added = reg.register_agent("http://127.0.0.1:8003/")
        self.assertEqual(added["agent_id"], "sql-helper")
        self.assertEqual(added["status"], "online")
        self.assertEqual(len(reg.list_agents()), 1)

        with self.assertRaises(ValueError):
            reg.register_agent("ftp://invalid-host")

        self.assertTrue(reg.unregister_agent("sql-helper"))
        self.assertFalse(reg.unregister_agent("not-exist"))
        self.assertEqual(len(reg.list_agents()), 0)

    def test_dispatch_and_audit_ledger_tracks_success_failure_and_tokens(self) -> None:
        reg = AgentRegistry(health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok"}})
        ledger = CallAuditLedger()

        de_res = dispatch_de_task(
            registry=reg,
            ledger=ledger,
            message="查一下脏数据占比",
            de_caller=lambda base_url, msg, sid: {"ok": True, "answer": "脏数据 50%，已拦截", "tokens": 1200},
        )
        self.assertTrue(de_res["ok"])

        da_res = dispatch_da_task(
            registry=reg,
            ledger=ledger,
            question="查一下 2026-12-19 的 GMV",
            da_caller=lambda base_url, q, sid: {"ok": False, "error": "Connection refused"},
        )
        self.assertFalse(da_res["ok"])

        ledger.record_supervisor_turn(tokens=800)
        stats = ledger.get_stats()
        self.assertEqual(stats["total_delegated_calls"], 2)
        self.assertEqual(stats["success_calls"], 1)
        self.assertEqual(stats["failed_calls"], 1)
        self.assertAlmostEqual(stats["success_rate"], 0.5)
        self.assertEqual(stats["supervisor_tokens"], 800)
        self.assertEqual(stats["delegated_tokens"], 1200)
        self.assertEqual(stats["grand_total_tokens"], 2000)


@unittest.skipUnless(HAS_FASTAPI, "系统 Python 未安装 fastapi/httpx，跳过 FastAPI 控制面接口测试")
class TestSupervisorFastAPI(unittest.TestCase):
    def test_supervisor_endpoints_end_to_end(self) -> None:
        reg = AgentRegistry(
            health_probe_fn=lambda url: {
                "reachable": True,
                "health": {"status": "ok", "backend": "acp", "model": "gemini-4-neon-medium"},
            }
        )
        ledger = CallAuditLedger()

        class FakeSupervisorRunner:
            backend = "acp"
            model_name = "gemini-4-neon-medium"

            async def set_model(self, m: str) -> str:
                self.model_name = "claude-opus-5-5-medium" if m == "opus" else m
                return self.model_name

            async def ask(self, question: str):
                ledger.record_supervisor_turn(tokens=321)
                return {
                    "ok": True,
                    "question": question,
                    "answer": "已完成 DE 排查与 DA 取数汇总。",
                    "trace": [
                        {
                            "step": 1,
                            "type": "http_delegate",
                            "service": "supervisor -> de-agent",
                            "tool": "call_de_agent",
                            "args": {"message": "查脏数据"},
                            "ok": True,
                            "result_summary": "ok=True, tokens=100",
                        }
                    ],
                    "tokens": {"supervisor": 321, "de_service": 100, "da_service": 200, "turn_total": 621},
                    "registry_snapshot": reg.list_agents(),
                    "audit_stats": ledger.get_stats(),
                }

        app = create_supervisor_app(registry=reg, ledger=ledger, runner=FakeSupervisorRunner())
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/health").json()["backend"], "acp")
            self.assertEqual(len(client.get("/api/registry").json()["agents"]), 2)

            add_resp = client.post(
                "/api/registry/register",
                json={"url": "http://127.0.0.1:8009", "alias": "custom-eval-agent"},
            )
            self.assertEqual(add_resp.status_code, 200)
            self.assertEqual(client.post("/api/registry/register", json={"url": "ftp://invalid"}).status_code, 400)
            self.assertEqual(client.delete("/api/registry/custom-eval-agent").status_code, 200)

            ask_resp = client.post("/api/concierge/ask", json={"question": "全网体检"})
            self.assertEqual(ask_resp.status_code, 200)
            self.assertEqual(ask_resp.json()["tokens"]["turn_total"], 621)
            self.assertEqual(client.get("/api/audit").json()["stats"]["supervisor_tokens"], 321)

            from unittest import mock

            with mock.patch("supervisor_agent_service.http_post_json", return_value={"ok": True, "model": "claude-opus-5-5-medium"}):
                m_resp = client.post("/api/model", json={"model": "opus", "sync_workers": True})
                self.assertEqual(m_resp.status_code, 200)
                self.assertEqual(m_resp.json()["model"], "claude-opus-5-5-medium")
                self.assertEqual(len(m_resp.json()["workers"]), 2)
                self.assertTrue(all(w["ok"] for w in m_resp.json()["workers"]))


if __name__ == "__main__":
    unittest.main()
