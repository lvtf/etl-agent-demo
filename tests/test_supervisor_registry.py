"""针对确定性控制面（Agent Registry + CallAuditLedger）与总控小秘书服务 (:8000) 的单元测试。"""

import unittest

from agent_registry_core import (
    AgentRegistry,
    CallAuditLedger,
    build_supervisor_agent_card,
    dispatch_da_review,
    dispatch_de_audit,
)

try:
    from fastapi.testclient import TestClient
    from supervisor_agent_service import create_supervisor_app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class TestAgentRegistryCore(unittest.TestCase):
    def test_refresh_all_distinguishes_online_and_offline_agents(self):
        def fake_card_probe(url: str):
            if url.endswith(":8001"):
                return {
                    "reachable": True,
                    "url": f"{url}/.well-known/agent.json",
                    "card": {
                        "name": "de-etl-quality-agent",
                        "display_name": "数开质检 Agent",
                        "owner_team": "DE",
                        "description": "审计 CSV 与清洗规则",
                        "skills": [{"id": "etl_audit", "method": "POST", "endpoint": "/a2a/etl_audit", "output_schema": "a2a.etl_audit.v1"}],
                    },
                }
            return {"reachable": False, "url": f"{url}/.well-known/agent.json", "error": "Connection refused"}

        def fake_health_probe(url: str):
            if url.endswith(":8001"):
                return {"reachable": True, "health": {"status": "ok", "feishu_de_bot_configured": True}}
            return {"reachable": False, "error": "Connection refused"}

        reg = AgentRegistry(card_probe_fn=fake_card_probe, health_probe_fn=fake_health_probe)
        agents = reg.refresh_all()
        by_id = {a["agent_id"]: a for a in agents}

        self.assertEqual(by_id["de-etl-quality-agent"]["status"], "online")
        self.assertEqual(by_id["de-etl-quality-agent"]["owner_team"], "DE")
        self.assertTrue(by_id["de-etl-quality-agent"]["feishu_bot"]["attached"])
        self.assertIn("Bot 2", by_id["de-etl-quality-agent"]["feishu_bot"]["label"])
        self.assertEqual(by_id["da-business-review-agent"]["status"], "offline")
        self.assertIsNone(by_id["da-business-review-agent"]["feishu_bot"]["attached"])
        self.assertIn("Connection refused", by_id["da-business-review-agent"]["error"])

        roster_prompt = reg.build_supervisor_roster_prompt()
        self.assertIn("[ONLINE] de-etl-quality-agent", roster_prompt)
        self.assertIn("feishu_bot=Bot 2", roster_prompt)
        self.assertIn("[OFFLINE] da-business-review-agent", roster_prompt)
        self.assertIn("a2a.etl_audit.v1", roster_prompt)

    def test_feishu_bot_detection_variants_and_da_card_skills(self):
        from a2a_contract import build_da_agent_card

        da_card = build_da_agent_card()
        self.assertEqual(da_card["skills"][0]["id"], "business_review")
        self.assertEqual(da_card["skills"][0]["endpoint"], "/api/review")

        def fake_card_probe(url: str):
            return {"reachable": True, "card": {"name": "worker", "display_name": "Worker"}}

        def fake_health_probe(url: str):
            if url.endswith(":8002"):
                return {"reachable": True, "health": {"status": "ok", "feishu_business_bot_configured": False}}
            return {"reachable": True, "health": {"status": "ok"}}

        reg = AgentRegistry(card_probe_fn=fake_card_probe, health_probe_fn=fake_health_probe)
        by_id = {a["agent_id"]: a for a in reg.refresh_all()}
        self.assertFalse(by_id["da-business-review-agent"]["feishu_bot"]["attached"])
        self.assertIn("纯 HTTP 模式", by_id["da-business-review-agent"]["feishu_bot"]["label"])
        self.assertIsNone(by_id["de-etl-quality-agent"]["feishu_bot"]["attached"])
        self.assertIn("无内置飞书机器人", by_id["de-etl-quality-agent"]["feishu_bot"]["label"])

    def test_dynamic_register_and_unregister_custom_agent(self):
        def fake_card_probe(url: str):
            return {
                "reachable": True,
                "card": {
                    "name": "sql-review-agent",
                    "display_name": "SQL 审核官 Agent",
                    "owner_team": "Data Governance",
                    "skills": [{"id": "review_sql", "endpoint": "/a2a/review_sql"}],
                },
            }

        reg = AgentRegistry(
            initial_entries=[],
            card_probe_fn=fake_card_probe,
            health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok"}},
        )
        added = reg.register_agent("http://127.0.0.1:8003/")
        self.assertEqual(added["agent_id"], "sql-review-agent")
        self.assertEqual(added["status"], "online")
        self.assertEqual(added["display_name"], "SQL 审核官 Agent")
        self.assertEqual(len(reg.list_agents()), 1)

        with self.assertRaises(ValueError):
            reg.register_agent("not-a-valid-url")

        self.assertTrue(reg.unregister_agent("sql-review-agent"))
        self.assertFalse(reg.unregister_agent("sql-review-agent"))
        self.assertEqual(len(reg.list_agents()), 0)

    def test_dispatch_and_audit_ledger_tracks_success_failure_and_tokens(self):
        reg = AgentRegistry(
            card_probe_fn=lambda url: {"reachable": False, "error": "mock"},
            health_probe_fn=lambda url: {"reachable": False, "error": "mock"},
        )
        ledger = CallAuditLedger()

        de_res = dispatch_de_audit(
            registry=reg,
            ledger=ledger,
            focus_date="2026-12-19",
            de_caller=lambda base_url, focus_date, caller: {
                "ok": True,
                "etl_status": "WARN",
                "gmv_usable": True,
                "dirty_rate": 0.5,
                "tokens": 1200,
            },
        )
        self.assertTrue(de_res["ok"])

        da_res = dispatch_da_review(
            registry=reg,
            ledger=ledger,
            question="复盘 2026-12-19",
            focus_date="2026-12-19",
            da_caller=lambda base_url, question, focus_date: {
                "ok": False,
                "error": "Connection refused",
            },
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

        card = build_supervisor_agent_card(registered_agents=reg.list_agents())
        self.assertEqual(card["name"], "supervisor-concierge-agent")
        self.assertEqual(len(card["subordinate_agents"]), 2)


@unittest.skipUnless(HAS_FASTAPI, "系统 Python 未安装 fastapi/httpx，跳过 FastAPI 控制面接口测试")
class TestSupervisorFastAPI(unittest.TestCase):
    def test_supervisor_endpoints_end_to_end(self):
        def fake_card_probe(url: str):
            return {
                "reachable": True,
                "card": {
                    "name": "mock-worker",
                    "display_name": f"Mock Worker ({url})",
                    "owner_team": "QA",
                    "skills": [],
                },
            }

        reg = AgentRegistry(
            card_probe_fn=fake_card_probe,
            health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok"}},
        )
        ledger = CallAuditLedger()

        class FakeSupervisorRunner:
            model_name = "mock-supervisor-model"

            async def ask(self, question: str):
                ledger.record_supervisor_turn(tokens=321)
                return {
                    "ok": True,
                    "question": question,
                    "answer": "已完成 DE 质检与 DA 复盘编排。",
                    "trace": [
                        {
                            "step": 1,
                            "type": "a2a_delegate",
                            "service": "supervisor -> de",
                            "tool": "delegate_to_de_quality_agent",
                            "args": {"focus_date": "2026-12-19"},
                            "ok": True,
                            "result_summary": "etl_status=WARN, gmv_usable=True",
                        }
                    ],
                    "tokens": {"supervisor": 321, "de_service": 100, "da_service": 200, "turn_total": 621},
                    "registry_snapshot": reg.list_agents(),
                    "audit_stats": ledger.get_stats(),
                }

        app = create_supervisor_app(registry=reg, ledger=ledger, runner=FakeSupervisorRunner())
        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("个人总控小秘书", home.text)

            card = client.get("/.well-known/agent.json")
            self.assertEqual(card.status_code, 200)
            self.assertEqual(card.json()["name"], "supervisor-concierge-agent")

            reg_resp = client.get("/api/registry")
            self.assertEqual(reg_resp.status_code, 200)
            self.assertEqual(len(reg_resp.json()["agents"]), 2)

            add_resp = client.post(
                "/api/registry/register",
                json={"url": "http://127.0.0.1:8009", "alias": "custom-eval-agent"},
            )
            self.assertEqual(add_resp.status_code, 200)
            self.assertEqual(add_resp.json()["agent"]["agent_id"], "custom-eval-agent")

            bad_resp = client.post("/api/registry/register", json={"url": "ftp://invalid"})
            self.assertEqual(bad_resp.status_code, 400)

            del_resp = client.delete("/api/registry/custom-eval-agent")
            self.assertEqual(del_resp.status_code, 200)

            ask_resp = client.post("/api/concierge/ask", json={"question": "全网体检"})
            self.assertEqual(ask_resp.status_code, 200)
            body = ask_resp.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["tokens"]["turn_total"], 621)

            audit_resp = client.get("/api/audit")
            self.assertEqual(audit_resp.status_code, 200)
            self.assertEqual(audit_resp.json()["stats"]["supervisor_tokens"], 321)


if __name__ == "__main__":
    unittest.main()
