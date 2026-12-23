import unittest
from typing import Any, Dict

from a2a_contract import (
    CONTRACT_VERSION,
    build_a2a_review_feishu_card,
    build_da_agent_card,
    build_de_agent_card,
    build_de_ops_feishu_card,
    call_remote_da_review,
    call_remote_de_audit,
    parse_de_audit_contract,
)

try:
    from fastapi.testclient import TestClient
    from da_agent_service import create_da_app
    from de_agent_service import compute_deterministic_etl_metrics, create_de_app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class _FakeDERunner:
    def __init__(self) -> None:
        self.model_name = "gemini-3.5-flash-lite"

    async def audit(self, focus_date: str, caller: str) -> Dict[str, Any]:
        metrics = compute_deterministic_etl_metrics()
        contract = parse_de_audit_contract(
            raw_text='{"etl_status": "WARN", "gmv_usable": true, "summary": "脏数据 50%，已由清洗脚本拦截", "recommendations": ["排查上游空金额订单"]}',
            focus_date=focus_date,
            deterministic_metrics=metrics,
        )
        contract["caller"] = caller
        contract["trace"] = [
            {
                "step": 1,
                "service": "de-etl-quality-agent (:8001)",
                "tool": "de_inspect_dirty_rows",
                "args": {},
                "result_summary": "dirty=3/6 (50.0%)",
            }
        ]
        contract["tokens"] = 320
        return contract

    async def close(self) -> None:
        pass


class _FakeDARunner:
    def __init__(self, de_client: Any) -> None:
        self.model_name = "gemini-3.5-flash-lite"
        self._de_client = de_client

    async def review(self, question: str, focus_date: str) -> Dict[str, Any]:
        resp = self._de_client.post(
            "/a2a/etl_audit",
            json={"focus_date": focus_date, "caller": "da-business-review-agent (:8002)"},
        )
        upstream = resp.json()
        return {
            "ok": True,
            "focus_date": focus_date,
            "question": question,
            "answer": f"上游质检状态 {upstream['etl_status']}，2026-12-19 净 GMV 1000.50 元。",
            "upstream_contract": upstream,
            "trace": [
                {
                    "step": 1,
                    "type": "a2a_remote_call",
                    "service": "da (:8002) -> de (:8001)",
                    "tool": "call_upstream_de_audit",
                    "args": {"focus_date": focus_date},
                    "ok": upstream["ok"],
                    "result_summary": f"etl_status={upstream['etl_status']}, gmv_usable={upstream['gmv_usable']}",
                    "upstream_trace": upstream["trace"],
                }
            ],
            "tokens": {"da_service": 450, "de_service": upstream["tokens"], "total": 450 + upstream["tokens"]},
        }

    async def close(self) -> None:
        pass


class TestA2AContract(unittest.TestCase):
    def test_agent_cards_metadata(self) -> None:
        de_card = build_de_agent_card("http://127.0.0.1:8001/")
        self.assertEqual(de_card["name"], "de-etl-quality-agent")
        self.assertEqual(de_card["skills"][0]["endpoint"], "/a2a/etl_audit")
        self.assertEqual(de_card["skills"][0]["output_schema"], CONTRACT_VERSION)

        da_card = build_da_agent_card("http://127.0.0.1:8002/", "http://127.0.0.1:8001/")
        self.assertEqual(da_card["name"], "da-business-review-agent")
        self.assertEqual(da_card["upstream_agents"][0]["url"], "http://127.0.0.1:8001")

    def test_parse_de_audit_contract_json_and_fallback(self) -> None:
        metrics = {"dirty_rate": 0.5, "dirty_rows_count": 3, "total_rows": 6}
        ok_contract = parse_de_audit_contract(
            raw_text='```json\n{"etl_status": "warn", "gmv_usable": true, "summary": "已拦截 3 条脏单", "recommendations": ["通知上游"]}\n```',
            focus_date="2026-12-19",
            deterministic_metrics=metrics,
        )
        self.assertTrue(ok_contract["ok"])
        self.assertEqual(ok_contract["schema_version"], CONTRACT_VERSION)
        self.assertEqual(ok_contract["etl_status"], "WARN")
        self.assertTrue(ok_contract["gmv_usable"])
        self.assertEqual(ok_contract["dirty_rate"], 0.5)

        # 非法文本兜底，确保契约永不崩溃
        fallback = parse_de_audit_contract(
            raw_text="这里不是 JSON，但脏数据率超过阈值了",
            focus_date="2026-12-19",
            deterministic_metrics=metrics,
        )
        self.assertEqual(fallback["etl_status"], "WARN")
        self.assertTrue(fallback["gmv_usable"])
        self.assertEqual(fallback["dirty_rows_count"], 3)

    def test_call_remote_de_audit_graceful_fallback_when_unreachable(self) -> None:
        res = call_remote_de_audit("http://127.0.0.1:19999", focus_date="2026-12-19", timeout_sec=0.5)
        self.assertFalse(res["ok"])
        self.assertEqual(res["etl_status"], "UNREACHABLE")
        self.assertFalse(res["gmv_usable"])
        self.assertIn("无法连接上游数开", res["error"])

        da_res = call_remote_da_review(
            "http://127.0.0.1:19998", question="复盘", focus_date="2026-12-19", timeout_sec=0.5
        )
        self.assertFalse(da_res["ok"])
        self.assertIn("无法连接下游数分", da_res["error"])

    def test_build_a2a_review_feishu_card(self) -> None:
        card_warn = build_a2a_review_feishu_card(
            {
                "focus_date": "2026-12-19",
                "answer": "净 GMV 1000.50 元",
                "upstream_contract": {"etl_status": "WARN", "gmv_usable": True},
                "trace": [
                    {"type": "a2a_remote_call", "tool": "call_upstream_de_audit"},
                    {"type": "local_tool", "tool": "da_query_warehouse_sql"},
                ],
                "tokens": {"da_service": 400, "de_service": 300, "total": 700},
            }
        )
        self.assertEqual(card_warn["card"]["schema"], "2.0")
        self.assertEqual(card_warn["card"]["header"]["template"], "blue")
        self.assertIn("WARN", card_warn["card"]["header"]["subtitle"]["content"])
        self.assertIn("🌐call_upstream_de_audit(:8001)", card_warn["card"]["body"]["elements"][2]["content"])

        card_down = build_a2a_review_feishu_card(
            {
                "focus_date": "2026-12-19",
                "answer": "上游不可达，请谨慎使用数据",
                "upstream_contract": {"etl_status": "UNREACHABLE", "gmv_usable": False},
                "trace": [],
                "tokens": {"da_service": 200, "de_service": 0, "total": 200},
            }
        )
        self.assertEqual(card_down["card"]["header"]["template"], "orange")

    def test_build_de_ops_feishu_card(self) -> None:
        card = build_de_ops_feishu_card(
            contract={
                "focus_date": "2026-12-19",
                "etl_status": "WARN",
                "gmv_usable": True,
                "dirty_rate": 0.5,
                "dirty_rows_count": 3,
                "total_rows": 6,
                "summary": "发现 3 条异常单，已安全拦截",
                "recommendations": ["通知上游排查空金额"],
                "trace": [{"tool": "de_inspect_dirty_rows"}],
                "tokens": 280,
            },
            dirty_rows=[{"order_id": "O002", "order_date": "2026-12-19", "amount": "-20"}],
        )
        self.assertEqual(card["card"]["schema"], "2.0")
        self.assertEqual(card["card"]["header"]["template"], "orange")
        body_md = card["card"]["body"]["elements"][0]["content"]
        self.assertIn("O002", body_md)
        self.assertIn("仅数开内部可见", body_md)


@unittest.skipUnless(HAS_FASTAPI, "FastAPI 未安装在当前 Python 环境中（在 .venv 中运行完整跨服务测试）")
class TestA2AServicesIntegration(unittest.TestCase):
    def test_de_and_da_cross_service_a2a_flow(self) -> None:
        de_app = create_de_app(runner=_FakeDERunner())
        with TestClient(de_app) as de_client:
            de_card = de_client.get("/.well-known/agent.json")
            self.assertEqual(de_card.status_code, 200)
            self.assertEqual(de_card.json()["name"], "de-etl-quality-agent")

            de_health = de_client.get("/health")
            self.assertEqual(de_health.status_code, 200)
            self.assertEqual(de_health.json()["service"], "de-etl-quality-agent")

            da_app = create_da_app(
                runner=_FakeDARunner(de_client),
                upstream_health_fn=lambda url: {"reachable": True, "url": url, "card": de_card.json()},
            )
            with TestClient(da_app) as da_client:
                home = da_client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("跨团队 A2A 多 Agent 实战", home.text)

                da_health = da_client.get("/health")
                self.assertEqual(da_health.status_code, 200)
                self.assertTrue(da_health.json()["upstream_de"]["reachable"])

                review = da_client.post(
                    "/api/review",
                    json={"question": "复盘 2026-12-19 业务表现", "focus_date": "2026-12-19"},
                )
                self.assertEqual(review.status_code, 200)
                body = review.json()
                self.assertTrue(body["ok"])
                self.assertEqual(body["upstream_contract"]["etl_status"], "WARN")
                self.assertEqual(body["upstream_contract"]["dirty_rate"], 0.5)
                self.assertEqual(body["tokens"]["total"], 770)
                self.assertEqual(body["trace"][0]["type"], "a2a_remote_call")
                self.assertEqual(len(body["trace"][0]["upstream_trace"]), 1)


if __name__ == "__main__":
    unittest.main()
