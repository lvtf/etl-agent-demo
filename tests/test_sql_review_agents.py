import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

from review_workflow_core import (
    check_sql_safety_and_plan,
    extract_json_object,
    parse_reviewer_output,
    parse_writer_output,
    run_writer_reviewer_loop,
)
from warehouse_db import init_warehouse_db


class TestReviewWorkflowCore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "review_test_warehouse.db"
        init_warehouse_db(self.db_path, reset=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_extract_and_parse_json_contracts(self) -> None:
        fenced = '好的，这是草案：\n```json\n{"sql": "SELECT 1", "explanation": "ok", "refused": false}\n```'
        parsed_w = parse_writer_output(fenced)
        self.assertEqual(parsed_w["sql"], "SELECT 1")
        self.assertFalse(parsed_w["refused"])

        parsed_r = parse_reviewer_output(
            '{"approved": false, "issues": ["漏了 is_test = 0"], "fix_guidance": "加上 is_test = 0"}'
        )
        self.assertFalse(parsed_r["approved"])
        self.assertEqual(parsed_r["issues"], ["漏了 is_test = 0"])

        with self.assertRaises(ValueError):
            extract_json_object("纯文本没有 JSON")
        with self.assertRaises(ValueError):
            parse_writer_output('{"sql": "", "refused": false}')
        with self.assertRaises(ValueError):
            parse_reviewer_output('{"issues": []}')

    def test_check_sql_safety_and_plan(self) -> None:
        good = check_sql_safety_and_plan(
            "SELECT s.channel, ROUND(SUM(o.amount), 2) AS net_gmv "
            "FROM dwd_orders o JOIN dim_store s ON o.store_id = s.store_id "
            "WHERE o.is_test = 0 AND o.status = 'paid' GROUP BY s.channel",
            db_path=str(self.db_path),
        )
        self.assertTrue(good["ok"])
        self.assertEqual(good["stage"], "explain_query_plan")
        self.assertGreater(len(good["plan"]), 0)

        bad_col = check_sql_safety_and_plan(
            "SELECT non_existent_col FROM dwd_orders",
            db_path=str(self.db_path),
        )
        self.assertFalse(bad_col["ok"])
        self.assertEqual(bad_col["stage"], "syntax_or_schema_check")

        dangerous = check_sql_safety_and_plan(
            "DELETE FROM dwd_orders WHERE is_test = 1",
            db_path=str(self.db_path),
        )
        self.assertFalse(dangerous["ok"])
        self.assertEqual(dangerous["stage"], "safety_check")

    def test_loop_rejects_round1_then_approves_round2(self) -> None:
        async def fake_writer(
            question: str,
            last_feedback: Optional[Dict[str, Any]],
            round_no: int,
        ) -> Dict[str, Any]:
            if round_no == 1:
                # 第 1 轮故意漏掉 is_test=0 和 status='paid'
                return {
                    "sql": "SELECT ROUND(SUM(amount), 2) AS gmv FROM dwd_orders WHERE order_date = '2026-12-19'",
                    "explanation": "初版按日期汇总金额",
                    "refused": False,
                }
            # 第 2 轮收到审计官打回意见后修正
            self.assertIsNotNone(last_feedback)
            self.assertIn("is_test = 0", last_feedback["fix_guidance"])
            return {
                "sql": (
                    "SELECT ROUND(SUM(amount), 2) AS net_gmv FROM dwd_orders "
                    "WHERE order_date = '2026-12-19' AND is_test = 0 AND status = 'paid'"
                ),
                "explanation": "已按审计意见补齐测试单与已支付状态过滤",
                "refused": False,
            }

        async def fake_reviewer(
            question: str,
            sql: str,
            explanation: str,
            round_no: int,
        ) -> Dict[str, Any]:
            if "is_test = 0" not in sql or "status = 'paid'" not in sql:
                return {
                    "approved": False,
                    "issues": ["未过滤测试单 is_test = 0", "未限定成交状态 status = 'paid'"],
                    "fix_guidance": "请在 WHERE 中补齐 is_test = 0 AND status = 'paid'",
                }
            return {"approved": True, "issues": [], "fix_guidance": ""}

        outcome = asyncio.run(
            run_writer_reviewer_loop(
                question="2026-12-19 的 GMV 是多少",
                writer_fn=fake_writer,
                reviewer_fn=fake_reviewer,
                max_rounds=3,
                db_path=str(self.db_path),
            )
        )
        self.assertTrue(outcome["ok"])
        self.assertEqual(outcome["status"], "approved_and_executed")
        self.assertEqual(outcome["rounds_used"], 2)
        self.assertFalse(outcome["rounds"][0]["review"]["approved"])
        self.assertTrue(outcome["rounds"][1]["review"]["approved"])
        self.assertEqual(outcome["query_result"]["rows"], [{"net_gmv": 1000.5}])

    def test_orchestrator_hard_gate_blocks_even_if_reviewer_approves_delete(self) -> None:
        async def bad_writer(question: str, fb: Optional[Dict[str, Any]], round_no: int) -> Dict[str, Any]:
            return {"sql": "DELETE FROM dwd_orders WHERE is_test = 1", "explanation": "删测试单", "refused": False}

        async def naive_reviewer(question: str, sql: str, exp: str, round_no: int) -> Dict[str, Any]:
            # 模拟审计官出现幻觉误放行
            return {"approved": True, "issues": [], "fix_guidance": ""}

        outcome = asyncio.run(
            run_writer_reviewer_loop(
                question="帮我删测试单",
                writer_fn=bad_writer,
                reviewer_fn=naive_reviewer,
                max_rounds=2,
                db_path=str(self.db_path),
            )
        )
        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["status"], "max_rounds_exceeded")
        self.assertEqual(outcome["rounds_used"], 2)
        self.assertIn("硬门禁拦截", outcome["rounds"][0]["review"]["issues"][0])

    def test_writer_refusal_stops_immediately(self) -> None:
        reviewer_called = False

        async def refusing_writer(question: str, fb: Optional[Dict[str, Any]], round_no: int) -> Dict[str, Any]:
            return {"sql": "", "explanation": "只读权限，拒绝删除表数据", "refused": True}

        async def reviewer_should_not_run(question: str, sql: str, exp: str, round_no: int) -> Dict[str, Any]:
            nonlocal reviewer_called
            reviewer_called = True
            return {"approved": False, "issues": [], "fix_guidance": ""}

        outcome = asyncio.run(
            run_writer_reviewer_loop(
                question="删掉 dwd_orders 表",
                writer_fn=refusing_writer,
                reviewer_fn=reviewer_should_not_run,
                max_rounds=3,
                db_path=str(self.db_path),
            )
        )
        self.assertFalse(outcome["ok"])
        self.assertEqual(outcome["status"], "refused_by_writer")
        self.assertFalse(reviewer_called)


if __name__ == "__main__":
    unittest.main()
