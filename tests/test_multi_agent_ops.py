import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from ops_multi_agent_core import (
    build_morning_brief_feishu_card,
    run_parallel_ops_pipeline,
)


class TestMultiAgentOps(unittest.TestCase):
    def test_specialists_run_truly_in_parallel_and_write_report(self) -> None:
        async def fake_sql(focus_date: str) -> Dict[str, Any]:
            await asyncio.sleep(0.12)
            return {"summary": f"{focus_date} 净 GMV 1000.50 元，环比 +100.1%", "tokens": 500}

        async def fake_etl(focus_date: str) -> Dict[str, Any]:
            await asyncio.sleep(0.12)
            return {"summary": f"{focus_date} 样例脏数据占比 50.0%，已拦截 3 条异常单", "tokens": 400}

        async def fake_lead(
            focus_date: str,
            sql_report: Dict[str, Any],
            etl_report: Dict[str, Any],
        ) -> Dict[str, Any]:
            self.assertTrue(sql_report["ok"])
            self.assertTrue(etl_report["ok"])
            return {
                "summary": f"## 1. 定级：黄灯\n- SQL: {sql_report['summary']}\n- ETL: {etl_report['summary']}",
                "tokens": 300,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            report_file = Path(tmpdir) / "morning_ops_brief.md"
            outcome = asyncio.run(
                run_parallel_ops_pipeline(
                    focus_date="2026-12-19",
                    sql_analyst_fn=fake_sql,
                    etl_auditor_fn=fake_etl,
                    ops_lead_fn=fake_lead,
                    report_path=report_file,
                )
            )

            self.assertTrue(outcome["ok"])
            self.assertTrue(outcome["all_specialists_ok"])
            # 两个 0.12s 任务并行执行，总墙钟时间应明显小于串行 0.24s
            self.assertLess(outcome["timing"]["parallel_wall_sec"], 0.22)
            self.assertGreater(outcome["timing"]["saved_sec"], 0.05)
            self.assertEqual(outcome["tokens"]["total"], 1200)
            self.assertTrue(report_file.exists())
            saved_text = report_file.read_text(encoding="utf-8")
            self.assertIn("1000.50", saved_text)
            self.assertIn("50.0%", saved_text)

            card = build_morning_brief_feishu_card(outcome)
            self.assertEqual(card["card"]["schema"], "2.0")
            self.assertEqual(card["card"]["header"]["template"], "blue")
            self.assertIn("2026-12-19", card["card"]["header"]["title"]["content"])

    def test_fault_isolation_when_one_specialist_fails(self) -> None:
        async def fake_sql(focus_date: str) -> Dict[str, Any]:
            return {"summary": "净 GMV 1000.50 元", "tokens": 200}

        async def broken_etl(focus_date: str) -> Dict[str, Any]:
            raise RuntimeError("模拟 CSV 磁盘读取超时")

        async def fake_lead(
            focus_date: str,
            sql_report: Dict[str, Any],
            etl_report: Dict[str, Any],
        ) -> Dict[str, Any]:
            self.assertTrue(sql_report["ok"])
            self.assertFalse(etl_report["ok"])
            self.assertIn("降级告警", etl_report["summary"])
            return {"summary": "已基于 SQL 专员数据输出降级晨会简报，ETL 需人工复查。", "tokens": 150}

        outcome = asyncio.run(
            run_parallel_ops_pipeline(
                focus_date="2026-12-19",
                sql_analyst_fn=fake_sql,
                etl_auditor_fn=broken_etl,
                ops_lead_fn=fake_lead,
            )
        )
        self.assertTrue(outcome["ok"])
        self.assertFalse(outcome["all_specialists_ok"])
        self.assertIn("模拟 CSV 磁盘读取超时", outcome["etl_report"]["error"])
        self.assertEqual(outcome["tokens"]["total"], 350)

        card = build_morning_brief_feishu_card(outcome)
        # 单路降级时卡片标题栏自动切换为橙色告警
        self.assertEqual(card["card"]["header"]["template"], "orange")


if __name__ == "__main__":
    unittest.main()
