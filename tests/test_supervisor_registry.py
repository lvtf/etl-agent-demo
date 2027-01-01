"""个人总控小秘书控制面（AgentRegistry / CallAuditLedger / 普通 HTTP 调度）单元测试。"""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from etl_agent.registry import (
    AgentRegistry,
    CallAuditLedger,
    dispatch_da_task,
    dispatch_de_task,
)
from etl_agent.runtime.acp_backend import ACP_MODEL_ALIASES

try:
    from fastapi.testclient import TestClient
    from etl_agent.api.supervisor_service import (
        SupervisorHistoryStore,
        build_acp_model_catalog,
        create_supervisor_app,
    )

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
    def _make_fake_runner(self, reg: AgentRegistry, ledger: CallAuditLedger):
        class FakeSupervisorRunner:
            backend = "acp"
            model_name = "gemini-4-neon-medium"

            async def set_model(self, m: str) -> str:
                self.model_name = ACP_MODEL_ALIASES.get(m.lower(), m)
                return self.model_name

            async def ask(self, question: str):
                ledger.record_supervisor_turn(tokens=321)
                return {
                    "ok": True,
                    "question": question,
                    "answer": "已完成 DE 排查与 DA 取数汇总。",
                    "model": self.model_name,
                    "backend": self.backend,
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

        return FakeSupervisorRunner()

    def test_supervisor_endpoints_end_to_end(self) -> None:
        reg = AgentRegistry(
            health_probe_fn=lambda url: {
                "reachable": True,
                "health": {"status": "ok", "backend": "acp", "model": "gemini-4-neon-medium"},
            }
        )
        ledger = CallAuditLedger()
        fake_runner = self._make_fake_runner(reg, ledger)

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "supervisor_history.db"
            app = create_supervisor_app(
                registry=reg,
                ledger=ledger,
                runner=fake_runner,
                history_db_path=db_path,
            )
            with TestClient(app) as client:
                html_resp = client.get("/")
                self.assertEqual(html_resp.status_code, 200)
                self.assertIn("/api/models", html_resp.text)
                self.assertIn("/api/history", html_resp.text)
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
                ask_data = ask_resp.json()
                self.assertEqual(ask_data["tokens"]["turn_total"], 621)
                self.assertIn("elapsed_ms", ask_data)
                self.assertIn("timestamp", ask_data)
                self.assertEqual(client.get("/api/audit").json()["stats"]["supervisor_tokens"], 321)

                with mock.patch(
                    "etl_agent.api.supervisor_service.http_post_json",
                    return_value={"ok": True, "model": "claude-opus-5-5-medium"},
                ):
                    m_resp = client.post("/api/model", json={"model": "opus", "sync_workers": True})
                    self.assertEqual(m_resp.status_code, 200)
                    self.assertEqual(m_resp.json()["model"], "claude-opus-5-5-medium")
                    self.assertEqual(len(m_resp.json()["workers"]), 2)
                    self.assertTrue(all(w["ok"] for w in m_resp.json()["workers"]))

    def test_sqlite_history_persists_across_restart_and_clears(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "history.db"
            reg1 = AgentRegistry(
                health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok", "model": "gemini-4-neon-medium"}}
            )
            ledger1 = CallAuditLedger()
            app1 = create_supervisor_app(
                registry=reg1,
                ledger=ledger1,
                runner=self._make_fake_runner(reg1, ledger1),
                history_db_path=db_path,
            )
            with TestClient(app1) as client1:
                self.assertEqual(client1.get("/api/history").json()["items"], [])
                ask_resp = client1.post("/api/concierge/ask", json={"question": "查一下 2026-12-19 净 GMV"})
                self.assertEqual(ask_resp.status_code, 200)
                items1 = client1.get("/api/history").json()["items"]
                self.assertEqual(len(items1), 1)
                self.assertEqual(items1[0]["question"], "查一下 2026-12-19 净 GMV")
                self.assertEqual(items1[0]["total_tokens"], 621)
                self.assertEqual(items1[0]["model"], "gemini-4-neon-medium")
                self.assertEqual(len(items1[0]["trace"]), 1)
                self.assertEqual(items1[0]["trace"][0]["tool"], "call_de_agent")

            # 模拟关闭并重启 :8000 服务（重新实例化 Store 和 App，指向同一 SQLite 文件）
            reopened_store = SupervisorHistoryStore(db_path=db_path)
            self.assertEqual(len(reopened_store.list_all()), 1)

            reg2 = AgentRegistry(
                health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok", "model": "gemini-4-neon-medium"}}
            )
            ledger2 = CallAuditLedger()
            app2 = create_supervisor_app(
                registry=reg2,
                ledger=ledger2,
                runner=self._make_fake_runner(reg2, ledger2),
                history_db_path=db_path,
            )
            with TestClient(app2) as client2:
                items2 = client2.get("/api/history").json()["items"]
                self.assertEqual(len(items2), 1)
                self.assertEqual(items2[0]["answer"], "已完成 DE 排查与 DA 取数汇总。")
                self.assertTrue(items2[0]["timestamp"])

                del_resp = client2.delete("/api/history")
                self.assertEqual(del_resp.status_code, 200)
                self.assertEqual(del_resp.json()["deleted"], 1)
                self.assertEqual(client2.get("/api/history").json()["items"], [])

    def test_models_catalog_covers_all_acp_aliases(self) -> None:
        catalog = build_acp_model_catalog()
        catalog_ids = {m["model_id"] for m in catalog["models"]}
        expected_ids = set(ACP_MODEL_ALIASES.values())
        self.assertTrue(expected_ids.issubset(catalog_ids))

        with tempfile.TemporaryDirectory() as tmp_dir:
            reg = AgentRegistry(
                health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok", "model": "gemini-4-neon-medium"}}
            )
            ledger = CallAuditLedger()
            app = create_supervisor_app(
                registry=reg,
                ledger=ledger,
                runner=self._make_fake_runner(reg, ledger),
                history_db_path=Path(tmp_dir) / "models_test.db",
            )
            with TestClient(app) as client:
                resp = client.get("/api/models")
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertTrue(data["ok"])
                self.assertGreaterEqual(len(data["groups"]), 7)
                api_ids = {m["model_id"] for m in data["models"]}
                self.assertIn("gemini-4-neon-xhigh", api_ids)
                self.assertIn("claude-opus-5-5-high", api_ids)
                self.assertIn("gemini-pro-orchestrator-neon", api_ids)

    def test_single_worker_model_switch_proxy(self) -> None:
        worker_models = {
            "http://127.0.0.1:8001": "gemini-4-neon-medium",
            "http://127.0.0.1:8002": "gemini-4-neon-medium",
        }

        def fake_probe(url: str):
            return {
                "reachable": True,
                "health": {"status": "ok", "backend": "acp", "model": worker_models.get(url, "gemini-4-neon-medium")},
            }

        reg = AgentRegistry(health_probe_fn=fake_probe)
        ledger = CallAuditLedger()

        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_supervisor_app(
                registry=reg,
                ledger=ledger,
                runner=self._make_fake_runner(reg, ledger),
                history_db_path=Path(tmp_dir) / "worker_model_test.db",
            )
            with TestClient(app) as client:
                called_urls = []

                def fake_post(url: str, payload, timeout: float):
                    called_urls.append((url, payload))
                    if url.startswith("http://127.0.0.1:8001"):
                        worker_models["http://127.0.0.1:8001"] = payload["model"]
                        return {"ok": True, "backend": "acp", "model": payload["model"]}
                    return {"ok": False, "error": "Connection refused"}

                with mock.patch("etl_agent.api.supervisor_service.http_post_json", side_effect=fake_post):
                    # 仅切换 de-agent，不影响 da-agent
                    ok_resp = client.post("/api/registry/de-agent/model", json={"model": "opus-high"})
                    self.assertEqual(ok_resp.status_code, 200)
                    ok_data = ok_resp.json()
                    self.assertEqual(ok_data["agent_id"], "de-agent")
                    self.assertEqual(ok_data["model"], "claude-opus-5-5-high")
                    self.assertEqual(ok_data["agent"]["model"], "claude-opus-5-5-high")
                    self.assertEqual(len(called_urls), 1)
                    self.assertTrue(called_urls[0][0].endswith(":8001/api/model"))

                    # 验证 da-agent 模型保持原样未被改动
                    agents_by_id = {a["agent_id"]: a for a in client.get("/api/registry").json()["agents"]}
                    self.assertEqual(agents_by_id["de-agent"]["model"], "claude-opus-5-5-high")
                    self.assertEqual(agents_by_id["da-agent"]["model"], "gemini-4-neon-medium")

                    # 不存在的节点返回 404
                    not_found = client.post("/api/registry/unknown-agent/model", json={"model": "neon"})
                    self.assertEqual(not_found.status_code, 404)

                    # 目标子 Agent 返回失败时返回 502
                    fail_resp = client.post("/api/registry/da-agent/model", json={"model": "sonnet"})
                    self.assertEqual(fail_resp.status_code, 502)

    def test_async_task_running_live_trace_and_completion(self) -> None:
        import asyncio
        import threading
        import time

        step1_done = threading.Event()
        allow_finish = threading.Event()

        class SlowStreamingRunner:
            backend = "acp"
            model_name = "gemini-4-neon-medium"

            async def ask(self, question: str, on_trace=None):
                if on_trace is not None:
                    on_trace(
                        [
                            {
                                "step": 1,
                                "type": "http_delegate",
                                "service": "supervisor (:8000) -> de-agent (:8001)",
                                "tool": "call_de_agent",
                                "args": {"message": "查脏数据"},
                                "ok": True,
                                "result_summary": "ok=True, tokens=111",
                            }
                        ]
                    )
                step1_done.set()
                await asyncio.to_thread(allow_finish.wait, 5.0)
                final_trace = [
                    {
                        "step": 1,
                        "type": "http_delegate",
                        "service": "supervisor (:8000) -> de-agent (:8001)",
                        "tool": "call_de_agent",
                        "args": {"message": "查脏数据"},
                        "ok": True,
                        "result_summary": "ok=True, tokens=111",
                    },
                    {
                        "step": 2,
                        "type": "http_delegate",
                        "service": "supervisor (:8000) -> da-agent (:8002)",
                        "tool": "call_da_agent",
                        "args": {"question": "查 GMV"},
                        "ok": True,
                        "result_summary": "ok=True, tokens=222",
                    },
                ]
                if on_trace is not None:
                    on_trace(final_trace)
                return {
                    "ok": True,
                    "question": question,
                    "answer": "## 联合简报\nDE 与 DA 已完成分析。",
                    "model": self.model_name,
                    "backend": self.backend,
                    "trace": final_trace,
                    "tokens": {"supervisor": 300, "de_service": 111, "da_service": 222, "turn_total": 633},
                }

        reg = AgentRegistry(
            health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok", "model": "gemini-4-neon-medium"}}
        )
        ledger = CallAuditLedger()

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "async_tasks.db"
            app = create_supervisor_app(
                registry=reg,
                ledger=ledger,
                runner=SlowStreamingRunner(),
                history_db_path=db_path,
            )
            with TestClient(app) as client:
                # 1) 提交异步任务：立刻返回 task_id 与 running 状态
                submit = client.post("/api/concierge/tasks", json={"question": "请联合排查并出简报"})
                self.assertEqual(submit.status_code, 200)
                submit_data = submit.json()
                self.assertTrue(submit_data["ok"])
                task_id = submit_data["task_id"]
                self.assertEqual(submit_data["task"]["status"], "running")
                self.assertEqual(submit_data["task"]["question"], "请联合排查并出简报")

                # 2) 等待第一步实时 trace 落盘，验证刷新时 GET /api/history 能立刻看到 running + 实时 trace
                self.assertTrue(step1_done.wait(timeout=3.0))
                hist_running = client.get("/api/history").json()["items"]
                self.assertEqual(len(hist_running), 1)
                self.assertEqual(hist_running[0]["task_id"], task_id)
                self.assertEqual(hist_running[0]["status"], "running")
                self.assertEqual(len(hist_running[0]["trace"]), 1)
                self.assertEqual(hist_running[0]["trace"][0]["tool"], "call_de_agent")

                # keep_running=true 时不会误删正在执行的任务
                keep_del = client.delete("/api/history?keep_running=true")
                self.assertEqual(keep_del.status_code, 200)
                self.assertEqual(len(client.get("/api/history").json()["items"]), 1)

                # 3) 放行后台任务完成，轮询 GET /api/concierge/tasks/{task_id} 直到 done
                allow_finish.set()
                final_task = None
                for _ in range(50):
                    poll = client.get(f"/api/concierge/tasks/{task_id}")
                    self.assertEqual(poll.status_code, 200)
                    final_task = poll.json()["task"]
                    if final_task["status"] == "done":
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(final_task)
                self.assertEqual(final_task["status"], "done")
                self.assertIn("联合简报", final_task["answer"])
                self.assertEqual(final_task["total_tokens"], 633)
                self.assertEqual(len(final_task["trace"]), 2)
                self.assertEqual(final_task["trace"][1]["tool"], "call_da_agent")

                # 未知 task_id 返回 404
                self.assertEqual(client.get("/api/concierge/tasks/not-exist").status_code, 404)

    def test_async_task_error_status_recorded(self) -> None:
        import time

        class FailingRunner:
            backend = "acp"
            model_name = "gemini-4-neon-medium"

            async def ask(self, question: str, on_trace=None):
                raise RuntimeError("模拟后台推理异常")

        reg = AgentRegistry(
            health_probe_fn=lambda url: {"reachable": True, "health": {"status": "ok", "model": "gemini-4-neon-medium"}}
        )
        ledger = CallAuditLedger()

        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_supervisor_app(
                registry=reg,
                ledger=ledger,
                runner=FailingRunner(),
                history_db_path=Path(tmp_dir) / "async_err.db",
            )
            with TestClient(app) as client:
                task_id = client.post("/api/concierge/tasks", json={"question": "触发异常"}).json()["task_id"]
                task_state = None
                for _ in range(50):
                    task_state = client.get(f"/api/concierge/tasks/{task_id}").json()["task"]
                    if task_state["status"] == "error":
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(task_state)
                self.assertEqual(task_state["status"], "error")
                self.assertIn("模拟后台推理异常", task_state["error"])


if __name__ == "__main__":
    unittest.main()
